import Foundation

actor LiveT3AgentSource: T3AgentSource {
    typealias Transport = @Sendable (URLRequest) async throws -> (Data, HTTPURLResponse)

    private static let liveStatuses = ["running", "starting", "preparing", "queued", "waiting"]
    private let port: @Sendable () -> Int?
    private let loadCredential: @Sendable () async throws -> String?
    private let issueCredential: @Sendable () async throws -> Void
    private let send: Transport
    private let budget: Duration
    private let issuanceNow: @Sendable () -> ContinuousClock.Instant
    private var session: Session?
    private var rejectedToken: String?
    private var replacementAttemptedFor: String?
    private var nextIssueAt: ContinuousClock.Instant?
    private var issuingCredential = false
    private var knownLocal: Environment?
    private var knownPeers: [Environment] = []

    init(
        port: @escaping @Sendable () -> Int?,
        loadCredential: @escaping @Sendable () async throws -> String?,
        issueCredential: @escaping @Sendable () async throws -> Void,
        send: @escaping Transport,
        budget: Duration = .seconds(2),
        issuanceNow: @escaping @Sendable () -> ContinuousClock.Instant = { .now }
    ) {
        self.port = port
        self.loadCredential = loadCredential
        self.issueCredential = issueCredential
        self.send = send
        self.budget = budget
        self.issuanceNow = issuanceNow
    }

    init(credentialFile: URL? = nil) {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let t3Home = home.appendingPathComponent(".t3", isDirectory: true)
        let runtime = t3Home.appendingPathComponent("userdata/server-runtime.json")
        let credentials = T3AgentCredential(
            t3Home: t3Home,
            file: credentialFile ?? home.appendingPathComponent("Library/Application Support/BrainBar/t3-session")
        )
        let configuration = URLSessionConfiguration.ephemeral
        configuration.urlCache = nil
        configuration.connectionProxyDictionary = [:]
        let http = URLSession(configuration: configuration, delegate: NoRedirects(), delegateQueue: nil)
        self.init(
            port: {
                guard let data = try? Data(contentsOf: runtime) else { return nil }
                return (try? JSONDecoder().decode(RuntimePort.self, from: data))?.port
            },
            loadCredential: { try credentials.read() },
            issueCredential: { try await credentials.issue() },
            send: { request in
                let (data, response) = try await http.data(for: request)
                guard let response = response as? HTTPURLResponse else { throw Failure.unreadable }
                return (data, response)
            }
        )
    }

    func snapshot() async -> T3AgentSnapshot {
        let takenAt = Date()
        let deadline = ContinuousClock.now.advanced(by: budget)
        guard let port = port(), (1...65535).contains(port),
              let origin = URL(string: "http://127.0.0.1:\(port)") else {
            return fallback("T3 runtime unavailable", at: takenAt)
        }
        let identity: Environment
        do {
            let request = URLRequest(url: origin.appendingPathComponent(".well-known/t3/environment"))
            let data = try await Self.request(request, by: deadline, send: send).0
            identity = try JSONDecoder().decode(Environment.self, from: data)
        } catch {
            return fallback("T3 server unavailable", at: takenAt)
        }

        if knownLocal?.environmentId != identity.environmentId { knownPeers = [] }
        knownLocal = identity

        let stored: String?
        do {
            stored = try await Self.before(deadline, loadCredential)
        } catch {
            return fallback("T3 credential unavailable", at: takenAt)
        }
        guard let token = stored, token != rejectedToken else {
            beginCredentialIssue(replacing: stored)
            return fallback(authorizationStatus, at: takenAt)
        }

        let endpoint = origin.appendingPathComponent("mcp")
        var reopened = false
        while !Task.isCancelled && ContinuousClock.now < deadline {
            do {
                let active: Session
                if let session, session.endpoint == endpoint, session.environmentID == identity.environmentId,
                   session.token == token {
                    active = session
                } else {
                    active = try await openSession(endpoint: endpoint, environmentID: identity.environmentId,
                                                   token: token, by: deadline)
                    session = active
                }

                async let local = Self.counts(session: active, environmentID: nil, by: deadline, send: send)
                async let peers = Self.peerCounts(session: active, by: deadline, send: send)
                let localCounts = await local
                let linked = await peers
                if let environments = linked.environments { knownPeers = environments }
                if localCounts == .unauthorized || linked.failure == .unauthorized {
                    throw Failure.unauthorized
                }
                if localCounts == .sessionGone || linked.failure == .sessionGone {
                    throw Failure.sessionGone
                }
                let peerMacs = linked.macs ?? unknownPeers
                let macs = [MacAgents(id: identity.environmentId, name: identity.label,
                                      isThisMac: true, running: localCounts.running)] + peerMacs
                if localCounts.running == nil && peerMacs.allSatisfy({ $0.running == nil }) {
                    return fallback("T3 counts unavailable", at: takenAt, macs: macs)
                }
                return T3AgentSnapshot(macs: macs, source: .t3, takenAt: takenAt)
            } catch Failure.unauthorized {
                session = nil
                rejectedToken = token
                beginCredentialIssue(replacing: token)
                return fallback(authorizationStatus, at: takenAt)
            } catch Failure.sessionGone where !reopened {
                session = nil
                reopened = true
            } catch {
                return fallback("T3 MCP unavailable", at: takenAt)
            }
        }
        return fallback("T3 sample deadline exceeded", at: takenAt)
    }

    private var authorizationStatus: String {
        issuingCredential ? "T3 authorization in progress" : "T3 authorization unavailable; retry delayed"
    }

    private func beginCredentialIssue(replacing token: String?) {
        let now = issuanceNow()
        guard !issuingCredential, nextIssueAt.map({ now >= $0 }) ?? true else { return }
        if let token {
            guard replacementAttemptedFor != token else { return }
            replacementAttemptedFor = token
        }
        issuingCredential = true
        nextIssueAt = now.advanced(by: .seconds(30 * 60))
        // Let the CLI finish writing its session even when the current sample ends.
        Task.detached(priority: .utility) { [weak self, issueCredential] in
            do {
                try await issueCredential()
                await self?.finishCredentialIssue(succeeded: true)
            } catch {
                await self?.finishCredentialIssue(succeeded: false)
            }
        }
    }

    private func finishCredentialIssue(succeeded: Bool) {
        if !succeeded { replacementAttemptedFor = nil }
        issuingCredential = false
    }

    private var unknownPeers: [MacAgents] {
        knownPeers.map { MacAgents(id: $0.environmentId, name: $0.label, isThisMac: false, running: nil) }
    }

    private func fallback(_ reason: String, at date: Date, macs: [MacAgents]? = nil) -> T3AgentSnapshot {
        let unknownMacs = knownLocal.map { [$0.unknownLocal] + unknownPeers } ?? []
        return T3AgentSnapshot(macs: macs ?? unknownMacs, source: .processesOnly(reason: reason), takenAt: date)
    }

    private func openSession(endpoint: URL, environmentID: String, token: String, by deadline: ContinuousClock.Instant)
        async throws -> Session
    {
        let initial = Session(endpoint: endpoint, environmentID: environmentID, token: token)
        let (data, response) = try await Self.request(
            initial.request("initialize", id: 0, params: Initialize()), by: deadline, send: send
        )
        let reply = try Self.decode(Initialized.self, from: data, response: response, id: 0)
        guard let id = response.value(forHTTPHeaderField: "mcp-session-id"), !id.isEmpty else {
            throw Failure.unreadable
        }
        let active = Session(endpoint: endpoint, environmentID: environmentID, token: token,
                             id: id, version: reply.protocolVersion)
        _ = try await Self.request(active.request("notifications/initialized", id: nil as Int?, params: Empty()),
                                   by: deadline, send: send)
        return active
    }

    private static func counts(session: Session, environmentID: String?, by deadline: ContinuousClock.Instant,
                               send: @escaping Transport) async -> Counts
    {
        do {
            var cursor: Int?
            var seen = Set<String>()
            var counts = Dictionary(uniqueKeysWithValues: AgentFamily.allCases.map { ($0, 0) })
            repeat {
                let page: ThreadPage = try await call(
                    "t3_thread_list", session: session,
                    arguments: ThreadArguments(environmentId: environmentID, cursor: cursor),
                    by: deadline, send: send
                )
                for thread in page.threads where liveStatuses.contains(thread.status) {
                    if seen.insert(thread.threadId).inserted, let family = family(thread.providerInstanceId) {
                        counts[family, default: 0] += 1
                    }
                }
                if let next = page.nextCursor, next <= (cursor ?? 0) { throw Failure.unreadable }
                cursor = page.nextCursor
            } while cursor != nil
            return .measured(counts)
        } catch Failure.unauthorized {
            return .unauthorized
        } catch Failure.sessionGone {
            return .sessionGone
        } catch {
            return .unavailable
        }
    }

    private static func peerCounts(session: Session, by deadline: ContinuousClock.Instant, send: @escaping Transport)
        async -> (environments: [Environment]?, macs: [MacAgents]?, failure: Counts?)
    {
        let linked: LinkedEnvironments
        do {
            linked = try await call("t3_environment_links", session: session, arguments: Empty(),
                                    by: deadline, send: send)
            guard linked.environmentId == session.environmentID else { throw Failure.unreadable }
        } catch Failure.unauthorized {
            return (nil, nil, .unauthorized)
        } catch Failure.sessionGone {
            return (nil, nil, .sessionGone)
        } catch {
            return (nil, nil, nil)
        }
        return await withTaskGroup(of: (Int, MacAgents).self) { group in
            for (index, peer) in linked.links.enumerated() {
                group.addTask {
                    let counts = await counts(session: session, environmentID: peer.environmentId,
                                              by: deadline, send: send)
                    return (index, MacAgents(id: peer.environmentId, name: peer.label,
                                            isThisMac: false, running: counts.running))
                }
            }
            var results: [(Int, MacAgents)] = []
            for await result in group { results.append(result) }
            return (linked.links, results.sorted { $0.0 < $1.0 }.map { $0.1 }, nil)
        }
    }

    private static func family(_ provider: String) -> AgentFamily? {
        switch provider {
        case "claudeAgent": .claude
        case "codex", "codex-worker": .codex
        case "cursor": .cursor
        case "antigravity": .gemini
        default: nil
        }
    }

    private static func call<Result: Decodable, Arguments: Encodable>(
        _ tool: String, session: Session, arguments: Arguments, by deadline: ContinuousClock.Instant,
        send: @escaping Transport
    ) async throws -> Result {
        let id = UUID().uuidString
        let (data, response) = try await request(
            session.request("tools/call", id: id, params: ToolCall(name: tool, arguments: arguments)),
            by: deadline, send: send
        )
        let result = try decode(ToolReply<Result>.self, from: data, response: response, id: id)
        guard result.isError != true, let content = result.structuredContent else {
            throw Failure.unreadable
        }
        return content
    }

    private static func request(_ request: URLRequest, by deadline: ContinuousClock.Instant,
                                send: @escaping Transport) async throws -> (Data, HTTPURLResponse)
    {
        guard ContinuousClock.now < deadline else { throw Failure.timeout }
        var bounded = request
        let remaining = ContinuousClock.now.duration(to: deadline).components
        bounded.timeoutInterval = max(0.001, Double(remaining.seconds) + Double(remaining.attoseconds) / 1e18)
        let outbound = bounded
        let (data, response) = try await before(deadline) { try await send(outbound) }
        switch response.statusCode {
        case 200...299: return (data, response)
        case 401: throw Failure.unauthorized
        case 404: throw Failure.sessionGone
        default: throw Failure.unreadable
        }
    }

    private static func before<Value: Sendable>(
        _ deadline: ContinuousClock.Instant, _ work: @escaping @Sendable () async throws -> Value
    ) async throws -> Value {
        guard ContinuousClock.now < deadline else { throw Failure.timeout }
        return try await withThrowingTaskGroup(of: Value.self) { group in
            group.addTask { try await work() }
            group.addTask {
                try await ContinuousClock().sleep(until: deadline)
                throw Failure.timeout
            }
            defer { group.cancelAll() }
            guard let value = try await group.next() else { throw Failure.unreadable }
            return value
        }
    }

    private static func decode<Result: Decodable, ID: Decodable & Equatable>(
        _ type: Result.Type, from data: Data, response: HTTPURLResponse, id: ID
    ) throws -> Result {
        let decoder = JSONDecoder()
        if response.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("text/event-stream") == true {
            // Notifications may arrive before the response. SSE assigns an event at each blank line.
            guard let text = String(data: data, encoding: .utf8) else { throw Failure.unreadable }
            let events = text.replacingOccurrences(of: "\r\n", with: "\n")
                .components(separatedBy: "\n\n")
            for event in events {
                let payload = event.split(separator: "\n").filter { $0.hasPrefix("data:") }
                    .map { $0.dropFirst(5) }.joined(separator: "\n")
                if let reply = try? decoder.decode(Reply<ID, Result>.self, from: Data(payload.utf8)),
                   reply.id == id, let result = reply.result { return result }
            }
            throw Failure.unreadable
        }
        let reply = try decoder.decode(Reply<ID, Result>.self, from: data)
        guard reply.id == id, let result = reply.result else { throw Failure.unreadable }
        return result
    }

    private enum Failure: Error { case unreadable, unauthorized, sessionGone, timeout }
    private enum Counts: Equatable {
        case measured([AgentFamily: Int]), unavailable, unauthorized, sessionGone
        var running: [AgentFamily: Int]? {
            if case let .measured(counts) = self { return counts }
            return nil
        }
    }

    private struct RuntimePort: Decodable { let port: Int }
    private struct Environment: Decodable {
        let environmentId: String
        let label: String
        var unknownLocal: MacAgents {
            MacAgents(id: environmentId, name: label, isThisMac: true, running: nil)
        }
    }
    private struct LinkedEnvironments: Decodable {
        let environmentId: String
        let links: [Environment]
    }
    private struct ThreadPage: Decodable {
        struct Thread: Decodable {
            let threadId: String
            let providerInstanceId: String
            let status: String
        }
        let threads: [Thread]
        let nextCursor: Int?
    }
    private struct ThreadArguments: Encodable {
        let allProjects = true
        let includeSubagents = true
        let statuses = LiveT3AgentSource.liveStatuses
        let limit = 100
        let environmentId: String?
        let cursor: Int?
    }
    private struct Empty: Encodable {}
    private struct Initialize: Encodable {
        struct Client: Encodable {
            let name = "BrainBar"
            let version = "1"
        }
        let protocolVersion = "2025-06-18"
        let capabilities = Empty()
        let clientInfo = Client()
    }
    private struct Initialized: Decodable { let protocolVersion: String }
    private struct Message<ID: Encodable, Params: Encodable>: Encodable {
        let jsonrpc = "2.0"
        let id: ID?
        let method: String
        let params: Params
    }
    private struct Reply<ID: Decodable, Result: Decodable>: Decodable {
        let id: ID?
        let result: Result?
    }
    private struct ToolCall<Arguments: Encodable>: Encodable {
        let name: String
        let arguments: Arguments
    }
    private struct ToolReply<Result: Decodable>: Decodable {
        let isError: Bool?
        let structuredContent: Result?
    }
    private struct Session: Sendable {
        let endpoint: URL
        let environmentID: String
        let token: String
        var id: String? = nil
        var version: String? = nil

        func request<ID: Encodable, Params: Encodable>(_ method: String, id: ID?, params: Params) throws -> URLRequest {
            var request = URLRequest(url: endpoint)
            request.httpMethod = "POST"
            request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            request.setValue(self.id, forHTTPHeaderField: "mcp-session-id")
            request.setValue(version, forHTTPHeaderField: "mcp-protocol-version")
            request.httpBody = try JSONEncoder().encode(Message(id: id, method: method, params: params))
            return request
        }
    }

    private final class NoRedirects: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }
}
