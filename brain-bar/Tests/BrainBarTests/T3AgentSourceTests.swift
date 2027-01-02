import Darwin
import Foundation
import os
import XCTest
@testable import BrainBar

final class T3AgentSourceTests: XCTestCase {
    func testBothMacsAndOnlyLiveSupportedProviders() async {
        let server = StubServer()
        let snapshot = await server.source().snapshot()

        XCTAssertEqual(snapshot.source, .t3)
        XCTAssertEqual(snapshot.macs, [
            MacAgents(id: "local", name: "MacBook Pro", isThisMac: true,
                      running: [.claude: 1, .codex: 2, .cursor: 1, .gemini: 0]),
            MacAgents(id: "m1", name: "M1", isThisMac: false,
                      running: [.claude: 0, .codex: 0, .cursor: 0, .gemini: 1]),
        ])
    }

    func testSlowPeerKeepsItsPositionWithUnknownCounts() async {
        let server = StubServer(slowPeer: true)
        let source = server.source(budget: .milliseconds(500))
        let start = ContinuousClock.now
        let snapshot = await source.snapshot()

        XCTAssertLessThan(start.duration(to: .now), .seconds(2))
        XCTAssertEqual(snapshot.source, .t3)
        XCTAssertEqual(snapshot.macs.map(\.id), ["local", "m1", "other"])
        XCTAssertEqual(snapshot.macs.first(where: { $0.id == "local" })?.running?[.codex], 2)
        XCTAssertNil(snapshot.macs.first(where: { $0.id == "m1" })?.running)
        XCTAssertEqual(snapshot.macs.first(where: { $0.id == "other" })?.running?[.gemini], 1)
    }

    func testUnauthorizedReissuesOnceAndReusesTheNewSession() async throws {
        let server = StubServer(rejectOriginal: true)
        let source = server.source()
        let first = await source.snapshot()
        guard case .processesOnly = first.source else { return XCTFail("Expected fallback while issuing") }
        try await server.waitForIssuedCredential()

        let second = await source.snapshot()
        let third = await source.snapshot()
        let issues = await server.issues
        let initializations = await server.initializations

        XCTAssertEqual(second.source, .t3)
        XCTAssertEqual(second.macs, third.macs)
        XCTAssertEqual(issues, 1)
        XCTAssertEqual(initializations, 2)
    }

    func testPersistent401IssuesOnceAcrossTwoAndManySnapshots() async throws {
        let server = StubServer(rejectOriginal: true, rejectReplacement: true)
        let source = server.source()
        let first = await source.snapshot()
        try await server.waitForIssuedCredential()
        let second = await source.snapshot()
        let issuesAfterTwo = await server.issues
        XCTAssertEqual(issuesAfterTwo, 1)

        for _ in 0..<24 {
            let snapshot = await source.snapshot()
            guard case .processesOnly = snapshot.source else { return XCTFail("Expected process fallback") }
        }

        guard case .processesOnly = first.source, case .processesOnly = second.source else {
            return XCTFail("Expected process fallback")
        }
        XCTAssertEqual(second.macs.map(\.running), [nil])
        let totalIssues = await server.issues
        let initializations = await server.initializations
        XCTAssertEqual(totalIssues, 1)
        XCTAssertEqual(initializations, 2)
    }

    func testFailedReplacementRetriesAfterBackoffAndRecovers() async throws {
        let server = StubServer(rejectOriginal: true, issueFailures: 1)
        let clock = OSAllocatedUnfairLock(initialState: ContinuousClock.now)
        let source = server.source(issuanceNow: { clock.withLock { $0 } })

        _ = await source.snapshot()
        try await waitForRetryDelay(source)
        clock.withLock { $0 = $0.advanced(by: .seconds(30 * 60)) }
        _ = await source.snapshot()
        try await server.waitForIssuedCredential()
        let recovered = await source.snapshot()
        let issues = await server.issues

        XCTAssertEqual(issues, 2)
        XCTAssertEqual(recovered.source, .t3)
        XCTAssertEqual(recovered.macs.first?.running?[.codex], 2)
    }

    func testRepeatedFailedReplacementsAreLimitedToOnePerBackoffWindow() async throws {
        let server = StubServer(rejectOriginal: true, issueFailures: 3)
        let clock = OSAllocatedUnfairLock(initialState: ContinuousClock.now)
        let source = server.source(issuanceNow: { clock.withLock { $0 } })

        for window in 1...3 {
            _ = await source.snapshot()
            try await waitForRetryDelay(source)
            clock.withLock { $0 = $0.advanced(by: .seconds(30 * 60 - 1)) }
            for _ in 0..<8 {
                let snapshot = await source.snapshot()
                XCTAssertEqual(snapshot.source, .processesOnly(reason: "T3 authorization unavailable; retry delayed"))
            }
            let issues = await server.issues
            XCTAssertEqual(issues, window)
            clock.withLock { $0 = $0.advanced(by: .seconds(1)) }
        }
    }

    func testHungIssuerTimesOutAndRetriesOncePerBackoffWindow() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        let issuer = directory.appendingPathComponent("t3")
        let pidFile = directory.appendingPathComponent("t3.pids")
        let file = directory.appendingPathComponent("t3-session")
        let credential = T3AgentCredential(t3Home: directory, file: file)
        let script = """
        #!/bin/sh
        trap '' TERM
        printf '%s\\n' "$$" >> "$0.pids"
        exec /bin/sleep 30
        """

        func issuerPIDs() -> [pid_t] {
            (try? String(contentsOf: pidFile, encoding: .utf8))?
                .split(whereSeparator: \.isNewline).compactMap { pid_t($0) } ?? []
        }

        defer {
            for pid in issuerPIDs() where kill(pid, 0) == 0 { _ = kill(pid, SIGKILL) }
            try? FileManager.default.removeItem(at: directory)
        }
        try Data(script.utf8).write(to: issuer)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: issuer.path)

        let server = StubServer(rejectOriginal: true)
        let clock = OSAllocatedUnfairLock(initialState: ContinuousClock.now)
        let source = server.source(issuanceNow: { clock.withLock { $0 } }, issueCredential: {
            // A busy Mac can take over half a second to start a new script, and the count needs its first line.
            try await credential.issue(executable: issuer.path, timeout: 2)
        })

        for window in 1...2 {
            let started = await source.snapshot()
            XCTAssertEqual(started.source, .processesOnly(reason: "T3 authorization in progress"))
            try await waitForRetryDelay(source)
            let timedOut = await source.snapshot()
            guard timedOut.source == .processesOnly(reason: "T3 authorization unavailable; retry delayed") else {
                return XCTFail("Hung issuer stayed in progress after the deadline")
            }
            clock.withLock { $0 = $0.advanced(by: .seconds(30 * 60 - 1)) }
            for _ in 0..<8 {
                let snapshot = await source.snapshot()
                XCTAssertEqual(snapshot.source, .processesOnly(reason: "T3 authorization unavailable; retry delayed"))
            }
            let pids = issuerPIDs()
            XCTAssertEqual(pids.count, window)
            let pid = try XCTUnwrap(pids.last)
            let deadline = ContinuousClock.now.advanced(by: .seconds(3))
            while kill(pid, 0) == 0 && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(20))
            }
            XCTAssertEqual(kill(pid, 0), -1, "The hung issuer must exit after the timeout")
            clock.withLock { $0 = $0.advanced(by: .seconds(1)) }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
    }

    private func waitForRetryDelay(_ source: LiveT3AgentSource) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(6))
        repeat {
            let snapshot = await source.snapshot()
            if snapshot.source == .processesOnly(reason: "T3 authorization unavailable; retry delayed") { return }
            try await Task.sleep(for: .milliseconds(10))
        } while ContinuousClock.now < deadline
        XCTFail("Expected authorization fallback with a retry delay")
    }

    func testSlowIssuanceSurvivesSampleDeadline() async throws {
        let server = StubServer(initialToken: nil, issueDelay: .seconds(1))
        let source = server.source(budget: .milliseconds(250))
        let start = ContinuousClock.now
        let first = await source.snapshot()
        let elapsed = start.duration(to: .now)
        guard case .processesOnly = first.source else { return XCTFail("Expected fallback while issuing") }
        XCTAssertLessThan(elapsed, .milliseconds(500))
        _ = await source.snapshot()
        try await server.waitForIssuedCredential()
        let snapshot = await source.snapshot()
        let issues = await server.issues
        XCTAssertEqual(snapshot.source, .t3)
        XCTAssertEqual(issues, 1)
    }

    func testFailedLinkDiscoveryRetainsKnownMacAndPeer401DoesNotReissue() async throws {
        let server = StubServer()
        let source = server.source()
        let first = await source.snapshot()
        XCTAssertEqual(first.macs.count, 2)
        let local = try XCTUnwrap(first.macs.first)

        await server.setLinksFailure(true)
        let missingLinks = await source.snapshot()
        await server.setLinksFailure(false)
        await server.rejectPeer()
        let rejectedPeer = await source.snapshot()
        for snapshot in [missingLinks, rejectedPeer] {
            XCTAssertEqual(snapshot.source, .t3)
            XCTAssertEqual(snapshot.macs, [
                local, MacAgents(id: "m1", name: "M1", isThisMac: false, running: nil),
            ])
        }
        let issues = await server.issues
        XCTAssertEqual(issues, 0)
    }

    func testMissingT3RuntimeFallsBackBeforeIssuingOrConnecting() async {
        let source = LiveT3AgentSource(port: { nil }, loadCredential: {
            XCTFail("Unexpected credential lookup")
            throw URLError(.cancelled)
        }, issueCredential: {
            XCTFail("Unexpected credential issuance")
        }, send: { _ in
            XCTFail("Unexpected connection")
            throw URLError(.cancelled)
        })

        let snapshot = await source.snapshot()
        guard case .processesOnly = snapshot.source else { return XCTFail("Expected process fallback") }
        XCTAssertTrue(snapshot.macs.isEmpty)
    }

    func testStoredCredentialRequiresOwnerOnlyPermissions() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("t3-session")
        try Data("fixture-token".utf8).write(to: file)
        let credential = T3AgentCredential(t3Home: directory, file: file)
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file.path)
        do {
            _ = try credential.read()
            XCTFail("A world-readable credential must be refused")
        } catch {
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        }
        let token = try credential.read()
        XCTAssertEqual(token, "fixture-token")
    }

    @MainActor
    func testPipelineUsesT3ZeroAndPreservesProcessFallback() {
        let monitor = AgentActivityMonitor(snapshotProvider: { "2918 1 2.1.114 claude --resume x\n" },
                                           executablePathResolver: { _ in nil })
        let activity = monitor.sample()
        let local = MacAgents(id: "local", name: "MacBook Pro", isThisMac: true,
                              running: [.claude: 0, .codex: 2, .cursor: 0, .gemini: 0])
        let peer = MacAgents(id: "m1", name: "M1", isThisMac: false, running: nil)
        let t3 = T3AgentSnapshot(macs: [local, peer], source: .t3, takenAt: Date())
        var inputs = BrainBarDesignFixture.inputs(.calm)
        inputs.t3Agents = t3
        inputs.agents = NDStore.agents(activity, nil, t3: t3)

        let state = NDPipelineState.make(inputs)
        XCTAssertEqual(state.agentsRunning, local.running)
        XCTAssertEqual(state.macs, [local, peer])
        XCTAssertEqual(state.agentsSource, .t3)

        let fallback = T3AgentSnapshot(macs: [], source: .processesOnly(reason: "T3 unavailable"), takenAt: Date())
        inputs.t3Agents = fallback
        inputs.agents = NDStore.agents(activity, nil, t3: fallback)
        XCTAssertEqual(NDPipelineState.make(inputs).agentsRunning[.claude], 1)
    }

    private actor StubServer {
        let slowPeer: Bool
        let rejectOriginal: Bool
        let rejectReplacement: Bool
        let issueDelay: Duration
        let issueFailures: Int
        private var token: String?
        private var linksFail = false
        private var peerRejects = false
        private(set) var issues = 0
        private(set) var initializations = 0

        init(slowPeer: Bool = false, rejectOriginal: Bool = false, rejectReplacement: Bool = false,
             initialToken: String? = "old", issueDelay: Duration = .zero, issueFailures: Int = 0) {
            self.slowPeer = slowPeer
            self.rejectOriginal = rejectOriginal
            self.rejectReplacement = rejectReplacement
            self.token = initialToken
            self.issueDelay = issueDelay
            self.issueFailures = issueFailures
        }

        nonisolated func source(
            budget: Duration = .seconds(2),
            issuanceNow: @escaping @Sendable () -> ContinuousClock.Instant = { .now },
            issueCredential: (@Sendable () async throws -> Void)? = nil
        ) -> LiveT3AgentSource {
            LiveT3AgentSource(port: { 3773 }, loadCredential: { await self.token },
                              issueCredential: issueCredential ?? { try await self.issue() },
                              send: { try await self.send($0) }, budget: budget, issuanceNow: issuanceNow)
        }

        private func issue() async throws {
            issues += 1
            if issueDelay > .zero { try await Task.sleep(for: issueDelay) }
            if issues <= issueFailures { throw URLError(.resourceUnavailable) }
            token = "new"
        }

        func waitForIssuedCredential() async throws {
            let deadline = ContinuousClock.now.advanced(by: .seconds(3))
            while token != "new" && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertEqual(token, "new")
        }

        func setLinksFailure(_ failing: Bool) { linksFail = failing }
        func rejectPeer() { peerRejects = true }

        private func send(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
            let url = try XCTUnwrap(request.url)
            XCTAssertEqual(url.host, "127.0.0.1")
            if url.path == "/.well-known/t3/environment" {
                XCTAssertNil(request.value(forHTTPHeaderField: "Authorization"))
                return try reply(["environmentId": "local", "label": "MacBook Pro"], url: url)
            }
            XCTAssertEqual(url.path, "/mcp")
            XCTAssertEqual(request.httpMethod, "POST")
            let bodyData = try XCTUnwrap(request.httpBody)
            let body = try XCTUnwrap(JSONSerialization.jsonObject(with: bodyData) as? [String: Any])
            if body["method"] as? String == "initialize" {
                initializations += 1
                return try reply(["id": 0, "result": ["protocolVersion": "2025-06-18"]], url: url,
                                 headers: ["mcp-session-id": "session"])
            }
            XCTAssertEqual(request.value(forHTTPHeaderField: "mcp-session-id"), "session")
            XCTAssertEqual(request.value(forHTTPHeaderField: "mcp-protocol-version"), "2025-06-18")
            if body["method"] as? String == "notifications/initialized" {
                XCTAssertNil(body["id"])
                return try reply([:], url: url, status: 202)
            }
            let authorization = request.value(forHTTPHeaderField: "Authorization")
            if (rejectOriginal && authorization == "Bearer old")
                || (rejectReplacement && authorization == "Bearer new") {
                return try reply([:], url: url, status: 401)
            }
            XCTAssertEqual(body["method"] as? String, "tools/call")
            let params = try XCTUnwrap(body["params"] as? [String: Any])
            let id = try XCTUnwrap(body["id"] as? String)
            let output: [String: Any]
            if params["name"] as? String == "t3_environment_links" {
                if linksFail { return try reply([:], url: url, status: 503) }
                var links = [["environmentId": "m1", "label": "M1"]]
                if slowPeer { links.append(["environmentId": "other", "label": "Other Mac"]) }
                output = ["environmentId": "local", "links": links]
            } else {
                XCTAssertEqual(params["name"] as? String, "t3_thread_list")
                let args = try XCTUnwrap(params["arguments"] as? [String: Any])
                XCTAssertEqual(args["allProjects"] as? Bool, true)
                XCTAssertEqual(args["includeSubagents"] as? Bool, true)
                XCTAssertEqual(Set(args["statuses"] as? [String] ?? []), ["running", "starting", "preparing", "queued", "waiting"])
                let threads: [[String: String]]
                let next: Any
                if let peer = args["environmentId"] as? String {
                    if peerRejects { return try reply([:], url: url, status: 401) }
                    if peer == "m1", slowPeer { try await Task.sleep(for: .seconds(10)) }
                    threads = [thread("a", "antigravity", "queued"), thread("b", "kiro", "running")]
                    next = NSNull()
                } else if args["cursor"] == nil {
                    threads = [thread("a", "claudeAgent", "waiting"), thread("b", "codex-worker", "running"),
                               thread("c", "cursor", "starting"), thread("d", "grok", "running")]
                    next = 4
                } else {
                    XCTAssertEqual(args["cursor"] as? Int, 4)
                    threads = [thread("b", "codex-worker", "running"), thread("e", "codex", "preparing"),
                               thread("f", "cursor", "completed")]
                    next = NSNull()
                }
                output = ["threads": threads, "nextCursor": next]
            }
            return try reply(["id": id, "result": ["structuredContent": output]], url: url, sse: true)
        }

        private func thread(_ id: String, _ provider: String, _ status: String) -> [String: String] {
            ["threadId": id, "providerInstanceId": provider, "status": status]
        }

        private func reply(_ result: [String: Any], url: URL, status: Int = 200,
                           headers: [String: String] = [:], sse: Bool = false) throws -> (Data, HTTPURLResponse) {
            let json = try JSONSerialization.data(withJSONObject: result)
            var fields = headers
            fields["Content-Type"] = sse ? "text/event-stream" : "application/json"
            let response = try XCTUnwrap(HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: fields))
            if !sse { return (json, response) }
            let text = "data: {\"method\":\"notifications/tools/list_changed\"}\r\n\r\ndata: "
                + String(decoding: json, as: UTF8.self) + "\r\n\r\n"
            return (Data(text.utf8), response)
        }
    }
}
