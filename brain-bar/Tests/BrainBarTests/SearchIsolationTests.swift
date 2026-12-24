import Foundation
import SQLite3
import XCTest
@testable import BrainBar

/// Holds the first `lower()` call SQLite makes on a connection, so a real search statement
/// stays open until the test releases it.
private final class StatementLatch: @unchecked Sendable {
    let entered = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var armed = true

    func install(on database: BrainDatabase) {
        let context = Unmanaged.passUnretained(self).toOpaque()
        let rc = try? database.withSQLiteHandleForTesting { handle in
            sqlite3_create_function_v2(handle, "lower", 1, SQLITE_UTF8, context, { call, _, values in
                Unmanaged<StatementLatch>.fromOpaque(sqlite3_user_data(call)).takeUnretainedValue().holdOnce()
                let text = values?[0].flatMap(sqlite3_value_text).map { String(cString: $0) } ?? ""
                sqlite3_result_text(call, text.lowercased(), -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self))
            }, nil, nil, nil)
        }
        XCTAssertEqual(rc, SQLITE_OK)
    }

    private func holdOnce() {
        let hold = lock.withLock { () -> Bool in
            defer { armed = false }
            return armed
        }
        guard hold else { return }
        entered.signal()
        release.wait()
    }
}

/// One newline-framed MCP connection.
private final class LineClient {
    private(set) var fd: Int32
    private var buffer = Data()

    init(path: String) throws {
        fd = socket(AF_UNIX, SOCK_STREAM, 0)
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: path.utf8.prefix($0.count - 1)) }
        let size = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, size) }
        }
        guard rc == 0 else { throw POSIXError(.init(rawValue: errno) ?? .ECONNREFUSED) }
    }

    deinit { hangUp() }

    func hangUp() {
        if fd >= 0 { close(fd) }
        fd = -1
    }

    func send(_ id: Int, _ method: String, _ params: [String: Any] = [:]) throws {
        var data = try JSONSerialization.data(withJSONObject: [
            "jsonrpc": "2.0", "id": id, "method": method, "params": params,
        ])
        data.append(0x0A)
        let sent = data.withUnsafeBytes { write(fd, $0.baseAddress!, $0.count) }
        XCTAssertEqual(sent, data.count)
    }

    func call(_ id: Int, _ tool: String, _ arguments: [String: Any]) throws {
        try send(id, "tools/call", ["name": tool, "arguments": arguments])
    }

    /// The next message, or nil when none arrives in time.
    func next(within seconds: TimeInterval = 5) throws -> [String: Any]? {
        let deadline = Date().addingTimeInterval(seconds)
        while true {
            if let end = buffer.firstIndex(of: 0x0A) {
                let line = Data(buffer[buffer.startIndex..<end])
                buffer = Data(buffer[buffer.index(after: end)...])
                return try JSONSerialization.jsonObject(with: line) as? [String: Any]
            }
            var ready = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let remaining = Int32(max(0, deadline.timeIntervalSinceNow * 1_000))
            guard poll(&ready, 1, remaining) > 0 else { return nil }
            var chunk = [UInt8](repeating: 0, count: 65_536)
            let count = read(fd, &chunk, chunk.count)
            guard count > 0 else { return nil }
            buffer.append(contentsOf: chunk[0..<count])
        }
    }
}

private func resultText(_ message: [String: Any]?) -> String {
    let result = message?["result"] as? [String: Any]
    return (result?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
}

/// One slow search must not silence BrainBar for everyone else.
final class SearchIsolationTests: XCTestCase {
    private var path = ""
    private var socketPath = ""

    override func setUpWithError() throws {
        path = brainBarTestTemporaryPath() + "search-isolation-\(UUID().uuidString).db"
        socketPath = (ProcessInfo.processInfo.environment["BRAINBAR_TEST_SOCKET_DIR"] ?? "/tmp")
            + "/bb-iso-\(UUID().uuidString.prefix(8)).sock"
        let seed = BrainDatabase(path: path)
        try seed.insertChunk(id: "needle-1", content: "quokka needle fixture", sessionId: "s", project: "fixture", contentType: "note", importance: 5)
        try seed.insertEntity(id: "e1", type: "tool", name: "Fixture Tool")
        seed.close()
    }

    override func tearDown() {
        removeBrainBarTestDatabase(path)
        super.tearDown()
    }

    /// Production topology: BrainBar opens its own connections, and the latch sits on the one that searches.
    private func withServer(
        latch: StatementLatch,
        helper: HybridSearchClientProtocol? = nil,
        configure: (BrainBarServer) -> Void = { _ in },
        _ body: () throws -> Void
    ) throws {
        let ready = DispatchSemaphore(value: 0)
        let server = BrainBarServer(socketPath: socketPath, dbPath: path, hybridSearchClient: helper, enableHybridSearchHelper: false)
        server.onSearchDatabaseOpenedForTesting = { latch.install(on: $0) }
        server.onDatabaseReady = { _ in ready.signal() }
        configure(server)
        server.start()
        defer {
            latch.release.signal()
            XCTAssertEqual(server.stopAndDrainForTesting(deadline: .now() + 10), .finished)
        }
        XCTAssertEqual(ready.wait(timeout: .now() + 10), .success)
        try body()
    }

    func testHeldSearchBlocksNoOtherClientAndSavesAreAccepted() throws {
        let latch = StatementLatch()
        try withServer(latch: latch) {
            let searcher = try LineClient(path: socketPath)
            try searcher.call(1, "brain_search", ["query": "quokka"])
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success, "The search never reached SQLite")

            // From here until the release, the search statement is open.
            let other = try LineClient(path: socketPath)
            try other.send(2, "initialize")
            let hello = try XCTUnwrap(try other.next(), "initialize got no answer while another client's search was running")
            XCTAssertEqual(hello["id"] as? Int, 2)
            try other.call(3, "brain_store", ["content": "saved during a slow search \(UUID().uuidString)"])
            let save = try XCTUnwrap(try other.next(), "brain_store got no answer while a search was running")
            XCTAssertEqual((save["result"] as? [String: Any])?["status"] as? String, "STORED", resultText(save))
            try other.call(4, "brain_recall", ["mode": "stats"])
            let recall = try XCTUnwrap(try other.next(), "brain_recall got no answer while a search was running")
            XCTAssertNil((recall["result"] as? [String: Any])?["isError"])
            XCTAssertNil(try searcher.next(within: 0), "The search must still be held at this point")

            latch.release.signal()
            let found = try XCTUnwrap(try searcher.next(within: 10))
            XCTAssertEqual(found["id"] as? Int, 1)
            XCTAssertTrue(resultText(found).contains("needle-1"), resultText(found))
        }
    }

    func testDisconnectedSearcherGetsNoMoreWorkAndItsReplyReachesNobody() throws {
        let latch = StatementLatch()
        // Always fails, so every search that runs is counted here and then takes the fallback.
        let helper = RecordingHybridSearchClient()
        let accepted = FDLog(), closed = DispatchSemaphore(value: 0)
        try withServer(latch: latch, helper: helper, configure: {
            $0.onClientAccepted = { accepted.append($0) }
            $0.onClientDescriptorClosed = { _ in closed.signal() }
        }) {
            let gone = try LineClient(path: socketPath)
            try gone.call(1, "brain_search", ["query": "quokka"])
            try gone.call(10, "brain_search", ["query": "never needed"])
            // Answered on the request queue, so the server has read the second search too.
            try gone.send(11, "ping")
            XCTAssertEqual(try gone.next()?["id"] as? Int, 11)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            gone.hangUp()
            XCTAssertEqual(closed.wait(timeout: .now() + 5), .success, "A held search must not delay a disconnect")
            let next = try LineClient(path: socketPath)
            try next.send(2, "initialize")
            XCTAssertEqual(try next.next()?["id"] as? Int, 2)
            XCTAssertEqual(accepted.values.first, accepted.values.last, "Fixture must reuse the closed descriptor")

            latch.release.signal()
            // Searches answer in order, so the old reply would arrive before this one.
            try next.call(3, "brain_search", ["query": "quokka"])
            XCTAssertEqual(try next.next(within: 10)?["id"] as? Int, 3)
            XCTAssertEqual(helper.requests.count, 2, "The abandoned search still waiting its turn must be dropped")
        }
    }

    /// A one-shot client behind a pipe closes its sending side as soon as it has asked.
    func testClientThatStoppedSendingStillGetsItsSearchAnswer() throws {
        let latch = StatementLatch()
        let closed = DispatchSemaphore(value: 0)
        try withServer(latch: latch, configure: { $0.onClientDescriptorClosed = { _ in closed.signal() } }) {
            let oneShot = try LineClient(path: socketPath)
            try oneShot.call(1, "brain_search", ["query": "quokka"])
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            XCTAssertEqual(shutdown(oneShot.fd, SHUT_WR), 0)
            // Arrives after that end-of-file, which gives the server its chance to drop the caller.
            let other = try LineClient(path: socketPath)
            try other.send(2, "ping")
            XCTAssertEqual(try other.next()?["id"] as? Int, 2)

            latch.release.signal()
            let found = try XCTUnwrap(try oneShot.next(within: 10), "The answer to a finished one-shot call was dropped")
            XCTAssertTrue(resultText(found).contains("needle-1"), resultText(found))
            XCTAssertEqual(closed.wait(timeout: .now() + 5), .success, "The connection must close once it is answered")
        }
    }

    // MARK: - The fallback's limit

    /// A statement that runs far past any limit used here, but ends by itself if nothing stops it.
    /// The temporary view hides the real table on the connection that runs this, and only there.
    private static let slowAliases = """
        CREATE TEMP VIEW kg_entity_aliases AS
        WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 20000000)
        SELECT 'a' || i AS alias, 'e1' AS entity_id FROM n;
        """
    private static let normalAliases = "DROP VIEW temp.kg_entity_aliases;"

    private func search(_ router: MCPRouter, _ arguments: [String: Any] = [:]) throws -> (result: [String: Any], text: String) {
        let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [
            "name": "brain_search", "arguments": ["query": "quokka"].merging(arguments) { $1 },
        ]])
        return (try XCTUnwrap(reply["result"] as? [String: Any]), resultText(reply))
    }

    func testFallbackStopsAtItsLimitAndSaysSo() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full", localSearchTimeLimit: 0.05)
        router.setDatabases(write: db, read: db)
        db.exec(Self.slowAliases)

        let cut = try search(router)
        XCTAssertNil(cut.result["isError"])
        XCTAssertTrue(cut.text.contains("stopped at its"), cut.text)
        XCTAssertFalse(cut.text.contains("No results found"), "A stopped search is not a search with no matches")
        XCTAssertEqual((cut.result["_meta"] as? [String: Any])?["cut"] as? String, "time_limit")

        // The limit belongs to that one search: the same connection works normally afterwards.
        db.exec(Self.normalAliases)
        let whole = try search(router)
        XCTAssertTrue(whole.text.contains("needle-1"), whole.text)
        XCTAssertFalse(whole.text.contains("stopped at its"), whole.text)
        XCTAssertNil((whole.result["_meta"] as? [String: Any])?["cut"])
    }

    func testNoticeSeparatesAPartialListFromAnEmptyOne() {
        let partial = MCPRouter.incompleteSearchNotice(.timeLimit, shown: 2, timeLimit: 8)
        XCTAssertEqual(partial, "Search stopped at its 8 s limit, so this list is incomplete: try again, or use fewer, rarer words.")
        let empty = MCPRouter.incompleteSearchNotice(.databaseError(SQLITE_BUSY), shown: 0, timeLimit: 8)
        XCTAssertTrue(empty.hasPrefix("Search stopped on a database error (SQLite 5) before it found anything."), empty)
    }

    func testStoppedUnreadSearchMarksNothingDelivered() throws {
        let writer = BrainDatabase(path: path)
        defer { writer.close() }
        _ = try writer.upsertSubscription(agentID: "reader", tags: [])
        let reader = BrainDatabase(path: path, openConfiguration: .init(busyTimeoutMillis: 250, readOnly: true))
        defer { reader.close() }
        let router = MCPRouter(profile: "full", localSearchTimeLimit: 0.05)
        router.setDatabases(write: writer, read: reader)
        let unread: [String: Any] = ["agent_id": "reader", "unread_only": true]

        reader.exec("PRAGMA query_only = OFF") // Allows the temporary view; the file itself stays read-only.
        reader.exec(Self.slowAliases)
        XCTAssertTrue(try search(router, unread).text.contains("stopped at its"))
        XCTAssertEqual(try writer.subscription(agentID: "reader")?.lastDeliveredSeq, 0)

        reader.exec(Self.normalAliases)
        XCTAssertTrue(try search(router, unread).text.contains("needle-1"))
        XCTAssertGreaterThan(try XCTUnwrap(writer.subscription(agentID: "reader")).lastDeliveredSeq, 0)
    }
}

private final class FDLog: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [Int32] = []
    var values: [Int32] { lock.withLock { stored } }
    func append(_ fd: Int32) { lock.withLock { stored.append(fd) } }
}
