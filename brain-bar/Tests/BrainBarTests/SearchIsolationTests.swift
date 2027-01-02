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
        let rc = try? database.withSQLiteHandleForTesting { (handle: OpaquePointer) -> Int32 in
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

    init(path: String, socket opened: Int32? = nil) throws {
        fd = opened ?? socket(AF_UNIX, SOCK_STREAM, 0)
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

    /// Hangs up, but keeps the descriptor number taken until this client goes away.
    func hangUp(leaving filler: Int32) {
        XCTAssertEqual(dup2(filler, fd), fd)
    }

    func send(_ id: Int, _ method: String, _ params: [String: Any] = [:]) throws {
        var data = try JSONSerialization.data(withJSONObject: [
            "jsonrpc": "2.0", "id": id, "method": method, "params": params,
        ])
        data.append(0x0A)
        let sent = data.withUnsafeBytes { bytes in write(fd, bytes.baseAddress, bytes.count) }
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

/// A value one thread leaves for another.
private final class Handoff<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value?
    var value: Value? {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
}

/// Stops a backup inside `VACUUM INTO`'s critical section, where it holds the writable connection.
private final class BackupGate: @unchecked Sendable {
    let entered = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)
    func hold() {
        entered.signal()
        release.wait()
    }
}

/// Another process's connection that holds the store's write lock until it is let go.
private final class OtherWriter {
    private var handle: OpaquePointer?

    init(path: String, first: String = "") {
        XCTAssertEqual(sqlite3_open(path, &handle), SQLITE_OK)
        sqlite3_busy_timeout(handle, 5_000)
        XCTAssertEqual(sqlite3_exec(handle, first + "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
    }

    deinit { release() }

    func release() {
        sqlite3_close(handle) // Closing rolls the open transaction back.
        handle = nil
    }
}

/// The statements SQLite starts on one connection.
final class StatementLog: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [String] = []
    var statements: [String] { lock.withLock { stored } }

    func install(on database: BrainDatabase) throws {
        let context = Unmanaged.passUnretained(self).toOpaque()
        let rc = try database.withSQLiteHandleForTesting { (handle: OpaquePointer) -> Int32 in
            sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_STMT), { _, context, statement, _ in
                guard let context, let text = sqlite3_sql(OpaquePointer(statement)) else { return 0 }
                Unmanaged<StatementLog>.fromOpaque(context).takeUnretainedValue().append(String(cString: text))
                return 0
            }, context)
        }
        XCTAssertEqual(rc, SQLITE_OK)
    }

    static func remove(from database: BrainDatabase) throws {
        _ = try database.withSQLiteHandleForTesting { (handle: OpaquePointer) -> Int32 in
            sqlite3_trace_v2(handle, 0, nil, nil)
        }
    }

    private func append(_ text: String) { lock.withLock { stored.append(text) } }
}

/// One slow search must not silence BrainBar for everyone else.
final class SearchIsolationTests: XCTestCase {
    private var path = ""
    private var socketPath = ""
    private let served = Handoff<BrainDatabase>()
    private let originalProfile = ProcessInfo.processInfo.environment["BRAINLAYER_MCP_PROFILE"]

    override func setUpWithError() throws {
        setenv("BRAINLAYER_MCP_PROFILE", "full", 1)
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
        if let originalProfile {
            setenv("BRAINLAYER_MCP_PROFILE", originalProfile, 1)
        } else {
            unsetenv("BRAINLAYER_MCP_PROFILE")
        }
        super.tearDown()
    }

    /// Production topology: BrainBar opens its own connections, and the latch sits on the one that searches.
    private func withServer(
        latch: StatementLatch,
        helper: HybridSearchClientProtocol? = nil,
        configure: (BrainBarServer) -> Void = { _ in },
        _ body: () throws -> Void
    ) throws {
        let ready = DispatchSemaphore(value: 0), served = served
        let server = BrainBarServer(socketPath: socketPath, dbPath: path, hybridSearchClient: helper, enableHybridSearchHelper: false)
        server.onSearchDatabaseOpenedForTesting = { latch.install(on: $0) }
        server.onDatabaseReady = { database in
            served.value = database
            ready.signal()
        }
        configure(server)
        server.start()
        defer {
            latch.release.signal()
            XCTAssertEqual(server.stopAndDrainForTesting(deadline: .now() + 10), .finished)
        }
        XCTAssertEqual(ready.wait(timeout: .now() + 10), .success)
        try body()
    }

    /// The search connection closes behind its queue, after the rest of the shutdown.
    func testFixtureShutdownIsNotFinishedBeforeTheSearchConnectionIsClosed() throws {
        let ready = DispatchSemaphore(value: 0), searching = Handoff<BrainDatabase>()
        let server = BrainBarServer(socketPath: socketPath, dbPath: path, enableHybridSearchHelper: false)
        server.onSearchDatabaseOpenedForTesting = { searching.value = $0 }
        server.onDatabaseReady = { _ in ready.signal() }
        server.start()
        XCTAssertEqual(ready.wait(timeout: .now() + 10), .success)
        let connection = try XCTUnwrap(searching.value)

        // Whoever uses the connection holds the lock that close() needs.
        let held = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), done = DispatchSemaphore(value: 0)
        Thread.detachNewThread {
            try? connection.withSQLiteHandleForTesting { (_: OpaquePointer) in
                held.signal()
                release.wait()
            }
            done.signal()
        }
        XCTAssertEqual(held.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(server.stopAndDrainForTesting(deadline: .now() + 1), .timedOut, "The connection is still open")
        release.signal()
        XCTAssertEqual(done.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(server.stopAndDrainForTesting(deadline: .now() + 10), .finished)
        XCTAssertFalse(connection.isOpen)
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

    /// Only a client with the old client's descriptor number could be sent its reply. Another thread
    /// can take that number first and keep it, and then only a new server can show anything.
    func testDisconnectedSearcherGetsNoMoreWorkAndItsReplyReachesNobody() throws {
        let attempts = 5
        for _ in 0..<attempts {
            if try disconnectSearcherAndReuseItsDescriptor() { return }
        }
        XCTFail("Another thread took the closed descriptor's number in all \(attempts) attempts, so nothing was tested")
    }

    /// The whole scenario on its own server. False when the next client did not get the old client's
    /// number: the abandoned search is then let go and the server shut down with nothing concluded.
    private func disconnectSearcherAndReuseItsDescriptor() throws -> Bool {
        let latch = StatementLatch()
        // Always fails, so every search that runs is counted here and then takes the fallback.
        let helper = RecordingHybridSearchClient()
        let accepted = FDLog(), closed = DispatchSemaphore(value: 0)
        var reused = false
        try withServer(latch: latch, helper: helper, configure: { server in
            server.onClientAccepted = { fd in accepted.append(fd) }
            server.onClientDescriptorClosed = { _ in closed.signal() }
        }) {
            let gone = try LineClient(path: socketPath)
            try gone.call(1, "brain_search", ["query": "quokka"])
            try gone.call(10, "brain_search", ["query": "never needed"])
            // Answered on the request queue, so the server has read the second search too.
            try gone.send(11, "ping")
            XCTAssertEqual(try gone.next()?["id"] as? Int, 11)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            let filler = open("/dev/null", O_RDONLY)
            defer { close(filler) }
            // The next client's socket is opened first and the old client's number stays taken, so the
            // server's old number is the free one.
            let opened = socket(AF_UNIX, SOCK_STREAM, 0)
            gone.hangUp(leaving: filler)
            XCTAssertEqual(closed.wait(timeout: .now() + 5), .success, "A held search must not delay a disconnect")
            let next = try LineClient(path: socketPath, socket: opened)
            try next.send(2, "initialize")
            XCTAssertEqual(try next.next()?["id"] as? Int, 2)
            let numbers = accepted.values
            XCTAssertEqual(numbers.count, 2)
            reused = numbers.first == numbers.last
            guard reused else { return }

            latch.release.signal()
            // Searches answer in order, so the old reply would arrive before this one.
            try next.call(3, "brain_search", ["query": "quokka"])
            XCTAssertEqual(try next.next(within: 10)?["id"] as? Int, 3)
            XCTAssertEqual(helper.requests.count, 2, "The abandoned search still waiting its turn must be dropped")
        }
        return reused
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

    /// A client that stopped sending is not read any more, so only its search's turn can show it left.
    func testClientThatLeftAfterItStoppedSendingGetsNoMoreWork() throws {
        let latch = StatementLatch(), closed = DispatchSemaphore(value: 0)
        // Always fails, so every search that runs is counted here and then takes the fallback.
        let helper = RecordingHybridSearchClient()
        let acceptedFDs = FDLog(), closedFDs = FDLog()
        try withServer(latch: latch, helper: helper, configure: { server in
            server.onClientAccepted = { fd in acceptedFDs.append(fd) }
            server.onClientDescriptorClosed = { fd in
                closedFDs.append(fd)
                closed.signal()
            }
        }) {
            let holder = try LineClient(path: socketPath)
            try holder.call(1, "brain_search", ["query": "quokka"])
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            let gone = try LineClient(path: socketPath), waiting = try LineClient(path: socketPath)
            for client in [gone, waiting] {
                try client.call(2, "brain_search", ["query": "quokka"])
                try client.send(3, "ping")
                XCTAssertEqual(try client.next()?["id"] as? Int, 3)
                XCTAssertEqual(shutdown(client.fd, SHUT_WR), 0)
            }
            // Arrives after both ends-of-file, so the server has stopped reading both clients.
            try holder.send(4, "ping")
            XCTAssertEqual(try holder.next()?["id"] as? Int, 4)
            gone.hangUp()
            XCTAssertEqual(closedFDs.values, [], "Nothing tells the server yet that the client left")

            latch.release.signal()
            XCTAssertTrue(resultText(try holder.next(within: 10)).contains("needle-1"))
            XCTAssertTrue(resultText(try waiting.next(within: 10)).contains("needle-1"), "A client that still waits gets its answer")
            XCTAssertEqual(helper.requests.count, 2, "The search of the client that left must not start")
            for _ in 0..<2 { XCTAssertEqual(closed.wait(timeout: .now() + 5), .success) }
            XCTAssertEqual(Set(closedFDs.values), Set(acceptedFDs.values.dropFirst()), "Both descriptors must be closed")
        }
    }

    // MARK: - Unread searches

    private let unread: [String: Any] = ["query": "quokka", "agent_id": "reader", "unread_only": true]

    private func subscribe(_ client: LineClient, id: Int) throws {
        try client.call(id, "brain_subscribe", ["agent_id": "reader", "tags": [String]()])
        XCTAssertTrue(resultText(try client.next()).contains("subscribed"))
    }

    private func reader() throws -> BrainDatabase.SubscriberRecord {
        try XCTUnwrap(try XCTUnwrap(served.value).subscription(agentID: "reader"))
    }

    func testAnsweredUnreadSearchMovesTheDeliveredMark() throws {
        let latch = StatementLatch()
        try withServer(latch: latch) {
            let client = try LineClient(path: socketPath)
            try subscribe(client, id: 1)
            try client.call(2, "brain_search", unread)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            XCTAssertEqual(try reader().lastDeliveredSeq, 0, "Nothing is delivered before the answer is")
            latch.release.signal()
            XCTAssertTrue(resultText(try client.next(within: 10)).contains("needle-1"))
            try client.send(3, "ping")
            XCTAssertEqual(try client.next()?["id"] as? Int, 3)
            XCTAssertGreaterThan(try reader().lastDeliveredSeq, 0)
            XCTAssertEqual(try reader().connectionState, "connected")
        }
    }

    func testDisconnectDuringAnUnreadSearchStaysADisconnect() throws {
        let latch = StatementLatch(), closed = DispatchSemaphore(value: 0)
        try withServer(latch: latch, configure: { $0.onClientDescriptorClosed = { _ in closed.signal() } }) {
            let gone = try LineClient(path: socketPath)
            try subscribe(gone, id: 1)
            try gone.call(2, "brain_search", unread)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            gone.hangUp()
            XCTAssertEqual(closed.wait(timeout: .now() + 5), .success)
            XCTAssertEqual(try reader().connectionState, "disconnected")

            latch.release.signal()
            let next = try LineClient(path: socketPath)
            try next.call(3, "brain_search", ["query": "quokka"])
            XCTAssertTrue(resultText(try next.next(within: 10)).contains("needle-1"))
            XCTAssertEqual(try reader().connectionState, "disconnected", "Its search must not bring a subscriber back")
            XCTAssertEqual(try reader().lastDeliveredSeq, 0, "Nobody received that answer")
        }
    }

    func testUnreadSearchMarksOnlyItsOwnSubscriber() throws {
        let latch = StatementLatch()
        try withServer(latch: latch) {
            let first = try LineClient(path: socketPath), second = try LineClient(path: socketPath)
            try subscribe(first, id: 1)
            try first.call(2, "brain_search", unread)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            try subscribe(second, id: 3)

            latch.release.signal()
            try second.call(4, "brain_search", ["query": "quokka"])
            XCTAssertTrue(resultText(try second.next(within: 10)).contains("needle-1"))
            XCTAssertEqual(try reader().lastDeliveredSeq, 0)

            // Reading as an agent this connection never subscribed as marks nothing either.
            let stranger = try LineClient(path: socketPath)
            try stranger.call(5, "brain_search", unread)
            XCTAssertTrue(resultText(try stranger.next(within: 10)).contains("needle-1"))
            try stranger.send(6, "ping")
            XCTAssertEqual(try stranger.next()?["id"] as? Int, 6)
            XCTAssertEqual(try reader().lastDeliveredSeq, 0)
            XCTAssertEqual(try reader().connectionState, "connected")
        }
    }

    /// Anyone may unsubscribe an agent from a tag. That must not make the caller the agent's owner.
    func testUnsubscribingAnAgentDoesNotTakeItOver() throws {
        let latch = StatementLatch(), closed = DispatchSemaphore(value: 0)
        try withServer(latch: latch, configure: { $0.onClientDescriptorClosed = { _ in closed.signal() } }) {
            let owner = try LineClient(path: socketPath), stranger = try LineClient(path: socketPath)
            try owner.call(1, "brain_subscribe", ["agent_id": "reader", "tags": ["alpha", "beta"]])
            XCTAssertTrue(resultText(try owner.next()).contains("subscribed"))

            try XCTUnwrap(served.value).insertChunk(id: "needle-2", content: "quokka for beta", sessionId: "s", project: "fixture", contentType: "note", importance: 5, tags: #"["beta"]"#)
            try stranger.call(2, "brain_search", unread)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            try stranger.call(3, "brain_unsubscribe", ["agent_id": "reader", "tags": ["alpha"]])
            XCTAssertTrue(resultText(try stranger.next()).contains("unsubscribed"))
            XCTAssertEqual(try reader().tags, ["beta"], "The stored tags change, as before")

            latch.release.signal()
            XCTAssertTrue(resultText(try stranger.next(within: 10)).contains("needle-2"))
            try stranger.send(4, "ping")
            XCTAssertEqual(try stranger.next()?["id"] as? Int, 4)
            XCTAssertEqual(try reader().lastDeliveredSeq, 0, "The stranger's answer is not the owner's")

            // The connected owner follows the change: no more pushes for the tag it lost.
            try stranger.call(5, "brain_store", ["content": "for alpha only", "tags": ["alpha"]])
            XCTAssertNotNil(try stranger.next())
            try owner.send(6, "ping")
            XCTAssertEqual(try owner.next()?["id"] as? Int, 6)

            stranger.hangUp()
            XCTAssertEqual(closed.wait(timeout: .now() + 5), .success)
            try owner.send(7, "ping")
            XCTAssertEqual(try owner.next()?["id"] as? Int, 7)
            XCTAssertEqual(try reader().connectionState, "connected", "The owner is still here")
        }
    }

    func testUnreadSearchIsAdmittedWhileAnotherProcessWrites() throws {
        let latch = StatementLatch()
        latch.release.signal() // Nothing to hold here.
        try withServer(latch: latch) {
            let client = try LineClient(path: socketPath), other = try LineClient(path: socketPath)
            try subscribe(client, id: 1)
            // Without this index, anything that sets up the schema has to write.
            let writer = OtherWriter(path: path, first: "DROP INDEX idx_kg_alias_lookup;")
            try client.call(2, "brain_search", unread)
            XCTAssertTrue(resultText(try client.next(within: 3)).contains("needle-1"), "The unread search waited for the writer")
            try other.send(3, "initialize")
            XCTAssertEqual(try other.next(within: 3)?["id"] as? Int, 3, "initialize waited for the writer")
            writer.release()
        }
    }

    func testDeliveryCommitsAndRestoresConnectionSettings() throws {
        let database = BrainDatabase(path: path)
        defer { database.close() }
        let reader = try database.upsertSubscription(agentID: "reader", tags: ["test"])
        let timeout = try database.pragma("busy_timeout")
        try database.recordDelivery(agentID: "reader", generation: reader.generation, seq: 1)
        XCTAssertEqual(try database.subscriber(agentID: "reader")?.lastDeliveredSeq, 1)
        XCTAssertEqual(try database.pragma("busy_timeout"), timeout)
        XCTAssertEqual(try database.withSQLiteHandleForTesting { sqlite3_get_autocommit($0) }, 1)
    }

    func testDeliveryRefusesStoreReplacedWhileWaitingForWriter() throws {
        try checkDeliveryDuringSwap(delay: 0)
    }

    func testDeliveryRefusesStoreReplacedWhileWriterPausesAfterSwap() throws {
        try checkDeliveryDuringSwap(delay: 0.05)
    }

    private func checkDeliveryDuringSwap(delay: TimeInterval) throws {
        let moved = path + ".old", prepared = path + ".new"
        defer {
            removeBrainBarTestDatabase(moved)
            removeBrainBarTestDatabase(prepared)
        }
        let database = BrainDatabase(path: path)
        defer { database.close() }
        let reader = try database.upsertSubscription(agentID: "reader", tags: ["test"])
        let timeout = try database.pragma("busy_timeout")
        let replacement = BrainDatabase(path: prepared)
        _ = try replacement.upsertSubscription(agentID: "reader", tags: ["test"])
        replacement.close()

        // Install after delivery sets its timeout (which replaces any earlier busy handler).
        // SQLite calls us synchronously on actual lock contention, before retrying the write.
        final class Swap {
            let path: String
            let writer: OtherWriter
            var attempted = false
            let delay: TimeInterval
            init(_ path: String, delay: TimeInterval) {
                self.delay = delay
                self.path = path
                writer = OtherWriter(path: path)
            }
            func run() -> Int32 {
                guard !attempted else { return 0 }
                attempted = true
                defer { writer.release() }
                do {
                    for suffix in ["", "-wal", "-shm"] {
                        try FileManager.default.moveItem(atPath: path + suffix, toPath: path + ".old" + suffix)
                    }
                    try FileManager.default.moveItem(atPath: path + ".new", toPath: path)
                    if delay > 0 { Thread.sleep(forTimeInterval: delay) }
                    return 1
                } catch {
                    XCTFail("Store swap failed: \(error)")
                    return 0
                }
            }
        }
        let swap = Swap(path, delay: delay)
        let context = Unmanaged.passUnretained(swap).toOpaque()
        try database.withSQLiteHandleForTesting { handle in
            let rc = sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_STMT), { _, context, statement, _ in
                guard let statement, let sql = sqlite3_sql(OpaquePointer(statement)) else { return 0 }
                let text = String(cString: sql)
                if text == "BEGIN IMMEDIATE" || text.hasPrefix("UPDATE brainbar_agents") {
                    sqlite3_busy_handler(sqlite3_db_handle(OpaquePointer(statement)), { pointer, _ in
                        guard let pointer else { return 0 }
                        return Unmanaged<Swap>.fromOpaque(pointer).takeUnretainedValue().run()
                    }, context)
                }
                return 0
            }, context)
            XCTAssertEqual(rc, SQLITE_OK)
            defer { sqlite3_trace_v2(handle, 0, nil, nil) }
            XCTAssertThrowsError(try database.recordDelivery(agentID: "reader", generation: reader.generation, seq: 1)) {
                print("Delivery swap delay=\(delay) extended=\(sqlite3_extended_errcode(handle))")
                guard case BrainDatabase.DBError.storeChanged = $0 else { return XCTFail("Unexpected error: \($0)") }
            }
            XCTAssertTrue(swap.attempted)
            XCTAssertEqual(sqlite3_get_autocommit(handle), 1)
        }
        // Apple's SQLite can refuse every statement on a handle whose file was moved, this one too.
        do {
            let restored = try database.pragma("busy_timeout")
            XCTAssertEqual(restored, timeout)
        } catch {
            guard case BrainDatabase.DBError.storeChanged = error else { return XCTFail("Unexpected error: \(error)") }
        }
        // The old handle can reject every read after a rename. A separate process sees
        // each file with its own WAL and has no cached state for the old pathname.
        // Not -readonly: the replacement was closed cleanly, and a WAL store without its -shm only opens for writing.
        for file in [moved, path] {
            let process = Process(), output = Pipe()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/sqlite3")
            process.arguments = ["-init", "/dev/null", file,
                                 "SELECT last_delivered_seq FROM brainbar_agents WHERE agent_id='reader'"]
            process.standardOutput = output
            try process.run()
            let data = output.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            XCTAssertEqual(process.terminationStatus, 0)
            XCTAssertEqual(String(decoding: data, as: UTF8.self), "0\n", file)
        }
    }

    func testDeliveredMarkIsSkippedWhenAWriterIsInTheWay() throws {
        for sameProcess in [true, false] {
            let latch = StatementLatch(), gate = BackupGate()
            try withServer(latch: latch) {
                defer { gate.release.signal() }
                let client = try LineClient(path: socketPath), other = try LineClient(path: socketPath)
                try subscribe(client, id: 1)
                let before = try reader().lastDeliveredSeq
                try client.call(2, "brain_search", unread)
                XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)

                var writer: OtherWriter?
                if sameProcess {
                    let database = try XCTUnwrap(served.value)
                    DispatchQueue.global().async { _ = try? database.withSQLiteHandleForTesting { _ in gate.hold() } }
                    XCTAssertEqual(gate.entered.wait(timeout: .now() + 10), .success)
                } else {
                    writer = OtherWriter(path: path)
                }
                latch.release.signal()
                XCTAssertTrue(resultText(try client.next(within: 3)).contains("needle-1"))
                try other.send(3, "initialize")
                XCTAssertEqual(try other.next(within: 3)?["id"] as? Int, 3, "initialize waited for the mark, same process: \(sameProcess)")

                gate.release.signal()
                writer?.release()
                XCTAssertEqual(try reader().lastDeliveredSeq, before)
                guard !sameProcess else { return } // The second round must start from an unmoved mark too.
                try client.call(4, "brain_search", unread)
                XCTAssertTrue(resultText(try client.next(within: 10)).contains("needle-1"))
                try client.send(5, "ping")
                XCTAssertEqual(try client.next()?["id"] as? Int, 5)
                XCTAssertGreaterThan(try reader().lastDeliveredSeq, before, "The next unread search marks as usual")
            }
        }
    }

    func testBackupStartedDuringAnUnreadSearchHoldsNoSearch() throws {
        let latch = StatementLatch(), gate = BackupGate()
        try withServer(latch: latch) {
            defer { gate.release.signal() }
            try XCTUnwrap(served.value).onBackupStagingCreatedForTesting = { gate.hold() }
            let client = try LineClient(path: socketPath), other = try LineClient(path: socketPath)
            try subscribe(client, id: 1)
            try client.call(2, "brain_search", unread)
            XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)
            try other.call(3, "brain_search", ["query": "quokka"]) // Already waiting when the backup starts.
            try other.send(4, "ping")
            XCTAssertEqual(try other.next()?["id"] as? Int, 4)

            let target = path + ".backup"
            defer { for file in [target, target + ".complete"] { unlink(file) } }
            let backup = try LineClient(path: socketPath)
            try backup.call(5, "brain_backup_vacuum_into", ["target_path": target])
            XCTAssertEqual(gate.entered.wait(timeout: .now() + 10), .success, "The backup never took the writable connection")

            latch.release.signal()
            XCTAssertTrue(resultText(try client.next()).contains("needle-1"), "The unread answer waited for the backup")
            XCTAssertTrue(resultText(try other.next()).contains("needle-1"), "The next search waited for the backup")
            try client.send(6, "ping")
            XCTAssertEqual(try client.next()?["id"] as? Int, 6, "The request queue waited for the backup")

            gate.release.signal()
            XCTAssertEqual(try backup.next(within: 10)?["id"] as? Int, 5)
            XCTAssertEqual(try reader().lastDeliveredSeq, 0, "The mark is left out during a backup")
            try client.call(7, "brain_search", unread)
            XCTAssertTrue(resultText(try client.next(within: 10)).contains("needle-1"), "Unread messages come back until acknowledged")
        }
    }

    // MARK: - Restart in one process

    /// The old server's helper client lives as long as its last search does, and both clients use
    /// one socket path. When the old one goes, it must leave the new helper's socket alone.
    func testHelperOfARestartedServerSurvivesTheOldServersLastSearch() throws {
        let script = path + ".helper"
        try """
        #!/usr/bin/env python3
        import json, os, socket, sys
        path = sys.argv[sys.argv.index("--socket-path") + 1]
        if os.path.exists(path): os.unlink(path)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path); server.listen(8); server.settimeout(0.5)
        parent = os.getppid()
        while os.getppid() == parent: # Never outlive the test that started it.
            try: conn, _ = server.accept()
            except socket.timeout: continue
            with conn:
                request = json.loads(conn.makefile().readline() or "{}")
                reply = {"ok": True, "ready": True, "text": "fixture helper answer", "metadata": {}}
                conn.sendall((json.dumps(reply) + "\\n").encode())
        """.write(toFile: script, atomically: true, encoding: .utf8)
        chmod(script, 0o755)
        let originalPython = ProcessInfo.processInfo.environment["BRAINBAR_PYTHON"]
        setenv("BRAINBAR_PYTHON", script, 1)
        defer {
            if let originalPython { setenv("BRAINBAR_PYTHON", originalPython, 1) } else { unsetenv("BRAINBAR_PYTHON") }
            unlink(script)
        }

        let latch = StatementLatch(), ready = DispatchSemaphore(value: 0)
        let server = BrainBarServer(socketPath: socketPath, dbPath: path)
        server.onSearchDatabaseOpenedForTesting = { latch.install(on: $0) }
        server.onDatabaseReady = { _ in ready.signal() }
        server.start()
        defer {
            latch.release.signal()
            XCTAssertEqual(server.stopAndDrainForTesting(deadline: .now() + 15), .finished)
        }
        XCTAssertEqual(ready.wait(timeout: .now() + 10), .success)
        let before = try LineClient(path: socketPath)
        try before.call(1, "brain_search", unread) // Never eligible for the helper, so it is held in SQLite.
        XCTAssertEqual(latch.entered.wait(timeout: .now() + 10), .success)

        server.stop()
        server.start()
        XCTAssertEqual(ready.wait(timeout: .now() + 10), .success)
        let helperSocket = HybridSearchHelperClient.defaultSocketPath()
        let limit = Date().addingTimeInterval(10)
        while !FileManager.default.fileExists(atPath: helperSocket), Date() < limit { usleep(10_000) }
        XCTAssertTrue(FileManager.default.fileExists(atPath: helperSocket), "The new helper never started")

        latch.release.signal()
        let after = try LineClient(path: socketPath)
        var route: [String: Any]?
        repeat {
            try after.call(2, "brain_search", ["query": "quokka"])
            route = (try after.next(within: 10)?["result"] as? [String: Any])?["_meta"] as? [String: Any]
        } while route?["why"] as? String == "not_ready" && Date() < limit
        XCTAssertEqual(route?["s"] as? String, "h", "The new helper lost its socket: \(route ?? [:])")
        XCTAssertTrue(FileManager.default.fileExists(atPath: helperSocket))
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

    /// Rows a search must never show: put away, replaced, or of a class it does not return.
    /// Each has its own word: a statement that finds one row can end before SQLite's first look at the time.
    private func seedHiddenRows(_ db: BrainDatabase) throws -> [String] {
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        let hidden: [(word: String, change: String)] = [
            ("zyzarchived", "archived_at = '2026-01-01T00:00:00Z'"),
            ("zyzsuperseded", "superseded_by = 'needle-1'"),
            ("zyzthinking", "source_class = 'agent-thinking'"),
            ("zyzworker", "source_class = 'brain-worker'"),
        ]
        for row in hidden {
            try db.insertChunk(id: "id-\(row.word)", content: "\(row.word) secret body", sessionId: "s", project: "fixture", contentType: "note", importance: 5)
            db.exec("UPDATE chunks SET \(row.change) WHERE id = 'id-\(row.word)'")
        }
        return hidden.map(\.word)
    }

    func testStoppedSearchNeverShowsAHiddenRow() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let words = try seedHiddenRows(db)
        // A cut-off column list once dropped these filters: every id search leaked, and a word search
        // could, depending on the state of the connection. Hence the repeats and the new connections.
        func stopped(_ db: BrainDatabase, _ query: String, timeLimit: TimeInterval) throws -> Bool {
            let found = try db.search(
                query: query, limit: 5, project: nil, source: nil, tag: nil, importanceMin: nil,
                subscriber: nil, unreadOnly: false, includeHiddenSourceClasses: false, timeLimit: timeLimit
            )
            XCTAssertEqual(found.incomplete, .timeLimit, query)
            return !found.rows.isEmpty
        }
        var byWord: [String] = [], byID: [String] = [], afterAlias: [String] = []
        for _ in 0..<10 {
            for word in words {
                let reader = BrainDatabase(path: path, openConfiguration: .init(busyTimeoutMillis: 250, readOnly: true))
                defer { reader.close() }
                if try stopped(reader, word, timeLimit: 0) { byWord.append(word) }
                if try stopped(reader, "id-\(word)", timeLimit: 0) { byID.append(word) }
                reader.exec("PRAGMA query_only = OFF") // Allows the temporary view; the file itself stays read-only.
                reader.exec(Self.slowAliases)
                if try stopped(reader, word, timeLimit: 0.05) { afterAlias.append(word) }
            }
        }
        XCTAssertEqual(byWord, [], "\(byWord.count) of 40 word searches showed a hidden row")
        XCTAssertEqual(byID, [], "\(byID.count) of 40 id searches showed a hidden row")
        XCTAssertEqual(afterAlias, [], "\(afterAlias.count) of 40 word searches after a slow alias lookup showed a hidden row")
    }

    func testNoStatementStartsOnceTheTimeIsUp() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full", localSearchTimeLimit: 0.05)
        router.setDatabases(write: db, read: db)
        db.exec(Self.slowAliases)
        let log = StatementLog()
        try log.install(on: db)
        defer { try? StatementLog.remove(from: db) }

        let words = (0..<50).map { "word\($0)" }.joined(separator: " ")
        XCTAssertTrue(try search(router, ["query": words]).text.contains("stopped at its"))
        let aliasLookups = log.statements.filter { $0.contains("kg_entity_aliases") }.count
        XCTAssertEqual(aliasLookups, 1, "The first word used up the time; the other 49 must not be looked up")
    }

    func testNoEntityFactsAreLookedUpOnceTheTimeIsUp() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "e2", type: "project", name: "Fixture Project")
        try db.insertRelation(sourceId: "e1", targetId: "e2", relationType: "belongs_to")
        let patient = MCPRouter(profile: "full"), hasty = MCPRouter(profile: "full", localSearchTimeLimit: 0.05)
        for router in [patient, hasty] { router.setDatabases(write: db, read: db) }
        let query: [String: Any] = ["query": "Fixture Tool", "include_kg": true]
        let log = StatementLog()
        try log.install(on: db)
        defer { try? StatementLog.remove(from: db) }
        func factLookups() -> Int { log.statements.filter { $0.contains("FROM kg_relations") }.count }

        let whole = try search(patient, query)
        XCTAssertNil((whole.result["_meta"] as? [String: Any])?["cut"])
        XCTAssertTrue(whole.text.contains("belongs_to: Fixture Project"), whole.text)
        let before = factLookups()
        XCTAssertGreaterThan(before, 0)

        db.exec(Self.slowAliases)
        let cut = try search(hasty, query)
        XCTAssertEqual((cut.result["_meta"] as? [String: Any])?["cut"] as? String, "time_limit")
        XCTAssertEqual(factLookups(), before, "The time was up before the facts lookup")
        XCTAssertFalse(cut.text.contains("belongs_to"), cut.text)
    }

    func testASearchThatEndsLateButInFullIsNotReportedAsCut() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full", localSearchTimeLimit: 0.05)
        router.setDatabases(write: db, read: db)
        // The time runs out after a statement that reads notes has ended, so nothing was interrupted.
        let rc = try db.withSQLiteHandleForTesting { (handle: OpaquePointer) -> Int32 in
            sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_PROFILE), { _, _, statement, _ in
                if let text = sqlite3_sql(OpaquePointer(statement)), String(cString: text).contains("c.rowid, c.id") {
                    usleep(80_000)
                }
                return 0
            }, nil)
        }
        XCTAssertEqual(rc, SQLITE_OK)
        defer { try? StatementLog.remove(from: db) }
        for limit in [[:], ["date_from": "2000-01-01"]] {
            let late = try search(router, limit.merging(["query": "needle-1"]) { $1 })
            XCTAssertTrue(late.text.contains("quokka needle fixture"), late.text)
            XCTAssertNil((late.result["_meta"] as? [String: Any])?["cut"], late.text)
            XCTAssertFalse(late.text.contains("stopped at its"), late.text)
            // A search by word is still to look at parts of words when its time is up.
            let cut = try search(router, limit)
            XCTAssertEqual((cut.result["_meta"] as? [String: Any])?["cut"] as? String, "time_limit", cut.text)
        }
    }

    // MARK: - Database errors

    private func assertPartial(_ answer: (result: [String: Any], text: String), file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertNil(answer.result["isError"], answer.text, file: file, line: line)
        XCTAssertTrue(answer.text.contains("needle-1"), answer.text, file: file, line: line)
        XCTAssertTrue(answer.text.contains("database error"), answer.text, file: file, line: line)
        XCTAssertEqual((answer.result["_meta"] as? [String: Any])?["cut"] as? String, "database_error", file: file, line: line)
    }

    func testLaterStatementThatCannotBePreparedKeepsTheRowsAlreadyFound() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabases(write: db, read: db)
        db.exec("CREATE TEMP VIEW chunks_fts_trigram AS SELECT 1 AS unusable")
        assertPartial(try search(router))
    }

    func testStepThatFailsKeepsTheRowsBeforeIt() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertChunk(id: "needle-2", content: "quokka " + String(repeating: "filler ", count: 40), sessionId: "s", project: "fixture", contentType: "note", importance: 5)
        let router = MCPRouter(profile: "full")
        router.setDatabases(write: db, read: db)
        // `abs` of the smallest integer is an overflow error, here only for the second row.
        db.exec("""
            CREATE TEMP VIEW chunks AS SELECT rowid AS rowid,
            CASE id WHEN 'needle-2' THEN abs(-9223372036854775807 - 1 + rowid * 0) ELSE importance END AS importance,
            * FROM main.chunks
            """)
        assertPartial(try search(router))
    }

    func testFailedAliasLookupIsReported() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabases(write: db, read: db)
        let rc = try db.withSQLiteHandleForTesting { (handle: OpaquePointer) -> Int32 in
            sqlite3_create_function_v2(handle, "lower", 1, SQLITE_UTF8, nil, { call, _, _ in
                sqlite3_result_error(call, "fixture failure", -1)
            }, nil, nil, nil)
        }
        XCTAssertEqual(rc, SQLITE_OK)
        assertPartial(try search(router))
    }

    func testAliasLookupThatCannotBePreparedIsReported() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabases(write: db, read: db)
        db.exec("CREATE TEMP VIEW kg_entities AS SELECT 1 AS id")
        assertPartial(try search(router))
    }

    func testStoreWithoutEntityTablesHasNoAliasesAndNoError() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabases(write: db, read: db)
        db.exec("DROP TABLE kg_entity_aliases")
        db.exec("DROP TABLE kg_entities")
        let whole = try search(router)
        XCTAssertTrue(whole.text.contains("needle-1"), whole.text)
        XCTAssertFalse(whole.text.contains("database error"), whole.text)
        XCTAssertNil((whole.result["_meta"] as? [String: Any])?["cut"])
        XCTAssertFalse(try db.tableExists("kg_entities"), "The search must not have created the tables")
    }

    /// "No subscriber" means no tag filter and no ack floor, so only a store without the table may say it.
    func testSubscriberLookupTellsAMissingTableFromAnUnreadableOne() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        _ = try db.upsertSubscription(agentID: "reader", tags: ["alpha", "beta"])
        try db.acknowledge(agentID: "reader", seq: 7)
        let record = try XCTUnwrap(db.subscriber(agentID: "reader"))
        XCTAssertEqual(record.tags, ["alpha", "beta"])
        XCTAssertEqual(record.lastAckedSeq, 7)
        XCTAssertNil(try db.subscriber(agentID: "nobody"))

        db.exec("CREATE TEMP VIEW brainbar_agents AS SELECT 1 AS unusable")
        XCTAssertThrowsError(try db.subscriber(agentID: "reader"))
        db.exec("DROP VIEW temp.brainbar_agents")
        db.exec("DROP TABLE brainbar_subscriptions")
        XCTAssertThrowsError(try db.subscriber(agentID: "reader"), "The agent exists, so its tags are unknown, not empty")
        db.exec("DROP TABLE brainbar_agents")
        XCTAssertNil(try db.subscriber(agentID: "reader"))
        XCTAssertFalse(try db.tableExists("brainbar_agents"))
    }

    func testFailedLocalSearchIsNotRunASecondTime() throws {
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(text: "quokka - 0 of 0 shown"))
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabases(write: db, read: db)
        db.exec("CREATE TEMP VIEW chunks AS SELECT 1 AS unusable")
        let log = StatementLog()
        try log.install(on: db)
        defer { try? StatementLog.remove(from: db) }

        XCTAssertEqual(try search(router).result["isError"] as? Bool, true)
        XCTAssertEqual(helper.requests.count, 1)
        let aliasLookups = log.statements.filter { $0.contains("kg_entity_aliases") }.count
        XCTAssertEqual(aliasLookups, 1, "One request must run one local search")
    }
}

private final class FDLog: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [Int32] = []
    var values: [Int32] { lock.withLock { stored } }
    func append(_ fd: Int32) { lock.withLock { stored.append(fd) } }
}
