import Foundation
import SQLite3
import XCTest
@testable import BrainBar

private func identityCall(_ router: MCPRouter, _ name: String, _ arguments: [String: Any]) -> [String: Any] {
    let response = router.handle([
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": ["name": name, "arguments": arguments] as [String: Any],
    ])
    return response["result"] as? [String: Any] ?? [:]
}

private func identityText(_ result: [String: Any]) -> String {
    (result["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
}

private final class LookedDepth: @unchecked Sendable { var value: Int? }

final class StoreFileIdentityTests: XCTestCase {
    private let directory = brainBarTestTemporaryDirectory().appendingPathComponent(UUID().uuidString)
    private var live: URL { directory.appendingPathComponent("live") }
    private var old: URL { directory.appendingPathComponent("old") }
    private var path: String { live.appendingPathComponent("brain.db").path }
    private var db: BrainDatabase!
    private var reader: BrainDatabase!
    private var search: BrainDatabase!

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: live, withIntermediateDirectories: true)
        db = BrainDatabase(path: path)
        try db.insertChunk(id: "old-note", content: "cobalt evidence from the original store",
                           sessionId: "session", project: "test", contentType: "assistant_text",
                           importance: 6, tags: "[\"cobalt\"]")
        reader = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
        search = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
    }

    override func tearDownWithError() throws {
        search?.close()
        reader?.close()
        db?.close()
        // The log of deferred notes is written in the background, into this directory.
        DeferredStoreTelemetry.waitForWritesForTesting()
        try FileManager.default.removeItem(at: directory)
    }

    private func router(_ helper: RecordingHybridSearchClient) -> MCPRouter {
        let router = MCPRouter(profile: "full", hybridSearchClient: helper, dbPath: path)
        router.setDatabases(write: db, read: reader, search: search)
        return router
    }

    // Move the WAL and shared memory with the database. Never mix two generations of sidecars.
    private func moveAside() throws {
        try FileManager.default.moveItem(at: live, to: old)
        try FileManager.default.createDirectory(at: live, withIntermediateDirectories: false)
    }

    func testSwapDuringOpenRetriesWriterAndReaderOnReplacement() throws {
        let replacement = directory.appendingPathComponent("replacement.db").path
        let next = BrainDatabase(path: replacement)
        try next.insertChunk(id: "new-note", content: "evidence from the replacement",
                             sessionId: "next", project: "test", contentType: "assistant_text",
                             importance: 6, tags: "[]")
        next.close()
        for readOnly in [true, false] {
            let link = directory.appendingPathComponent("start-\(readOnly).db").path
            try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: path)
            let opened = BrainDatabase.$afterOpenForTesting.withValue({
                let files = FileManager.default
                if try files.destinationOfSymbolicLink(atPath: link) != replacement {
                    try files.removeItem(atPath: link)
                    try files.createSymbolicLink(atPath: link, withDestinationPath: replacement)
                }
            }) {
                BrainDatabase(path: link, openConfiguration: .init(readOnly: readOnly))
            }
            defer { opened.close() }
            XCTAssertTrue(opened.isOpen)
            XCTAssertEqual(opened.currentFileIdentity, BrainDatabase.FileIdentity(path: replacement))
            XCTAssertNil(try opened.getChunk(id: "old-note"))
            XCTAssertNotNil(try opened.getChunk(id: "new-note"))
        }
    }

    func testSwapDuringOpenNeverPublishesAnUnstableHandle() throws {
        let link = directory.appendingPathComponent("unstable.db").path
        let first = path, second = directory.appendingPathComponent("second.db").path
        BrainDatabase(path: second).close()
        try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: first)
        let opened = BrainDatabase.$afterOpenForTesting.withValue({
            let files = FileManager.default
            let target = try files.destinationOfSymbolicLink(atPath: link) == first ? second : first
            try files.removeItem(atPath: link)
            try files.createSymbolicLink(atPath: link, withDestinationPath: target)
        }) { BrainDatabase(path: link) }
        defer { opened.close() }
        XCTAssertFalse(opened.isOpen)
        XCTAssertNil(opened.openedFileIdentity)
        guard case BrainDatabase.DBError.storeChanged? = opened.lastOpenError as? BrainDatabase.DBError else {
            return XCTFail("Expected storeChanged, got \(String(describing: opened.lastOpenError))")
        }
        XCTAssertThrowsError(try opened.withSQLiteHandleForTesting { _ in })
        let save = try opened.storeOrQueueWithinBudget(content: "during restore", tags: [], importance: 5, source: "mcp")
        guard case .queued(_, _, _, let reason) = save else { return XCTFail("Expected a queued save") }
        XCTAssertEqual(reason, "STORE_CHANGED")
    }

    func testFirstWritableOpenCreatesAndVerifiesANewFile() throws {
        let fresh = directory.appendingPathComponent("fresh.db").path
        XCTAssertNil(BrainDatabase.FileIdentity(path: fresh))
        let opened = BrainDatabase(path: fresh)
        defer { opened.close() }
        XCTAssertTrue(opened.isOpen)
        XCTAssertNotNil(opened.currentFileIdentity)
        XCTAssertTrue(try opened.tableExists("chunks"))
    }

    // SQLite resolves the symlink on open. Retarget only BrainBar's path, leaving both
    // real files and their WALs in place. The SQL function controls which side notices first.
    private final class Swap {
        let link: String
        let replacement: String?
        let code: Int32
        var called = false

        init(link: String, replacement: String?, code: Int32) {
            self.link = link
            self.replacement = replacement
            self.code = code
        }

        func run(_ context: OpaquePointer?) {
            if !called, let replacement {
                do {
                    try FileManager.default.removeItem(atPath: link)
                    try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: replacement)
                } catch { XCTFail("Retarget failed: \(error)") }
            }
            called = true
            if code == SQLITE_OK { sqlite3_result_null(context) }
            else { sqlite3_result_error_code(context, code) }
        }
    }

    private func duringStatement(
        _ sql: String, code: Int32, replace: Bool = true,
        check: (BrainDatabase, BrainDatabase) throws -> Void
    ) throws {
        let link = directory.appendingPathComponent("current.db").path
        try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: path)
        let current = BrainDatabase(path: link)
        let replacement = BrainDatabase(path: directory.appendingPathComponent("next.db").path)
        let swap = Swap(link: link, replacement: replace ? replacement.databasePath : nil, code: code)
        defer {
            current.close()
            replacement.close()
            withExtendedLifetime(swap) {}
        }
        for store in [current, replacement] {
            _ = try store.upsertSubscription(agentID: "reader", tags: ["test"])
        }
        try current.withSQLiteHandleForTesting { handle in
            let pointer = Unmanaged.passUnretained(swap).toOpaque()
            XCTAssertEqual(sqlite3_extended_result_codes(handle, 1), SQLITE_OK)
            XCTAssertEqual(sqlite3_create_function_v2(handle, "swap_store", 0, SQLITE_UTF8, pointer, { call, _, _ in
                Unmanaged<Swap>.fromOpaque(sqlite3_user_data(call)).takeUnretainedValue().run(call)
            }, nil, nil, nil), SQLITE_OK)
            XCTAssertEqual(sqlite3_exec(handle, sql, nil, nil, nil), SQLITE_OK)
        }
        try check(current, replacement)
        XCTAssertTrue(swap.called)
        XCTAssertEqual(current.currentFileIdentity == nil, replace)
    }

    private let updateAgent = "CREATE TEMP TRIGGER swap_once BEFORE UPDATE ON brainbar_agents BEGIN SELECT swap_store(); END"
    private let insertNote = "CREATE TEMP TRIGGER swap_once BEFORE INSERT ON chunks BEGIN SELECT swap_store(); END"

    func testUnreadSubscriberWhenSQLiteNoticesFirst() throws {
        let view = "CREATE TEMP VIEW brainbar_agents AS SELECT * FROM main.brainbar_agents WHERE swap_store()"
        try duringStatement(view, code: SQLITE_IOERR) { current, _ in
            XCTAssertThrowsError(try current.subscriber(agentID: "reader")) {
                guard case BrainDatabase.DBError.storeChanged = $0 else { return XCTFail("Unexpected error: \($0)") }
            }
        }
    }

    func testSearchWhenSQLiteNoticesFirstDoesNotReturnPartialResults() throws {
        let view = "CREATE TEMP VIEW kg_entities AS SELECT 1 AS id, swap_store() AS name"
        try duringStatement(view, code: SQLITE_IOERR) { current, _ in
            XCTAssertThrowsError(try current.search(
                query: "cobalt", limit: 10, project: nil, source: nil, tag: nil, importanceMin: nil,
                subscriber: nil, unreadOnly: false, includeHiddenSourceClasses: false, timeLimit: nil
            )) {
                guard case BrainDatabase.DBError.storeChanged = $0 else { return XCTFail("Unexpected error: \($0)") }
            }
        }
    }

    private func checkDelivery(code: Int32) throws {
        try duringStatement(updateAgent, code: code) { current, replacement in
            let reader = try XCTUnwrap(current.subscriber(agentID: "reader"))
            XCTAssertThrowsError(try current.recordDelivery(agentID: "reader", generation: reader.generation, seq: 1)) {
                guard case BrainDatabase.DBError.storeChanged = $0 else { return XCTFail("Unexpected error: \($0)") }
            }
            for store in [current, replacement] {
                XCTAssertEqual(try store.subscriber(agentID: "reader")?.lastDeliveredSeq, 0)
            }
        }
    }

    func testDeliveryWhenIdentityCheckNoticesFirst() throws { try checkDelivery(code: SQLITE_OK) }
    func testDeliveryWhenSQLiteNoticesFirst() throws { try checkDelivery(code: SQLITE_IOERR) }

    func testAcknowledgementWhenSQLiteNoticesFirst() throws {
        try duringStatement(updateAgent, code: SQLITE_IOERR) { current, replacement in
            XCTAssertThrowsError(try current.acknowledge(agentID: "reader", seq: 1)) {
                guard case BrainDatabase.DBError.storeChanged = $0 else { return XCTFail("Unexpected error: \($0)") }
            }
            for store in [current, replacement] {
                XCTAssertEqual(try store.subscriber(agentID: "reader")?.lastAckedSeq, 0)
            }
        }
    }

    func testSaveWhenSQLiteNoticesFirstQueuesOnce() throws {
        try duringStatement(insertNote, code: SQLITE_IOERR | (1 << 8)) { current, replacement in
            let result = try current.storeOrQueueWithinBudget(content: "unwritten note", tags: [], importance: 5, source: "mcp")
            guard case .queued(_, _, let id, let reason) = result else { return XCTFail("Expected a queued save") }
            XCTAssertEqual(reason, "STORE_CHANGED")
            let data = try Data(contentsOf: current.pendingStoreQueuePathForReceipt())
            XCTAssertEqual(data.split(separator: 10).count, 1)
            let note = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            XCTAssertEqual(note["content"] as? String, "unwritten note")
            XCTAssertEqual(note["chunk_id"] as? String, id)
            for store in [current, replacement] { XCTAssertNil(try store.getChunk(id: id)) }
        }
    }

    func testSaveIOErrorWithoutReplacementIsNotQueued() throws {
        try duringStatement(insertNote, code: SQLITE_IOERR, replace: false) { current, _ in
            XCTAssertThrowsError(try current.storeOrQueueWithinBudget(content: "unwritten note", tags: [], importance: 5, source: "mcp")) {
                XCTAssertEqual(($0 as? BrainDatabase.DBError)?.sqliteCode, SQLITE_IOERR)
            }
            XCTAssertFalse(FileManager.default.fileExists(atPath: current.pendingStoreQueuePathForReceipt().path))
        }
    }

    func testHelperErrorDuringMissingAndPartialRestoreThenOriginalReturns() throws {
        let helper = RecordingHybridSearchClient()
        let client = router(helper)
        defer { client.stopPendingStoreDrains() }
        func lookup() -> [String: Any] { identityCall(client, "brain_search", ["query": "cobalt"]) }
        XCTAssertTrue(identityText(lookup()).contains("old-note"))
        try moveAside()
        XCTAssertEqual(lookup()["isError"] as? Bool, true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        try Data("SQLite format 3\0".utf8).write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(lookup()["isError"] as? Bool, true)
        XCTAssertEqual(helper.requests.count, 3)
        try FileManager.default.moveItem(at: live, to: directory.appendingPathComponent("partial"))
        try FileManager.default.moveItem(at: old, to: live)
        XCTAssertTrue(identityText(lookup()).contains("old-note"))
    }

    func testReadingTheQueueNeverMakesTheFolderOfAMovedStore() throws {
        let id = try db.queuePendingStore(content: "A note that waits while the folder is away",
                                          tags: [], importance: 5, source: "mcp").chunkID
        DeferredStoreTelemetry.waitForWritesForTesting()
        try FileManager.default.moveItem(at: live, to: old)
        XCTAssertNil(db.pendingStoreQueueSnapshotIfReadable(), "A queue that is away is not an empty one.")
        XCTAssertTrue(db.flushPendingStores().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: live.path))
        try FileManager.default.moveItem(at: old, to: live)
        XCTAssertEqual(db.pendingStoreQueueSnapshotIfReadable()?.depth, 1)
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertNotNil(try db.getChunk(id: id))
    }

    func testAFolderBackBetweenTwoLooksIsNotAnEmptyQueue() throws {
        _ = try db.queuePendingStore(content: "A note that waits while the folder is away",
                                     tags: [], importance: 5, source: "mcp")
        DeferredStoreTelemetry.waitForWritesForTesting()
        try FileManager.default.moveItem(at: live, to: old)
        // Asking whether the open file is still in place needs the database's lock.
        // Holding that lock stops such a reader between its two looks.
        let held = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), looked = DispatchSemaphore(value: 0)
        let database: BrainDatabase = db
        DispatchQueue.global().async {
            try? database.withSQLiteHandleForTesting { _ in held.signal(); release.wait() }
        }
        held.wait()
        defer { release.signal() }
        let depth = LookedDepth()
        DispatchQueue.global().async { depth.value = database.pendingStoreQueueSnapshotIfReadable()?.depth; looked.signal() }
        // The answer comes at once; the long limit is only spent by a reader that waits for the lock.
        let unblocked = looked.wait(timeout: .now() + 20) == .success
        try FileManager.default.moveItem(at: old, to: live)
        release.signal()
        if !unblocked { looked.wait() }
        XCTAssertNil(depth.value, "The folder was away at the first look.")
        XCTAssertEqual(db.pendingStoreQueueSnapshotIfReadable()?.depth, 1)
    }

    func testAnEmptyFolderInTheStoresPlaceIsNotAnEmptyQueue() throws {
        XCTAssertEqual(db.pendingStoreQueueSnapshotIfReadable()?.depth, 0)
        _ = try db.queuePendingStore(content: "A note that waits while the folder is away",
                                     tags: [], importance: 5, source: "mcp")
        DeferredStoreTelemetry.waitForWritesForTesting()
        try moveAside()
        XCTAssertNil(db.pendingStoreQueueSnapshotIfReadable())
        try Data().write(to: live.appendingPathComponent("pending-stores.jsonl"))
        XCTAssertNil(db.pendingStoreQueueSnapshotIfReadable(), "An empty queue file of another store.")
        try FileManager.default.removeItem(at: live)
        try FileManager.default.moveItem(at: old, to: live)
        XCTAssertEqual(db.pendingStoreQueueSnapshotIfReadable()?.depth, 1)
    }

    /// The router alone stores the note once its folder is back: no save, search or restart helps it.
    func testTheRouterKeepsLookingForAQueueFolderThatIsAway() throws {
        let key = "BRAINBAR_PENDING_STORES_PATH"
        let previous = ProcessInfo.processInfo.environment[key]
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        for besideTheStore in [false, true] {
            let folder = besideTheStore ? live : directory.appendingPathComponent("queue")
            if besideTheStore {
                unsetenv(key)
            } else {
                setenv(key, folder.appendingPathComponent("pending-stores.jsonl").path, 1)
                XCTAssertEqual(db.pendingStoreQueueSnapshotIfReadable()?.depth, 0, "No folder before the first note.")
            }
            let id = try db.queuePendingStore(content: "A note waiting in \(folder.lastPathComponent)",
                                              tags: [], importance: 5, source: "mcp").chunkID
            DeferredStoreTelemetry.waitForWritesForTesting()
            let away = directory.appendingPathComponent("away")
            try FileManager.default.moveItem(at: folder, to: away)
            let stored = expectation(description: "stored")
            let looked = expectation(description: "looked while the folder was away")
            looked.assertForOverFulfill = false
            let client = MCPRouter(profile: "full", dbPath: path, onPendingStoresFlushed: { _ in stored.fulfill() })
            defer { client.stopPendingStoreDrains() }
            client.observeScanScheduledForTesting { ownsRetries in if ownsRetries { looked.fulfill() } }
            client.setDatabases(write: db, read: reader, search: search)
            wait(for: [looked], timeout: 5)
            XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
            try FileManager.default.moveItem(at: away, to: folder)
            wait(for: [stored], timeout: 10)
            XCTAssertNotNil(try db.getChunk(id: id))
        }
    }

    func testTheDeferredLogNeverMakesTheFolderOfAMovedStore() throws {
        let key = "BRAINLAYER_DEFERRED_TELEMETRY_PATH"
        let previous = ProcessInfo.processInfo.environment[key]
        let enabled = "BRAINLAYER_WRITER_TELEMETRY"
        let wasEnabled = ProcessInfo.processInfo.environment[enabled]
        unsetenv(key)
        setenv(enabled, "1", 1)
        defer {
            if let previous { setenv(key, previous, 1) }
            if let wasEnabled { setenv(enabled, wasEnabled, 1) } else { unsetenv(enabled) }
        }
        func record() {
            DeferredStoreTelemetry.record("queued", dbPath: path, queueID: "q", chunkID: "c", origin: nil, queuedAt: nil)
            DeferredStoreTelemetry.waitForWritesForTesting()
        }
        try FileManager.default.moveItem(at: live, to: old)
        record()
        XCTAssertFalse(FileManager.default.fileExists(atPath: live.path))
        if FileManager.default.fileExists(atPath: live.path) { try FileManager.default.removeItem(at: live) }
        try FileManager.default.moveItem(at: old, to: live)
        record()
        XCTAssertTrue(FileManager.default.fileExists(atPath: live.appendingPathComponent("logs/deferred-stores.jsonl").path))
    }

    func testEmptyHelperCannotResurrectOldNoteAndOtherReadsFailClosed() throws {
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(
            text: "Search results - 0 of 0 shown"))
        let client = router(helper)
        defer { client.stopPendingStoreDrains() }
        try moveAside()
        BrainDatabase(path: path).close()
        let calls: [(String, [String: Any])] = [
            ("brain_search", ["query": "cobalt"]), ("brain_recall", ["mode": "stats"]),
            ("brain_expand", ["chunk_id": "old-note"]), ("brain_tags", ["query": "cobalt"]),
            ("brain_entity", ["query": "Cobalt"]), ("brain_get_person", ["name": "Cobalt"]),
        ]
        for (name, arguments) in calls {
            let output = identityCall(client, name, arguments)
            XCTAssertEqual(output["isError"] as? Bool, true, name)
            XCTAssertTrue(identityText(output).contains("Database not available"), name)
            XCTAssertTrue(identityText(output).contains("Restart BrainBar"), name)
        }
        XCTAssertEqual(helper.requests.count, 1)
    }

    func testUnreadSearchCannotUseSubscriberFromPreviousFile() throws {
        let client = router(RecordingHybridSearchClient())
        defer { client.stopPendingStoreDrains() }
        try moveAside()
        let replacement = BrainDatabase(path: path)
        defer { replacement.close() }
        client.setDatabases(write: replacement, read: reader, search: replacement)
        let result = identityCall(client, "brain_search", [
            "query": "cobalt", "agent_id": "reader", "unread_only": true,
        ])
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertTrue(identityText(result).contains("Database not available"))
    }

    func testReplacementAtDurabilityBarrierKeepsEntireReplayQueue() throws {
        for note in ["copper", "silver"] {
            try db.queuePendingStore(content: "Replay the \(note) note", tags: [], importance: 5, source: "mcp")
        }
        let queue = db.pendingStoreQueuePathForReceipt()
        let before = try Data(contentsOf: queue)
        XCTAssertEqual(Array(before).split(separator: 10).count, 2)
        let replacement = directory.appendingPathComponent("replacement.db")
        BrainDatabase(path: replacement.path).close()
        db.pendingStoreReplayDurabilityBarrierForTesting = { [self] in
            // Keep the queue at the same path so a missing final guard would actually drop it.
            for suffix in ["", "-wal", "-shm"] where FileManager.default.fileExists(atPath: path + suffix) {
                try FileManager.default.moveItem(atPath: path + suffix,
                                                 toPath: directory.appendingPathComponent("prior.db" + suffix).path)
            }
            try FileManager.default.moveItem(atPath: replacement.path, toPath: path)
        }
        XCTAssertTrue(db.flushPendingStores().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: replacement.path))
        XCTAssertEqual(try Data(contentsOf: queue), before)
        db.pendingStoreReplayDurabilityBarrierForTesting = nil
    }

    func testConcurrentClientsAndDeferredStoreCannotReplayIntoMovedDatabase() throws {
        let client = router(RecordingHybridSearchClient())
        client.stopPendingStoreDrains()
        try moveAside()
        let replacement = BrainDatabase(path: path)
        defer { replacement.close() }
        let receipt = identityCall(client, "brain_store", ["content": "A fresh note after the restore"])
        XCTAssertEqual(receipt["status"] as? String, "DEFERRED")
        XCTAssertEqual((receipt["deferred"] as? [String: Any])?["reason"] as? String, "STORE_CHANGED")
        XCTAssertFalse(identityText(receipt).contains("DB busy"))
        XCTAssertTrue(identityText(receipt).contains("Restart BrainBar"))
        let id = try XCTUnwrap(receipt["chunk_id"] as? String)
        DispatchQueue.concurrentPerform(iterations: 2) { index in
            let result = index == 0
                ? identityCall(client, "brain_search", ["query": "cobalt", "agent_id": "local"])
                : identityCall(client, "brain_recall", ["mode": "stats"])
            XCTAssertEqual(result["isError"] as? Bool, true)
        }
        XCTAssertTrue(db.flushPendingStores().isEmpty)
        XCTAssertNil(try db.getChunk(id: id))
        XCTAssertEqual(replacement.flushPendingStores().count, 1)
        XCTAssertNotNil(try replacement.getChunk(id: id))
    }
}
