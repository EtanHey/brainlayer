import Darwin
import XCTest
import SQLite3
@testable import BrainBar

final class BrainBarReliabilityTests: XCTestCase {
    /// The configured lock budget is structural; host scheduling is measured only
    /// by the separate, loose prompt-path backstop.
    private static let interactiveQueueBudget: TimeInterval = 0.25

    private var servers: [BrainBarServer] = []
    private var tempDirectories: [URL] = []

    func testDaemonHeartbeatQueueIsIndependentFromBlockingRequestQueue() throws {
        let directory = makeReliabilityTempDirectory()
        let heartbeatPath = directory.appendingPathComponent("daemon.heartbeat").path
        let requestQueueBlocked = expectation(description: "request queue blocked")
        let releaseRequestQueue = DispatchSemaphore(value: 0)
        let server = BrainBarServer(
            socketPath: directory.appendingPathComponent("brainbar.sock").path,
            dbPath: directory.appendingPathComponent("brainbar.db").path,
            enableHybridSearchHelper: false
        )
        servers.append(server)

        server.enqueueOnRequestQueue {
            requestQueueBlocked.fulfill()
            releaseRequestQueue.wait()
        }
        wait(for: [requestQueueBlocked], timeout: 1)
        server.startDaemonHeartbeatOnQueue(path: heartbeatPath, interval: 0.01)

        let heartbeatWritten = expectation(description: "heartbeat written while request queue remains blocked")
        DispatchQueue.global().async {
            for _ in 0..<100 {
                if FileManager.default.fileExists(atPath: heartbeatPath) {
                    heartbeatWritten.fulfill()
                    return
                }
                usleep(10_000)
            }
        }
        wait(for: [heartbeatWritten], timeout: 1)
        releaseRequestQueue.signal()
    }

    override func tearDown() {
        for server in servers {
            server.stop()
        }
        servers.removeAll()
        for directory in tempDirectories {
            try? FileManager.default.removeItem(at: directory)
        }
        tempDirectories.removeAll()
        super.tearDown()
    }

    func testSingleInstanceLockRejectsSecondOwner() throws {
        let lockURL = try makeInstanceLockTempDirectory().appendingPathComponent("instance.lock")
        let lockPath = lockURL.path

        let first = try BrainBarInstanceLock.acquire(lockPath: lockPath)
        defer { first.release() }

        let attributes = try FileManager.default.attributesOfItem(atPath: lockPath)
        XCTAssertEqual(attributes[.type] as? FileAttributeType, .typeRegular)
        XCTAssertEqual(attributes[.ownerAccountID] as? NSNumber, NSNumber(value: geteuid()))
        XCTAssertEqual(attributes[.posixPermissions] as? NSNumber, NSNumber(value: 0o600))
        XCTAssertEqual(try String(contentsOf: lockURL, encoding: .utf8), "\(getpid())\n")

        XCTAssertThrowsError(try BrainBarInstanceLock.acquire(lockPath: lockPath)) { error in
            guard case BrainBarInstanceLock.AcquireError.alreadyRunning = error else {
                XCTFail("Expected alreadyRunning, got \(error)")
                return
            }
        }
    }

    func testInstanceLockPathSurvivesReleaseAndReacquireContends() throws {
        let directory = try makeInstanceLockTempDirectory()
        let path = directory.appendingPathComponent("instance.lock").path
        let first = try BrainBarInstanceLock.acquire(lockPath: path)
        defer { first.release() }
        let inode = try XCTUnwrap(FileManager.default.attributesOfItem(atPath: path)[.systemFileNumber] as? NSNumber)
        first.release()
        XCTAssertTrue(FileManager.default.fileExists(atPath: path))
        let second = try BrainBarInstanceLock.acquire(lockPath: path)
        defer { second.release() }
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: path)[.systemFileNumber] as? NSNumber, inode)
        first.release() // A repeated release must not disturb the new owner.
        XCTAssertThrowsError(try BrainBarInstanceLock.acquire(lockPath: path)) { error in
            XCTAssertEqual(error as? BrainBarInstanceLock.AcquireError, .alreadyRunning)
        }
    }

    func testInstanceLockRejectsGroupWritableFileBeforeWritingPID() throws {
        let lockURL = try makeInstanceLockTempDirectory().appendingPathComponent("instance.lock")
        let originalMetadata = Data("0\n".utf8)
        try originalMetadata.write(to: lockURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o660], ofItemAtPath: lockURL.path)

        XCTAssertThrowsError(try BrainBarInstanceLock.acquire(lockPath: lockURL.path)) { error in
            guard case BrainBarInstanceLock.AcquireError.openFailed = error else {
                XCTFail("Expected openFailed, got \(error)")
                return
            }
        }
        XCTAssertEqual(try Data(contentsOf: lockURL), originalMetadata)
    }

    func testInstanceLockRejectsDirectory() throws {
        let directory = try makeInstanceLockTempDirectory()
        XCTAssertThrowsError(try BrainBarInstanceLock.acquire(lockPath: directory.path)) { error in
            guard case BrainBarInstanceLock.AcquireError.openFailed = error else {
                XCTFail("Expected openFailed, got \(error)")
                return
            }
        }
        let attributes = try FileManager.default.attributesOfItem(atPath: directory.path)
        XCTAssertEqual(attributes[.type] as? FileAttributeType, .typeDirectory)
    }

    func testKnownStoreFirstSaveAndWritableReopenMarkOnlyTheirOwnPath() throws {
        let root = makeReliabilityTempDirectory()
        let path = root.appendingPathComponent("custom.db").path
        let marker = path + ".drain-seen"
        let files = FileManager.default
        let db = BrainDatabase(path: path)
        XCTAssertTrue(db.isOpen)
        XCTAssertFalse(files.fileExists(atPath: marker))
        _ = try db.store(content: "invented note", tags: [], importance: 5, source: "mcp")
        db.close()
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: marker)), Data())
        try files.removeItem(atPath: marker) // A database from before the marker existed.
        let reader = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
        XCTAssertTrue(reader.isOpen)
        reader.close()
        XCTAssertFalse(files.fileExists(atPath: marker))
        let writer = BrainDatabase(path: path)
        XCTAssertTrue(writer.isOpen)
        writer.close()
        XCTAssertTrue(files.fileExists(atPath: marker))
        try files.moveItem(atPath: path, toPath: path + ".saved")
        let refused = BrainDatabase(path: path)
        XCTAssertFalse(refused.isOpen)
        XCTAssertFalse(files.fileExists(atPath: path))
        let other = BrainDatabase(path: root.appendingPathComponent("other.db").path)
        XCTAssertTrue(other.isOpen)
        other.close()
        try files.moveItem(atPath: marker, toPath: marker + ".saved")
        refused.reopenIfNeeded()
        XCTAssertTrue(refused.isOpen)
        refused.close()
    }

    func testKnownStoreRejectsEmptyAndUnrelatedFilesBeforeWALOrMenuCounts() throws {
        let root = makeReliabilityTempDirectory()
        for name in ["zero.db", "other.db"] {
            let path = root.appendingPathComponent(name).path
            try Data().write(to: URL(fileURLWithPath: path + ".drain-seen"))
            try Data().write(to: URL(fileURLWithPath: path))
            if name == "other.db" {
                let handle = try openReliabilitySQLiteConnection(path: path)
                XCTAssertEqual(sqlite3_exec(handle, "CREATE TABLE unrelated(id)", nil, nil, nil), SQLITE_OK)
                sqlite3_close(handle)
            }
            let original = try Data(contentsOf: URL(fileURLWithPath: path))
            for readOnly in [false, true] {
                let db = BrainDatabase(path: path, openConfiguration: .init(readOnly: readOnly))
                XCTAssertFalse(db.isOpen)
                XCTAssertTrue(db.lastOpenError?.localizedDescription.contains(path) == true)
                let reason = name == "zero.db" ? "is empty" : "is not a BrainLayer store"
                XCTAssertTrue(db.lastOpenError?.localizedDescription.contains(reason) == true)
                db.close()
            }
            let menu = BrainDatabase.MenuStatsReader(path: path, openConfiguration: .init(readOnly: true),
                                                     activityWindowMinutes: 60, bucketCount: 12)
            XCTAssertThrowsError(try menu.refresh())
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: path)), original)
        }
    }

    func testKnownStoreUsesLayerPathUnlessBarOverridesIt() {
        let root = makeReliabilityTempDirectory()
        let layer = root.appendingPathComponent("layer.db").path
        let bar = root.appendingPathComponent("bar.db").path
        let previous = ProcessInfo.processInfo.environment.filter { ["BRAINLAYER_DB", "BRAINBAR_DB_PATH"].contains($0.key) }
        defer {
            for key in ["BRAINLAYER_DB", "BRAINBAR_DB_PATH"] {
                if let value = previous[key] { setenv(key, value, 1) } else { unsetenv(key) }
            }
        }
        unsetenv("BRAINBAR_DB_PATH")
        setenv("BRAINLAYER_DB", layer, 1)
        XCTAssertEqual(BrainBarServer.defaultDBPath(), layer)
        setenv("BRAINBAR_DB_PATH", bar, 1)
        XCTAssertEqual(BrainBarServer.defaultDBPath(), bar)
    }

    func testKnownStoreUnwritableFolderKeepsExistingNotesAvailableButGuardsFirstCommit() throws {
        let root = makeReliabilityTempDirectory()
        let path = root.appendingPathComponent("existing.db").path
        // Keep both WAL and SHM open so SQLite can still write to existing files.
        let seed = BrainDatabase(path: path)
        let empty = BrainDatabase(path: root.appendingPathComponent("empty.db").path)
        defer { seed.close(); empty.close() }
        let old = try seed.store(content: "existing", tags: [], importance: 5, source: "mcp")
        let marker = path + ".drain-seen"
        try FileManager.default.removeItem(atPath: marker)
        XCTAssertEqual(chmod(root.path, 0o500), 0)
        defer { XCTAssertEqual(chmod(root.path, 0o700), 0) }
        let reopened = BrainDatabase(path: path, openConfiguration: .init(runMigrations: false))
        defer { reopened.close() }
        XCTAssertTrue(reopened.isOpen)
        XCTAssertNotNil(try reopened.getChunk(id: old.chunkID))
        _ = try reopened.store(content: "second", tags: [], importance: 5, source: "mcp")
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker))
        XCTAssertThrowsError(try empty.store(content: "first", tags: [], importance: 5, source: "mcp", chunkID: "first"))
        XCTAssertNil(try empty.getChunk(id: "first"))
        XCTAssertEqual(chmod(root.path, 0o700), 0)
        _ = try reopened.store(content: "third", tags: [], importance: 5, source: "mcp")
        XCTAssertTrue(FileManager.default.fileExists(atPath: marker))
    }

    func testKnownStoreNotificationsQueueSilentlyBeforePing() throws {
        let root = makeReliabilityTempDirectory()
        let path = root.appendingPathComponent("missing.db").path
        let socket = root.appendingPathComponent("notify.sock").path
        try Data().write(to: URL(fileURLWithPath: path + ".drain-seen"))
        let queue = root.appendingPathComponent("pending-stores.jsonl")
        let previous = ProcessInfo.processInfo.environment["BRAINBAR_PENDING_STORES_PATH"]
        setenv("BRAINBAR_PENDING_STORES_PATH", queue.path, 1)
        defer {
            if let previous { setenv("BRAINBAR_PENDING_STORES_PATH", previous, 1) }
            else { unsetenv("BRAINBAR_PENDING_STORES_PATH") }
        }
        let server = BrainBarServer(socketPath: socket, dbPath: path, enableHybridSearchHelper: false)
        server.start()
        defer {
            XCTAssertEqual(server.stopAndDrainForTesting(), .finished)
            DeferredStoreTelemetry.waitForWritesForTesting()
        }
        let fd = try connectReliabilitySocket(path: socket, timeout: 3)
        defer { close(fd) }
        let messages: [[String: Any]] = [
            ["jsonrpc": "2.0", "method": "tools/call", "params": ["name": "brain_recall"]],
            ["jsonrpc": "2.0", "method": "tools/call",
             "params": ["name": "brain_store", "arguments": ["content": "silent save"]] as [String: Any]],
            ["jsonrpc": "2.0", "method": "ping", "id": 99]
        ]
        var frames = Data()
        for message in messages {
            let data = try JSONSerialization.data(withJSONObject: message)
            frames.append(Data("Content-Length: \(data.count)\r\n\r\n".utf8))
            frames.append(data)
        }
        XCTAssertEqual(frames.withUnsafeBytes { write(fd, $0.baseAddress, $0.count) }, frames.count)
        XCTAssertEqual(try readReliabilityFramedMessage(from: fd, timeout: 3)["id"] as? Int, 99)
        XCTAssertTrue(try String(contentsOf: queue, encoding: .utf8).contains("silent save"))
    }

    func testKnownStoreWaitsOnSocketAndReplaysAfterOlderSnapshotReturns() throws {
        let root = makeReliabilityTempDirectory()
        let path = root.appendingPathComponent("missing.db").path
        let socket = root.appendingPathComponent("test.sock").path
        let queue = root.appendingPathComponent("pending-stores.jsonl")
        let previousQueue = ProcessInfo.processInfo.environment["BRAINBAR_PENDING_STORES_PATH"]
        let previousProfile = ProcessInfo.processInfo.environment["BRAINLAYER_MCP_PROFILE"]
        setenv("BRAINLAYER_MCP_PROFILE", "core", 1)
        setenv("BRAINBAR_PENDING_STORES_PATH", queue.path, 1)
        defer {
            if let previousProfile { setenv("BRAINLAYER_MCP_PROFILE", previousProfile, 1) }
            else { unsetenv("BRAINLAYER_MCP_PROFILE") }
            if let previousQueue { setenv("BRAINBAR_PENDING_STORES_PATH", previousQueue, 1) }
            else { unsetenv("BRAINBAR_PENDING_STORES_PATH") }
        }
        let snapshot = BrainDatabase(path: path + ".older")
        let old = try snapshot.store(content: "old note", tags: [], importance: 5, source: "mcp")
        snapshot.close()
        try Data().write(to: URL(fileURLWithPath: path + ".drain-seen"))
        let ready = expectation(description: "reopened without a restart")
        let server = BrainBarServer(socketPath: socket, dbPath: path, enableHybridSearchHelper: false,
                                    databaseRecoveryPolicy: .init(initialRetryDelayMillis: 25, maximumRetryDelayMillis: 50))
        server.onDatabaseReady = { _ in ready.fulfill() }
        server.start()
        defer {
            XCTAssertEqual(server.stopAndDrainForTesting(), .finished)
            DeferredStoreTelemetry.waitForWritesForTesting()
        }
        func call(_ name: String, _ arguments: [String: Any] = [:]) throws -> [String: Any] {
            let reply = try sendReliabilityMCPRequest(to: socket, request: [
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": name, "arguments": arguments] as [String: Any]
            ], timeout: 3)
            return try XCTUnwrap(reply["result"] as? [String: Any])
        }
        func text(_ result: [String: Any]) -> String {
            (result["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        }
        XCTAssertEqual(try call("expand_palette")["expanded"] as? Bool, true)
        for name in ["brain_recall", "brain_search", "brain_subscribe", "brain_backup_vacuum_into"] {
            let result = try call(name)
            XCTAssertEqual(result["isError"] as? Bool, true)
            XCTAssertTrue(text(result).contains(path))
            XCTAssertTrue(text(result).contains("is missing"))
            XCTAssertTrue(text(result).contains("restore"))
            XCTAssertTrue(text(result).contains("docs/backup-strategy.md"))
            XCTAssertTrue(text(result).contains("-wal and -shm"))
        }
        let queued = try call("brain_store", ["content": "waiting note"])
        XCTAssertEqual(queued["status"] as? String, "DEFERRED")
        XCTAssertTrue(text(queued).contains(path))
        let id = try XCTUnwrap(queued["chunk_id"] as? String)
        for phrase in ["STORED (deferred)", id, "it WILL be stored", "Do NOT re-store"] {
            XCTAssertTrue(text(queued).contains(phrase), phrase)
        }
        XCTAssertTrue(try String(contentsOf: queue, encoding: .utf8).contains(id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        guard !FileManager.default.fileExists(atPath: path) else { return }
        try FileManager.default.moveItem(atPath: path + ".older", toPath: path)
        wait(for: [ready], timeout: 5)
        let reader = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
        defer { reader.close() }
        XCTAssertNotNil(try reader.getChunk(id: old.chunkID))
        let deadline = Date().addingTimeInterval(5)
        while try reader.getChunk(id: id) == nil, Date() < deadline { Thread.sleep(forTimeInterval: 0.025) }
        XCTAssertEqual(try reader.getChunk(id: id)?["content"] as? String, "waiting note")
        XCTAssertNil(try call("brain_recall", ["mode": "stats"])["isError"])
    }

    func testInitializeReturnsImmediatelyWhileStartupDatabaseIsWriteLocked() throws {
        let directory = makeReliabilityTempDirectory()
        let dbPath = directory.appendingPathComponent("brainbar.db").path
        let socketPath = directory.appendingPathComponent("brainbar.sock").path

        let seededDB = BrainDatabase(path: dbPath)
        XCTAssertTrue(seededDB.isOpen)
        seededDB.close()

        let lockDB = try openReliabilitySQLiteConnection(path: dbPath)
        defer { sqlite3_close(lockDB) }
        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        var lockCommitted = false
        defer {
            if !lockCommitted {
                sqlite3_exec(lockDB, "COMMIT", nil, nil, nil)
            }
        }

        let databaseReady = expectation(description: "database ready after initialize lock clears")
        let server = BrainBarServer(
            socketPath: socketPath,
            dbPath: dbPath,
            enableHybridSearchHelper: false,
            databaseRecoveryPolicy: .init(
                busyTimeoutMillis: 1_000,
                initialRetryDelayMillis: 25,
                maximumRetryDelayMillis: 50
            )
        )
        server.onDatabaseReady = { _ in
            databaseReady.fulfill()
        }
        servers.append(server)
        server.start()

        let started = Date()
        let response = try sendReliabilityMCPRequest(
            to: socketPath,
            request: [
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": [
                    "protocolVersion": "2024-11-05",
                    "capabilities": [:] as [String: Any],
                    "clientInfo": ["name": "reliability-test", "version": "1.0"]
                ]
            ],
            timeout: 0.50
        )

        XCTAssertLessThan(Date().timeIntervalSince(started), 0.35)
        XCTAssertEqual((response["result"] as? [String: Any])?["protocolVersion"] as? String, "2024-11-05")
        XCTAssertEqual(sqlite3_exec(lockDB, "COMMIT", nil, nil, nil), SQLITE_OK)
        lockCommitted = true
        wait(for: [databaseReady], timeout: 1.0)
    }

    func testBrainStoreQueuesWithinBudgetWhenDatabaseWriteLockIsHeld() throws {
        let directory = makeReliabilityTempDirectory()
        let dbPath = directory.appendingPathComponent("brainbar.db").path
        let queuePath = directory.appendingPathComponent("pending-stores.jsonl").path
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath, 1)
        defer { unsetenv("BRAINBAR_PENDING_STORES_PATH") }

        // Replay stays owned and cannot enter store() while this oracle observes it.
        let drainQueue = DispatchQueue(label: "reliability-held-store-drain")
        drainQueue.suspend()
        defer { drainQueue.resume() }
        let db = BrainDatabase(path: dbPath)
        XCTAssertTrue(db.isOpen)
        defer { db.close() }

        var observedPolicy: (Int32, Int)?
        var enteredStoreTransaction = false
        db.observeStorePolicyForTesting = { observedPolicy = ($0, $1) }
        db.onStoreTransactionForTesting = { enteredStoreTransaction = true }
        db.failNextStoreWithBusyForTesting = true
        let router = MCPRouter(pendingStoreDrainQueue: drainQueue)
        router.setDatabase(db)

        let lockDB = try openReliabilitySQLiteConnection(path: dbPath)
        defer { sqlite3_close(lockDB) }
        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        defer { sqlite3_exec(lockDB, "COMMIT", nil, nil, nil) }

        let started = Date()
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Queued while another writer holds the database lock",
                    "tags": ["reliability-test"],
                    "importance": 8
                ] as [String: Any]
            ] as [String: Any]
        ])

        let policy = try XCTUnwrap(observedPolicy, "Observe the policy actually selected by brain_store")
        XCTAssertEqual(policy.0, 25)
        XCTAssertEqual(policy.1, 0, "The prompt path must never enter a retry sleep")
        XCTAssertLessThan(TimeInterval(policy.0) / 1_000, Self.interactiveQueueBudget)
        XCTAssertFalse(db.failNextStoreWithBusyForTesting, "The injected BUSY outcome must be consumed")
        XCTAssertFalse(enteredStoreTransaction, "BUSY must queue before entering the lock-wait path")
        XCTAssertLessThan(Date().timeIntervalSince(started), 1.0, "Loose prompt-path stall backstop")
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["queued"] as? Bool, true)
        XCTAssertEqual(result["status"] as? String, "DEFERRED")
        let queueID = try XCTUnwrap(result["queue_id"] as? String)
        let queuedAt = try XCTUnwrap(result["queued_at"] as? String)
        XCTAssertFalse(queueID.isEmpty)
        XCTAssertNotNil(ISO8601DateFormatter().date(from: queuedAt))
        XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath))
        let queuedText = try String(contentsOfFile: queuePath, encoding: .utf8)
        XCTAssertTrue(queuedText.contains("Queued while another writer holds the database lock"))
        XCTAssertTrue(queuedText.contains(queueID))
        XCTAssertTrue(queuedText.contains(queuedAt))
    }

    func testQueuedWriteBurstDoesNotTakeReadPathDown() throws {
        let directory = makeReliabilityTempDirectory()
        let dbPath = directory.appendingPathComponent("brainbar.db").path
        let queuePath = directory.appendingPathComponent("pending-stores.jsonl").path
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath, 1)
        defer { unsetenv("BRAINBAR_PENDING_STORES_PATH") }

        let db = BrainDatabase(path: dbPath)
        XCTAssertTrue(db.isOpen)
        defer { db.close() }
        try db.insertChunk(
            id: "read-survives-write-burst",
            content: "BrainBar read path should survive queued write bursts",
            sessionId: "s1",
            project: "reliability",
            contentType: "assistant_text",
            importance: 8
        )

        let router = MCPRouter()
        router.setDatabase(db)

        let lockDB = try openReliabilitySQLiteConnection(path: dbPath)
        defer { sqlite3_close(lockDB) }
        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        defer { sqlite3_exec(lockDB, "COMMIT", nil, nil, nil) }

        for index in 0..<5 {
            let response = router.handle([
                "jsonrpc": "2.0",
                "id": index,
                "method": "tools/call",
                "params": [
                    "name": "brain_store",
                    "arguments": [
                        "content": "Queued burst item \(index)",
                        "tags": ["r02-regression", "burst"],
                        "importance": 7
                    ] as [String: Any]
                ] as [String: Any]
            ])
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertEqual(result["queued"] as? Bool, true)
        }

        let started = Date()
        let searchResponse = router.handle([
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "read path survive", "num_results": 5]
            ] as [String: Any]
        ])

        XCTAssertLessThan(Date().timeIntervalSince(started), Self.interactiveQueueBudget)
        let result = try XCTUnwrap(searchResponse["result"] as? [String: Any])
        XCTAssertNil(result["isError"])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.compactMap { $0["text"] as? String }.joined(separator: "\n")
        XCTAssertTrue(text.contains("read-survives-write-burst") || text.contains("read path should survive"))
    }

    func testReadOnlySearchSucceedsWhileAnotherWriterHoldsImmediateTransaction() throws {
        let directory = makeReliabilityTempDirectory()
        let dbPath = directory.appendingPathComponent("brainbar.db").path

        let writeDB = BrainDatabase(path: dbPath)
        XCTAssertTrue(writeDB.isOpen)
        defer { writeDB.close() }
        try writeDB.insertChunk(
            id: "read-db-wal-concurrent",
            content: "Read-only WAL search survives immediate writer transaction",
            sessionId: "s1",
            project: "reliability",
            contentType: "assistant_text",
            importance: 8
        )

        let readDB = BrainDatabase(
            path: dbPath,
            openConfiguration: .init(busyTimeoutMillis: 250, readOnly: true)
        )
        XCTAssertTrue(readDB.isOpen)
        defer { readDB.close() }

        let lockDB = try openReliabilitySQLiteConnection(path: dbPath)
        defer { sqlite3_close(lockDB) }
        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        defer { sqlite3_exec(lockDB, "COMMIT", nil, nil, nil) }

        let router = MCPRouter()
        router.setDatabases(write: writeDB, read: readDB)

        let started = Date()
        let searchResponse = router.handle([
            "jsonrpc": "2.0",
            "id": 199,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": [
                    "query": "WAL search survives",
                    "num_results": 5,
                    "agent_id": "force-swift-read-path"
                ] as [String: Any]
            ] as [String: Any]
        ])

        XCTAssertLessThan(Date().timeIntervalSince(started), Self.interactiveQueueBudget)
        let result = try XCTUnwrap(searchResponse["result"] as? [String: Any])
        XCTAssertNil(result["isError"])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.compactMap { $0["text"] as? String }.joined(separator: "\n")
        XCTAssertTrue(text.contains("Read-only WAL search survives"), text)
    }

    private func makeInstanceLockTempDirectory() throws -> URL {
        let directory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(".build.noindex/instance-lock-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
        )
        tempDirectories.append(directory)
        return directory
    }

    private func makeReliabilityTempDirectory() -> URL {
        let shortID = UUID().uuidString.prefix(8)
        let directory = URL(fileURLWithPath: "/private/tmp/br-\(shortID)", isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        tempDirectories.append(directory)
        return directory
    }
}

private func openReliabilitySQLiteConnection(path: String) throws -> OpaquePointer {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        let message = db.flatMap { String(cString: sqlite3_errmsg($0)) } ?? "unknown"
        if let db {
            sqlite3_close(db)
        }
        throw NSError(domain: "BrainBarReliabilityTests", code: Int(rc), userInfo: [
            NSLocalizedDescriptionKey: "Failed to open sqlite connection: \(message)"
        ])
    }
    return db
}

private func sendReliabilityMCPRequest(
    to socketPath: String,
    request: [String: Any],
    timeout: TimeInterval
) throws -> [String: Any] {
    let fd = try connectReliabilitySocket(path: socketPath, timeout: timeout)
    defer { close(fd) }

    let payload = try JSONSerialization.data(withJSONObject: request)
    var framed = Data("Content-Length: \(payload.count)\r\n\r\n".utf8)
    framed.append(payload)
    _ = framed.withUnsafeBytes { ptr in
        write(fd, ptr.baseAddress, ptr.count)
    }

    return try readReliabilityFramedMessage(from: fd, timeout: timeout)
}

private func connectReliabilitySocket(path: String, timeout: TimeInterval) throws -> Int32 {
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else {
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }

    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let pathBytes = path.utf8CString
    let pathCapacity = MemoryLayout.size(ofValue: addr.sun_path)
    guard pathBytes.count <= pathCapacity else {
        close(fd)
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(ENAMETOOLONG), userInfo: [
            NSLocalizedDescriptionKey: "Socket path too long (\(pathBytes.count) > \(pathCapacity)): \(path)"
        ])
    }
    withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
        ptr.withMemoryRebound(to: CChar.self, capacity: pathCapacity) { dest in
            pathBytes.withUnsafeBufferPointer { src in
                _ = memcpy(dest, src.baseAddress!, src.count)
            }
        }
    }

    let deadline = Date().addingTimeInterval(timeout)
    var lastErrno = ENOENT
    while Date() < deadline {
        let result = withUnsafePointer(to: &addr) { addrPtr in
            addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                connect(fd, ptr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        if result == 0 {
            return fd
        }
        lastErrno = errno
        if errno != ENOENT && errno != ECONNREFUSED {
            break
        }
        Thread.sleep(forTimeInterval: 0.01)
    }

    close(fd)
    throw NSError(domain: NSPOSIXErrorDomain, code: Int(lastErrno))
}

private func readReliabilityFramedMessage(from fd: Int32, timeout: TimeInterval) throws -> [String: Any] {
    let deadline = Date().addingTimeInterval(timeout)
    var buffer = Data()
    var readBuf = [UInt8](repeating: 0, count: 4096)

    while Date() < deadline {
        let count = read(fd, &readBuf, readBuf.count)
        if count > 0 {
            buffer.append(contentsOf: readBuf[0..<count])
            if let headerRange = buffer.range(of: Data("\r\n\r\n".utf8)),
               let header = String(data: buffer[..<headerRange.lowerBound], encoding: .utf8),
               let contentLengthLine = header
                .split(separator: "\r\n")
                .first(where: { $0.lowercased().hasPrefix("content-length:") }),
               let contentLength = Int(contentLengthLine.split(separator: ":")[1].trimmingCharacters(in: .whitespaces)),
               buffer.count >= headerRange.upperBound + contentLength {
                let body = buffer[headerRange.upperBound..<(headerRange.upperBound + contentLength)]
                return try JSONSerialization.jsonObject(with: body) as? [String: Any] ?? [:]
            }
        } else if count == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            break
        }
        Thread.sleep(forTimeInterval: 0.01)
    }

    throw NSError(domain: "BrainBarReliabilityTests", code: 2, userInfo: [
        NSLocalizedDescriptionKey: "Timed out waiting for MCP response"
    ])
}
