// SocketIntegrationTests.swift — RED tests for end-to-end socket + MCP flow.
//
// Tests the full pipeline: connect to Unix socket → send Content-Length framed
// MCP request → receive Content-Length framed response.

import BrainBarLifecycle
import SQLite3
import XCTest
@testable import BrainBar

private final class SQLiteProgressGate: @unchecked Sendable {
    let entered = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var shouldBlock = true

    func step() -> Int32 {
        lock.lock()
        let block = shouldBlock
        shouldBlock = false
        lock.unlock()
        if block {
            entered.signal()
            release.wait()
        }
        return 0
    }
}

private final class BrainDatabaseCapture: @unchecked Sendable {
    private let lock = NSLock()
    private var captured: BrainDatabase?

    func set(_ database: BrainDatabase) {
        lock.lock()
        captured = database
        lock.unlock()
    }

    func get() -> BrainDatabase? {
        lock.lock()
        defer { lock.unlock() }
        return captured
    }
}

private final class FixtureCleanupAttempt: @unchecked Sendable {
    private let done = DispatchGroup()
    private let lock = NSLock()
    private var capturedResult: BrainBarFixtureCleanupResult?

    convenience init(server: BrainBarServer, database: BrainDatabase, path: String, deadline: DispatchTime) {
        self.init { finishBrainBarSocketFixture(server, database: database, path: path, deadline: deadline) }
    }

    init(_ work: @escaping @Sendable () -> BrainBarFixtureCleanupResult) {
        done.enter()
        DispatchQueue.global().async {
            let result = work()
            self.lock.lock()
            self.capturedResult = result
            self.lock.unlock()
            self.done.leave()
        }
    }

    func wait(until deadline: DispatchTime) -> Bool {
        done.wait(timeout: deadline) == .success
    }

    var result: BrainBarFixtureCleanupResult? {
        lock.lock()
        defer { lock.unlock() }
        return capturedResult
    }
}

private final class ClientLifecycleCapture: @unchecked Sendable {
    private let condition = NSCondition()
    private var acceptedFDs: [Int32] = []
    private var closedFDs = Set<Int32>()

    func recordAccepted(_ fd: Int32) {
        condition.lock()
        acceptedFDs.append(fd)
        condition.broadcast()
        condition.unlock()
    }

    func recordClosed(_ fd: Int32) {
        condition.lock()
        closedFDs.insert(fd)
        condition.broadcast()
        condition.unlock()
    }

    func waitForAccepted(at index: Int, timeout: TimeInterval = 5) -> Int32? {
        let deadline = Date().addingTimeInterval(timeout)
        condition.lock()
        defer { condition.unlock() }
        while acceptedFDs.count <= index {
            guard condition.wait(until: deadline) else { return nil }
        }
        return acceptedFDs[index]
    }

    func waitForClosed(_ fd: Int32, timeout: TimeInterval = 5) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        condition.lock()
        defer { condition.unlock() }
        while !closedFDs.contains(fd) {
            guard condition.wait(until: deadline) else { return false }
        }
        return true
    }
}

private func blockSQLiteProgress(_ context: UnsafeMutableRawPointer?) -> Int32 {
    guard let context else { return 0 }
    return Unmanaged<SQLiteProgressGate>.fromOpaque(context).takeUnretainedValue().step()
}

final class SocketIntegrationTests: XCTestCase {
    // sun_path holds 104 bytes, too few for a socket inside a worktree's build folder.
    // BRAINBAR_TEST_SOCKET_DIR moves it to another short folder; the default stays /tmp.
    let testSocketPath = (ProcessInfo.processInfo.environment["BRAINBAR_TEST_SOCKET_DIR"] ?? "/tmp")
        + "/brainbar-test-\(ProcessInfo.processInfo.processIdentifier).sock"
    var server: BrainBarServer!
    var db: BrainDatabase!
    var tempDBPath: String!
    private var storeDirectory: URL!
    var originalMCPProfile: String?
    var fixtureCleanupAllowed = true
    /// What `readMCPMessages` read past the frame it returned, by descriptor. The next read starts
    /// here, so a frame that arrives together with another one is never dropped.
    private var unreadMCPBytes: [Int32: Data] = [:]

    private func makeStoreDirectory() throws -> URL {
        let folder = brainBarTestTemporaryDirectory()
            .appendingPathComponent("brainbar-integration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        return folder
    }

    override func setUpWithError() throws {
        try super.setUpWithError()
        storeDirectory = try makeStoreDirectory()
        fixtureCleanupAllowed = true
        BrainBarSignalSafety.ignoreSIGPIPE()
        originalMCPProfile = ProcessInfo.processInfo.environment["BRAINLAYER_MCP_PROFILE"]
        setenv("BRAINLAYER_MCP_PROFILE", "full", 1)
        tempDBPath = storeDirectory.appendingPathComponent("brainbar.db").path
        db = BrainDatabase(path: tempDBPath)
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db)
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")
    }

    /// The lifecycle watchdog only kills the daemon when this probe fails, so
    /// the real server must answer it on its scratch socket.
    func testWatchdogLivenessProbeIsAnsweredByTheRealServer() {
        XCTAssertTrue(BrainBarLifecycleWatchdog.socketAnswersPing(path: testSocketPath, timeout: 3))
    }

    func testConcurrentSocketStoresHaveDistinctPendingQueues() throws {
        let otherFolder = try makeStoreDirectory()
        defer { try? FileManager.default.removeItem(at: otherFolder) }
        let other = BrainDatabase(path: otherFolder.appendingPathComponent("brainbar.db").path)
        defer { other.close() }
        XCTAssertNotEqual(db.pendingStoreQueuePathForReceipt(), other.pendingStoreQueuePathForReceipt())
        XCTAssertEqual(db.pendingStoreQueuePathForReceipt(), storeDirectory.appendingPathComponent("pending-stores.jsonl"))
    }

    override func tearDown() {
        defer { super.tearDown() }
        guard let storeDirectory else { return }
        if fixtureCleanupAllowed {
            let result = finishBrainBarSocketFixture(server, database: db, path: tempDBPath)
            XCTAssertEqual(result, .finished)
            if result == .finished {
                DeferredStoreTelemetry.waitForWritesForTesting()
                XCTAssertNoThrow(try FileManager.default.removeItem(at: storeDirectory))
            }
        } else {
            XCTFail("Fixture join failed; retain the still-owned database and paths for diagnosis")
        }
        if let originalMCPProfile {
            setenv("BRAINLAYER_MCP_PROFILE", originalMCPProfile, 1)
        } else {
            unsetenv("BRAINLAYER_MCP_PROFILE")
        }
    }

    // MARK: - Connection

    func testFixtureShutdownDeadlineRetainsHeldInitialRequestBeforeReplacement() throws {
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let requestFinished = DispatchGroup()
        requestFinished.enter()
        server.enqueueOnRequestQueue {
            entered.signal()
            release.wait()
            requestFinished.leave()
        }
        var attempt: FixtureCleanupAttempt?
        defer {
            release.signal()
            let requestJoined = requestFinished.wait(timeout: .now() + 5) == .success
            let cleanupJoined = attempt?.wait(until: .now() + 5) ?? true
            fixtureCleanupAllowed = fixtureCleanupAllowed && requestJoined && cleanupJoined
            XCTAssertTrue(requestJoined, "Release and join the initial fixture's held request")
            XCTAssertTrue(cleanupJoined, "The test-owned cleanup caller must also finish")
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 5), .success)
        let ownedPaths = existingFixtureDatabasePaths()
        XCTAssertTrue(ownedPaths.contains(tempDBPath))
        attempt = FixtureCleanupAttempt(server: server, database: db, path: tempDBPath, deadline: .now() + 0.2)
        let cleanup = try XCTUnwrap(attempt)

        XCTAssertTrue(cleanup.wait(until: .now() + 2), "Shutdown must return a failure while the request stays held")
        XCTAssertEqual(cleanup.result, .timedOut)
        XCTAssertTrue(db.isOpen, "A timed-out drain still owns the provided database")
        for path in ownedPaths {
            XCTAssertTrue(FileManager.default.fileExists(atPath: path), "Retain unfinished fixture: \(path)")
        }

        release.signal()
        let requestJoined = requestFinished.wait(timeout: .now() + 5) == .success
        let cleanupJoined = cleanup.wait(until: .now() + 5)
        fixtureCleanupAllowed = requestJoined && cleanupJoined
        guard fixtureCleanupAllowed else { return }
        try finishReleasedFixture()
    }

    func testFixtureShutdownDeadlineRetainsHeldOpenerThenJoinsDescriptors() throws {
        // Drain the initial provided-DB fixture before replacing it. Ordinary
        // stop()/close() would leave its router/cache work outside the join.
        try finishReleasedFixture()
        db = BrainDatabase(path: tempDBPath)
        let ownedPaths = existingFixtureDatabasePaths()
        XCTAssertTrue(ownedPaths.contains(tempDBPath))
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        var attempt: FixtureCleanupAttempt?
        defer {
            release.signal()
            if let attempt {
                let joined = attempt.wait(until: .now() + 5)
                fixtureCleanupAllowed = fixtureCleanupAllowed && joined
                XCTAssertTrue(joined, "Release and join the held opener's cleanup caller")
            }
        }
        let openingServer = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath,
                                          enableHybridSearchHelper: false)
        openingServer.beforeDatabaseOpenForTesting = { entered.signal(); release.wait() }
        let lifecycle = ClientLifecycleCapture()
        openingServer.onClientAccepted = { lifecycle.recordAccepted($0) }
        openingServer.onClientDescriptorClosed = { lifecycle.recordClosed($0) }
        server = openingServer
        server.start()
        XCTAssertEqual(entered.wait(timeout: .now() + 5), .success)
        let client = try connectClient()
        defer { close(client) }
        let accepted = try XCTUnwrap(lifecycle.waitForAccepted(at: 0))
        attempt = FixtureCleanupAttempt(server: openingServer, database: db, path: tempDBPath, deadline: .now() + 0.2)
        let cleanup = try XCTUnwrap(attempt)

        // The gate remains held throughout observation. An omitted join cannot
        // pass by winning a scheduling race against opener completion.
        XCTAssertTrue(cleanup.wait(until: .now() + 2), "Shutdown must return a failure while the opener stays held")
        XCTAssertEqual(cleanup.result, .timedOut)
        XCTAssertTrue(db.isOpen, "A timed-out opener still owns the fixture database")
        for path in ownedPaths {
            XCTAssertTrue(FileManager.default.fileExists(atPath: path), "Retain unfinished fixture: \(path)")
        }
        release.signal()
        let joined = cleanup.wait(until: .now() + 5)
        fixtureCleanupAllowed = joined
        guard joined else { return }
        try finishReleasedFixture()
        XCTAssertTrue(lifecycle.waitForClosed(accepted, timeout: 0))
    }

    private func existingFixtureDatabasePaths() -> [String] {
        ["", "-wal", "-shm"].map { tempDBPath + $0 }.filter { FileManager.default.fileExists(atPath: $0) }
    }

    func testFixtureShutdownDeadlineBoundsReplayAndCacheDrains() throws {
        let replay = DispatchQueue(label: "fixture-held-replay")
        let router = MCPRouter(pendingStoreDrainQueue: replay)
        try assertBoundedFixtureDrain(enqueue: { replay.async(execute: $0) },
                                    finish: { router.finishOwnedWorkForTesting(deadline: $0) })
        try assertBoundedFixtureDrain(enqueue: { router.entityCache.enqueueWorkForTesting($0) },
                                    finish: { router.entityCache.stopAndDrainForTesting(deadline: $0) })
    }

    private func assertBoundedFixtureDrain(
        enqueue: (@escaping @Sendable () -> Void) -> Void,
        finish: @escaping @Sendable (DispatchTime) -> FixtureShutdownResult
    ) throws {
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let heldWork = DispatchGroup()
        heldWork.enter()
        enqueue { entered.signal(); release.wait(); heldWork.leave() }
        var attempt: FixtureCleanupAttempt?
        defer {
            release.signal()
            XCTAssertEqual(heldWork.wait(timeout: .now() + 5), .success)
            if let attempt { XCTAssertTrue(attempt.wait(until: .now() + 5)) }
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 5), .success)
        attempt = FixtureCleanupAttempt { finish(.now() + 0.2) }
        let cleanup = try XCTUnwrap(attempt)
        XCTAssertTrue(cleanup.wait(until: .now() + 2))
        XCTAssertEqual(cleanup.result, .timedOut)
        release.signal()
        XCTAssertEqual(heldWork.wait(timeout: .now() + 5), .success)
        XCTAssertTrue(cleanup.wait(until: .now() + 5))
        let retry = FixtureCleanupAttempt { finish(.now() + 3) }
        XCTAssertTrue(retry.wait(until: .now() + 5))
        XCTAssertEqual(retry.result, .finished)
        XCTAssertEqual(finish(.now()), .timedOut, "An expired absolute budget cannot restart at the next stage")
    }

    private func finishReleasedFixture() throws {
        let cleanup = FixtureCleanupAttempt(server: server, database: db, path: tempDBPath, deadline: .now() + 3)
        let joined = cleanup.wait(until: .now() + 5)
        fixtureCleanupAllowed = fixtureCleanupAllowed && joined
        XCTAssertTrue(joined, "Join all fixture work before replacing the server or removing files")
        guard joined else { throw NSError(domain: "FixtureShutdownJoin", code: 1) }
        XCTAssertEqual(cleanup.result, .finished)
        guard cleanup.result == .finished else {
            fixtureCleanupAllowed = false
            throw NSError(domain: "FixtureShutdownIncomplete", code: 1)
        }
        for suffix in ["", "-wal", "-shm", ".drain-seen"] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: tempDBPath + suffix),
                           "Owned work must finish before fixture removal: \(suffix)")
        }
    }

    func testConnectsToSocket() throws {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0, "Should create socket")
        defer { close(fd) }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 104) { dest in
                _ = testSocketPath.withCString { src in
                    strcpy(dest, src)
                }
            }
        }

        let result = withUnsafePointer(to: &addr) { addrPtr in
            addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                connect(fd, ptr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        XCTAssertEqual(result, 0, "Should connect to brainbar socket (errno: \(errno))")
    }

    func testTwelveIdleClientsLatchAgeFilteredSeversWithoutDroppedRequests() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { server.stop(); try? FileManager.default.removeItem(at: dir) }
        let receipt = dir.appendingPathComponent("transport.json")
        server.stop()
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db,
            diagnostics: .daemon(environment: ["BRAINLAYER_TRANSPORT_HEALTH_PATH": receipt.path],
                debugLogPath: dir.appendingPathComponent("debug.log").path,
                lifecycleLogPath: dir.appendingPathComponent("lifecycle.log").path))
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath))
        var clients: [Int32] = []
        defer { for fd in clients { close(fd) } }
        for _ in 0..<12 {
            let fd = try connectClient(); clients.append(fd)
            try initializeClient(fd: fd, name: "private-idle-recovery")
        }
        Thread.sleep(forTimeInterval: 10.1)
        // This live short-lived connect-only probe must not enter the baseline.
        let probe = try connectClient(); defer { close(probe) }
        server.stop()
        let stopped = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: receipt)) as? [String: Any])
        XCTAssertTrue(stopped["incident"] is NSNull, "Idle severs have no failed-request episode")
        let recovery = try XCTUnwrap(stopped["reconnect"] as? [String: Any], "Idle clients need independent aggregate evidence")
        XCTAssertEqual(recovery["severed_persistent"] as? Int, 12)
        XCTAssertEqual(recovery["recovered_persistent"] as? Int, 0)
    }

    func testWaitTracksUnansweredIDsAcrossOutOfOrderReplies() {
        let pending = BrainBarServer.PendingAnswers()
        pending.receive("slow", at: 1)
        pending.receive(2, at: 12)
        pending.answered(2)
        XCTAssertEqual(pending.longestMS(at: 32), 31000)
        pending.answered("slow")
        XCTAssertNil(pending.longestMS(at: 40))
        pending.receive(3, at: 41)
        pending.receive(3, at: 42)
        XCTAssertNil(pending.longestMS(at: 43))
    }

    func testNativeServerPublishesTransportAnswersOnScratchPath() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { server.stop(); try? FileManager.default.removeItem(at: dir) }
        let receipt = dir.appendingPathComponent("transport.json")
        server.stop()
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db,
            diagnostics: .daemon(environment: ["BRAINLAYER_TRANSPORT_HEALTH_PATH": receipt.path],
                debugLogPath: dir.appendingPathComponent("debug.log").path,
                lifecycleLogPath: dir.appendingPathComponent("lifecycle.log").path))
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath))
        let response = try sendMCPRequest(["jsonrpc": "2.0", "id": 91, "method": "ping"])
        XCTAssertNotNil(response["result"])
        let deadline = Date().addingTimeInterval(6)
        var answers = 0
        while Date() < deadline {
            if let data = try? Data(contentsOf: receipt),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let counts = json["counts"] as? [String: Int] { answers = counts["requests_answered"] ?? 0 }
            if answers > 0 { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertEqual(answers, 1, "Actual native response must appear in the transport receipt")
        let stream = try connectClient()
        try sendMCPRequest(on: stream, request: ["jsonrpc": "2.0", "id": 93, "method": "watch-brain-bus"])
        _ = try readMCPMessage(fd: stream)
        close(stream) // A notification stream must not become a phantom unanswered request.
        let progressGate = SQLiteProgressGate()
        sqlite3_progress_handler(db.dbHandle, 1, blockSQLiteProgress, Unmanaged.passUnretained(progressGate).toOpaque())
        defer { sqlite3_progress_handler(db.dbHandle, 0, nil, nil) }
        defer { progressGate.release.signal(); server.stop() }
        let fd = try connectClient()
        try sendMCPRequest(on: fd, request: ["jsonrpc": "2.0", "id": 92, "method": "tools/call",
            "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": dir.appendingPathComponent("backup.db").path]]])
        XCTAssertEqual(progressGate.entered.wait(timeout: .now() + 2), .success)
        Thread.sleep(forTimeInterval: 0.05) // Establish a lower bound while SQLite is gated.
        close(fd) // The server has received this request, but the backup has not answered it.
        let dropDeadline = Date().addingTimeInterval(6)
        var dropped = 0
        var final: [String: Any] = [:]
        while Date() < dropDeadline {
            if let data = try? Data(contentsOf: receipt),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let counts = json["counts"] as? [String: Int] {
                dropped = counts["requests_dropped"] ?? 0
                final = json
            }
            if dropped > 0 { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertEqual(dropped, 1)
        let counts = try XCTUnwrap(final["counts"] as? [String: Int])
        let detail = try XCTUnwrap(final["drop_detail"] as? [String: Int])
        XCTAssertEqual(detail["peer"], 1, "The answered ping closed normally and cannot add a loss")
        XCTAssertEqual(detail["server"], 0)
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(detail["longest_ms"]), 40)
        XCTAssertEqual(counts["disconnects_with_in_flight"], 1)
        XCTAssertEqual(counts["requests_received"], 2)
        XCTAssertEqual(counts["requests_answered"], 1)
        XCTAssertEqual(final["in_flight_requests"] as? Int, 0)
        let attributes = try FileManager.default.attributesOfItem(atPath: receipt.path)
        XCTAssertEqual((attributes[.posixPermissions] as? NSNumber)?.intValue, 0o600)
        XCTAssertFalse(String(data: try Data(contentsOf: receipt), encoding: .utf8)!.contains("target_path"))

    }

    func testPrivateServerRestartRetainsAnUnconsumedFailureEpisode() throws {
        try exerciseUnconsumedFailureEpisode(shutdown: false)
    }

    func testPrivateServerShutdownLatchesFinalInFlightDropsBeforeRestart() throws {
        try exerciseUnconsumedFailureEpisode(shutdown: true)
    }

    private func exerciseUnconsumedFailureEpisode(shutdown: Bool) throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { server.stop(); try? FileManager.default.removeItem(at: dir) }
        let receipt = dir.appendingPathComponent("transport.json")
        server.stop()
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db,
            diagnostics: .daemon(environment: ["BRAINLAYER_TRANSPORT_HEALTH_PATH": receipt.path],
                debugLogPath: dir.appendingPathComponent("debug.log").path,
                lifecycleLogPath: dir.appendingPathComponent("lifecycle.log").path))
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath))
        let client = try connectClient()
        try initializeClient(fd: client, name: "private-restart-control")
        if shutdown {
            // Two earlier drops are below threshold. Shutdown must supply the third.
            for id in [291, 292] {
                let prior = try connectClient()
                let priorGate = SQLiteProgressGate()
                let backupDone = DispatchSemaphore(value: 0)
                server.onDeferredBackupResponseDropped = { _ in backupDone.signal() }
                sqlite3_progress_handler(db.dbHandle, 1, blockSQLiteProgress, Unmanaged.passUnretained(priorGate).toOpaque())
                defer {
                    priorGate.release.signal()
                    sqlite3_progress_handler(db.dbHandle, 0, nil, nil)
                }
                try sendMCPRequest(on: prior, request: ["jsonrpc": "2.0", "id": id, "method": "tools/call",
                    "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": dir.appendingPathComponent("prior-\(id).db").path]]])
                XCTAssertEqual(priorGate.entered.wait(timeout: .now() + 2), .success)
                close(prior)
                let deadline = Date().addingTimeInterval(6)
                var drops = 0
                while Date() < deadline {
                    if let data = try? Data(contentsOf: receipt),
                       let value = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                        drops = (value["counts"] as? [String: Int])?["requests_dropped"] ?? 0
                        XCTAssertTrue(value["incident"] == nil || value["incident"] is NSNull, "Below-threshold drops must not latch")
                    }
                    if drops == id - 290 { break }
                    Thread.sleep(forTimeInterval: 0.02)
                }
                XCTAssertEqual(drops, id - 290)
                priorGate.release.signal()
                XCTAssertEqual(backupDone.wait(timeout: .now() + 6), .success)
            }
            server.onDeferredBackupResponseDropped = nil
        }
        let gate = SQLiteProgressGate()
        sqlite3_progress_handler(db.dbHandle, 1, blockSQLiteProgress, Unmanaged.passUnretained(gate).toOpaque())
        defer { sqlite3_progress_handler(db.dbHandle, 0, nil, nil) }
        defer { gate.release.signal(); server.stop() }
        var batch = try MCPFraming.encode(["jsonrpc": "2.0", "id": 301, "method": "tools/call",
            "params": ["name": "brain_recall", "arguments": ["mode": "stats"]]])
        for id in [302, 303] { batch.append(try MCPFraming.encode(["jsonrpc": "2.0", "id": id, "method": "ping"])) }
        if shutdown {
            batch = try MCPFraming.encode(["jsonrpc": "2.0", "id": 301, "method": "tools/call",
                "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": dir.appendingPathComponent("backup.db").path]]])
        }
        let written = batch.withUnsafeBytes { write(client, $0.baseAddress, batch.count) }
        XCTAssertEqual(written, batch.count)
        XCTAssertEqual(gate.entered.wait(timeout: .now() + 2), .success)
        let shutdownDone = DispatchSemaphore(value: 0)
        if shutdown {
            // Keep the peer open. Only server cleanup can drop these held requests.
            let stoppingServer = server!
            DispatchQueue.global().async { stoppingServer.stop(); shutdownDone.signal() }
        } else {
            close(client)
            gate.release.signal()
        }
        let deadline = Date().addingTimeInterval(6)
        var dropped = 0
        while Date() < deadline {
            if let data = try? Data(contentsOf: receipt),
               let value = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let frame = shutdown ? value["incident"] as? [String: Any] : value
                dropped = (frame?["counts"] as? [String: Int])?["requests_dropped"] ?? 0
                if shutdown, dropped == 3 {
                    XCTAssertEqual(value["reason"] as? String, "BrainBar server stopped")
                    XCTAssertNil(value["counts"], "Stopped current evidence must remain nonnumeric")
                    print("shutdown_transport_receipt=\(String(data: data, encoding: .utf8)!)")
                }
            }
            if dropped == 3 { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertEqual(dropped, 3, "The private server must first measure three real unanswered requests")
        if shutdown {
            gate.release.signal()
            XCTAssertEqual(shutdownDone.wait(timeout: .now() + 6), .success)
            close(client)
        }
        server.stop()
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath))
        let restartDeadline = Date().addingTimeInterval(2)
        var restarted: [String: Any] = [:]
        while Date() < restartDeadline {
            if let data = try? Data(contentsOf: receipt),
               let value = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               value["state"] as? String == "measured" { restarted = value; break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        let incident = try XCTUnwrap(restarted["incident"] as? [String: Any], "Restart before the Python poll must retain the episode")
        XCTAssertEqual((incident["counts"] as? [String: Int])?["requests_dropped"], 3)
        let detail = try XCTUnwrap(incident["drop_detail"] as? [String: Int])
        XCTAssertEqual(detail["peer"], shutdown ? 2 : 3)
        XCTAssertEqual(detail["server"], shutdown ? 1 : 0)
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(detail["longest_ms"]), 0)
        XCTAssertEqual(restarted["observed_seconds"] as? Int, 0)
        if shutdown {
            let wire = try JSONSerialization.data(withJSONObject: restarted, options: [.sortedKeys])
            print("restarted_transport_receipt=\(String(data: wire, encoding: .utf8)!)")
        }
    }

    // MARK: - MCP Initialize handshake

    func testMCPInitializeOverSocket() throws {
        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "test", "version": "1.0"]
            ]
        ])

        let result = response["result"] as? [String: Any]
        XCTAssertNotNil(result)
        XCTAssertEqual(result?["protocolVersion"] as? String, "2024-11-05")
    }

    // MARK: - MCP tools/list over socket

    func testMCPToolsListOverSocket() throws {
        // Must initialize first
        _ = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "test", "version": "1.0"]
            ]
        ])

        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ])

        let tools = (response["result"] as? [String: Any])?["tools"] as? [[String: Any]]
        XCTAssertNotNil(tools)
        XCTAssertEqual(tools?.count, 16)

        let encodedResponse = try MCPFraming.encodeJSONResponse(response)
        XCTAssertGreaterThan(encodedResponse.count, 8192)

        for tool in tools ?? [] {
            XCTAssertNotNil(
                tool["annotations"],
                "\(tool["name"] ?? "unknown") should keep annotations over framed socket transport"
            )
        }
    }

    func testCoreDescriptionsAreUntruncatedOverSocket() throws {
        restartServer(profile: "core")
        let fd = try connectClient()
        defer { close(fd) }
        try initializeClient(fd: fd, name: "deep-recall-description-proof")
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 2, "method": "tools/list",
        ])
        let response = try readMCPMessage(fd: fd, timeout: 2)
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let tools = try XCTUnwrap(result["tools"] as? [[String: Any]])
        let expected = [
            "brain_search": "Lookup facts.",
            "brain_store": "Store directly. status: STORED|DUPLICATE|MERGED|DEFERRED all = success, "
                + "do NOT re-store; REJECTED|ERROR = nothing stored, no chunk_id.",
            "brain_recall": "Session context.",
            "brain_expand": "Open chunk.",
            "expand_palette": "Expose all tools.",
        ]
        XCTAssertEqual(tools.count, expected.count)
        for tool in tools {
            let name = try XCTUnwrap(tool["name"] as? String)
            XCTAssertEqual(tool["description"] as? String, expected[name], name)
        }
        let metadata = result["_meta"] as? [String: Any]
        XCTAssertNil(metadata?["brainlayer/descriptionsTruncated"])
        let payload = try JSONSerialization.data(withJSONObject: tools, options: [.sortedKeys])
        XCTAssertLessThanOrEqual(payload.count, 1_600)
        print("W24 tools/list bytes=\(payload.count) socket=\(testSocketPath) "
              + String(decoding: payload, as: UTF8.self))
    }

    func testCorePaletteExpansionIsIsolatedPerSocketClient() throws {
        restartServer(profile: "core")
        let firstFD = try connectClient()
        defer { close(firstFD) }
        let secondFD = try connectClient()
        defer { close(secondFD) }
        try initializeClient(fd: firstFD, name: "first-core-client")
        try initializeClient(fd: secondFD, name: "second-core-client")

        let coreNames: Set<String> = [
            "brain_search", "brain_store", "brain_recall", "brain_expand", "expand_palette",
        ]
        XCTAssertEqual(Set(try listedToolNames(on: firstFD, id: 2)), coreNames)
        XCTAssertEqual(Set(try listedToolNames(on: secondFD, id: 2)), coreNames)

        try sendMCPRequest(on: firstFD, request: [
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
        ])
        let expansion = try readMCPMessages(fd: firstFD, expectedCount: 2)[0]
        XCTAssertEqual((expansion["result"] as? [String: Any])?["expanded"] as? Bool, true)

        XCTAssertEqual(try listedToolNames(on: firstFD, id: 4).count, 16)
        XCTAssertEqual(Set(try listedToolNames(on: secondFD, id: 3)), coreNames)
    }

    /// `initialize` advertises `tools.listChanged`, and the palette is per connection.
    /// A client only re-reads tools/list when told, so a successful expand_palette must
    /// send notifications/tools/list_changed to that connection, after the result, once.
    func testExpandPaletteSendsToolsListChangedOnlyToTheExpandingConnection() throws {
        restartServer(profile: "core")
        let expandingFD = try connectClient()
        defer { close(expandingFD) }
        let bystanderFD = try connectClient()
        defer { close(bystanderFD) }
        try initializeClient(fd: expandingFD, name: "list-changed-expander")
        try initializeClient(fd: bystanderFD, name: "list-changed-bystander")

        try sendMCPRequest(on: expandingFD, request: [
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
        ])
        let frames = try readMCPMessages(fd: expandingFD, expectedCount: 2)
        XCTAssertEqual(frames[0]["id"] as? Int, 2, "the tool result comes first")
        XCTAssertEqual((frames[0]["result"] as? [String: Any])?["expanded"] as? Bool, true)
        XCTAssertEqual(frames[1]["method"] as? String, "notifications/tools/list_changed")
        XCTAssertNil(frames[1]["id"], "a notification carries no id")
        XCTAssertEqual(frames[1]["jsonrpc"] as? String, "2.0")

        XCTAssertEqual(
            try pendingBytes(fd: bystanderFD), 0,
            "a connection that did not expand must not be told its list changed"
        )

        // A second expand_palette changes nothing, so it sends no second notification.
        try sendMCPRequest(on: expandingFD, request: [
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
        ])
        let repeated = try readMCPMessage(fd: expandingFD)
        XCTAssertEqual((repeated["result"] as? [String: Any])?["already_expanded"] as? Bool, true)
        XCTAssertEqual(try pendingBytes(fd: expandingFD), 0, "no notification when the palette did not change")
    }

    func testExpandPaletteSendsToolsListChangedInNewlineFraming() throws {
        restartServer(profile: "core")
        let fd = try connectClient()
        defer { close(fd) }
        try sendRawLineJSON(on: fd, object: [
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "list-changed-newline", "version": "1.0"],
            ],
        ])
        _ = try readRawLineJSONLines(fd: fd, count: 1)
        try sendRawLineJSON(on: fd, object: [
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
        ])
        let lines = try readRawLineJSONLines(fd: fd, count: 2).map {
            try JSONSerialization.jsonObject(with: $0) as? [String: Any] ?? [:]
        }
        XCTAssertEqual(lines[0]["id"] as? Int, 2)
        XCTAssertEqual(lines[1]["method"] as? String, "notifications/tools/list_changed")
        XCTAssertNil(lines[1]["id"])
    }

    func testSessionThatNeverExpandsReceivesNoToolsListChanged() throws {
        restartServer(profile: "core")
        let fd = try connectClient()
        defer { close(fd) }
        try initializeClient(fd: fd, name: "never-expands")
        XCTAssertEqual(
            Set(try listedToolNames(on: fd, id: 2)),
            ["brain_search", "brain_store", "brain_recall", "brain_expand", "expand_palette"]
        )
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": ["name": "brain_recall", "arguments": ["mode": "stats"] as [String: Any]],
        ])
        _ = try readMCPMessage(fd: fd)
        XCTAssertEqual(try pendingBytes(fd: fd), 0)
    }

    func testWritersRefuseReplacedStoreWithoutChangingOldRows() throws {
        let fd = try connectClient()
        defer { close(fd) }
        try initializeClient(fd: fd, name: "restore-test")
        for id in ["old-note", "new-note"] {
            try db.insertChunk(id: id, content: "private cobalt text for \(id)", sessionId: "session",
                               project: "test", contentType: "assistant_text", importance: 6)
        }
        _ = try db.upsertSubscription(agentID: "reader", tags: ["cobalt"])
        try db.markDelivered(agentID: "reader", seq: 1)
        XCTAssertEqual(try queryString("""
            SELECT count(*) FROM chunks WHERE id IN ('old-note', 'new-note')
            AND importance = 6 AND archived_at IS NULL AND superseded_by IS NULL
            """, on: db.dbHandle), "2")
        let reader = try XCTUnwrap(db.subscriber(agentID: "reader"))
        XCTAssertEqual(reader.tags, ["cobalt"])
        XCTAssertEqual(reader.lastAckedSeq, 0)
        XCTAssertEqual(reader.lastDeliveredSeq, 1)
        // Move the open database and its WAL together, keeping both generations in the fixture.
        let old = storeDirectory.appendingPathComponent("old")
        try FileManager.default.createDirectory(at: old, withIntermediateDirectories: false)
        for suffix in ["", "-wal", "-shm", ".drain-seen"] {
            let file = URL(fileURLWithPath: tempDBPath + suffix)
            if FileManager.default.fileExists(atPath: file.path) {
                try FileManager.default.moveItem(at: file, to: old.appendingPathComponent(file.lastPathComponent))
            }
        }
        let replacement = BrainDatabase(path: tempDBPath)
        XCTAssertTrue(replacement.isOpen)
        replacement.close()
        // Compare the bytes: a new connection to the moved store fails with an I/O error while the server still has it open.
        let oldFiles = ["", "-wal"].map { old.appendingPathComponent(URL(fileURLWithPath: tempDBPath + $0).lastPathComponent) }
        let before = try oldFiles.map { try Data(contentsOf: $0) }
        XCTAssertTrue(before.allSatisfy { !$0.isEmpty })
        let calls: [(String, [String: Any])] = [
            ("brain_update", ["chunk_id": "old-note", "importance": 9]),
            ("brain_supersede", ["old_chunk_id": "old-note", "new_chunk_id": "new-note", "confirm": true]),
            ("brain_archive", ["chunk_id": "old-note"]),
            ("brain_maintenance_rebuild_trigram", ["batch_size": 10]),
            ("brain_subscribe", ["agent_id": "other", "tags": ["cobalt"]]),
            ("brain_unsubscribe", ["agent_id": "reader", "tags": ["cobalt"]]),
            ("brain_ack", ["agent_id": "reader", "seq": 1]),
        ]
        for (offset, call) in calls.enumerated() {
            try sendMCPRequest(on: fd, request: [
                "jsonrpc": "2.0", "id": 2 + offset, "method": "tools/call",
                "params": ["name": call.0, "arguments": call.1] as [String: Any],
            ])
            let reply = try readMCPMessage(fd: fd)
            let result = try XCTUnwrap(reply["result"] as? [String: Any], call.0)
            XCTAssertEqual(result["isError"] as? Bool, true, call.0)
            let content = try XCTUnwrap(result["content"] as? [[String: Any]])
            XCTAssertTrue((content.first?["text"] as? String)?.contains("Restart BrainBar") == true, call.0)
            XCTAssertFalse(String(describing: reply).contains("private cobalt"), call.0)
            XCTAssertTrue(try oldFiles.map { try Data(contentsOf: $0) } == before, call.0)
        }
    }

    func testCoreProfileRejectsServerHandledToolsUntilExpansion() throws {
        restartServer(profile: "core")
        let fd = try connectClient()
        defer { close(fd) }
        try initializeClient(fd: fd, name: "core-subscription-client")

        let serverHandledTools: [(name: String, arguments: [String: Any])] = [
            ("brain_subscribe", ["agent_id": "core-agent", "tags": ["agent-message"]]),
            ("brain_unsubscribe", ["agent_id": "core-agent", "tags": ["agent-message"]]),
            ("brain_ack", ["agent_id": "core-agent", "seq": 1]),
        ]
        for (offset, tool) in serverHandledTools.enumerated() {
            try sendMCPRequest(on: fd, request: [
                "jsonrpc": "2.0", "id": 2 + offset, "method": "tools/call",
                "params": ["name": tool.name, "arguments": tool.arguments] as [String: Any],
            ])
            let deferred = try readMCPMessage(fd: fd)
            XCTAssertEqual(
                (deferred["error"] as? [String: Any])?["code"] as? Int,
                -32601,
                "\(tool.name) should stay deferred until this client expands its palette"
            )
        }

        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
        ])
        // The result, then notifications/tools/list_changed.
        _ = try readMCPMessages(fd: fd, expectedCount: 2)

        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": ["agent_id": "core-agent", "tags": ["agent-message"]] as [String: Any],
            ],
        ])
        let expanded = try readMCPMessage(fd: fd)
        XCTAssertNil(expanded["error"])
        XCTAssertNotNil(expanded["result"])
    }

    func testRawLineToolsListCompactsForClaudeExtensionLimit() throws {
        let fd = try connectClient()
        defer { close(fd) }

        try sendRawLineJSON(on: fd, object: [
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "claude-extension-test", "version": "1.0"]
            ]
        ])
        _ = try readRawLineJSONData(fd: fd)

        try sendRawLineJSON(on: fd, object: [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ])

        let line = try readRawLineJSONData(fd: fd)
        let response = try JSONSerialization.jsonObject(with: line) as? [String: Any] ?? [:]
        let tools = (response["result"] as? [String: Any])?["tools"] as? [[String: Any]]

        XCTAssertLessThan(
            line.count,
            8192,
            "Claude Desktop's MCPB utility process parses raw extension stdout in 8192-byte chunks"
        )
        XCTAssertEqual(tools?.count, 16)
        for tool in tools ?? [] {
            XCTAssertNil(
                tool["annotations"],
                "\(tool["name"] ?? "unknown") should omit optional annotations over raw newline transport"
            )
        }
    }

    func testWatchBrainBusStreamsStoreEventsOverRawUnixSocket() throws {
        let watchFD = try connectClient()
        defer { close(watchFD) }

        try sendRawLineJSON(on: watchFD, object: [
            "jsonrpc": "2.0",
            "id": 50,
            "method": "watch-brain-bus",
        ])
        _ = try readBrainBusEvent(fd: watchFD, matching: "health_tick")

        let storeResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 51,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Brain bus stream integration",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        XCTAssertNil(storeResponse["error"])

        let event = try readBrainBusEvent(fd: watchFD, matching: "last_chunk_id")
        XCTAssertEqual(event["method"] as? String, "notifications/brain-bus")
        let params = try XCTUnwrap(event["params"] as? [String: Any])
        XCTAssertEqual(params["type"] as? String, "last_chunk_id")
        XCTAssertFalse((params["last_chunk_id"] as? String ?? "").isEmpty)
    }

    // MARK: - MCP tools/call brain_search over socket

    func testMCPBrainSearchOverSocket() throws {
        let fd = try connectClient()
        defer { close(fd) }
        try initializeClient(fd: fd, name: "search-smoke")

        let note = "Kestrel observation at the copper lighthouse"
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": ["name": "brain_store", "arguments": ["content": note]]
        ])
        let stored = try readMCPMessage(fd: fd)
        let receipt = try XCTUnwrap(stored["result"] as? [String: Any])
        XCTAssertEqual(receipt["status"] as? String, "STORED")

        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": ["query": "Kestrel"]]
        ])
        let response = try readMCPMessage(fd: fd)
        XCTAssertNil(response["error"])
        XCTAssertEqual(response["id"] as? Int, 3)
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNotEqual(result["isError"] as? Bool, true)
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        XCTAssertTrue(content.contains { ($0["text"] as? String)?.contains(note) == true })
    }

    func testBrainBackupVacuumIntoOverSocketCreatesRestorableSnapshot() throws {
        restartServer(profile: "core")
        let socketAttributes = try FileManager.default.attributesOfItem(atPath: testSocketPath)
        let socketPermissions = try XCTUnwrap(socketAttributes[.posixPermissions] as? NSNumber)
        XCTAssertEqual(socketPermissions.intValue & 0o777, 0o600, "The local MCP trust boundary must be owner-only")

        let targetPath = brainBarTestTemporaryPath() + "brainbar-backup-\(UUID().uuidString).db"
        let completionMarkerPath = targetPath + ".complete"
        defer { removeBrainBarTestDatabase(targetPath) }
        defer { try? FileManager.default.removeItem(atPath: completionMarkerPath) }

        // Each helper call opens a fresh socket, matching the scheduled Python
        // client and proving that the allowance is independent of session state.
        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 20, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-test", "version": "1.0"]]
        ])

        let toolsResponse = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 21, "method": "tools/list",
        ])
        XCTAssertNil(toolsResponse["error"], "Core tools/list should succeed before checking its inventory")
        let toolsResult = try XCTUnwrap(toolsResponse["result"] as? [String: Any])
        let listedTools = try XCTUnwrap(toolsResult["tools"] as? [[String: Any]])
        XCTAssertFalse(
            listedTools.contains { ($0["name"] as? String) == "brain_backup_vacuum_into" },
            "The backup allowance must not expand the advertised core palette"
        )

        _ = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "vacuum over socket",
                    "tags": ["backup-test"]
                ] as [String: Any]
            ]
        ])

        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": [
                "name": "brain_backup_vacuum_into",
                "arguments": ["target_path": targetPath]
            ]
        ])

        XCTAssertNil(response["error"])
        let result = response["result"] as? [String: Any]
        XCTAssertEqual(result?["isError"] as? Bool, nil)
        XCTAssertTrue(FileManager.default.fileExists(atPath: targetPath))
        XCTAssertTrue(FileManager.default.fileExists(atPath: completionMarkerPath))

        var restored: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(targetPath, &restored, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { sqlite3_close(restored) }
        XCTAssertEqual(try queryString("PRAGMA integrity_check", on: restored), "ok")
        XCTAssertEqual(
            try queryString("SELECT content FROM chunks WHERE content = 'vacuum over socket'", on: restored),
            "vacuum over socket"
        )
    }

    func testBlockedBackupVacuumDoesNotStarveFreshSocketProtocolFlow() throws {
        // Use the production topology: a write connection for VACUUM and an
        // independent read-only connection for normal recall traffic.
        server.stop()
        db.close()
        setenv("BRAINLAYER_MCP_PROFILE", "core", 1)
        let databaseReady = DispatchSemaphore(value: 0)
        let databaseCapture = BrainDatabaseCapture()
        server = BrainBarServer(
            socketPath: testSocketPath,
            dbPath: tempDBPath,
            enableHybridSearchHelper: false
        )
        server.onDatabaseReady = { database in
            databaseCapture.set(database)
            databaseReady.signal()
        }
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")
        XCTAssertEqual(databaseReady.wait(timeout: .now() + 1), .success)
        guard let writeDatabase = databaseCapture.get() else {
            return XCTFail("Server should expose its ready write database")
        }

        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 39, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-liveness-warmup", "version": "1.0"]],
        ])
        Thread.sleep(forTimeInterval: 0.05)

        let subscriberFD = try connectClient()
        try initializeClient(fd: subscriberFD, name: "backup-liveness-subscriber")
        try sendMCPRequest(on: subscriberFD, request: [
            "jsonrpc": "2.0", "id": 44, "method": "tools/call",
            "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
        ])
        // The result, then notifications/tools/list_changed.
        _ = try readMCPMessages(fd: subscriberFD, expectedCount: 2)
        try sendMCPRequest(on: subscriberFD, request: [
            "jsonrpc": "2.0", "id": 45, "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": ["agent_id": "backup-liveness-agent", "tags": ["agent-message"]],
            ],
        ])
        _ = try readMCPMessage(fd: subscriberFD)

        let progressGate = SQLiteProgressGate()
        defer { progressGate.release.signal() }
        sqlite3_progress_handler(
            writeDatabase.dbHandle,
            1,
            blockSQLiteProgress,
            Unmanaged.passUnretained(progressGate).toOpaque()
        )
        defer { sqlite3_progress_handler(writeDatabase.dbHandle, 0, nil, nil) }

        let targetPath = brainBarTestTemporaryPath() + "brainbar-blocked-backup-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(targetPath) }
        defer { try? FileManager.default.removeItem(atPath: targetPath + ".complete") }

        let backupFD = try connectClient()
        defer { close(backupFD) }
        try sendMCPRequest(on: backupFD, request: [
            "jsonrpc": "2.0",
            "id": 40,
            "method": "tools/call",
            "params": [
                "name": "brain_backup_vacuum_into",
                "arguments": ["target_path": targetPath],
            ],
        ])
        XCTAssertEqual(progressGate.entered.wait(timeout: .now() + 1), .success)

        // Subscriber cleanup cannot write on the VACUUM connection and block
        // the request queue while the backup is held.
        close(subscriberFD)
        Thread.sleep(forTimeInterval: 0.05)

        // Deployment health is a held-open, fresh-socket protocol sequence —
        // initialize + tools/list + a real tool call — not a version/plist probe.
        let probeFD = try connectClient()
        defer { close(probeFD) }
        try sendMCPRequest(on: probeFD, request: [
            "jsonrpc": "2.0", "id": 41, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-liveness-probe", "version": "1.0"]],
        ])
        let initialize = try? readMCPMessage(fd: probeFD, timeout: 0.5)
        XCTAssertNotNil(initialize?["result"])
        let heldInfo = (initialize?["result"] as? [String: Any])?["serverInfo"] as? [String: Any]
        XCTAssertEqual(heldInfo?["backupSnapshotInProgress"] as? Bool, true)

        // Both restart paths probe ping on a fresh connection without initializing it first.
        let pingFD = try connectClient()
        defer { close(pingFD) }
        try sendMCPRequest(on: pingFD, request: ["jsonrpc": "2.0", "id": 48, "method": "ping"])
        let ping = try readMCPMessage(fd: pingFD, timeout: 1)
        XCTAssertEqual(ping["id"] as? Int, 48)
        XCTAssertNotNil(ping["result"] as? [String: Any])
        XCTAssertNil(ping["error"])

        // #1413 structured busy contract on the served wire: a second snapshot is
        // rejected before admission with a machine-readable code, never as terminal.
        let busyFD = try connectClient()
        defer { close(busyFD) }
        let busyTarget = brainBarTestTemporaryPath() + "brainbar-busy-backup-\(UUID().uuidString).db"
        try sendMCPRequest(on: busyFD, request: [
            "jsonrpc": "2.0", "id": 46, "method": "tools/call",
            "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": busyTarget]],
        ])
        let busy = try readMCPMessage(fd: busyFD, timeout: 1)
        let busyError = try XCTUnwrap(busy["error"] as? [String: Any])
        XCTAssertEqual(busyError["code"] as? Int, -32000)
        XCTAssertEqual(busyError["message"] as? String, "A BrainBar backup snapshot is already in progress.")
        let busyData = try XCTUnwrap(busyError["data"] as? [String: Any])
        XCTAssertEqual(busyData["brainlayer_error_code"] as? String, "backup_snapshot_busy")
        XCTAssertEqual(busyData["admitted"] as? Bool, false)
        XCTAssertFalse(FileManager.default.fileExists(atPath: busyTarget))

        if initialize != nil {
            try sendMCPRequest(on: probeFD, request: [
                "jsonrpc": "2.0", "id": 42, "method": "tools/list", "params": [:] as [String: Any],
            ])
            let tools = try readMCPMessage(fd: probeFD, timeout: 0.5)
            XCTAssertNotNil((tools["result"] as? [String: Any])?["tools"])

            try sendMCPRequest(on: probeFD, request: [
                "jsonrpc": "2.0", "id": 43, "method": "tools/call",
                "params": ["name": "brain_recall", "arguments": ["mode": "stats"]],
            ])
            let call = try readMCPMessage(fd: probeFD, timeout: 0.5)
            XCTAssertNil(call["error"])
            XCTAssertNotNil(call["result"])
        }

        progressGate.release.signal()
        let backupResponse = try readMCPMessage(fd: backupFD, timeout: 2)
        XCTAssertEqual(backupResponse["id"] as? Int, 40)
        XCTAssertNil(backupResponse["error"])
        XCTAssertNotNil(backupResponse["result"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: targetPath + ".complete"))

        let idleFD = try connectClient()
        defer { close(idleFD) }
        try sendMCPRequest(on: idleFD, request: [
            "jsonrpc": "2.0", "id": 47, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-status-idle", "version": "1.0"]],
        ])
        let idle = try readMCPMessage(fd: idleFD, timeout: 1)
        let idleInfo = (idle["result"] as? [String: Any])?["serverInfo"] as? [String: Any]
        XCTAssertEqual(idleInfo?["backupSnapshotInProgress"] as? Bool, false)
    }

    private func assertStoreWhileQueueLocked(on fd: Int32, queue: URL, duringBackup: Bool = false) throws {
        let path = queue.deletingLastPathComponent().appendingPathComponent(".\(queue.lastPathComponent).lock")
        let lock = open(path.path, O_CREAT | O_RDWR, 0o600)
        guard lock >= 0 else { return XCTFail("cannot open queue lock") }
        defer { close(lock) }
        let deadline = DispatchTime.now() + .seconds(1)
        while flock(lock, LOCK_EX | LOCK_NB) != 0 {
            guard errno == EWOULDBLOCK, DispatchTime.now() < deadline else { return XCTFail("cannot hold queue lock") }
            Thread.sleep(forTimeInterval: 0.002)
        }
        try assertStoreWithBusyQueue(on: fd, duringBackup: duringBackup)
    }

    private func assertStoreWithBusyQueue(on fd: Int32, duringBackup: Bool = false) throws {
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": 76, "method": "tools/call",
            "params": ["name": "brain_store", "arguments": ["content": "blocked store"]],
        ])
        XCTAssertTrue(BrainBarLifecycleWatchdog.socketAnswersPing(path: testSocketPath, timeout: duringBackup ? 4 : 1))
        let response = try readMCPMessage(fd: fd, timeout: duringBackup ? 4 : 1)
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        if !duringBackup {
            XCTAssertEqual(result["status"] as? String, "STORED")
            XCTAssertNotNil(result["chunk_id"])
            return
        }
        // The backup forbids SQLite writes and this test never releases the append lock.
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertNil(result["status"])
        XCTAssertNil(result["chunk_id"])
        let text = (result["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(text.contains("ERROR") && text.contains("Retry"), text)
    }

    private func withWaitingAppend(
        ping: Bool = false, seed: Bool = false, takeover: ClientLifecycleCapture? = nil,
        closeAfterAdmission: Bool = false, beforeSync: (() throws -> Void)? = nil,
        check: (Int32, URL, Int32, DispatchSemaphore) throws -> Void
    ) throws {
        try withServerOpeningItsOwnStore { queue in
            if let takeover {
                // Put the readiness probe behind us before numbering accepted clients.
                _ = try sendMCPRequest(["jsonrpc": "2.0", "id": 79, "method": "ping"])
                server.onClientAccepted = { takeover.recordAccepted($0) }
            }
            let fd = try (takeover == nil ? connectClient() : subscribe(agent: "waiting-writer", tags: ["waiting"]))
            var closed = false
            defer { if !closed { close(fd) } }
            // Only now is the probe's own close over; earlier it could count as this client's.
            if let takeover { server.onClientDescriptorClosed = { takeover.recordClosed($0) } }
            if takeover == nil { try initializeClient(fd: fd, name: "waiting-writer") }
            let lock = open(queue.deletingLastPathComponent().appendingPathComponent(".pending-stores.jsonl.lock").path,
                            O_CREAT | O_RDWR, 0o600)
            guard lock >= 0 else { return XCTFail("Cannot open queue lock") }
            defer { close(lock) }
            // Finish the startup scan first, then keep replay from racing the file assertions.
            let paused = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            server.enqueueStoreDrainForTesting {
                paused.signal()
                _ = release.wait(timeout: .now() + 6)
            }
            defer { release.signal() }
            guard paused.wait(timeout: .now() + 2) == .success else { return XCTFail("Drain did not pause") }
            if seed {
                // Seed without a scheduled drain racing the shutdown assertions.
                try db.queuePendingStore(content: "already acknowledged", tags: [], importance: 5, source: "mcp")
            }
            guard flock(lock, LOCK_EX | LOCK_NB) == 0 else { return XCTFail("Cannot hold queue lock") }
            if let beforeSync {
                db.pendingStoreSyncForTesting = { descriptor in
                    try beforeSync()
                    try BrainDatabase.syncPendingStoreDescriptor(descriptor)
                }
            }
            let admitted = DispatchSemaphore(value: 0)
            db.observeStorePolicyForTesting = { _, _ in admitted.signal() }
            db.failNextStoreWithBusyForTesting = true
            var batch = try MCPFraming.encode([
                "jsonrpc": "2.0", "id": 81, "method": "tools/call",
                "params": ["name": "brain_store", "arguments": ["content": "waiting for disk"]],
            ])
            if ping { batch.append(try MCPFraming.encode(["jsonrpc": "2.0", "id": 82, "method": "ping"])) }
            XCTAssertEqual(batch.withUnsafeBytes { write(fd, $0.baseAddress, batch.count) }, batch.count)
            guard admitted.wait(timeout: .now() + 2) == .success else { return XCTFail("No store attempt") }
            if closeAfterAdmission {
                closed = true
                XCTAssertEqual(close(fd), 0)
            }
            try check(fd, queue, lock, release)
        }
    }

    func testWaitingAppendLetsOtherClientsPingAndSearch() throws {
        try withWaitingAppend(ping: true) { fd, queue, lock, _ in
            let unlockAt = DispatchTime.now() + 1
            let reader = try connectClient()
            defer { close(reader) }
            try sendMCPRequest(on: reader, request: ["jsonrpc": "2.0", "id": 83, "method": "ping"])
            try sendMCPRequest(on: reader, request: [
                "jsonrpc": "2.0", "id": 84, "method": "tools/call",
                "params": ["name": "brain_search", "arguments": ["query": "Kestrel"]],
            ])
            let probeReplies = try readMCPMessages(fd: reader, expectedCount: 2, timeout: 0.75)
            XCTAssertEqual(probeReplies.compactMap { $0["id"] as? Int }, [83, 84])
            for reply in probeReplies {
                let result = try XCTUnwrap(reply["result"] as? [String: Any])
                XCTAssertNotEqual(result["isError"] as? Bool, true)
            }
            _ = DispatchSemaphore(value: 0).wait(timeout: unlockAt)
            var byte: UInt8 = 0
            XCTAssertEqual(recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT), -1, "Premature receipt or ping")
            XCTAssertEqual(flock(lock, LOCK_UN), 0)
            let replies = try readMCPMessages(fd: fd, expectedCount: 2, timeout: 2)
            XCTAssertEqual(replies.compactMap { $0["id"] as? Int }, [81, 82])
            let receipt = try XCTUnwrap(replies.first?["result"] as? [String: Any])
            XCTAssertEqual(receipt["status"] as? String, "DEFERRED")
            let lines = try Data(contentsOf: queue).split(separator: 0x0A)
            XCTAssertEqual(lines.count, 1)
            let item = try JSONDecoder().decode(BrainDatabase.PendingStoreItem.self, from: XCTUnwrap(lines.first))
            XCTAssertEqual(item.content, "waiting for disk")
            XCTAssertEqual(item.queueID, try XCTUnwrap(receipt["queue_id"] as? String))
            XCTAssertEqual(item.chunkID, try XCTUnwrap(receipt["chunk_id"] as? String))
        }
    }

    private func assertDeferredThenEOF(_ fd: Int32) throws {
        let reply = try readMCPMessage(fd: fd, timeout: 2)
        XCTAssertEqual(reply["id"] as? Int, 81)
        XCTAssertEqual((reply["result"] as? [String: Any])?["status"] as? String, "DEFERRED")
        try assertEndOfStream(fd)
    }

    private func assertEndOfStream(_ fd: Int32) throws {
        XCTAssertTrue(unreadMCPBytes[fd]?.isEmpty ?? true, "Unexpected buffered frame")
        var event = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        XCTAssertEqual(poll(&event, 1, 2000), 1)
        var byte: UInt8 = 0
        XCTAssertEqual(read(fd, &byte, 1), 0, "Expected EOF immediately after the last reply")
    }

    private func queuedNotes(_ queue: URL) throws -> [String] {
        try Data(contentsOf: queue).split(separator: 0x0A).map {
            try JSONDecoder().decode(BrainDatabase.PendingStoreItem.self, from: $0).content
        }
    }

    func testWaitingAppendSurvivesStopOnce() throws {
        try withWaitingAppend(ping: true, seed: true) { fd, queue, lock, release in
            let stopping = DispatchSemaphore(value: 0)
            let stopped = DispatchSemaphore(value: 0)
            let running = try XCTUnwrap(server)
            running.onFixtureDrainStartedForTesting = { stopping.signal() }
            DispatchQueue.global().async {
                XCTAssertEqual(running.stopAndDrainForTesting(), .finished)
                stopped.signal()
            }
            XCTAssertEqual(stopping.wait(timeout: .now() + 0.5), .success)
            release.signal()
            XCTAssertEqual(stopped.wait(timeout: .now() + 0.05), .timedOut)
            XCTAssertEqual(flock(lock, LOCK_UN), 0)
            XCTAssertEqual(stopped.wait(timeout: .now() + 3), .success)
            try assertDeferredThenEOF(fd)
            XCTAssertEqual(try queuedNotes(queue), ["already acknowledged", "waiting for disk"])
        }
    }

    func testReplayLimitStopSendsReceiptAndLeavesBothNotesForRestart() throws {
        try withServerOpeningItsOwnStore { queue in
            let fd = try connectClient()
            defer { close(fd) }
            try initializeClient(fd: fd, name: "restart-writer")
            let startup = DispatchSemaphore(value: 0)
            server.enqueueStoreDrainForTesting { startup.signal() }
            XCTAssertEqual(startup.wait(timeout: .now() + 5), .success)
            try db.queuePendingStore(content: "older note", tags: [], importance: 5, source: "mcp")

            // Stop after the request has seen the backlog, while its own append is syncing.
            let syncing = DispatchSemaphore(value: 0)
            let release = DispatchGroup()
            release.enter()
            db.pendingStoreSyncForTesting = { descriptor in
                syncing.signal()
                XCTAssertEqual(release.wait(timeout: .now() + 10), .success)
                try BrainDatabase.syncPendingStoreDescriptor(descriptor)
            }
            db.failNextStoreWithBusyForTesting = true
            try sendMCPRequest(on: fd, request: [
                "jsonrpc": "2.0", "id": 81, "method": "tools/call",
                "params": ["name": "brain_store", "arguments": ["content": "new note"]],
            ])
            XCTAssertEqual(syncing.wait(timeout: .now() + 5), .success)
            let running = try XCTUnwrap(server)
            let stopping = DispatchSemaphore(value: 0)
            let stopped = DispatchSemaphore(value: 0)
            running.onFixtureDrainStartedForTesting = { stopping.signal() }
            DispatchQueue.global().async {
                XCTAssertEqual(running.stopAndDrainForTesting(), .finished)
                stopped.signal()
            }
            XCTAssertEqual(stopping.wait(timeout: .now() + 5), .success)
            release.leave()
            try assertDeferredThenEOF(fd)
            XCTAssertEqual(stopped.wait(timeout: .now() + 5), .success)
            XCTAssertEqual(try queuedNotes(queue), ["older note", "new note"])

            let reopened = BrainDatabase(path: tempDBPath)
            defer { reopened.close() }
            let replayed = DispatchSemaphore(value: 0)
            let router = MCPRouter(onPendingStoresFlushed: { items in
                XCTAssertEqual(items.count, 2)
                replayed.signal()
            })
            defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
            router.setDatabase(reopened)
            XCTAssertEqual(replayed.wait(timeout: .now() + 5), .success)
            XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
            XCTAssertEqual(try queryString(
                "SELECT group_concat(content, '|') FROM (SELECT content FROM chunks ORDER BY rowid)",
                on: reopened.dbHandle
            ), "older note|new note")
        }
    }

    func testWaitingAppendProductionStopAnswersBeforeEOF() throws {
        try withWaitingAppend { fd, queue, lock, release in
            let running = try XCTUnwrap(server)
            let stopped = DispatchSemaphore(value: 0)
            let started = DispatchSemaphore(value: 0)
            DispatchQueue.global().async {
                started.signal()
                running.stop()
                stopped.signal()
            }
            XCTAssertEqual(started.wait(timeout: .now() + 1), .success)
            release.signal()
            XCTAssertEqual(stopped.wait(timeout: .now() + 0.2), .timedOut)
            XCTAssertEqual(flock(lock, LOCK_UN), 0)
            XCTAssertEqual(stopped.wait(timeout: .now() + 3), .success)
            try assertDeferredThenEOF(fd)
            XCTAssertEqual(try queuedNotes(queue), ["waiting for disk"])
        }
    }

    func testWaitingAppendHalfCloseStillAnswers() throws {
        try withWaitingAppend { fd, queue, lock, _ in
            XCTAssertEqual(shutdown(fd, SHUT_WR), 0)
            XCTAssertEqual(flock(lock, LOCK_UN), 0)
            try assertDeferredThenEOF(fd)
            XCTAssertEqual(try queuedNotes(queue), ["waiting for disk"])
        }
    }

    /// Observe only the held append, after any other client's store has returned.
    /// record posts synchronously once per call, even when disk writes coalesce.
    private func assertOneLateStore(failed: Bool, complete: () throws -> Void) throws {
        let recorded = DispatchSemaphore(value: 0)
        let logged = DispatchSemaphore(value: 0)
        server.onDisconnectedStoreLogForTesting = { message in
            XCTAssertEqual(message, "brain_store append failed after client disconnected")
            logged.signal()
        }
        let observer = NotificationCenter.default.addObserver(
            forName: BrainBarOperationReceipts.changed, object: nil, queue: nil
        ) { _ in recorded.signal() }
        defer { NotificationCenter.default.removeObserver(observer) }
        try complete() // Joins the server after releasing the append.
        guard recorded.wait(timeout: .now()) == .success else { return XCTFail("Missing late store receipt") }
        XCTAssertEqual(recorded.wait(timeout: .now()), .timedOut, "Duplicate late store receipt")
        if failed { XCTAssertEqual(logged.wait(timeout: .now()), .success) }
        XCTAssertEqual(logged.wait(timeout: .now()), .timedOut, "Unexpected late store log")

        // Read the same sidecar as the panel. A queued save has no new-row count.
        let ui = BrainBarOperationReceipts(url: BrainBarOperationReceipts.fileURL(dbPath: tempDBPath))
        let updated = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in
            ui.reload()
            return ui.ingest?.failed == failed && ui.ingest?.count == nil
        }, object: nil)
        wait(for: [updated], timeout: 3)
    }

    func testWaitingAppendRecordsAfterFailedPushDisconnect() throws {
        let lifecycle = ClientLifecycleCapture()
        try withWaitingAppend(ping: true, takeover: lifecycle, closeAfterAdmission: true) { _, _, lock, release in
            let original = try XCTUnwrap(lifecycle.waitForAccepted(at: 0))
            // EOF alone cannot wake a suspended reader. A push discovers the lost peer.
            let publisher = try connectClient()
            defer { close(publisher) }
            try initializeClient(fd: publisher, name: "publisher")
            let result = try store(on: publisher, id: 83, content: "push while saving", tags: ["waiting"])
            XCTAssertEqual(result["status"] as? String, "STORED")
            XCTAssertTrue(lifecycle.waitForClosed(original, timeout: 1))
            let replayed = DispatchSemaphore(value: 0)
            server.beforeBackgroundPushForTesting = { replayed.signal() }
            try assertOneLateStore(failed: false) {
                XCTAssertEqual(flock(lock, LOCK_UN), 0)
                release.signal()
                XCTAssertEqual(replayed.wait(timeout: .now() + 3), .success)
                server.stop()
            }
            try assertEndOfStream(publisher)
        }
    }

    func testWaitingAppendRecordsFailureAfterTakeoverDuringStop() throws {
        let lifecycle = ClientLifecycleCapture()
        try withWaitingAppend(ping: true, takeover: lifecycle, beforeSync: {
            throw NSError(domain: "waiting for disk", code: 1)
        }) { fd, _, lock, release in
            let original = try XCTUnwrap(lifecycle.waitForAccepted(at: 0))
            let owner = try subscribe(agent: "waiting-writer", tags: ["waiting"])
            defer { close(owner) }
            XCTAssertTrue(lifecycle.waitForClosed(original, timeout: 1))
            try assertEndOfStream(fd)
            // Release from inside stop so only its synchronous join can take the result.
            server.onFixtureDrainStartedForTesting = {
                XCTAssertEqual(flock(lock, LOCK_UN), 0)
                release.signal()
            }
            try assertOneLateStore(failed: true) {
                XCTAssertEqual(server.stopAndDrainForTesting(), .finished)
                server.onFixtureDrainStartedForTesting = nil
            }
            try assertEndOfStream(owner)
        }
    }

    func testWaitingAppendClosedClientCannotAnswerOnReusedDescriptor() throws {
        var attempts = [String]()
        for _ in 1...3 {
            let lifecycle = ClientLifecycleCapture()
            let syncing = DispatchSemaphore(value: 0)
            let resume = DispatchSemaphore(value: 0)
            var reused = false
            try withWaitingAppend(takeover: lifecycle, beforeSync: {
                syncing.signal()
                guard resume.wait(timeout: .now() + 5) == .success else {
                    XCTFail("Replacement did not release the queued write")
                    throw CocoaError(.fileWriteUnknown)
                }
                resume.signal() // The same hook also syncs the directory.
            }) { fd, queue, lock, release in
                defer { resume.signal() }
                let original = try XCTUnwrap(lifecycle.waitForAccepted(at: 0))
                // Admission precedes open(lock) and open(queue). Keep the old socket
                // alive through both opens, then hold the receipt until after accept.
                XCTAssertEqual(flock(lock, LOCK_UN), 0)
                guard syncing.wait(timeout: .now() + 2) == .success else {
                    return XCTFail("Append did not reach file sync")
                }
                let replacement = socket(AF_UNIX, SOCK_STREAM, 0)
                guard replacement >= 0 else { return XCTFail("Cannot reserve replacement") }
                defer { close(replacement) }
                XCTAssertEqual(shutdown(fd, SHUT_RDWR), 0)
                // Takeover disconnects the suspended reader. Reserve lower holes
                // before connect so accept is the next allocation at the target.
                let owner = try subscribe(agent: "waiting-writer", tags: ["waiting"])
                defer { close(owner) }
                guard lifecycle.waitForClosed(original, timeout: 1) else { return XCTFail("No disconnect") }
                var fillers = [Int32]()
                defer { fillers.forEach { close($0) } }
                while true {
                    let hole = socket(AF_UNIX, SOCK_STREAM, 0)
                    guard hole >= 0 else { return XCTFail("Cannot reserve descriptor") }
                    if hole >= original {
                        close(hole)
                        break
                    }
                    fillers.append(hole)
                }
                try connectReservedClient(replacement)
                let accepted = try XCTUnwrap(lifecycle.waitForAccepted(at: 2, timeout: 1))
                attempts.append("\(original) -> \(accepted)")
                reused = accepted == original
                try sendMCPRequest(on: replacement, request: ["jsonrpc": "2.0", "id": 91, "method": "ping"])
                XCTAssertEqual(try readMCPMessage(fd: replacement)["id"] as? Int, 91)
                try assertOneLateStore(failed: false) {
                    resume.signal()
                    release.signal()
                    server.stop()
                }
                try assertEndOfStream(replacement)
                XCTAssertEqual(try queuedNotes(queue), ["waiting for disk"])
            }
            // Other threads share the descriptor table. Only a missed allocation
            // gets another fresh fixture. Any failed assertion still fails the test.
            if reused { return }
        }
        XCTFail("No replacement reused the waiting client's server descriptor in three attempts: \(attempts)")
    }

    func testWaitingAppendBackupStartsBeforeUnlockThenReplays() throws {
        try withWaitingAppend { fd, _, lock, release in
            let gate = SQLiteProgressGate()
            sqlite3_progress_handler(db.dbHandle, 1, blockSQLiteProgress, Unmanaged.passUnretained(gate).toOpaque())
            defer {
                gate.release.signal()
                sqlite3_progress_handler(db.dbHandle, 0, nil, nil)
            }
            let target = brainBarTestTemporaryPath() + "waiting-backup-\(UUID().uuidString).db"
            defer { removeBrainBarTestDatabase(target) }
            defer { try? FileManager.default.removeItem(atPath: target + ".complete") }
            let backup = try connectClient()
            defer { close(backup) }
            release.signal()
            try sendMCPRequest(on: backup, request: [
                "jsonrpc": "2.0", "id": 92, "method": "tools/call",
                "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": target]],
            ])
            guard gate.entered.wait(timeout: .now() + 1) == .success else { return XCTFail("Backup did not start") }
            XCTAssertEqual(flock(lock, LOCK_UN), 0)
            let receipt = try readMCPMessage(fd: fd, timeout: 1)
            let result = try XCTUnwrap(receipt["result"] as? [String: Any])
            XCTAssertEqual(result["status"] as? String, "DEFERRED")
            let chunk = try XCTUnwrap(result["chunk_id"] as? String)
            XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 1)
            gate.release.signal()
            let response = try readMCPMessage(fd: backup, timeout: 3)
            XCTAssertNil(response["error"])
            XCTAssertTrue(FileManager.default.fileExists(atPath: target + ".complete"))
            let deadline = Date().addingTimeInterval(5)
            while db.pendingStoreQueueSnapshot().depth != 0 && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 0)
            XCTAssertEqual(try db.getChunk(id: chunk)?["content"] as? String, "waiting for disk")
        }
    }

    func testBrainStoreBoundsLocalQueueLockBehindAnotherAppend() throws {
        try withServerOpeningItsOwnStore { _ in
            let fd = try connectClient()
            defer { close(fd) }
            try initializeClient(fd: fd, name: "local-lock-test")
            let database = try XCTUnwrap(db)
            let entered = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            let finished = DispatchSemaphore(value: 0)
            database.pendingStoreSyncForTesting = { descriptor in
                entered.signal()
                XCTAssertEqual(release.wait(timeout: .now() + 5), .success)
                try BrainDatabase.syncPendingStoreDescriptor(descriptor)
            }
            DispatchQueue.global().async {
                defer { finished.signal() }
                do {
                    try database.queuePendingStore(content: "other writer", tags: [], importance: 5, source: "mcp")
                } catch { XCTFail("Queue fixture failed: \(error)") }
            }
            defer {
                release.signal()
                release.signal() // file and directory sync
                XCTAssertEqual(finished.wait(timeout: .now() + 5), .success)
                database.pendingStoreSyncForTesting = nil
            }
            XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
            try assertStoreWithBusyQueue(on: fd)
        }
    }

    func testBrainStoreQueueLockDoesNotBlockSocketOrLoseCommittedReceipt() throws {
        try withServerOpeningItsOwnStore { queue in
            let fd = try connectClient()
            defer { close(fd) }
            try initializeClient(fd: fd, name: "lock-test")
            try assertStoreWhileQueueLocked(on: fd, queue: queue)
            XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
            XCTAssertEqual(try queryString("SELECT COUNT(*) FROM chunks", on: db.dbHandle), "1")
        }
    }

    func testCommittedStoreHandsOffContendedDrain() throws {
        try withServerOpeningItsOwnStore { queue in
            let fd = try connectClient()
            defer { close(fd) }
            try initializeClient(fd: fd, name: "post-commit-lock-test")
            // Take the lock after the preflight, before the post-commit drain.
            let subscriber = try subscribe(agent: "after-commit", tags: ["waiting"])
            defer { close(subscriber) }
            let lock = open(queue.deletingLastPathComponent().appendingPathComponent(".pending-stores.jsonl.lock").path,
                            O_CREAT | O_RDWR, 0o600)
            defer { close(lock) }
            let pending = Data(#"{"content":"still waiting","tags":["waiting"],"importance":5,"source":"mcp"}"#.utf8)
            db.onStoreTransactionForTesting = {
                let deadline = DispatchTime.now() + .seconds(1)
                while flock(lock, LOCK_EX | LOCK_NB) != 0 {
                    guard errno == EWOULDBLOCK, DispatchTime.now() < deadline else { return XCTFail("cannot hold queue lock") }
                    Thread.sleep(forTimeInterval: 0.002)
                }
                do { try pending.write(to: queue) } catch { XCTFail("Cannot seed pending line: \(error)") }
            }
            defer { db.onStoreTransactionForTesting = nil }
            let receipt = try store(on: fd, id: 77, content: "committed", tags: [])
            XCTAssertEqual(receipt["status"] as? String, "STORED")
            XCTAssertEqual(try queryString("SELECT COUNT(*) FROM chunks WHERE content='committed'", on: db.dbHandle), "1")
            db.onStoreTransactionForTesting = nil
            XCTAssertEqual(flock(lock, LOCK_UN), 0)
            try assertNextNotification(on: subscriber, content: "still waiting", tags: ["waiting"])
        }
    }

    func testBrainStoreDuringBackupIsDurablyDeferredAndDrainsAfterSnapshot() throws {
        server.stop()
        db.close()
        let databaseReady = DispatchSemaphore(value: 0)
        let databaseCapture = BrainDatabaseCapture()
        server = BrainBarServer(
            socketPath: testSocketPath,
            dbPath: tempDBPath,
            enableHybridSearchHelper: false
        )
        server.onDatabaseReady = { database in
            databaseCapture.set(database)
            databaseReady.signal()
        }
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath))
        XCTAssertEqual(databaseReady.wait(timeout: .now() + 1), .success)
        let writeDatabase = try XCTUnwrap(databaseCapture.get())
        let subscriberFD = try connectClient()
        defer { close(subscriberFD) }
        try initializeClient(fd: subscriberFD, name: "snapshot-store-subscriber")
        try sendMCPRequest(on: subscriberFD, request: [
            "jsonrpc": "2.0", "id": 79, "method": "tools/call",
            "params": ["name": "brain_subscribe", "arguments": [
                "agent_id": "snapshot-store-subscriber", "tags": ["snapshot-notify"]
            ]],
        ])
        let subscription = try readMCPMessage(fd: subscriberFD, timeout: 2)
        XCTAssertNil(subscription["error"])
        let secondFD = try subscribe(agent: "second-recipient", tags: ["second"])
        defer { close(secondFD) }
        let progressGate = SQLiteProgressGate()
        sqlite3_progress_handler(
            writeDatabase.dbHandle, 1, blockSQLiteProgress,
            Unmanaged.passUnretained(progressGate).toOpaque()
        )
        defer {
            progressGate.release.signal()
            sqlite3_progress_handler(writeDatabase.dbHandle, 0, nil, nil)
        }

        let targetPath = brainBarTestTemporaryPath() + "brainbar-store-snapshot-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(targetPath) }
        defer { try? FileManager.default.removeItem(atPath: targetPath + ".complete") }
        let backupFD = try connectClient()
        defer { close(backupFD) }
        try initializeClient(fd: backupFD, name: "snapshot-store-backup")
        try sendMCPRequest(on: backupFD, request: [
            "jsonrpc": "2.0", "id": 80, "method": "tools/call",
            "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": targetPath]],
        ])
        XCTAssertEqual(progressGate.entered.wait(timeout: .now() + 1), .success)

        let storeFD = try connectClient()
        defer { close(storeFD) }
        try initializeClient(fd: storeFD, name: "snapshot-store-client")
        try assertStoreWhileQueueLocked(on: storeFD, queue: writeDatabase.pendingStoreQueuePathForReceipt(), duringBackup: true)
        let content = "store during snapshot \(UUID().uuidString)"
        let storeRequest: [String: Any] = [
            "jsonrpc": "2.0", "id": 81, "method": "tools/call",
            "params": ["name": "brain_store", "arguments": [
                "content": content, "project": "snapshot-test", "tags": ["snapshot-notify"]
            ]],
        ]
        try sendMCPRequest(on: storeFD, request: storeRequest)
        let deferred = try readMCPMessage(fd: storeFD, timeout: 2)
        XCTAssertNil(deferred["error"])
        let receipt = try XCTUnwrap(deferred["result"] as? [String: Any])
        XCTAssertEqual(receipt["status"] as? String, "DEFERRED")
        let chunkID = try XCTUnwrap(receipt["chunk_id"] as? String)
        XCTAssertFalse(chunkID.isEmpty)
        let text = ((receipt["content"] as? [[String: Any]])?.first)?["text"] as? String ?? ""
        XCTAssertTrue(text.contains("STORED (deferred)"), text)
        XCTAssertTrue(text.contains("backup finishes"), text)
        let deferredMetadata = try XCTUnwrap(receipt["deferred"] as? [String: Any])
        XCTAssertEqual(deferredMetadata["reason"] as? String, "BACKUP_SNAPSHOT")
        let queuePath = try XCTUnwrap(deferredMetadata["queue_path"] as? String)
        defer { try? FileManager.default.removeItem(atPath: queuePath) }
        XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath))
        XCTAssertEqual(writeDatabase.pendingStoreQueueSnapshot().depth, 1)

        // A retry while VACUUM is still held must share the durable receipt.
        try sendMCPRequest(on: storeFD, request: storeRequest)
        let retriedDuringBackup = try readMCPMessage(fd: storeFD, timeout: 2)
        let retryDuringResult = try XCTUnwrap(retriedDuringBackup["result"] as? [String: Any])
        XCTAssertEqual(retryDuringResult["status"] as? String, "DEFERRED")
        XCTAssertEqual(retryDuringResult["chunk_id"] as? String, chunkID)
        XCTAssertEqual(retryDuringResult["queue_id"] as? String, receipt["queue_id"] as? String)
        XCTAssertEqual(writeDatabase.pendingStoreQueueSnapshot().depth, 1)

        func sendToSecond(_ tags: [String]) throws -> [String: Any] {
            try sendMCPRequest(on: storeFD, request: [
                "jsonrpc": "2.0", "id": 83, "method": "tools/call",
                "params": ["name": "brain_store", "arguments": [
                    "content": content, "project": "snapshot-test", "tags": tags
                ] as [String: Any]],
            ])
            return try XCTUnwrap(try readMCPMessage(fd: storeFD, timeout: 2)["result"] as? [String: Any])
        }
        let second = try sendToSecond(["second", madeUpToken])
        let reordered = try sendToSecond(["[REDACTED:github]", "second"])
        XCTAssertEqual(second["status"] as? String, "DEFERRED")
        XCTAssertNotEqual(second["queue_id"] as? String, receipt["queue_id"] as? String)
        XCTAssertEqual(second["queue_id"] as? String, reordered["queue_id"] as? String)
        XCTAssertEqual(writeDatabase.pendingStoreQueueSnapshot().depth, 2)

        progressGate.release.signal()
        let backupResponse = try readMCPMessage(fd: backupFD, timeout: 2)
        XCTAssertNil(backupResponse["error"])
        let deadline = Date().addingTimeInterval(5)
        while writeDatabase.pendingStoreQueueSnapshot().depth != 0 && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        XCTAssertEqual(writeDatabase.pendingStoreQueueSnapshot().depth, 0)
        let secondPush = try readMCPMessage(fd: secondFD, timeout: 2)
        let params = try XCTUnwrap(secondPush["params"] as? [String: Any])
        XCTAssertEqual(params["content"] as? String, content)
        XCTAssertEqual((params["meta"] as? [String: Any])?["tags"] as? String, "second,[REDACTED:github]")
        let secondID = try XCTUnwrap(second["chunk_id"] as? String)
        XCTAssertEqual(try writeDatabase.getChunk(id: secondID)?["id"] as? String, chunkID)
        var notificationBytes = Data()
        var notificationBuffer = [UInt8](repeating: 0, count: 65_536)
        let notificationDeadline = Date().addingTimeInterval(1)
        while Date() < notificationDeadline {
            let count = read(subscriberFD, &notificationBuffer, notificationBuffer.count)
            if count > 0 {
                notificationBytes.append(contentsOf: notificationBuffer[0..<count])
            }
            Thread.sleep(forTimeInterval: 0.02)
        }
        let notifications = String(decoding: notificationBytes, as: UTF8.self)
        XCTAssertEqual(notifications.components(separatedBy: "\"method\":\"notifications").count - 1, 1, notifications)
        XCTAssertTrue(notifications.contains(chunkID), notifications)

        try sendMCPRequest(on: storeFD, request: [
            "jsonrpc": "2.0", "id": 82, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": ["query": content]],
        ])
        let search = try readMCPMessage(fd: storeFD, timeout: 2)
        XCTAssertNil(search["error"])
        let searchText = (((search["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first)?["text"] as? String ?? ""
        XCTAssertTrue(searchText.contains(content), searchText)

        // A client that retries despite the receipt still resolves to one row.
        try sendMCPRequest(on: storeFD, request: storeRequest)
        let retry = try readMCPMessage(fd: storeFD, timeout: 2)
        XCTAssertNil(retry["error"])
        let retryResult = try XCTUnwrap(retry["result"] as? [String: Any])
        XCTAssertEqual(retryResult["chunk_id"] as? String, chunkID)
        XCTAssertEqual(try queryString("SELECT COUNT(*) FROM chunks WHERE content = '\(content)'", on: writeDatabase.dbHandle), "1")
    }

    func testPendingDrainDoesNotBlockStoreOrInitializeDuringBackup() throws {
        server.stop()
        db.close()
        let pendingPath = brainBarTestTemporaryPath() + "brainbar-backup-liveness-\(UUID().uuidString).jsonl"
        let previousPendingPath = ProcessInfo.processInfo.environment["BRAINBAR_PENDING_STORES_PATH"]
        setenv("BRAINBAR_PENDING_STORES_PATH", pendingPath, 1)
        defer {
            if let previousPendingPath {
                setenv("BRAINBAR_PENDING_STORES_PATH", previousPendingPath, 1)
            } else {
                unsetenv("BRAINBAR_PENDING_STORES_PATH")
            }
            try? FileManager.default.removeItem(atPath: pendingPath)
        }
        let databaseReady = DispatchSemaphore(value: 0)
        let databaseCapture = BrainDatabaseCapture()
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, enableHybridSearchHelper: false)
        server.onDatabaseReady = { database in
            databaseCapture.set(database)
            databaseReady.signal()
        }
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath))
        XCTAssertEqual(databaseReady.wait(timeout: .now() + 1), .success)
        let writeDatabase = try XCTUnwrap(databaseCapture.get())
        let storeFD = try connectClient()
        defer { close(storeFD) }
        try initializeClient(fd: storeFD, name: "backup-drain-store")
        writeDatabase.failNextStoreWithBusyForTesting = true
        try sendMCPRequest(on: storeFD, request: [
            "jsonrpc": "2.0", "id": 90, "method": "tools/call",
            "params": ["name": "brain_store", "arguments": ["content": "busy before backup \(UUID().uuidString)"]],
        ])
        let busy = try readMCPMessage(fd: storeFD, timeout: 2)
        XCTAssertEqual((busy["result"] as? [String: Any])?["status"] as? String, "DEFERRED")

        let progressGate = SQLiteProgressGate()
        sqlite3_progress_handler(
            writeDatabase.dbHandle, 1, blockSQLiteProgress,
            Unmanaged.passUnretained(progressGate).toOpaque()
        )
        defer {
            progressGate.release.signal()
            sqlite3_progress_handler(writeDatabase.dbHandle, 0, nil, nil)
        }
        let targetPath = brainBarTestTemporaryPath() + "brainbar-drain-liveness-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(targetPath) }
        defer { try? FileManager.default.removeItem(atPath: targetPath + ".complete") }
        let backupFD = try connectClient()
        defer { close(backupFD) }
        try sendMCPRequest(on: backupFD, request: [
            "jsonrpc": "2.0", "id": 91, "method": "tools/call",
            "params": ["name": "brain_backup_vacuum_into", "arguments": ["target_path": targetPath]],
        ])
        XCTAssertEqual(progressGate.entered.wait(timeout: .now() + 1), .success)
        Thread.sleep(forTimeInterval: 0.6) // Allow the pending drain tick to fire.

        try sendMCPRequest(on: storeFD, request: [
            "jsonrpc": "2.0", "id": 92, "method": "tools/call",
            "params": ["name": "brain_store", "arguments": ["content": "during blocked drain \(UUID().uuidString)"]],
        ])
        let during = try? readMCPMessage(fd: storeFD, timeout: 0.5)
        XCTAssertEqual((during?["result"] as? [String: Any])?["status"] as? String, "DEFERRED")
        let probeFD = try connectClient()
        defer { close(probeFD) }
        try sendMCPRequest(on: probeFD, request: [
            "jsonrpc": "2.0", "id": 93, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-drain-liveness", "version": "1.0"]],
        ])
        let initialize = try? readMCPMessage(fd: probeFD, timeout: 0.5)
        XCTAssertNotNil(initialize?["result"])
        progressGate.release.signal()
        _ = try? readMCPMessage(fd: backupFD, timeout: 3)
    }

    func testDisconnectedBackupResponseDoesNotLeakToReusedServerDescriptor() throws {
        // Use the production topology so VACUUM and normal protocol traffic use
        // separate write/read SQLite connections.
        server.stop()
        db.close()
        setenv("BRAINLAYER_MCP_PROFILE", "core", 1)
        let databaseReady = DispatchSemaphore(value: 0)
        let databaseCapture = BrainDatabaseCapture()
        server = BrainBarServer(
            socketPath: testSocketPath,
            dbPath: tempDBPath,
            enableHybridSearchHelper: false
        )
        let reusedDescriptorDrop = DispatchSemaphore(value: 0)
        let clientLifecycle = ClientLifecycleCapture()
        server.onDatabaseReady = { database in
            databaseCapture.set(database)
            databaseReady.signal()
        }
        server.onDeferredBackupResponseDropped = { descriptorWasReused in
            if descriptorWasReused {
                reusedDescriptorDrop.signal()
            }
        }
        server.onClientAccepted = { clientLifecycle.recordAccepted($0) }
        server.onClientDescriptorClosed = { clientLifecycle.recordClosed($0) }
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")
        XCTAssertEqual(databaseReady.wait(timeout: .now() + 1), .success)
        guard let writeDatabase = databaseCapture.get() else {
            return XCTFail("Server should expose its ready write database")
        }
        guard let readinessProbeServerFD = clientLifecycle.waitForAccepted(at: 0) else {
            return XCTFail("Server should observe the readiness probe connection")
        }
        XCTAssertTrue(
            clientLifecycle.waitForClosed(readinessProbeServerFD),
            "Readiness probe must be fully disconnected before descriptor allocation starts"
        )

        // Hold one known-low descriptor to release for the replacement client's
        // socket(). Other holes are filled explicitly after the backup server
        // descriptor closes, so concurrent fd churn cannot invalidate a fixed
        // spare-count assumption.
        let replacementClientHoleFD = socket(AF_UNIX, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(replacementClientHoleFD, 0)
        guard replacementClientHoleFD >= 0 else { return }
        var replacementClientHoleIsOpen = true
        defer {
            if replacementClientHoleIsOpen {
                close(replacementClientHoleFD)
            }
        }

        let progressGate = SQLiteProgressGate()
        defer { progressGate.release.signal() }
        sqlite3_progress_handler(
            writeDatabase.dbHandle,
            1,
            blockSQLiteProgress,
            Unmanaged.passUnretained(progressGate).toOpaque()
        )
        defer { sqlite3_progress_handler(writeDatabase.dbHandle, 0, nil, nil) }

        let targetPath = brainBarTestTemporaryPath() + "brainbar-reused-fd-backup-\(UUID().uuidString).db"
        let completionMarkerPath = targetPath + ".complete"
        defer { removeBrainBarTestDatabase(targetPath) }
        defer { try? FileManager.default.removeItem(atPath: completionMarkerPath) }

        let backupFD = try connectClient()
        defer { close(backupFD) }
        XCTAssertGreaterThan(backupFD, replacementClientHoleFD)
        guard let backupServerFD = clientLifecycle.waitForAccepted(at: 1) else {
            return XCTFail("Server should accept the backup connection")
        }
        try sendMCPRequest(on: backupFD, request: [
            "jsonrpc": "2.0",
            "id": 40,
            "method": "tools/call",
            "params": [
                "name": "brain_backup_vacuum_into",
                "arguments": ["target_path": targetPath],
            ],
        ])
        XCTAssertEqual(progressGate.entered.wait(timeout: .now() + 1), .success)

        XCTAssertEqual(shutdown(backupFD, SHUT_RDWR), 0)
        XCTAssertTrue(
            clientLifecycle.waitForClosed(backupServerFD),
            "Backup server descriptor must close before constructing its replacement"
        )

        // socket() always returns the lowest free descriptor. Fill every free
        // hole below the known backup server fd, briefly acquire the target to
        // prove it is free, then release only the target and the one low client
        // hole. The probe's socket() consumes the low hole; accept() must consume
        // the target.
        var fillerFDs: [Int32] = []
        defer { fillerFDs.forEach { close($0) } }
        while true {
            let fd = socket(AF_UNIX, SOCK_STREAM, 0)
            XCTAssertGreaterThanOrEqual(fd, 0)
            guard fd >= 0 else { return }
            if fd == backupServerFD {
                close(fd)
                break
            }
            XCTAssertLessThan(fd, backupServerFD, "Backup server descriptor should be the next target hole")
            guard fd < backupServerFD else {
                close(fd)
                return
            }
            fillerFDs.append(fd)
        }
        close(replacementClientHoleFD)
        replacementClientHoleIsOpen = false

        let probeFD = try connectClient()
        defer { close(probeFD) }
        guard let probeServerFD = clientLifecycle.waitForAccepted(at: 2) else {
            return XCTFail("Server should accept the replacement connection")
        }
        XCTAssertEqual(
            probeServerFD,
            backupServerFD,
            "Replacement connection must reuse the disconnected backup server descriptor"
        )
        try sendMCPRequest(on: probeFD, request: [
            "jsonrpc": "2.0", "id": 41, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-fd-reuse-probe", "version": "1.0"]],
        ])
        let initialize = try readMCPMessage(fd: probeFD, timeout: 0.5)
        XCTAssertNotNil(initialize["result"])

        progressGate.release.signal()
        let completionDeadline = Date().addingTimeInterval(5)
        while !FileManager.default.fileExists(atPath: completionMarkerPath), Date() < completionDeadline {
            Thread.sleep(forTimeInterval: 0.01)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: completionMarkerPath))
        XCTAssertEqual(
            reusedDescriptorDrop.wait(timeout: .now() + 5),
            .success,
            "The test must reach the session-identity guard with the descriptor occupied by a replacement client"
        )

        let unsolicited = try? readMCPMessage(fd: probeFD, timeout: 1)
        XCTAssertNotEqual(
            unsolicited?["id"] as? Int,
            40,
            "The replacement connection received the disconnected backup client's response"
        )
        XCTAssertNil(unsolicited, "The replacement connection must not receive an unsolicited response")
    }

    func testBrainBackupVacuumIntoRefusesExistingCompletionMarkerWithoutOverwritingIt() throws {
        let targetPath = brainBarTestTemporaryPath() + "brainbar-backup-\(UUID().uuidString).db"
        let completionMarkerPath = targetPath + ".complete"
        let originalMarker = Data("unrelated data".utf8)
        try originalMarker.write(to: URL(fileURLWithPath: completionMarkerPath))
        defer { removeBrainBarTestDatabase(targetPath) }
        defer { try? FileManager.default.removeItem(atPath: completionMarkerPath) }

        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 30, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "backup-marker-test", "version": "1.0"]]
        ])
        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": [
                "name": "brain_backup_vacuum_into",
                "arguments": ["target_path": targetPath]
            ]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: targetPath))
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: completionMarkerPath)), originalMarker)
    }

    func testMCPBrainSearchOverSocketUsesInjectedHybridHelper() throws {
        server.stop()
        let helper = RecordingHybridSearchClient(
            response: HybridSearchResponse(
                text: #"""
┌─ brain_search: "techgym speakers workshop" ─ 1 result
├─ [1] manual-a0b8a  score:0.97  imp: 8  2026-05-16
└─
"""#
            )
        )
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db, hybridSearchClient: helper)
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")

        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "test", "version": "1.0"]]
        ])

        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 19,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "techgym speakers workshop", "num_results": 3, "source": "all"] as [String: Any]
            ]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("manual-a0b8a"))
        XCTAssertEqual(helper.requests.count, 1)
        XCTAssertEqual(helper.requests.first?["query"] as? String, "techgym speakers workshop")
        XCTAssertEqual(helper.requests.first?["source"] as? String, "all")
    }

    func testMCPBrainSubscribeOverSocketReturnsCursorState() throws {
        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "subscriber", "version": "1.0"]]
        ])

        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-1",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? "{}"
        let payload = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]

        XCTAssertEqual(payload?["status"] as? String, "subscribed")
        XCTAssertEqual(payload?["agent_id"] as? String, "agent-1")
        XCTAssertEqual(payload?["last_delivered_seq"] as? Int, 0)
        XCTAssertEqual(payload?["last_acked_seq"] as? Int, 0)
        XCTAssertNotNil(payload?["generation"])
    }

    func testSubscriptionArgumentsAreCheckedBeforeSocketWrites() throws {
        func call(_ name: String, _ fields: [String: Any]) throws -> [String: Any] {
            let response = try sendMCPRequest([
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": name, "arguments": fields] as [String: Any]
            ])
            return try XCTUnwrap(response["result"] as? [String: Any])
        }
        let both = ["blue", "green"]
        let agent = "fixture"
        XCTAssertNil(try call("brain_subscribe", ["subscriber_id": agent, "tags": both])["isError"])
        for bad in ["blue", NSNull(), ["blue", 7] as [Any]] as [Any] {
            for name in ["brain_unsubscribe", "brain_subscribe"] {
                let result = try call(name, ["agent_id": agent, "tags": bad])
                XCTAssertEqual(result["isError"] as? Bool, true)
                XCTAssertTrue((result["content"] as? [[String: String]])?.first?["text"]?.contains("tags") == true)
                XCTAssertEqual(try db.subscription(agentID: agent)?.tags, both)
            }
        }
        try db.markDelivered(agentID: agent, seq: 1)
        XCTAssertEqual(try call("brain_ack", ["agent_id": agent, "seq": true])["isError"] as? Bool, true)
        XCTAssertEqual(try db.subscription(agentID: agent)?.lastAckedSeq, 0)
        let fractional = try call("brain_ack", ["agent_id": agent, "seq": 1.5])
        XCTAssertEqual(fractional["isError"] as? Bool, true)
        XCTAssertTrue((fractional["content"] as? [[String: String]])?.first?["text"]?.contains("seq must be an integer") == true)
        XCTAssertEqual(try db.subscription(agentID: agent)?.lastAckedSeq, 0)
        XCTAssertNil(try call("brain_unsubscribe", ["agent_id": agent, "tags": [String]()])["isError"])
        XCTAssertEqual(try db.subscription(agentID: agent)?.tags, both)
        XCTAssertNil(try call("brain_unsubscribe", ["agent_id": agent, "tags": ["blue"]])["isError"])
        XCTAssertEqual(try db.subscription(agentID: agent)?.tags, ["green"])
        XCTAssertNil(try call("brain_unsubscribe", ["agent_id": agent])["isError"])
        XCTAssertEqual(try db.subscription(agentID: agent)?.tags, [])
    }

    func testMCPBrainUnsubscribeOverSocketReturnsResult() throws {
        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "subscriber", "version": "1.0"]]
        ])

        _ = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-1",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])

        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": [
                "name": "brain_unsubscribe",
                "arguments": [
                    "agent_id": "agent-1",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? "{}"
        let payload = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]

        XCTAssertEqual(payload?["status"] as? String, "unsubscribed")
        XCTAssertEqual(payload?["agent_id"] as? String, "agent-1")
    }

    func testMCPBrainAckRejectsAgentWithoutBrainBarSubscription() throws {
        _ = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "ack-owner-check", "version": "1.0"]]
        ])

        let response = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": [
                "name": "brain_ack",
                "arguments": [
                    "agent_id": "cmuxlayer-owned-agent",
                    "seq": 42
                ] as [String: Any]
            ]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = try XCTUnwrap(content.first?["text"] as? String)
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertTrue(text.contains("No BrainBar subscription"))
        XCTAssertNil(try db.subscription(agentID: "cmuxlayer-owned-agent"))
    }

    func testMatchingStorePushesChannelNotificationAndRequiresAckToClearUnread() throws {
        let subscriberFD = try connectClient()
        defer { close(subscriberFD) }

        try initializeClient(fd: subscriberFD, name: "subscriber")
        try sendMCPRequest(on: subscriberFD, request: [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-live",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        _ = try readMCPMessage(fd: subscriberFD)

        _ = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 3,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "publisher", "version": "1.0"]
            ]
        ])

        let publishResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Live push message for agent live",
                    "tags": ["agent-message"],
                    "importance": 6
                ] as [String: Any]
            ]
        ])
        XCTAssertNil(publishResponse["error"])

        let notification = try readMCPMessage(fd: subscriberFD)
        XCTAssertEqual(notification["method"] as? String, "notifications/claude/channel")
        let params = notification["params"] as? [String: Any]
        let content = params?["content"] as? String ?? ""
        XCTAssertTrue(content.contains("Live push message for agent live"))
        let meta = params?["meta"] as? [String: Any]
        let rowID = (meta?["rowid"] as? String).flatMap(Int.init)
        XCTAssertNotNil(rowID)

        let unreadResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": [
                    "query": "Live push message",
                    "agent_id": "agent-live",
                    "unread_only": true
                ] as [String: Any]
            ]
        ])

        let unreadResult = unreadResponse["result"] as? [String: Any]
        let unreadContent = unreadResult?["content"] as? [[String: Any]]
        let unreadText = unreadContent?.first?["text"] as? String ?? ""
        XCTAssertTrue(unreadText.contains("Live push message for agent live"), "Live-delivered chunk should stay unread until ack")

        let ackResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": [
                "name": "brain_ack",
                "arguments": [
                    "agent_id": "agent-live",
                    "seq": rowID as Any
                ] as [String: Any]
            ]
        ])
        XCTAssertNil(ackResponse["error"])

        let clearedResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": [
                    "query": "Live push message",
                    "agent_id": "agent-live",
                    "unread_only": true
                ] as [String: Any]
            ]
        ])
        let clearedResult = clearedResponse["result"] as? [String: Any]
        let clearedContent = clearedResult?["content"] as? [[String: Any]]
        let clearedText = clearedContent?.first?["text"] as? String ?? ""
        XCTAssertFalse(clearedText.contains("Live push message for agent live"), "Acked chunk should no longer be unread")
    }

    /// QUARANTINED in CI — see https://github.com/EtanHey/brainlayer/issues/891
    ///
    /// This is a FENCE, not a fix. The test is correct and the product path it covers
    /// is not known to be broken: it passes locally in ~0.1 s against a 5 s deadline,
    /// roughly 50x headroom. In CI it fails by losing or delaying the notification,
    /// measured at ~55% (6 failures in 11 runs on 2026-09-22 alone) across commits
    /// whose diffs cannot touch the socket path at all.
    ///
    /// It was blocking merges on unrelated PRs and caused a multi-hour hunt for a
    /// regression that did not exist. Do NOT raise the deadline: a 0.1 s operation
    /// missing a 5 s deadline is reporting a real synchronisation gap, and widening
    /// it would delete the only signal we have. Fix it in its own lane, then delete
    /// this skip.
    ///
    /// Run it deliberately anywhere with: BRAINLAYER_RUN_FLAKY_SOCKET_TESTS=1
    func testFlushedQueuedStoreAlsoPushesChannelNotification() throws {
        let environment = ProcessInfo.processInfo.environment
        try XCTSkipIf(
            environment["CI"] == "true" && environment["BRAINLAYER_RUN_FLAKY_SOCKET_TESTS"] != "1",
            "Quarantined in CI: brainlayer#891 lost-notification flake (~55% on 2026-09-22). "
            + "Set BRAINLAYER_RUN_FLAKY_SOCKET_TESTS=1 to run it."
        )
        let tempDir = URL(fileURLWithPath: brainBarTestTemporaryPath())
            .appendingPathComponent("brainbar-flush-notify-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let queuedPayload = """
        {"content":"Queued subscriber message","tags":["agent-message"],"importance":4,"source":"mcp"}
        """
        try queuedPayload.write(to: queuePath, atomically: true, encoding: .utf8)

        server.stop()
        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let previousQueuePath = ProcessInfo.processInfo.environment["BRAINBAR_PENDING_STORES_PATH"]
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath.path, 1)
        defer {
            if let previousQueuePath {
                setenv("BRAINBAR_PENDING_STORES_PATH", previousQueuePath, 1)
            } else {
                unsetenv("BRAINBAR_PENDING_STORES_PATH")
            }
        }
        let flushDB = BrainDatabase(path: dbPath)
        server = BrainBarServer(socketPath: testSocketPath, dbPath: dbPath, database: flushDB)
        defer {
            server.stop()
            flushDB.close()
        }
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")

        let subscriberFD = try connectClient()
        defer { close(subscriberFD) }

        try initializeClient(fd: subscriberFD, name: "subscriber-flush")
        try sendMCPRequest(on: subscriberFD, request: [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-flush",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        _ = try readMCPMessage(fd: subscriberFD)

        _ = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 3,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "publisher-flush", "version": "1.0"]
            ]
        ])

        let publishResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Live trigger message",
                    "tags": ["agent-message"],
                    "importance": 6
                ] as [String: Any]
            ]
        ])
        XCTAssertNil(publishResponse["error"])

        let notifications = try readMCPMessages(fd: subscriberFD, expectedCount: 2)
        let receivedContents = notifications.compactMap {
            ($0["params"] as? [String: Any])?["content"] as? String
        }

        XCTAssertEqual(Set(receivedContents), Set(["Live trigger message", "Queued subscriber message"]))
    }

    // MARK: - What a subscriber is sent is what was stored

    /// Made up, and built from parts so no scanner takes this file for a leak.
    private let madeUpToken = "ghp_" + String(repeating: "0", count: 36)

    /// One client subscribed to `tags`, and one that stores.
    private func subscriberAndPublisher(tags: [String]) throws -> (subscriber: Int32, publisher: Int32) {
        let subscriber = try subscribe(agent: "agent-outgoing", tags: tags)
        let publisher = try connectClient()
        try initializeClient(fd: publisher, name: "publisher")
        return (subscriber, publisher)
    }

    private func subscribe(agent: String, tags: [String]) throws -> Int32 {
        let subscriber = try connectClient()
        try initializeClient(fd: subscriber, name: "subscriber")
        try sendMCPRequest(on: subscriber, request: [
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": ["agent_id": agent, "tags": tags] as [String: Any],
            ],
        ])
        XCTAssertNil(try readMCPMessage(fd: subscriber)["error"])
        return subscriber
    }

    private func store(on fd: Int32, id: Int, content: String, tags: [String], importance: Int = 5) throws -> [String: Any] {
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": ["content": content, "tags": tags, "importance": importance] as [String: Any],
            ],
        ])
        return try XCTUnwrap(try readMCPMessage(fd: fd)["result"] as? [String: Any])
    }

    /// Checks the next channel notification, and that it says what its row says. A repeated note
    /// has no row of its own, so `rowTags` names the tags of the row it repeats.
    private func assertNextNotification(
        on fd: Int32,
        content: String,
        tags: [String],
        importance: Int = 5,
        rowTags: [String]? = nil,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let notification = try readMCPMessage(fd: fd)
        XCTAssertEqual(notification["method"] as? String, "notifications/claude/channel", file: file, line: line)
        let sent = String(decoding: try JSONSerialization.data(withJSONObject: notification), as: UTF8.self)
        XCTAssertFalse(sent.contains(madeUpToken), "the notification holds the made-up token", file: file, line: line)
        let params = try XCTUnwrap(notification["params"] as? [String: Any], file: file, line: line)
        let meta = try XCTUnwrap(params["meta"] as? [String: Any], file: file, line: line)
        XCTAssertEqual(params["content"] as? String, content, file: file, line: line)
        XCTAssertEqual(meta["tags"] as? String, tags.joined(separator: ","), file: file, line: line)
        XCTAssertEqual(meta["importance"] as? String, String(importance), file: file, line: line)

        let chunkID = try XCTUnwrap(meta["chunk_id"] as? String, file: file, line: line)
        let rowID = try XCTUnwrap((meta["rowid"] as? String).flatMap(Int64.init), file: file, line: line)
        XCTAssertEqual(
            try db.storedChunkDetails(chunkID: chunkID, rowID: rowID),
            BrainDatabase.StoredChunkDetails(content: content, tags: rowTags ?? tags, importance: importance),
            "the row itself", file: file, line: line
        )
    }

    /// Restarts the server the way the app runs it: it opens the store itself, with separate
    /// connections to write and to read. Keep its queue separate from the initial store.
    private func withServerOpeningItsOwnStore(_ body: (_ queueFile: URL) throws -> Void) throws {
        try finishReleasedFixture()
        let folder = brainBarTestTemporaryDirectory()
            .appendingPathComponent("brainbar-outgoing-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        tempDBPath = folder.appendingPathComponent("brainbar.db").path
        let ready = DispatchSemaphore(value: 0)
        let opened = BrainDatabaseCapture()
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, enableHybridSearchHelper: false)
        server.onDatabaseReady = { database in
            opened.set(database)
            ready.signal()
        }
        defer {
            // Unfinished work still owns the store: `tearDown` then reports it and the folder stays.
            if (try? finishReleasedFixture()) != nil {
                DeferredStoreTelemetry.waitForWritesForTesting()
                try? FileManager.default.removeItem(at: folder)
            }
        }
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")
        XCTAssertEqual(ready.wait(timeout: .now() + 5), .success)
        db = try XCTUnwrap(opened.get())
        try body(folder.appendingPathComponent("pending-stores.jsonl"))
    }

    func testSubscriberIsSentTheScrubbedNote() throws {
        try withServerOpeningItsOwnStore { _ in
            let clients = try subscriberAndPublisher(tags: ["agent-message"])
            defer { close(clients.subscriber); close(clients.publisher) }

            _ = try store(
                on: clients.publisher, id: 3,
                content: "rotated \(madeUpToken) today", tags: ["agent-message", madeUpToken], importance: 6
            )

            try assertNextNotification(
                on: clients.subscriber,
                content: "rotated [REDACTED:github] today", tags: ["agent-message", "[REDACTED:github]"], importance: 6
            )
        }
    }

    func testSubscriberIsSentMaskedNumbersWhenTheMaskIsOn() throws {
        PersonalNumberMask.enabledForTesting = true
        defer { PersonalNumberMask.enabledForTesting = nil }
        let clients = try subscriberAndPublisher(tags: ["agent-message"])
        defer { close(clients.subscriber); close(clients.publisher) }

        _ = try store(
            on: clients.publisher, id: 3,
            content: "Bank account 12345678 is on file, key \(madeUpToken)", tags: ["agent-message", "passport 123456782"]
        )

        try assertNextNotification(
            on: clients.subscriber,
            content: "Bank account [personal-number] is on file, key [REDACTED:github]",
            tags: ["agent-message", "passport [personal-number]"]
        )
    }

    func testSubscriberIsSentAnOrdinaryNoteUnchanged() throws {
        let clients = try subscriberAndPublisher(tags: ["agent-message"])
        defer { close(clients.subscriber); close(clients.publisher) }
        let content = "  פתק רגיל, \"quoted\"\n\tcafe\u{301} 👩‍💻 commit 3c15e0b2c  "

        _ = try store(
            on: clients.publisher, id: 3, content: content, tags: ["agent-message", "תגית", "a b"], importance: 9
        )

        try assertNextNotification(
            on: clients.subscriber, content: content, tags: ["agent-message", "תגית", "a b"], importance: 9
        )
    }

    /// A repeated note writes no row: the text and importance are the row's, the tags are its own.
    func testSubscriberIsSentTheRowOfARepeatedNote() throws {
        let clients = try subscriberAndPublisher(tags: ["first", "second"])
        defer { close(clients.subscriber); close(clients.publisher) }

        _ = try store(on: clients.publisher, id: 3, content: "said twice", tags: ["first"], importance: 7)
        try assertNextNotification(on: clients.subscriber, content: "said twice", tags: ["first"], importance: 7)
        let repeated = try store(on: clients.publisher, id: 4, content: "said twice", tags: ["second"], importance: 2)
        XCTAssertEqual(repeated["status"] as? String, "DUPLICATE")
        try assertNextNotification(
            on: clients.subscriber, content: "said twice", tags: ["second"], importance: 7, rowTags: ["first"]
        )
    }

    /// Agents A and B, one publisher, and a last note to both: whatever `body` sent too much
    /// comes before that note, and whatever it did not send is missing from the front.
    private func withTwoAgents(
        _ body: (_ a: Int32, _ b: Int32, _ publisher: Int32, _ queueFile: URL) throws -> Void
    ) throws {
        try withServerOpeningItsOwnStore { queue in
            let a = try subscribe(agent: "agent-a", tags: ["to-a"])
            let b = try subscribe(agent: "agent-b", tags: ["to-b"])
            let publisher = try connectClient()
            defer { close(a); close(b); close(publisher) }
            try initializeClient(fd: publisher, name: "publisher")
            try body(a, b, publisher, queue)
            _ = try store(on: publisher, id: 99, content: "last note", tags: ["to-a", "to-b"])
            try assertNextNotification(on: a, content: "last note", tags: ["to-a", "to-b"])
            try assertNextNotification(on: b, content: "last note", tags: ["to-a", "to-b"])
        }
    }

    func testARepeatedNoteReachesOnlyTheAgentItIsAddressedTo() throws {
        try withTwoAgents { a, b, publisher, _ in
            _ = try store(on: publisher, id: 3, content: "please continue", tags: ["to-a"])
            for (id, tags) in [(4, ["to-b", madeUpToken]), (5, [])] {
                let repeated = try store(on: publisher, id: id, content: "please continue", tags: tags)
                XCTAssertEqual(repeated["status"] as? String, "DUPLICATE")
            }

            try assertNextNotification(on: a, content: "please continue", tags: ["to-a"])
            try assertNextNotification(
                on: b, content: "please continue", tags: ["to-b", "[REDACTED:github]"], rowTags: ["to-a"]
            )
        }
    }

    /// The same sequence out of the queue file, in one replay. The last line is a retry of the second.
    func testAReplayedRepeatReachesOnlyTheAgentItIsAddressedTo() throws {
        try withTwoAgents { a, b, publisher, queue in
            try queueRepeats(tags: [["to-a"], ["to-b", madeUpToken], [], ["to-b", madeUpToken]], in: queue)

            let trigger = try store(on: publisher, id: 3, content: "this one starts the replay", tags: ["unrelated"])
            XCTAssertEqual(trigger["flushed_count"] as? Int, 0)

            try assertNextNotification(on: a, content: "please continue", tags: ["to-a"])
            try assertNextNotification(
                on: b, content: "please continue", tags: ["to-b", "[REDACTED:github]"], rowTags: ["to-a"]
            )
        }
    }

    /// Delivery goes by the set of tags, so a retry with the same tags in another order is a retry.
    func testAReplayedRetryWithItsTagsInAnotherOrderIsToldOnce() throws {
        try withTwoAgents { a, b, publisher, queue in
            try queueRepeats(tags: [["to-a", "to-b"], ["to-b", "to-a"]], in: queue)

            let trigger = try store(on: publisher, id: 3, content: "this one starts the replay", tags: ["unrelated"])
            XCTAssertEqual(trigger["flushed_count"] as? Int, 0)

            try assertNextNotification(on: a, content: "please continue", tags: ["to-a", "to-b"])
            try assertNextNotification(on: b, content: "please continue", tags: ["to-a", "to-b"])
        }
    }

    func testARepeatReplayedInTheBackgroundReachesOnlyTheAgentItIsAddressedTo() throws {
        try withTwoAgents { a, b, publisher, _ in
            let first = try store(on: publisher, id: 3, content: "please continue", tags: ["to-a"])
            db.failNextStoreWithBusyForTesting = true
            let deferred = try store(on: publisher, id: 4, content: "please continue", tags: ["to-b"])
            XCTAssertEqual(deferred["status"] as? String, "DEFERRED")

            try assertNextNotification(on: b, content: "please continue", tags: ["to-b"], rowTags: ["to-a"])
            try assertNextNotification(on: a, content: "please continue", tags: ["to-a"])
            let promised = try XCTUnwrap(deferred["chunk_id"] as? String)
            let reopened = BrainDatabase(path: tempDBPath)
            defer { reopened.close() }
            XCTAssertEqual(try reopened.getChunk(id: promised)?["id"] as? String, first["chunk_id"] as? String)
            let expanded = try reopened.expandChunk(id: promised)
            XCTAssertEqual((expanded["target"] as? [String: Any])?["content"] as? String, "please continue")
        }
    }

    /// Writes one queue line for each list of tags, all with the same text.
    private func queueRepeats(tags tagLists: [[String]], in queueFile: URL) throws {
        var lines = Data()
        for (index, tags) in tagLists.enumerated() {
            lines.append(try JSONSerialization.data(withJSONObject: [
                "content": "please continue", "tags": tags, "importance": 5, "source": "mcp",
                "queue_id": "repeat-\(index)", "conversation_id": "one-conversation",
            ] as [String: Any]))
            lines.append(0x0A)
        }
        try lines.write(to: queueFile)
    }

    /// Writes a repeat for B into the queue, then sends two requests in one write: a store that
    /// schedules replay, and `second`.
    private func replayThenSend(
        _ second: String, arguments: [String: Any], on publisher: Int32, queueFile: URL
    ) throws {
        try queueRepeats(tags: [["to-a"], ["to-b"]], in: queueFile)

        var frames = Data()
        let calls: [(name: String, arguments: [String: Any])] = [
            ("brain_store", ["content": "this one starts the replay", "tags": ["unrelated"]]),
            (second, arguments),
        ]
        for (index, call) in calls.enumerated() {
            let body = try JSONSerialization.data(withJSONObject: [
                "jsonrpc": "2.0", "id": 3 + index, "method": "tools/call",
                "params": ["name": call.name, "arguments": call.arguments] as [String: Any],
            ] as [String: Any])
            frames.append(Data("Content-Length: \(body.count)\r\n\r\n".utf8))
            frames.append(body)
        }
        XCTAssertEqual(frames.withUnsafeBytes { write(publisher, $0.baseAddress!, frames.count) }, frames.count)
    }

    func testReplaySkipsAnAgentWhoUnsubscribedBeforeItRan() throws {
        try withServerOpeningItsOwnStore { queue in
            let witness = try subscribe(agent: "agent-a", tags: ["to-a"])
            defer { close(witness) }
            let b = try subscribe(agent: "agent-b", tags: ["to-b", "to-all"])
            let publisher = try connectClient()
            defer { close(b); close(publisher) }
            try initializeClient(fd: publisher, name: "publisher")

            let release = DispatchSemaphore(value: 0)
            server.enqueueStoreDrainForTesting { XCTAssertEqual(release.wait(timeout: .now() + 10), .success) }
            defer { release.signal() }
            try replayThenSend(
                "brain_unsubscribe", arguments: ["agent_id": "agent-b", "tags": ["to-b"]],
                on: publisher, queueFile: queue
            )
            let answers = try readMCPMessages(fd: publisher, expectedCount: 2)
            XCTAssertEqual(answers.compactMap { $0["id"] as? Int }, [3, 4])
            XCTAssertEqual((answers.first?["result"] as? [String: Any])?["flushed_count"] as? Int, 0)
            XCTAssertNil((answers.last?["result"] as? [String: Any])?["isError"])

            release.signal()
            try assertNextNotification(on: witness, content: "please continue", tags: ["to-a"])
            _ = try store(on: publisher, id: 5, content: "after leaving", tags: ["to-b"])
            _ = try store(on: publisher, id: 6, content: "last note", tags: ["to-all"])
            try assertNextNotification(on: b, content: "last note", tags: ["to-all"])
        }
    }

    func testReplayReachesAnAgentWhoSubscribedBeforeItRan() throws {
        try withServerOpeningItsOwnStore { queue in
            let newcomer = try connectClient()
            defer { close(newcomer) }
            try initializeClient(fd: newcomer, name: "newcomer")

            let release = DispatchSemaphore(value: 0)
            server.enqueueStoreDrainForTesting { XCTAssertEqual(release.wait(timeout: .now() + 10), .success) }
            defer { release.signal() }
            try replayThenSend(
                "brain_subscribe", arguments: ["agent_id": "agent-new", "tags": ["to-b"]],
                on: newcomer, queueFile: queue
            )
            let answers = try readMCPMessages(fd: newcomer, expectedCount: 2)
            XCTAssertEqual(answers.compactMap { $0["id"] as? Int }, [3, 4])
            XCTAssertEqual((answers.first?["result"] as? [String: Any])?["flushed_count"] as? Int, 0)
            XCTAssertNil((answers.last?["result"] as? [String: Any])?["isError"])
            release.signal()
            try assertNextNotification(on: newcomer, content: "please continue", tags: ["to-b"], rowTags: ["to-a"])
        }
    }

    /// SQLite refuses to read one column that a repeated store does not need, so only the read
    /// for the push fails.
    func testAPushWhoseRowCannotBeReadIsLoggedByIDAndCode() throws {
        let clients = try subscriberAndPublisher(tags: ["agent-message"])
        defer { close(clients.subscriber); close(clients.publisher) }
        let first = try store(on: clients.publisher, id: 3, content: "unreadable note", tags: ["elsewhere"])
        let chunkID = try XCTUnwrap(first["chunk_id"] as? String)
        try db.withSQLiteHandleForTesting { handle in
            _ = sqlite3_set_authorizer(handle, { _, action, _, column, _, _ in
                guard action == SQLITE_READ, let column, String(cString: column) == "importance" else { return SQLITE_OK }
                return SQLITE_DENY
            }, nil)
        }

        let log = try standardError {
            for (id, tags) in [(4, ["agent-message"]), (5, [])] {
                let repeated = try store(on: clients.publisher, id: id, content: "unreadable note", tags: tags)
                XCTAssertEqual(repeated["status"] as? String, "DUPLICATE")
            }
        }
        try db.withSQLiteHandleForTesting { handle in _ = sqlite3_set_authorizer(handle, nil, nil) }

        let lines = log.split(separator: "\n").filter { $0.contains("not pushed") }
        XCTAssertEqual(lines.count, 1, "one for the addressed note, none for the untagged one")
        XCTAssertTrue(
            lines.first?.hasSuffix(
                "[BrainBar] Note \(chunkID) not pushed: its row could not be read, SQLite code \(SQLITE_AUTH)"
            ) == true,
            String(lines.first ?? "")
        )

        _ = try store(on: clients.publisher, id: 6, content: "readable again", tags: ["agent-message"])
        try assertNextNotification(on: clients.subscriber, content: "readable again", tags: ["agent-message"])
    }

    /// What the process writes to standard error, where NSLog goes, while `body` runs.
    private func standardError(during body: () throws -> Void) throws -> String {
        let file = brainBarTestTemporaryDirectory().appendingPathComponent("stderr-\(UUID().uuidString).txt")
        XCTAssertTrue(FileManager.default.createFile(atPath: file.path, contents: nil))
        defer { try? FileManager.default.removeItem(at: file) }
        let output = open(file.path, O_WRONLY | O_APPEND)
        let saved = dup(STDERR_FILENO)
        XCTAssertGreaterThanOrEqual(min(output, saved), 0)
        dup2(output, STDERR_FILENO)
        defer { close(output); close(saved) }
        do { defer { dup2(saved, STDERR_FILENO) }; try body() }
        return try String(contentsOf: file, encoding: .utf8)
    }

    /// Older builds queued raw text, and the next store replays it. The line is written after the
    /// subscription, so the replay at server start cannot send it before anyone listens.
    func testSubscriberIsSentTheScrubbedNoteFromAnOldQueueLine() throws {
        try withServerOpeningItsOwnStore { queue in
            let clients = try subscriberAndPublisher(tags: ["agent-message"])
            defer { close(clients.subscriber); close(clients.publisher) }
            let line: [String: Any] = [
                "content": "queued \(madeUpToken) here", "tags": ["agent-message", madeUpToken],
                "importance": 4, "source": "mcp",
            ]
            try JSONSerialization.data(withJSONObject: line).write(to: queue)

            db.failNextStoreWithBusyForTesting = true
            let receipt = try store(on: clients.publisher, id: 3, content: "append before replay", tags: ["agent-message"])
            XCTAssertEqual(receipt["status"] as? String, "DEFERRED")

            try assertNextNotification(
                on: clients.subscriber,
                content: "queued [REDACTED:github] here", tags: ["agent-message", "[REDACTED:github]"], importance: 4
            )
            try assertNextNotification(on: clients.subscriber, content: "append before replay", tags: ["agent-message"])
        }
    }

    func testReplayedPushLeavesPingResponsiveWhileAnotherWriterHoldsTheStore() throws {
        try withContendedReplayPush { _ in
            XCTAssertTrue(BrainBarLifecycleWatchdog.socketAnswersPing(path: testSocketPath, timeout: 1))
        }
    }

    func testReplayedPushRecordsDeliveryAfterAnotherWriterReleasesTheStore() throws {
        let retry = DispatchSemaphore(value: 0)
        try withContendedReplayPush(onBusy: { retry.signal() }) { rowID in
            // Hold through a failed bounded attempt. Dropping that mark would lose this update.
            XCTAssertEqual(retry.wait(timeout: .now() + 3), .success)
            XCTAssertGreaterThan(rowID, 0)
        }
    }

    private func withContendedReplayPush(
        onBusy: (@Sendable () -> Void)? = nil,
        whileLocked: (Int64) throws -> Void
    ) throws {
        try withServerOpeningItsOwnStore { _ in
            let clients = try subscriberAndPublisher(tags: ["waiting"])
            defer { close(clients.subscriber); close(clients.publisher) }
            let writer = BrainDatabase(path: tempDBPath)
            defer { writer.close() }
            let ready = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            defer { release.signal() }
            server.beforeBackgroundPushForTesting = {
                ready.signal()
                _ = release.wait(timeout: .now() + 5)
            }
            server.onPushBusyForTesting = onBusy
            db.failNextStoreWithBusyForTesting = true
            let receipt = try store(on: clients.publisher, id: 3, content: "queued delivery", tags: ["waiting"])
            XCTAssertEqual(receipt["status"] as? String, "DEFERRED")
            guard ready.wait(timeout: .now() + 5) == .success else { return XCTFail("No replay") }

            // Replay has committed. Let its queued push run only after the second writer wins.
            guard sqlite3_exec(writer.dbHandle, "BEGIN IMMEDIATE", nil, nil, nil) == SQLITE_OK else {
                return XCTFail("Could not acquire the fixture writer")
            }
            let rowID: Int64
            do {
                defer { XCTAssertEqual(sqlite3_exec(writer.dbHandle, "ROLLBACK", nil, nil, nil), SQLITE_OK) }
                release.signal()
                let push = try readMCPMessage(fd: clients.subscriber)
                XCTAssertEqual(push["method"] as? String, "notifications/claude/channel")
                let params = try XCTUnwrap(push["params"] as? [String: Any])
                XCTAssertEqual(params["content"] as? String, "queued delivery")
                let meta = try XCTUnwrap(params["meta"] as? [String: Any])
                rowID = try XCTUnwrap((meta["rowid"] as? String).flatMap(Int64.init))
                XCTAssertEqual(try writer.subscriber(agentID: "agent-outgoing")?.lastDeliveredSeq, 0)
                try whileLocked(rowID)
            }
            let deadline = DispatchTime.now() + 3
            while try writer.subscriber(agentID: "agent-outgoing")?.lastDeliveredSeq != rowID,
                  DispatchTime.now() < deadline {
                Thread.sleep(forTimeInterval: 0.01)
            }
            let record = try XCTUnwrap(writer.subscriber(agentID: "agent-outgoing"))
            XCTAssertEqual(record.lastDeliveredSeq, rowID)
            XCTAssertEqual(record.lastAckedSeq, 0)
        }
    }

    func testSubscriberIsSentTheScrubbedNoteFromTheBackgroundReplay() throws {
        try withServerOpeningItsOwnStore { _ in
            let clients = try subscriberAndPublisher(tags: ["agent-message"])
            defer { close(clients.subscriber); close(clients.publisher) }
            db.failNextStoreWithBusyForTesting = true

            let receipt = try store(
                on: clients.publisher, id: 3,
                content: "deferred \(madeUpToken) here", tags: ["agent-message", madeUpToken], importance: 8
            )
            XCTAssertEqual(receipt["status"] as? String, "DEFERRED")

            try assertNextNotification(
                on: clients.subscriber,
                content: "deferred [REDACTED:github] here", tags: ["agent-message", "[REDACTED:github]"], importance: 8
            )
        }
    }

    func testDeadSubscriberDoesNotBlockLiveSubscriberNotification() throws {
        let deadFD = try connectClient()
        try initializeClient(fd: deadFD, name: "dead-subscriber")
        try sendMCPRequest(on: deadFD, request: [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-dead",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        _ = try readMCPMessage(fd: deadFD)
        close(deadFD)

        let liveFD = try connectClient()
        defer { close(liveFD) }
        try initializeClient(fd: liveFD, name: "live-subscriber")
        try sendMCPRequest(on: liveFD, request: [
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-live-2",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        _ = try readMCPMessage(fd: liveFD)

        let storeResponse = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Fanout survives dead subscriber",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        XCTAssertNil(storeResponse["error"])

        let notification = try readMCPMessage(fd: liveFD)
        XCTAssertEqual(notification["method"] as? String, "notifications/claude/channel")
        let params = notification["params"] as? [String: Any]
        let content = params?["content"] as? String ?? ""
        XCTAssertTrue(content.contains("Fanout survives dead subscriber"))
    }

    func testSecondConnectionTakesOverAgentIdentity() throws {
        let firstFD = try connectClient()
        defer { close(firstFD) }
        try initializeClient(fd: firstFD, name: "first")
        try sendMCPRequest(on: firstFD, request: [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-takeover",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        _ = try readMCPMessage(fd: firstFD)

        let secondFD = try connectClient()
        defer { close(secondFD) }
        try initializeClient(fd: secondFD, name: "second")
        try sendMCPRequest(on: secondFD, request: [
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "agent-takeover",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])
        _ = try readMCPMessage(fd: secondFD)

        var oneByte = [UInt8](repeating: 0, count: 1)
        let firstRead = read(firstFD, &oneByte, 1)
        XCTAssertLessThanOrEqual(firstRead, 0, "First socket should be closed after takeover")

        _ = try sendMCPRequest([
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Takeover delivery",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ])

        let notification = try readMCPMessage(fd: secondFD)
        XCTAssertEqual(notification["method"] as? String, "notifications/claude/channel")
    }

    // MARK: - C1: Write retry cap

    func testServerDisconnectsStalledClient() throws {
        // Connect but never read — server should disconnect after its write retries
        // run out, not block the serial queue forever.
        // A fresh server, so its callbacks are set before it starts. Its database
        // callback comes after listen(), so no probe connection is needed and the
        // stalled client is the first one accepted.
        server.stop()
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db)
        let lifecycle = ClientLifecycleCapture()
        let ready = DispatchSemaphore(value: 0)
        server.onClientAccepted = { lifecycle.recordAccepted($0) }
        server.onClientDescriptorClosed = { lifecycle.recordClosed($0) }
        server.onDatabaseReady = { _ in ready.signal() }
        server.start()
        XCTAssertEqual(ready.wait(timeout: .now() + 5), .success)

        let clientFD = socket(AF_UNIX, SOCK_STREAM, 0)
        guard clientFD >= 0 else { throw NSError(domain: "test", code: 1) }
        defer { close(clientFD) }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 104) { dest in
                _ = testSocketPath.withCString { src in strcpy(dest, src) }
            }
        }
        let connectResult = withUnsafePointer(to: &addr) { addrPtr in
            addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                connect(clientFD, ptr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        XCTAssertEqual(connectResult, 0, "Should connect")
        let stalledServerFD = try XCTUnwrap(lifecycle.waitForAccepted(at: 0))

        // Set tiny receive buffer to force EAGAIN on server-side writes
        var bufSize: Int32 = 1
        setsockopt(clientFD, SOL_SOCKET, SO_RCVBUF, &bufSize, socklen_t(MemoryLayout<Int32>.size))

        // Send an initialize request, then tools/list: its full answer is larger than
        // the socket buffer, so the server cannot finish writing it.
        var frame = Data()
        for json in [
            #"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"stall","version":"1"}}}"#,
            #"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        ] {
            frame.append(Data("Content-Length: \(json.utf8.count)\r\n\r\n\(json)".utf8))
        }
        frame.withUnsafeBytes { ptr in
            _ = write(clientFD, ptr.baseAddress!, frame.count)
        }

        // This client stays open until the test returns, so only the server can close
        // the accepted descriptor here.
        if lifecycle.waitForClosed(stalledServerFD) {
            // What did arrive must stop inside the tools/list answer: the write stalled.
            var received = MCPFraming()
            var buffer = [UInt8](repeating: 0, count: 65_536)
            while true {
                let count = read(clientFD, &buffer, buffer.count)
                guard count > 0 else { break }
                received.append(Data(buffer[0..<count]))
            }
            XCTAssertFalse(
                received.extractMessages().contains { $0["id"] as? Int == 2 },
                "The tools/list answer arrived whole, so no write stalled"
            )
            XCTAssertGreaterThan(received.bufferCount, 0, "The answer must be cut off, not missing")
        } else {
            XCTFail("Server must drop the client whose write stalled")
        }

        // A second client should still be able to connect and get a response,
        // proving the serial queue wasn't blocked.
        let secondResponse = try sendMCPRequest([
            "jsonrpc": "2.0", "id": 99, "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "capabilities": [:] as [String: Any],
                       "clientInfo": ["name": "second", "version": "1.0"]]
        ])
        XCTAssertNotNil(secondResponse["result"], "Serial queue must not be blocked — second client should get response")
    }

    func testStdioAdapterBridgesInitializeAndSubscribe() throws {
        let adapterPath = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Scripts/brainbar_stdio_adapter.py")
            .path
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [
            "python3",
            adapterPath,
            "--socket",
            testSocketPath,
        ]

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = Pipe()
        try process.run()
        defer {
            process.terminate()
            process.waitUntilExit()
        }

        try sendLineJSON([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "adapter", "version": "1.0"]
            ]
        ], to: stdinPipe.fileHandleForWriting)

        let initializeResponse = try readLineJSON(from: stdoutPipe.fileHandleForReading)
        let capabilities = (initializeResponse["result"] as? [String: Any])?["capabilities"] as? [String: Any]
        let experimental = capabilities?["experimental"] as? [String: Any]
        XCTAssertEqual((experimental?["claude/channel"] as? [String: Any])?.isEmpty, true)

        try sendLineJSON([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "agent_id": "adapter-agent",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ], to: stdinPipe.fileHandleForWriting)

        let subscribeResponse = try readLineJSON(from: stdoutPipe.fileHandleForReading)
        let result = subscribeResponse["result"] as? [String: Any]
        XCTAssertNotNil(result)
    }

    func testStdioAdapterDrainsResponsesAfterStdinEOF() throws {
        let adapterPath = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Scripts/brainbar_stdio_adapter.py")
            .path
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [
            "python3",
            adapterPath,
            "--socket",
            testSocketPath,
        ]

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = Pipe()
        try process.run()

        try sendLineJSON([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "adapter-eof", "version": "1.0"]
            ]
        ], to: stdinPipe.fileHandleForWriting)
        try sendLineJSON([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ], to: stdinPipe.fileHandleForWriting)
        try stdinPipe.fileHandleForWriting.close()

        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)

        let stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        let outputLines = String(decoding: stdoutData, as: UTF8.self)
            .split(separator: "\n")
            .map(String.init)
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        XCTAssertEqual(outputLines.count, 2)

        let initializeResponse = try JSONSerialization.jsonObject(with: Data(outputLines[0].utf8)) as? [String: Any]
        XCTAssertNotNil(initializeResponse?["result"])

        let toolsResponse = try JSONSerialization.jsonObject(with: Data(outputLines[1].utf8)) as? [String: Any]
        let tools = (toolsResponse?["result"] as? [String: Any])?["tools"] as? [[String: Any]]
        XCTAssertEqual(tools?.count, 16)
    }

    // MARK: - C2: Socket path length validation

    func testRejectsOverlongSocketPath() throws {
        // sockaddr_un.sun_path is 104 bytes on macOS, NUL included. A longer path must be
        // refused, not bound under a shortened name. The folder's own path is short, so
        // a shortened name would still land inside it.
        let folder = URL(fileURLWithPath: testSocketPath).deletingLastPathComponent()
            .appendingPathComponent("bb-long-\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let longName = String(repeating: "x", count: 200) + ".sock"
        let longPath = folder.appendingPathComponent(longName).path
        let longDBPath = storeDirectory.appendingPathComponent("long.db").path
        let longDB = BrainDatabase(path: longDBPath)
        defer {
            longDB.close()
            removeBrainBarTestDatabase(longDBPath)
        }
        let longServer = BrainBarServer(socketPath: longPath, dbPath: longDBPath, database: longDB)
        defer { longServer.stop() }
        let refused = expectation(description: "start refused because the socket path is too long")
        let expectedReason = "socket path is \(longPath.utf8.count) bytes long, the limit is 103: \(longPath)"
        longServer.onStartRejected = { reason in
            XCTAssertEqual(reason, expectedReason)
            refused.fulfill()
        }
        longServer.start()
        wait(for: [refused], timeout: 5)

        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: folder.path),
            [longName + ".lock"],
            "Only the instance lock may exist: no socket under a shortened name"
        )
    }

    func testRejectsSocketPathItCannotBind() throws {
        let root = URL(fileURLWithPath: testSocketPath).deletingLastPathComponent()
            .appendingPathComponent("bb-bind-\(UUID().uuidString.prefix(8))", isDirectory: true)
        // A folder stands where the socket belongs: unlink() cannot clear it, so bind() fails.
        let blocker = root.appendingPathComponent("s.sock", isDirectory: true)
        try FileManager.default.createDirectory(at: blocker, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("kept".utf8).write(to: blocker.appendingPathComponent("keep"))

        let blockedServer = BrainBarServer(socketPath: blocker.path, dbPath: tempDBPath, database: db)
        defer { blockedServer.stop() }
        let refused = expectation(description: "start refused because bind() failed")
        let expectedReason = "bind() failed with errno \(EADDRINUSE) "
            + "(\(String(cString: strerror(EADDRINUSE)))): \(blocker.path)"
        blockedServer.onStartRejected = { reason in
            XCTAssertEqual(reason, expectedReason)
            refused.fulfill()
        }
        blockedServer.start()
        wait(for: [refused], timeout: 5)

        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: blocker.path), ["keep"])
    }

    // MARK: - Helper

    private func restartServer(profile: String) {
        server.stop()
        setenv("BRAINLAYER_MCP_PROFILE", profile, 1)
        server = BrainBarServer(socketPath: testSocketPath, dbPath: tempDBPath, database: db)
        server.start()
        XCTAssertTrue(waitForSocket(at: testSocketPath), "Server should bind \(testSocketPath)")
    }

    private func listedToolNames(on fd: Int32, id: Int) throws -> [String] {
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0", "id": id, "method": "tools/list",
        ])
        let response = try readMCPMessage(fd: fd)
        let tools = (response["result"] as? [String: Any])?["tools"] as? [[String: Any]]
        return tools?.compactMap { $0["name"] as? String } ?? []
    }

    private func waitForSocket(at path: String, timeout: TimeInterval = 3.0) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            let fd = socket(AF_UNIX, SOCK_STREAM, 0)
            guard fd >= 0 else { return false }
            var addr = sockaddr_un()
            addr.sun_family = sa_family_t(AF_UNIX)
            let pathBytes = path.utf8CString
            withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 104) { destination in
                    pathBytes.withUnsafeBufferPointer { source in
                        _ = memcpy(destination, source.baseAddress!, source.count)
                    }
                }
            }
            let connected = withUnsafePointer(to: &addr) { addrPointer in
                addrPointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { socketAddress in
                    connect(fd, socketAddress, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
                }
            }
            close(fd)
            if connected { return true }
            Thread.sleep(forTimeInterval: 0.01)
        }
        return false
    }

    private func sendMCPRequest(_ request: [String: Any]) throws -> [String: Any] {
        let fd = try connectClient()
        defer { close(fd) }
        try sendMCPRequest(on: fd, request: request)
        return try readMCPMessage(fd: fd)
    }

    private func queryString(_ sql: String, on db: OpaquePointer?) throws -> String? {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else {
            throw NSError(domain: "sqlite", code: Int(rc), userInfo: [NSLocalizedDescriptionKey: "prepare failed \(rc)"])
        }
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        guard let value = sqlite3_column_text(stmt, 0) else { return nil }
        return String(cString: value)
    }

    private func connectClient() throws -> Int32 {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw NSError(domain: "test", code: 1, userInfo: [NSLocalizedDescriptionKey: "socket() failed"]) }

        do {
            try connectReservedClient(fd)
            return fd
        } catch {
            close(fd)
            throw error
        }
    }

    private func connectReservedClient(_ fd: Int32) throws {
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 104) { dest in
                _ = testSocketPath.withCString { src in
                    strcpy(dest, src)
                }
            }
        }

        let connectResult = withUnsafePointer(to: &addr) { addrPtr in
            addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                connect(fd, ptr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard connectResult == 0 else {
            throw NSError(domain: "test", code: 2, userInfo: [NSLocalizedDescriptionKey: "connect() failed: errno \(errno)"])
        }
        let flags = fcntl(fd, F_GETFL)
        _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        unreadMCPBytes[fd] = nil // The number may be reused from a closed connection.
    }

    private func initializeClient(fd: Int32, name: String) throws {
        try sendMCPRequest(on: fd, request: [
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": name, "version": "1.0"]
            ]
        ])
        _ = try readMCPMessage(fd: fd)
    }

    private func sendMCPRequest(on fd: Int32, request: [String: Any]) throws {
        let jsonData = try JSONSerialization.data(withJSONObject: request)
        let header = "Content-Length: \(jsonData.count)\r\n\r\n"
        var frame = Data(header.utf8)
        frame.append(jsonData)

        let sent = frame.withUnsafeBytes { ptr in
            write(fd, ptr.baseAddress!, frame.count)
        }
        guard sent == frame.count else {
            throw NSError(domain: "test", code: 3, userInfo: [NSLocalizedDescriptionKey: "write() incomplete"])
        }
    }

    private func sendRawLineJSON(on fd: Int32, object: [String: Any]) throws {
        var data = try JSONSerialization.data(withJSONObject: object)
        data.append(0x0A)
        let sent = data.withUnsafeBytes { ptr in
            write(fd, ptr.baseAddress!, data.count)
        }
        guard sent == data.count else {
            throw NSError(domain: "test", code: 3, userInfo: [NSLocalizedDescriptionKey: "raw write() incomplete"])
        }
    }

    private func readRawLineJSONData(fd: Int32, timeout: TimeInterval = 5.0) throws -> Data {
        var buffer = Data()
        var readBuf = [UInt8](repeating: 0, count: 65536)
        let deadline = Date().addingTimeInterval(timeout)

        while Date() < deadline {
            let n = read(fd, &readBuf, readBuf.count)
            if n > 0 {
                buffer.append(contentsOf: readBuf[0..<n])
                if let newlineIndex = buffer.firstIndex(of: 0x0A) {
                    return Data(buffer[..<newlineIndex])
                }
            } else if n == 0 {
                break
            } else if errno != EAGAIN && errno != EINTR && errno != EWOULDBLOCK {
                break
            }
            Thread.sleep(forTimeInterval: 0.01)
        }

        throw NSError(domain: "test", code: 4, userInfo: [NSLocalizedDescriptionKey: "Timeout reading raw line response"])
    }

    /// Reads `count` newline-delimited frames in one pass, so a frame that shares a
    /// read() with the one before it is not dropped with the local buffer.
    private func readRawLineJSONLines(fd: Int32, count: Int, timeout: TimeInterval = 5.0) throws -> [Data] {
        var buffer = Data()
        var lines: [Data] = []
        var readBuf = [UInt8](repeating: 0, count: 65536)
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            while let newlineIndex = buffer.firstIndex(of: 0x0A) {
                lines.append(Data(buffer[buffer.startIndex..<newlineIndex]))
                buffer.removeSubrange(buffer.startIndex...newlineIndex)
                if lines.count == count { return lines }
            }
            let n = read(fd, &readBuf, readBuf.count)
            if n > 0 {
                buffer.append(contentsOf: readBuf[0..<n])
                continue
            } else if n == 0 {
                break
            } else if errno != EAGAIN && errno != EINTR && errno != EWOULDBLOCK {
                break
            }
            Thread.sleep(forTimeInterval: 0.01)
        }
        throw NSError(domain: "test", code: 4, userInfo: [
            NSLocalizedDescriptionKey: "Timeout reading \(count) raw lines (got \(lines.count))",
        ])
    }

    /// Bytes the server sent that nobody has read, after giving it `settle` to send more.
    private func pendingBytes(fd: Int32, settle: TimeInterval = 0.3) throws -> Int {
        Thread.sleep(forTimeInterval: settle)
        var readBuf = [UInt8](repeating: 0, count: 65536)
        var total = unreadMCPBytes[fd]?.count ?? 0
        while true {
            let n = read(fd, &readBuf, readBuf.count)
            if n > 0 { total += n; continue }
            if n == 0 || errno == EAGAIN || errno == EWOULDBLOCK { return total }
            if errno == EINTR { continue }
            throw NSError(domain: "test", code: 7, userInfo: [NSLocalizedDescriptionKey: "read() errno \(errno)"])
        }
    }

    private func readBrainBusEvent(fd: Int32, matching type: String, timeout: TimeInterval = 5.0) throws -> [String: Any] {
        let deadline = Date().addingTimeInterval(timeout)
        var buffer = Data()
        var readBuf = [UInt8](repeating: 0, count: 65536)
        while Date() < deadline {
            while let newlineIndex = buffer.firstIndex(of: 0x0A) {
                let line = Data(buffer[..<newlineIndex])
                buffer.removeSubrange(buffer.startIndex...newlineIndex)
                guard !line.isEmpty else { continue }
                let message = try JSONSerialization.jsonObject(with: line) as? [String: Any] ?? [:]
                let params = message["params"] as? [String: Any]
                if params?["type"] as? String == type {
                    return message
                }
            }

            let n = read(fd, &readBuf, readBuf.count)
            if n > 0 {
                buffer.append(contentsOf: readBuf[0..<n])
            } else if n == 0 {
                break
            } else if errno != EAGAIN && errno != EINTR && errno != EWOULDBLOCK {
                break
            }
            Thread.sleep(forTimeInterval: 0.01)
        }
        throw NSError(domain: "test", code: 6, userInfo: [NSLocalizedDescriptionKey: "Timeout reading brain bus event \(type)"])
    }

    private func readMCPMessage(fd: Int32, timeout: TimeInterval = 5.0) throws -> [String: Any] {
        return try readMCPMessages(fd: fd, expectedCount: 1, timeout: timeout).first ?? [:]
    }

    private func readMCPMessages(fd: Int32, expectedCount: Int, timeout: TimeInterval = 5.0) throws -> [[String: Any]] {
        var buffer = unreadMCPBytes.removeValue(forKey: fd) ?? Data()
        defer { unreadMCPBytes[fd] = buffer }
        var readBuf = [UInt8](repeating: 0, count: 65536)
        let deadline = Date().addingTimeInterval(timeout)
        var messages: [[String: Any]] = []

        while Date() < deadline {
            while let headerEnd = buffer.range(of: Data("\r\n\r\n".utf8)) {
                let headerStr = String(data: buffer[buffer.startIndex..<headerEnd.lowerBound], encoding: .utf8) ?? ""
                guard let clLine = headerStr.split(separator: "\r\n").first(where: { $0.hasPrefix("Content-Length:") }) else {
                    break
                }
                let headerParts = clLine.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
                guard headerParts.count == 2,
                      let cl = Int(headerParts[1].trimmingCharacters(in: .whitespaces)),
                      cl >= 0 else {
                    throw NSError(
                        domain: "test",
                        code: 5,
                        userInfo: [NSLocalizedDescriptionKey: "Malformed Content-Length header"]
                    )
                }
                let bodyStart = headerEnd.upperBound
                guard buffer.count >= bodyStart + cl else {
                    break
                }
                let bodyData = buffer[bodyStart..<(bodyStart + cl)]
                let message = try JSONSerialization.jsonObject(with: bodyData) as? [String: Any] ?? [:]
                messages.append(message)
                buffer.removeSubrange(buffer.startIndex..<(bodyStart + cl))
                if messages.count == expectedCount {
                    return messages
                }
            }
            let n = read(fd, &readBuf, readBuf.count)
            if n > 0 {
                buffer.append(contentsOf: readBuf[0..<n])
                continue
            } else if n == 0 {
                break // EOF
            } else if errno != EAGAIN && errno != EINTR && errno != EWOULDBLOCK {
                break
            }
            Thread.sleep(forTimeInterval: 0.01)
        }

        throw NSError(domain: "test", code: 4, userInfo: [NSLocalizedDescriptionKey: "Timeout reading response"])
    }

    private func sendLineJSON(_ object: [String: Any], to handle: FileHandle) throws {
        let data = try JSONSerialization.data(withJSONObject: object)
        handle.write(data)
        handle.write(Data([0x0A]))
    }

    private func readLineJSON(from handle: FileHandle, timeout: TimeInterval = 5.0) throws -> [String: Any] {
        let deadline = Date().addingTimeInterval(timeout)
        var buffer = Data()
        let fd = handle.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        var readBuf = [UInt8](repeating: 0, count: 4096)
        while Date() < deadline {
            let count = read(fd, &readBuf, readBuf.count)
            if count > 0 {
                buffer.append(contentsOf: readBuf[0..<count])
                if let newlineIndex = buffer.firstIndex(of: 0x0A) {
                    let line = buffer[..<newlineIndex]
                    return try JSONSerialization.jsonObject(with: line) as? [String: Any] ?? [:]
                }
            } else if count == 0 {
                Thread.sleep(forTimeInterval: 0.01)
            } else {
                if errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR {
                    break
                }
                Thread.sleep(forTimeInterval: 0.01)
            }
        }
        throw NSError(domain: "test", code: 5, userInfo: [NSLocalizedDescriptionKey: "Timeout reading line JSON"])
    }

    // MARK: - Issue #726 — tool descriptions must survive every profile x framing

    /// Fetches tools/list over a REAL socket in the given framing, returning the
    /// tools plus the exact byte count that went over the wire. Unit tests at
    /// `router.handle()` sit one layer above the raw-line compaction and stayed
    /// green while the wire was wrong twice — these assertions run on the wire.
    private func wireToolsList(
        palette: WirePalette,
        framing: WireFraming
    ) throws -> (tools: [[String: Any]], byteCount: Int) {
        restartServer(profile: palette.serverProfile)
        let fd = try connectClient()
        defer { close(fd) }

        var nextID = 1
        // `trailingNotifications` frames follow the answer (expand_palette sends
        // notifications/tools/list_changed); they are read in the same call because
        // the newline reader drops whatever is left in its buffer.
        func exchange(
            _ request: [String: Any],
            trailingNotifications: Int = 0
        ) throws -> (json: [String: Any], byteCount: Int) {
            var payload = request
            payload["id"] = nextID
            nextID += 1
            switch framing {
            case .contentLength:
                try sendMCPRequest(on: fd, request: payload)
                let json = try readMCPMessages(fd: fd, expectedCount: 1 + trailingNotifications)[0]
                let encoded = try MCPFraming.encodeJSONResponse(json)
                return (json, encoded.count)
            case .newline:
                try sendRawLineJSON(on: fd, object: payload)
                let line = try readRawLineJSONLines(fd: fd, count: 1 + trailingNotifications)[0]
                let json = try JSONSerialization.jsonObject(with: line) as? [String: Any] ?? [:]
                // +1 for the delimiter newline the server appends.
                return (json, line.count + 1)
            }
        }

        _ = try exchange([
            "jsonrpc": "2.0",
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "wire-\(palette.rawValue)-\(framing.rawValue)", "version": "1.0"],
            ],
        ])

        if palette.requiresExpansion {
            let expansion = try exchange([
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": ["name": "expand_palette", "arguments": [:] as [String: Any]],
            ], trailingNotifications: 1)
            XCTAssertNil(expansion.json["error"], "expand_palette should succeed on the core profile")
        }

        let listed = try exchange(["jsonrpc": "2.0", "method": "tools/list"])
        let tools = (listed.json["result"] as? [String: Any])?["tools"] as? [[String: Any]] ?? []
        return (tools, listed.byteCount)
    }

    func testEveryToolCarriesADescriptionOnEveryProfileAndFraming() throws {
        for framing in WireFraming.allCases {
            for palette in WirePalette.allCases {
                let label = "palette=\(palette.rawValue) framing=\(framing.rawValue)"
                let listed = try wireToolsList(palette: palette, framing: framing)

                print("[#726] \(label) tools=\(listed.tools.count) bytes=\(listed.byteCount)")

                XCTAssertFalse(listed.tools.isEmpty, "\(label): tools/list returned no tools")
                let expectedCount = palette == .core ? 5 : 16
                XCTAssertEqual(listed.tools.count, expectedCount, "\(label): unexpected tool count")

                for tool in listed.tools {
                    let name = tool["name"] as? String ?? "unknown"
                    let description = tool["description"] as? String
                    XCTAssertNotNil(
                        description,
                        "\(label): \(name) reached the agent with NO description — descriptions are the contract (#726)"
                    )
                    XCTAssertFalse(
                        (description ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                        "\(label): \(name) reached the agent with an EMPTY description (#726)"
                    )
                }
            }
        }
    }

    func testRawLineToolsListStaysUnderTheChunkLimitOnEveryProfile() throws {
        for palette in WirePalette.allCases {
            let listed = try wireToolsList(palette: palette, framing: .newline)
            XCTAssertLessThan(
                listed.byteCount,
                8192,
                "palette=\(palette.rawValue): raw newline tools/list must fit Claude Desktop's 8192-byte MCPB chunk"
            )
        }
    }

    /// Etan, 2026-08-19: brain_store must be a default (core) tool whose description
    /// is on the wire at boot with no expand_palette call, in BOTH framings.
    func testBrainStoreIsInTheDefaultPaletteWithItsDescriptionOnBoot() throws {
        for framing in WireFraming.allCases {
            let listed = try wireToolsList(palette: .core, framing: framing)
            let store = listed.tools.first { ($0["name"] as? String) == "brain_store" }
            XCTAssertNotNil(store, "framing=\(framing.rawValue): brain_store must be in the boot palette")
            let description = (store?["description"] as? String) ?? ""
            XCTAssertFalse(
                description.isEmpty,
                "framing=\(framing.rawValue): brain_store's description must be present on boot"
            )
            XCTAssertTrue(
                description.contains("STORED"),
                "framing=\(framing.rawValue): brain_store must carry its outcome contract on boot"
            )
        }
    }

    /// Rung 2 of the ladder: a payload too big even without annotations/schema prose
    /// must SHORTEN descriptions with an explicit notice, never silently drop them.
    func testOversizedRawToolsListTruncatesDescriptionsWithAnExplicitNotice() throws {
        let longDescription = String(repeating: "contract sentence. ", count: 40)
        let tools: [[String: Any]] = (0..<40).map { index in
            [
                "name": "tool_\(index)",
                "description": longDescription,
                "annotations": ["readOnlyHint": true] as [String: Any],
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "query": ["type": "string", "description": longDescription] as [String: Any],
                    ] as [String: Any],
                ] as [String: Any],
            ]
        }
        let response: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 1,
            "result": ["tools": tools] as [String: Any],
        ]

        let encoded = try XCTUnwrap(BrainBarServer.encodeRawJSONResponse(response))
        XCTAssertLessThan(encoded.count, 8192, "the ladder should land under the chunk limit")

        let decoded = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        )
        let result = try XCTUnwrap(decoded["result"] as? [String: Any])
        let decodedTools = try XCTUnwrap(result["tools"] as? [[String: Any]])
        XCTAssertEqual(decodedTools.count, 40, "no tool may be dropped to fit")

        for tool in decodedTools {
            let description = (tool["description"] as? String) ?? ""
            XCTAssertFalse(
                description.isEmpty,
                "\(tool["name"] ?? "unknown") lost its description instead of being truncated (#726)"
            )
            XCTAssertTrue(
                description.hasSuffix("…[truncated]"),
                "a shortened description must say so"
            )
            XCTAssertNil(tool["annotations"], "annotations drop before descriptions")
        }

        let meta = try XCTUnwrap(result["_meta"] as? [String: Any])
        let notice = try XCTUnwrap(meta["brainlayer/descriptionsTruncated"] as? [String: Any])
        XCTAssertEqual((notice["tools"] as? [String])?.count, 40, "the notice must name what was shortened")
        XCTAssertEqual(notice["limitBytes"] as? Int, 8192)
        XCTAssertNotNil(notice["reason"] as? String)
    }

    func testOverLimitRawToolsListAlreadyAtDescriptionFloorEmitsNotice() throws {
        let shortDescription = "Short tool contract."
        let tools: [[String: Any]] = (0..<617).map { index in
            [
                "name": "floor_tool_\(index)",
                "description": shortDescription,
                "inputSchema": ["type": "object"] as [String: Any],
            ]
        }
        let response: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 1,
            "result": ["tools": tools] as [String: Any],
        ]

        let encoded = try XCTUnwrap(BrainBarServer.encodeRawJSONResponse(response))
        XCTAssertGreaterThanOrEqual(encoded.count, 8192, "the floor case must remain over the limit")

        let decoded = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        )
        let result = try XCTUnwrap(decoded["result"] as? [String: Any])
        let decodedTools = try XCTUnwrap(result["tools"] as? [[String: Any]])
        XCTAssertEqual(decodedTools.count, tools.count, "the floor path must preserve every tool")
        XCTAssertTrue(decodedTools.allSatisfy { ($0["description"] as? String) == shortDescription })

        let meta = try XCTUnwrap(result["_meta"] as? [String: Any])
        let notice = try XCTUnwrap(meta["brainlayer/descriptionsTruncated"] as? [String: Any])
        XCTAssertEqual(notice["budgetChars"] as? Int, 48)
        XCTAssertEqual(notice["tools"] as? [String], [])
        XCTAssertNotNil(notice["reason"] as? String)
    }

    /// The shipped palette must fit rung 1 — full descriptions, no truncation at all.
    /// If a new tool pushes the raw line over, this fails LOUDLY here instead of
    /// quietly shipping shortened contracts to every agent.
    func testShippedPalettesFitWithoutAnyDescriptionTruncation() throws {
        for palette in WirePalette.allCases {
            _ = try wireToolsList(palette: palette, framing: .newline)
        }

        // Re-fetch full with the raw notice visible.
        restartServer(profile: "full")
        let fd = try connectClient()
        defer { close(fd) }
        try sendRawLineJSON(on: fd, object: [
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "headroom", "version": "1.0"],
            ],
        ])
        _ = try readRawLineJSONData(fd: fd)
        try sendRawLineJSON(on: fd, object: ["jsonrpc": "2.0", "id": 2, "method": "tools/list"])
        let line = try readRawLineJSONData(fd: fd)
        let response = try XCTUnwrap(try JSONSerialization.jsonObject(with: line) as? [String: Any])
        let result = try XCTUnwrap(response["result"] as? [String: Any])

        XCTAssertNil(
            (result["_meta"] as? [String: Any])?["brainlayer/descriptionsTruncated"],
            "the shipped palette must fit with FULL descriptions; shorten descriptions rather than "
                + "letting the ladder truncate them (#726)"
        )
        for tool in (result["tools"] as? [[String: Any]]) ?? [] {
            XCTAssertFalse(
                ((tool["description"] as? String) ?? "").hasSuffix("…[truncated]"),
                "\(tool["name"] ?? "unknown") shipped a truncated description"
            )
        }
        print("[#726] shipped full raw-line bytes=\(line.count + 1)")
    }
}

private enum WireFraming: String, CaseIterable {
    case contentLength
    case newline
}

private enum WirePalette: String, CaseIterable {
    case core
    case expanded
    case full

    var serverProfile: String { self == .full ? "full" : "core" }
    var requiresExpansion: Bool { self == .expanded }
}
