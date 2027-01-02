import Darwin
import SQLite3
import XCTest
@testable import BrainBar

final class HybridSearchHelperClientTests: XCTestCase {
    deinit {}

    func testResolvePythonExecutableUsesInstallTimeRepoRoot() throws {
        let repoRoot = brainBarTestTemporaryPath() + "brainbar-helper-repo-\(UUID().uuidString)"
        let pythonPath = "\(repoRoot)/.venv/bin/python"
        try FileManager.default.createDirectory(
            atPath: "\(repoRoot)/.venv/bin",
            withIntermediateDirectories: true
        )
        FileManager.default.createFile(atPath: pythonPath, contents: Data("#!/bin/sh\n".utf8))
        chmod(pythonPath, 0o755)
        defer { try? FileManager.default.removeItem(atPath: repoRoot) }

        let resolved = HybridSearchHelperClient.resolvePythonExecutable(environment: [
            "BRAINLAYER_REPO_ROOT": repoRoot,
            "PATH": "/nonexistent"
        ])

        XCTAssertEqual(resolved, pythonPath)
    }

    func testResolvePythonExecutablePrefersHomebrewVenvOverBarePython3() throws {
        // On a Homebrew clone with no repo checkout, bare `python3` on PATH is the
        // system interpreter (e.g. python3.14) that lacks the `brainlayer` module.
        // The formula venv at <prefix>/opt/brainlayer/libexec/venv/bin/python MUST win.
        let prefix = brainBarTestTemporaryPath() + "brainbar-brew-\(UUID().uuidString)"
        let venvPython = "\(prefix)/opt/brainlayer/libexec/venv/bin/python"
        try FileManager.default.createDirectory(
            atPath: "\(prefix)/opt/brainlayer/libexec/venv/bin",
            withIntermediateDirectories: true
        )
        FileManager.default.createFile(atPath: venvPython, contents: Data("#!/bin/sh\n".utf8))
        chmod(venvPython, 0o755)

        let pathDir = brainBarTestTemporaryPath() + "brainbar-brew-path-\(UUID().uuidString)"
        let barePython3 = "\(pathDir)/python3"
        try FileManager.default.createDirectory(atPath: pathDir, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: barePython3, contents: Data("#!/bin/sh\n".utf8))
        chmod(barePython3, 0o755)

        defer {
            try? FileManager.default.removeItem(atPath: prefix)
            try? FileManager.default.removeItem(atPath: pathDir)
        }

        let resolved = HybridSearchHelperClient.resolvePythonExecutable(environment: [
            "HOMEBREW_PREFIX": prefix,
            "PATH": pathDir
        ])

        XCTAssertEqual(resolved, venvPython)
    }

    func testResolvePythonPathPrefersInstalledPackageWhenUnset() throws {
        let repoRoot = brainBarTestTemporaryPath() + "brainbar-helper-src-\(UUID().uuidString)"
        try FileManager.default.createDirectory(
            atPath: "\(repoRoot)/src",
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(atPath: repoRoot) }

        let resolved = HybridSearchHelperClient.resolvePythonPath(environment: [
            "BRAINLAYER_REPO_ROOT": repoRoot
        ])

        XCTAssertNil(resolved)
    }

    func testResolvePythonPathUsesRepoSourceDirectoryOnlyWhenFallbackRequested() throws {
        let repoRoot = brainBarTestTemporaryPath() + "brainbar-helper-src-\(UUID().uuidString)"
        try FileManager.default.createDirectory(
            atPath: "\(repoRoot)/src",
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(atPath: repoRoot) }

        let resolved = HybridSearchHelperClient.resolvePythonPath(environment: [
            "BRAINLAYER_REPO_ROOT": repoRoot,
            "BRAINLAYER_SOURCE_FALLBACK": "1"
        ])

        XCTAssertEqual(resolved, "\(repoRoot)/src")
    }

    func testResolvePythonPathPreservesExistingPythonPath() throws {
        let resolved = HybridSearchHelperClient.resolvePythonPath(environment: [
            "PYTHONPATH": "/custom/pythonpath",
            "BRAINLAYER_REPO_ROOT": "/ignored"
        ])

        XCTAssertEqual(resolved, "/custom/pythonpath")
    }

    func testSearchReportsLaunchFailureWithoutSocketRetry() throws {
        let client = HybridSearchHelperClient(
            socketPath: "/tmp/bb-missing-\(UUID().uuidString).sock",
            dbPath: "/tmp/brainlayer-test.db",
            pythonExecutable: "/no/such/python",
            environment: [:]
        )

        do {
            _ = try client.search(arguments: ["query": "techgym speakers workshop"])
            XCTFail("Expected launch failure")
        } catch let error as HybridSearchHelperError {
            guard case .launch = error else {
                return XCTFail("Expected launch error, got \(error)")
            }
        }
    }

    func testSearchRejectsTooLongSocketPathBeforeLaunch() throws {
        let longPath = "/tmp/" + String(repeating: "x", count: 200) + ".sock"
        let client = HybridSearchHelperClient(
            socketPath: longPath,
            dbPath: "/tmp/brainlayer-test.db",
            pythonExecutable: "/no/such/python",
            environment: [:]
        )

        do {
            _ = try client.search(arguments: ["query": "techgym speakers workshop"])
            XCTFail("Expected socket path validation failure")
        } catch let error as HybridSearchHelperError {
            guard case .socketPathTooLong(let path) = error else {
                return XCTFail("Expected socket path error, got \(error)")
            }
            XCTAssertEqual(path, longPath)
        }
    }

    func testConfigureSocketTimeoutsMakesReadsFinite() throws {
        var fds: [Int32] = [0, 0]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
        defer {
            close(fds[0])
            close(fds[1])
        }

        try HybridSearchHelperClient.configureSocketTimeouts(fd: fds[0], timeout: 0.05)

        var byte = UInt8(0)
        let startedAt = Date()
        let count = read(fds[0], &byte, 1)
        let elapsed = Date().timeIntervalSince(startedAt)

        XCTAssertEqual(count, -1)
        XCTAssertTrue(errno == EAGAIN || errno == EWOULDBLOCK)
        XCTAssertLessThan(elapsed, 1.0)
    }

    func testConfigureNoSigpipeAcceptsOpenUnixSocket() throws {
        var fds: [Int32] = [0, 0]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
        defer {
            close(fds[0])
            close(fds[1])
        }

        try HybridSearchHelperClient.configureNoSigpipe(fd: fds[0])

        var value: Int32 = 0
        var length = socklen_t(MemoryLayout<Int32>.size)
        XCTAssertEqual(getsockopt(fds[0], SOL_SOCKET, SO_NOSIGPIPE, &value, &length), 0)
        XCTAssertEqual(value, 1)
    }

    /// The production server passes its budget explicitly, so it must be the router's measured default.
    /// #1725 raised MCPRouter's default to 6s, but BrainBarServer still passed 0.8s: installed 1.5.94
    /// served 0/20 live agent searches through hybrid (budget_exceeded, then helper_busy cascades).
    func testProductionServerUsesTheRouterHybridBudget() {
        XCTAssertEqual(BrainBarServer.hybridSearchBudgetSeconds, MCPRouter.defaultHybridSearchBudget)
        XCTAssertGreaterThanOrEqual(BrainBarServer.hybridSearchBudgetSeconds, 6.0)
    }

    func testBrainBarHelperSocketTimeoutIsDecoupledFromSearchBudget() {
        XCTAssertGreaterThan(
            BrainBarServer.hybridHelperSocketIOTimeoutSeconds,
            BrainBarServer.hybridSearchBudgetSeconds * 10
        )
    }

    private func holdUpdateLock(_ fixture: FakeHybridHelperFixture) throws -> Int32 {
        let fd = open(fixture.directory.path + "/update-custody.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            close(fd)
            throw POSIXError(.EAGAIN)
        }
        return fd
    }

    func testWarmupResumesAfterUpdateWithoutSearch() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let fd = try holdUpdateLock(fixture)
        defer { close(fd) }
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath, pythonExecutable: fixture.executablePath,
            environment: [:], readinessTimeout: 10, readinessProbeInterval: 0.02, updateRoot: fixture.directory.path
        )
        defer { client.stop() }
        client.startWarming()
        XCTAssertFalse(client.isRunning) // Serial queue barrier after the first attempt.
        XCTAssertEqual(flock(fd, LOCK_UN), 0)
        XCTAssertTrue(waitUntil(timeout: 15) { client.isReady })
        XCTAssertTrue(client.isRunning)
    }

    // Injected retry clock tests
    private final class RetryClock: @unchecked Sendable {
        private let lock = NSLock()
        private var now: TimeInterval = 0
        private var exits: [String] = []
        func uptime() -> TimeInterval { lock.withLock { now } }
        func advance(_ seconds: TimeInterval) { lock.withLock { now += seconds } }
        func logExit(_ message: String) { lock.withLock { exits.append(message) } }
        var messages: [String] { lock.withLock { exits } }
        private var pending: [(DispatchQueue, TimeInterval, DispatchWorkItem)] = []

        func schedule(_ queue: DispatchQueue, _ delay: TimeInterval, _ item: DispatchWorkItem) {
            lock.withLock { pending.append((queue, delay, item)) }
        }

        func take() throws -> (DispatchQueue, TimeInterval, DispatchWorkItem) {
            try lock.withLock {
                XCTAssertEqual(pending.count, 1)
                return try XCTUnwrap(pending.isEmpty ? nil : pending.removeFirst())
            }
        }

        var isEmpty: Bool { lock.withLock { pending.isEmpty } }
    }

    private func withDeferredWarmup(
        warmDelay: TimeInterval = 0,
        readinessTimeout: TimeInterval = 10,
        fromSearch: Bool = false,
        _ body: (HybridSearchHelperClient, RetryClock, Int32, FakeHybridHelperFixture) throws -> Void
    ) throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: warmDelay)
        defer { fixture.cleanup() }
        let fd = try holdUpdateLock(fixture)
        defer { close(fd) }
        let clock = RetryClock()
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath, pythonExecutable: fixture.executablePath,
            environment: [:], readinessTimeout: readinessTimeout, readinessProbeInterval: 0.02, updateRoot: fixture.directory.path,
            scheduleWarmupRetry: clock.schedule
        )
        defer { client.stop() }
        if fromSearch {
            XCTAssertThrowsError(try client.search(arguments: ["query": "blocked"]))
        } else {
            client.startWarming()
        }
        XCTAssertFalse(client.isRunning)
        try body(client, clock, fd, fixture)
    }

    func testBlockedSearchSchedulesOnlyOneRetry() throws {
        try withDeferredWarmup(fromSearch: true) { client, clock, fd, _ in
            XCTAssertFalse(clock.isEmpty)
            XCTAssertThrowsError(try client.search(arguments: ["query": "still blocked"]))
            let (queue, delay, item) = try clock.take()
            XCTAssertEqual(delay, 2)
            XCTAssertEqual(flock(fd, LOCK_UN), 0)
            queue.async(execute: item)
            XCTAssertTrue(waitUntil(timeout: 15) { client.isReady })
            XCTAssertTrue(clock.isEmpty)
        }
    }

    func testFirstWarmupTimeoutAfterUpdateDoesNotScheduleRestart() throws {
        try withDeferredWarmup(readinessTimeout: 1) { client, clock, fd, fixture in
            try Data().write(to: fixture.directory.appendingPathComponent("unready"))
            let (queue, _, retry) = try clock.take()
            XCTAssertEqual(flock(fd, LOCK_UN), 0)
            queue.async(execute: retry)
            XCTAssertTrue(client.isRunning)
            XCTAssertTrue(waitUntil(timeout: 4) { !client.isRunning })
            XCTAssertFalse(client.isReady)
            XCTAssertTrue(clock.isEmpty)
        }
    }

    func testStopBetweenProbesAfterSecondWarmupRequest() throws {
        try withDeferredWarmup(warmDelay: 1) { client, clock, fd, fixture in
            let (queue, _, item) = try clock.take()
            XCTAssertEqual(flock(fd, LOCK_UN), 0)
            queue.async(execute: item)
            XCTAssertTrue(waitUntil(timeout: 15) { client.isRunning })
            XCTAssertFalse(client.isReady)
            client.startWarming()
            let elapsed = ContinuousClock().measure { client.stop() }
            XCTAssertLessThan(elapsed, .milliseconds(800))
            XCTAssertFalse(client.isRunning)
            XCTAssertFalse(client.isReady)
            let starts = fixture.directory.appendingPathComponent("starts")
            if FileManager.default.fileExists(atPath: starts.path) {
                let count = try String(contentsOf: starts, encoding: .utf8)
                XCTAssertTrue(count.isEmpty || count == "x")
            }
            XCTAssertTrue(clock.isEmpty)
        }
    }

    func testStopCancelsDeferredWarmup() throws {
        try withDeferredWarmup { client, clock, fd, _ in
            let (queue, _, item) = try clock.take()
            client.stop()
            XCTAssertTrue(item.isCancelled)
            XCTAssertEqual(flock(fd, LOCK_UN), 0)
            queue.async(execute: item)
            XCTAssertFalse(client.isRunning)
            XCTAssertTrue(clock.isEmpty)
        }
    }

    func testSearchWinsDeferredWarmup() throws {
        try withDeferredWarmup { client, clock, fd, fixture in
            let (queue, _, item) = try clock.take()
            XCTAssertEqual(flock(fd, LOCK_UN), 0)
            let router = MCPRouter(hybridSearchClient: client)
            XCTAssertNil(try router.hybridSearchWithinBudget(arguments: ["query": "early"]))
            XCTAssertTrue(waitUntil(timeout: 15) { client.isReady })
            XCTAssertTrue(item.isCancelled)
            queue.async(execute: item)
            XCTAssertEqual(try client.search(arguments: ["query": "later"]).text, "fake hybrid result")
            XCTAssertEqual(try String(contentsOf: fixture.directory.appendingPathComponent("starts"), encoding: .utf8), "x")
            XCTAssertTrue(clock.isEmpty)
        }
    }

    func testPersistentUpdateSlowsToOneAttemptPerMinute() throws {
        try withDeferredWarmup { client, clock, _, _ in
            for attempt in 1...302 {
                let (queue, delay, item) = try clock.take()
                XCTAssertEqual(delay, attempt <= 300 ? 2 : 60)
                queue.async(execute: item)
                XCTAssertFalse(client.isRunning)
            }
        }
    }
    // End injected retry clock tests

    private func withReadyHelper(
        socketTimeout: TimeInterval = 2, readinessTimeout: TimeInterval = 10,
        _ body: (HybridSearchHelperClient, RetryClock, FakeHybridHelperFixture) throws -> Void
    ) throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let clock = RetryClock()
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath, pythonExecutable: fixture.executablePath,
            environment: [:], socketIOTimeout: socketTimeout, readinessTimeout: readinessTimeout,
            readinessProbeInterval: 0.02, updateRoot: fixture.directory.path,
            scheduleWarmupRetry: clock.schedule, uptime: clock.uptime, logExit: clock.logExit
        )
        defer { client.stop() }
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
        try body(client, clock, fixture)
    }

    // A control request to the fixture, outside the search path. EOF acknowledges exit.
    private func endHelper(_ client: HybridSearchHelperClient) {
        XCTAssertThrowsError(try client.sendRequest(method: "exit75", arguments: nil, timeout: 2)) {
            guard case HybridSearchHelperError.invalidResponse = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertTrue(waitUntil(timeout: 5) { !client.isRunning })
    }

    func testUnexpectedExitWarmsWithoutSearchAndBacksOff() throws {
        try withReadyHelper(readinessTimeout: 1) { client, clock, fixture in
            for delay in [1.0, 5, 30, 60] {
                endHelper(client)
                XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
                XCTAssertFalse(client.isReady)
                let (queue, actual, item) = try clock.take()
                XCTAssertEqual(actual, delay)
                if delay > 1 {
                    client.startWarming()
                    XCTAssertThrowsError(try client.search(arguments: ["query": "during pause"]))
                    XCTAssertFalse(client.isRunning)
                }
                queue.async(execute: item)
                XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
                XCTAssertTrue(clock.isEmpty)
            }
            let db = BrainDatabase(path: fixture.dbPath)
            defer { db.close(); removeBrainBarTestDatabase(fixture.dbPath) }
            let router = MCPRouter(hybridSearchClient: client)
            router.setDatabase(db)
            for count in [5, 6] {
                endHelper(client)
                XCTAssertTrue(waitUntil(timeout: 3) { client.processForTesting == nil })
                XCTAssertTrue(clock.isEmpty)
                guard clock.isEmpty else { return }
                XCTAssertEqual(clock.messages.filter { $0.contains("stopped automatic restarts") }.count, 1)
                XCTAssertTrue(clock.messages.contains { $0.contains("count=5") })
                if count == 6 {
                    let hold = fixture.directory.appendingPathComponent("unready")
                    try Data().write(to: hold)
                    XCTAssertThrowsError(try router.hybridSearchWithinBudget(arguments: ["query": "slow"]))
                    XCTAssertFalse(client.isRunning) // Queue barrier after the on-demand readiness timeout.
                    XCTAssertTrue(clock.isEmpty)
                    XCTAssertTrue(clock.messages.last?.contains("retired: notReady") == true)
                    try FileManager.default.removeItem(at: hold)
                }
                XCTAssertThrowsError(try router.hybridSearchWithinBudget(arguments: ["query": "wake"]))
                XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
                XCTAssertEqual(try String(contentsOf: fixture.directory.appendingPathComponent("starts"), encoding: .utf8),
                               String(repeating: "x", count: count == 5 ? 6 : 8))
            }
            clock.advance(300)
            endHelper(client)
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            XCTAssertEqual(try clock.take().1, 1)
        }
    }

    func testUnexpectedExitRouterDistinguishesWarmupLossAndCustody() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let db = BrainDatabase(path: fixture.dbPath)
        defer { db.close(); removeBrainBarTestDatabase(fixture.dbPath) }
        let clock = RetryClock()
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath, pythonExecutable: fixture.executablePath,
            environment: [:], readinessProbeInterval: 0.02, updateRoot: fixture.directory.path,
            scheduleWarmupRetry: clock.schedule
        )
        defer { client.stop() }
        let router = MCPRouter(hybridSearchClient: client)
        router.setDatabase(db)
        func search(_ reason: String?) throws -> String {
            let response = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "_meta": ["brainlayer/timing": true], "arguments": ["query": "fixture"]]])
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            let route = try XCTUnwrap(result["_meta"] as? [String: Any])
            XCTAssertEqual(route["s"] as? String, reason == nil ? "h" : "l")
            XCTAssertEqual(route["why"] as? String, reason)
            return try toolText(response)
        }
        let cold = try search("not_ready")
        XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
        endHelper(client)
        XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
        XCTAssertEqual(try search("helper_error"), cold)
        let fd = try holdUpdateLock(fixture)
        defer { close(fd) }
        _ = try search("helper_updating")
        XCTAssertEqual(flock(fd, LOCK_UN), 0)
        let (queue, _, retry) = try clock.take()
        queue.async(execute: retry)
        XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
        XCTAssertTrue(try search(nil).contains("fake hybrid result"))
    }

    func testUnexpectedExitDuringReplacementPollingSchedulesOnce() throws {
        try withReadyHelper { client, clock, fixture in
            try Data().write(to: fixture.directory.appendingPathComponent("unready"))
            endHelper(client)
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            let (queue, _, retry) = try clock.take()
            queue.async(execute: retry)
            let child = try XCTUnwrap(client.processForTesting)
            XCTAssertFalse(client.isReady)
            child.terminate()
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            child.terminationHandler?(child)
            queue.sync {}
            XCTAssertEqual(try clock.take().1, 5)
        }
    }

    func testUnexpectedExitLogsOnlyStatusAndLifetimeAndResetsAfterStableRun() throws {
        try withReadyHelper { client, clock, _ in
            clock.advance(7)
            endHelper(client)
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            let (queue, _, item) = try clock.take()
            queue.async(execute: item)
            XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
            clock.advance(301)
            try XCTUnwrap(client.processForTesting).terminate()
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            XCTAssertEqual(try clock.take().1, 1)
            XCTAssertEqual(clock.messages, [
                "[BrainBar] Hybrid search helper stopped itself after a request that hung: exit=75 lived=7s",
                "[BrainBar] Hybrid search helper ended unexpectedly: signal=\(SIGTERM) lived=301s",
            ])
        }
    }

    func testUnexpectedExitDuringSearchPreservesErrorAndRecovers() throws {
        try withReadyHelper { client, clock, _ in
            XCTAssertThrowsError(try client.search(arguments: ["query": "exit75"])) {
                guard case HybridSearchHelperError.invalidResponse = $0 else { return XCTFail("\($0)") }
            }
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            let (queue, delay, restart) = try clock.take()
            XCTAssertEqual(delay, 1)
            XCTAssertEqual(clock.messages, ["[BrainBar] Hybrid search helper stopped itself after a request that hung: exit=75 lived=0s"])
            queue.async(execute: restart)
            XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
            XCTAssertEqual(try client.search(arguments: ["query": "after"]).text, "fake hybrid result")
        }
    }

    private func checkExitOrder(callbackFirst: Bool) throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let clock = RetryClock()
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath, pythonExecutable: fixture.executablePath,
            environment: [:], readinessProbeInterval: 0.02, updateRoot: fixture.directory.path,
            scheduleWarmupRetry: clock.schedule, scheduleExitCheck: clock.schedule,
            uptime: clock.uptime, logExit: clock.logExit
        )
        defer { client.stop() }
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
        let child = try XCTUnwrap(client.processForTesting)
        let deliver = try XCTUnwrap(child.terminationHandler)
        child.terminationHandler = nil
        // Split EOF and process death so the search always queues its grace check.
        XCTAssertThrowsError(try client.search(arguments: ["query": "emptyreply"])) {
            guard case HybridSearchHelperError.invalidResponse = $0 else { return XCTFail("\($0)") }
        }
        let (queue, grace, check) = try clock.take()
        XCTAssertEqual(grace, 0.1)
        child.terminate()
        XCTAssertTrue(waitUntil(timeout: 3) { !child.isRunning })
        if callbackFirst { deliver(child) }
        queue.async(execute: check)
        if !callbackFirst { deliver(child) }
        queue.sync {}
        XCTAssertEqual(clock.messages, ["[BrainBar] Hybrid search helper ended unexpectedly: signal=\(SIGTERM) lived=0s"])
        let (_, delay, restart) = try clock.take()
        XCTAssertEqual(delay, 1)
        queue.async(execute: restart)
        XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
    }

    func testUnexpectedExitCallbackFirst() throws { try checkExitOrder(callbackFirst: true) }
    func testUnexpectedExitGraceCheckFirst() throws { try checkExitOrder(callbackFirst: false) }

    private func checkRetirement(query: String, stop: Bool) throws {
        try withReadyHelper(socketTimeout: 0.25) { client, clock, fixture in
            let first = try XCTUnwrap(client.processForTesting)
            let deliver = first.terminationHandler
            first.terminationHandler = nil
            clock.advance(12)
            let reason = query == "emptyreply" ? "invalidResponse" : "read(errno \(EAGAIN))"
            XCTAssertThrowsError(try client.search(arguments: ["query": query])) {
                XCTAssertEqual(HybridSearchHelperError.loggable($0), reason)
            }
            XCTAssertFalse(client.isReady)
            XCTAssertTrue(waitUntil(timeout: 5) { !client.isRunning })
            let (queue, delay, restart) = try clock.take()
            XCTAssertEqual(delay, 1)
            XCTAssertEqual(clock.messages, ["[BrainBar] Hybrid search helper retired: \(reason) lived=12s"])
            XCTAssertNotNil(client.recoveryError)
            if stop { client.stop() }
            queue.async(execute: restart)
            queue.sync {}
            if stop {
                XCTAssertTrue(restart.isCancelled)
                XCTAssertFalse(client.isRunning)
                return
            }
            XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
            deliver?(first)
            XCTAssertEqual(try client.search(arguments: ["query": "again"]).text, "fake hybrid result")
            XCTAssertEqual(clock.messages.count, 1)
            XCTAssertTrue(clock.isEmpty)
            XCTAssertEqual(try String(contentsOf: fixture.directory.appendingPathComponent("starts"), encoding: .utf8), "xx")
        }
    }

    func testRetirementAfterEOF() throws { try checkRetirement(query: "emptyreply", stop: false) }
    func testRetirementAfterTimeout() throws { try checkRetirement(query: "hang", stop: false) }
    func testRetirementStopAfterEOF() throws { try checkRetirement(query: "emptyreply", stop: true) }
    func testRetirementStopAfterTimeout() throws { try checkRetirement(query: "hang", stop: true) }

    private func checkReplacementTimeout(stop: Bool) throws {
        try withReadyHelper(readinessTimeout: 1) { client, clock, fixture in
            let hold = fixture.directory.appendingPathComponent("unready")
            try Data().write(to: hold)
            endHelper(client)
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            let (queue, delay, retry) = try clock.take()
            XCTAssertEqual(delay, 1)
            queue.async(execute: retry)
            let replacement = try XCTUnwrap(client.processForTesting)
            XCTAssertTrue(waitUntil(timeout: 4) { !client.isRunning })
            XCTAssertFalse(replacement.isRunning)
            XCTAssertNotNil(client.recoveryError)
            let (_, nextDelay, next) = try clock.take()
            XCTAssertEqual(nextDelay, 5)
            try FileManager.default.removeItem(at: hold)
            if stop { client.stop() }
            queue.async(execute: next)
            queue.sync {}
            if stop {
                XCTAssertTrue(next.isCancelled)
                XCTAssertFalse(client.isRunning)
            } else {
                XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
                XCTAssertEqual(try client.search(arguments: ["query": "after"]).text, "fake hybrid result")
            }
            XCTAssertTrue(clock.isEmpty)
            XCTAssertEqual(try String(contentsOf: fixture.directory.appendingPathComponent("starts"), encoding: .utf8),
                           stop ? "xx" : "xxx")
        }
    }

    func testRetirementAfterReplacementTimeout() throws { try checkReplacementTimeout(stop: false) }
    func testRetirementStopAfterReplacementTimeout() throws { try checkReplacementTimeout(stop: true) }

    func testUnexpectedExitDuringUpdateDefersToCustody() throws {
        try withReadyHelper { client, clock, fixture in
            let fd = try holdUpdateLock(fixture)
            defer { close(fd) }
            endHelper(client)
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            let (queue, _, restart) = try clock.take()
            queue.async(execute: restart)
            XCTAssertFalse(client.isRunning)
            let (_, delay, retry) = try clock.take()
            XCTAssertEqual(delay, 2)
            XCTAssertEqual(flock(fd, LOCK_UN), 0)
            queue.async(execute: retry)
            XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
        }
    }

    func testUnexpectedExitDiscoveredBySearchNeedsNoSecondWarmup() throws {
        try withReadyHelper { client, clock, fixture in
            let first = try XCTUnwrap(client.processForTesting)
            let deliver = first.terminationHandler
            first.terminationHandler = nil
            endHelper(client)
            XCTAssertTrue(client.isReady)
            XCTAssertThrowsError(try client.search(arguments: ["query": "first"])) {
                guard case HybridSearchHelperError.notReady = $0 else { return XCTFail("\($0)") }
            }
            let (queue, delay, item) = try clock.take()
            XCTAssertEqual(delay, 1)
            queue.async(execute: item)
            XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
            deliver?(first)
            XCTAssertEqual(try client.search(arguments: ["query": "second"]).text, "fake hybrid result")
            XCTAssertTrue(clock.isEmpty)
            XCTAssertEqual(try String(contentsOf: fixture.directory.appendingPathComponent("starts"), encoding: .utf8), "xx")
        }
    }

    func testUnexpectedExitCannotRestartAfterStop() throws {
        try withReadyHelper { client, clock, fixture in
            endHelper(client)
            XCTAssertTrue(waitUntil(timeout: 3) { !clock.isEmpty })
            let (queue, _, item) = try clock.take()
            client.stop()
            XCTAssertTrue(item.isCancelled)
            queue.async(execute: item)
            client.startWarming()
            XCTAssertFalse(client.isRunning)
            XCTAssertTrue(clock.isEmpty)
            XCTAssertEqual(try String(contentsOf: fixture.directory.appendingPathComponent("starts"), encoding: .utf8), "x")
        }
    }

    func testUnexpectedExitDeliveredAfterStopIsIgnored() throws {
        try withReadyHelper { client, clock, _ in
            let first = try XCTUnwrap(client.processForTesting)
            let deliver = first.terminationHandler
            first.terminationHandler = nil
            endHelper(client)
            client.stop()
            deliver?(first)
            XCTAssertFalse(client.isRunning)
            XCTAssertTrue(clock.isEmpty)
            XCTAssertTrue(clock.messages.isEmpty)
        }
    }

    func testStartWarmingMarksHelperReadyAfterStatusHandshake() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0.01, warmDelay: 0.15)
        defer { fixture.cleanup() }

        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath,
            dbPath: fixture.dbPath,
            pythonExecutable: fixture.executablePath,
            environment: [:],
            socketIOTimeout: 2.0,
            readinessTimeout: 2.0,
            readinessProbeInterval: 0.02
        )
        defer { client.stop() }

        client.startWarming()

        XCTAssertTrue(waitUntil(timeout: 2.0) { client.isReady })
        XCTAssertTrue(client.isRunning)

        let response = try client.search(arguments: ["query": "ready helper"])
        XCTAssertEqual(response.text, "fake hybrid result")
    }

    func testRouterHelperErrorFlagRequiresJSONBooleanTrue() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let db = BrainDatabase(path: fixture.dbPath)
        defer { db.close(); removeBrainBarTestDatabase(fixture.dbPath) }
        try db.insertChunk(
            id: "local-flag-hit", content: "flagfailure found locally", sessionId: "s1",
            project: "brainlayer", contentType: "assistant_text", importance: 7
        )
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath,
            pythonExecutable: fixture.executablePath, environment: [:],
            socketIOTimeout: 2, readinessTimeout: 5, readinessProbeInterval: 0.02
        )
        defer { client.stop() }
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 5) { client.isReady })
        let router = MCPRouter(hybridSearchClient: client, hybridSearchBudget: 2)
        router.setDatabase(db)

        func call(_ arguments: [String: Any]) -> [String: Any] {
            router.handle([
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "_meta": ["brainlayer/timing": true],
                           "arguments": arguments] as [String: Any]
            ])
        }

        func search(_ arguments: [String: Any]) throws -> (String, [String: Any]) {
            let response = call(arguments)
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertNotEqual(result["isError"] as? Bool, true)
            return try (toolText(response), XCTUnwrap(result["_meta"] as? [String: Any]))
        }

        let calls = fixture.directory.appendingPathComponent("searches")
        for query in ["missingflag", "flagfailure"] {
            for filtered in [false, true] {
                var arguments: [String: Any] = ["query": query, "num_results": -1]
                if filtered { arguments["importance_min"] = 3 }
                let response = call(arguments)
                let result = try XCTUnwrap(response["result"] as? [String: Any])
                XCTAssertEqual(result["isError"] as? Bool, true)
                let advice = "Error: Schema validation error: num_results=-1 must be between 1 and 100"
                XCTAssertEqual(try toolText(response), advice)
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: calls.path))
        let (zero, _) = try search(["query": "flagfailure", "num_results": 0])
        XCTAssertTrue(zero.contains("local-flag-hit"), zero)
        XCTAssertEqual(try String(contentsOf: calls, encoding: .utf8), "5,")

        let (text, route) = try search(["query": "flagfailure"])
        XCTAssertTrue(text.contains("local-flag-hit"), text)
        XCTAssertFalse(text.contains("private helper failure"))
        XCTAssertEqual(route["why"] as? String, "helper_error")
        let (_, filtered) = try search(["query": "flagfailure", "importance_min": 3])
        XCTAssertEqual(filtered["why"] as? String, "helper_error")
        for query in ["missingflag", "falseflag", "numericflag"] {
            let (answer, meta) = try search(["query": query])
            XCTAssertEqual(answer, "fake hybrid result", query)
            XCTAssertEqual(meta["s"] as? String, "h", query)
        }

        try db.withSQLiteHandleForTesting { handle in
            XCTAssertEqual(sqlite3_set_authorizer(handle, { _, action, _, _, _, _ in
                action == SQLITE_SELECT ? SQLITE_DENY : SQLITE_OK
            }, nil), SQLITE_OK)
        }
        defer { _ = try? db.withSQLiteHandleForTesting { sqlite3_set_authorizer($0, nil, nil) } }
        let failure = call(["query": "flagfailure"])
        let result = try XCTUnwrap(failure["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertEqual((result["content"] as? [[String: Any]])?.count, 1)
        XCTAssertFalse(try toolText(failure).contains("private helper failure"))
    }

    func testRouterBudgetMissDoesNotStopReadyHelperProcess() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0.25, warmDelay: 0.0)
        defer { fixture.cleanup() }
        let tempDB = fixture.dbPath
        let db = BrainDatabase(path: tempDB)
        defer { db.close(); removeBrainBarTestDatabase(fixture.dbPath) }
        try db.insertChunk(
            id: "budget-miss-fallback",
            content: "Budget miss fallback content from Swift database",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )

        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath,
            dbPath: fixture.dbPath,
            pythonExecutable: fixture.executablePath,
            environment: [:],
            socketIOTimeout: 2.0,
            readinessTimeout: 5.0,
            readinessProbeInterval: 0.02,
            readinessProbeTimeout: 0.05
        )
        defer { client.stop() }
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 5.0) { client.isReady })

        let router = MCPRouter(hybridSearchClient: client, hybridSearchBudget: 0.05)
        router.setDatabase(db)

        let started = Date()
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "budget miss fallback", "num_results": 5]
            ] as [String: Any]
        ])
        let elapsed = Date().timeIntervalSince(started)

        XCTAssertLessThan(elapsed, 0.20)
        let text = try toolText(response)
        XCTAssertTrue(text.contains("Budget miss fallback content"), text)
        XCTAssertTrue(waitUntil(timeout: 1.0) { client.isRunning && client.isReady })
    }

    /// The fake helper is as old as the ones before the dates: it says it is ready and ignores what it does not know.
    func testASearchWithADateOrTagDoesNotTrustAnOlderHelper() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let db = BrainDatabase(path: fixture.dbPath)
        defer { db.close(); removeBrainBarTestDatabase(fixture.dbPath) }
        for (id, created) in [("inside", "2026-12-20T09:00:00Z"), ("outside", "2026-11-01T09:00:00Z")] {
            try db.insertChunk(
                id: id, content: "synthetic \(id) note", sessionId: "s1", project: "p", contentType: "note",
                importance: 5, tags: "[\"\(id)\"]", createdAt: created
            )
        }
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath, dbPath: fixture.dbPath, pythonExecutable: fixture.executablePath,
            environment: [:], socketIOTimeout: 5, readinessTimeout: 10, readinessProbeInterval: 0.02
        )
        defer { client.stop() }
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 10) { client.isReady })
        let router = MCPRouter(hybridSearchClient: client)
        router.setDatabase(db)
        func ask(_ arguments: [String: Any]) throws -> String {
            try toolText(router.handle([
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "arguments": arguments] as [String: Any],
            ]))
        }
        XCTAssertTrue(try ask(["query": "synthetic"]).contains("fake hybrid result"))
        for limit in [["date_from": "2026-12-20"], ["tag": "inside"]] {
            let answer = try ask(limit.merging(["query": "synthetic"]) { $1 })
            XCTAssertTrue(answer.contains("inside") && !answer.contains("outside"), answer)
            XCTAssertFalse(answer.contains("fake hybrid result"), answer)
        }
    }

    func testStopDoesNotWaitForeverWhenHelperIgnoresTerminate() throws {
        let fixture = try makeFakeHybridHelperFixture(
            searchDelay: 0.01,
            warmDelay: 0.0,
            ignoreTerminate: true
        )
        defer { fixture.cleanup() }

        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath,
            dbPath: fixture.dbPath,
            pythonExecutable: fixture.executablePath,
            environment: [:],
            socketIOTimeout: 2.0,
            readinessTimeout: 2.0,
            readinessProbeInterval: 0.02
        )
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 2.0) { client.isReady })

        let started = Date()
        client.stop()

        XCTAssertLessThan(Date().timeIntervalSince(started), 3.5)
        XCTAssertFalse(client.isRunning)
    }

    /// A restarted server has a new client on the same socket path.
    func testStopIsFinal() throws {
        let fixture = try makeFakeHybridHelperFixture(searchDelay: 0, warmDelay: 0)
        defer { fixture.cleanup() }
        let client = HybridSearchHelperClient(
            socketPath: fixture.socketPath,
            dbPath: fixture.dbPath,
            pythonExecutable: fixture.executablePath,
            environment: [:],
            socketIOTimeout: 2.0,
            readinessTimeout: 2.0,
            readinessProbeInterval: 0.02
        )
        client.startWarming()
        XCTAssertTrue(waitUntil(timeout: 2.0) { client.isReady })
        client.stop()
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.socketPath))

        XCTAssertTrue(FileManager.default.createFile(atPath: fixture.socketPath, contents: Data("next".utf8)))
        client.startWarming()
        client.stop() // Runs behind the refused start.
        XCTAssertFalse(client.isRunning)
        XCTAssertThrowsError(try client.search(arguments: ["query": "late"]))
        XCTAssertFalse(client.isRunning)
        XCTAssertEqual(FileManager.default.contents(atPath: fixture.socketPath), Data("next".utf8))
    }

    private struct FakeHybridHelperFixture {
        let directory: URL
        let executablePath: String
        let socketPath: String
        let dbPath: String

        func cleanup() {
            try? FileManager.default.removeItem(at: directory)
            try? FileManager.default.removeItem(atPath: socketPath)
        }
    }

    private func makeFakeHybridHelperFixture(
        searchDelay: TimeInterval,
        warmDelay: TimeInterval,
        ignoreTerminate: Bool = false
    ) throws -> FakeHybridHelperFixture {
        let directory = brainBarTestTemporaryDirectory()
            .appendingPathComponent("brainbar-fake-helper-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let scriptURL = directory.appendingPathComponent("fake-helper.py")
        let socketPath = "/tmp/bb-fake-\(UUID().uuidString.prefix(8)).sock"
        try? FileManager.default.removeItem(atPath: socketPath)
        let dbPath = directory.appendingPathComponent("brain.db").path
        let script = """
#!/usr/bin/env python3
import json
import os
import signal
import socket
import sys
import time

with open(os.path.join(os.path.dirname(__file__), "starts"), "a") as starts:
    starts.write("x")
socket_path = sys.argv[sys.argv.index("--socket-path") + 1]
if \(ignoreTerminate ? "True" : "False"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
try:
    os.unlink(socket_path)
except FileNotFoundError:
    pass
time.sleep(\(warmDelay))
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(socket_path)
server.listen(8)
while True:
    conn, _ = server.accept()
    with conn:
        data = b""
        while b"\\n" not in data:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
        if not data:
            continue
        request = json.loads(data.split(b"\\n", 1)[0].decode("utf-8"))
        if request.get("method") == "exit75":
            os._exit(75)
        if request.get("method") == "status":
            response = {"ok": True, "ready": not os.path.exists(os.path.join(os.path.dirname(__file__), "unready"))}
        elif request.get("method") == "brain_search":
            time.sleep(\(searchDelay))
            response = {"ok": True, "text": "fake hybrid result", "metadata": {}}
            query = request["arguments"]["query"]
            with open(os.path.join(os.path.dirname(__file__), "searches"), "a") as calls:
                calls.write(str(request["arguments"].get("num_results")) + ",")
            if query == "exit75":
                os._exit(75)
            if query == "emptyreply":
                continue
            if query == "hang":
                signal.pause()
            if query == "flagfailure":
                response.update(isError=True, text="private helper failure")
            elif query == "falseflag":
                response["isError"] = False
            elif query == "numericflag":
                response["isError"] = 1
        else:
            response = {"ok": False, "error": "unsupported"}
        conn.sendall(json.dumps(response).encode("utf-8") + b"\\n")
"""
        try script.write(to: scriptURL, atomically: true, encoding: .utf8)
        chmod(scriptURL.path, 0o755)
        return FakeHybridHelperFixture(
            directory: directory,
            executablePath: scriptURL.path,
            socketPath: socketPath,
            dbPath: dbPath
        )
    }

    private func waitUntil(timeout: TimeInterval, predicate: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if predicate() {
                return true
            }
            RunLoop.current.run(until: Date().addingTimeInterval(0.01))
        }
        return predicate()
    }

    private func toolText(_ response: [String: Any]) throws -> String {
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        return content.compactMap { $0["text"] as? String }.joined(separator: "\n")
    }
}
