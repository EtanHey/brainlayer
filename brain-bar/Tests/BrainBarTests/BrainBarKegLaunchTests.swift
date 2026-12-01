@testable import BrainBarLifecycle
import Darwin
import Foundation
import XCTest
@testable import BrainBar

final class BrainBarKegLaunchTests: XCTestCase {
    private func fixture() throws -> URL {
        let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(".build.noindex/keg-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        return root
    }

    private func write(_ text: String, to url: URL) throws {
        try Data(text.utf8).write(to: url, options: .atomic)
    }

    func testAllKegLaunchersRefuseExclusiveFlock() throws {
        let root = try fixture()
        let executable = root.appendingPathComponent("brainlayer")
        let marker = root.appendingPathComponent("started")
        try write("#!/bin/sh\n: > \"\(marker.path)\"\n", to: executable)
        XCTAssertEqual(chmod(executable.path, 0o700), 0)

        let runner = ProcessBrainLayerCLIRunner(environment: ["BRAINLAYER_CLI": executable.path], updateRoot: root.path)
        let helper = HybridSearchHelperClient(
            socketPath: FileManager.default.temporaryDirectory
                .appendingPathComponent("bbk-" + String(UUID().uuidString.prefix(8))).path, dbPath: ":memory:",
            pythonExecutable: executable.path, updateRoot: root.path
        )
        let state = root.appendingPathComponent("update-state")
        let lock = root.appendingPathComponent("update.lock")
        try FileManager.default.createDirectory(at: lock, withIntermediateDirectories: false)
        let pid = lock.appendingPathComponent("pid")

        func assertLaunchesDeferred(file: StaticString = #filePath, line: UInt = #line) {
            let probe = LaunchctlWatcherProcessProbe.run([executable.path], updateRoot: root.path, supervisorCLI: executable.path)
            XCTAssertEqual(probe.updateBlock, .updating, file: file, line: line)
            let restart = BrainBarLifecycleWatchdog.RelaunchCommand(executablePath: executable.path, arguments: [])
            XCTAssertFalse(BrainBarLifecycleWatchdog.run(command: restart, updateRoot: root.path), file: file, line: line)
            let status = runner.run(["backup", "auth", "--status"], timeout: 1)
            XCTAssertEqual(DriveAuthStatus.parse(status).reason, BrainBarKegLaunch.message, file: file, line: line)
            let action = runner.run(["backup", "auth"], timeout: 1)
            XCTAssertEqual(DriveAuthOutcome.parse(action), .updateDeferred(BrainBarKegLaunch.message), file: file, line: line)
            let retry = runner.run(["maintenance-calendar", "--recover-failed"], timeout: 1)
            XCTAssertEqual(retry?.updateBlock, .updating, file: file, line: line)
            XCTAssertThrowsError(try helper.start(), file: file, line: line) { error in
                XCTAssertEqual(error as? BrainBarKegLaunch.Blocked, .updating, file: file, line: line)
            }
            XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path), file: file, line: line)
        }

        try write("op\nsuccess\n", to: state)
        try write("\(getpid())\n", to: pid)
        XCTAssertNil(try BrainBarKegLaunch.liveUpdatePID(root: root.path))
        let custody = open(root.appendingPathComponent("update-custody.lock").path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        XCTAssertGreaterThanOrEqual(custody, 0)
        defer { close(custody) }
        XCTAssertEqual(flock(custody, LOCK_EX | LOCK_NB), 0)
        XCTAssertEqual(try BrainBarKegLaunch.liveUpdatePID(root: root.path), getpid())
        assertLaunchesDeferred()
        try FileManager.default.removeItem(at: lock)
        assertLaunchesDeferred()
        XCTAssertEqual(flock(custody, LOCK_UN), 0)

        XCTAssertEqual(runner.run(["backup", "auth", "--status"], timeout: 1)?.terminationStatus, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: marker.path))
    }

    func testStaleReceiptsAndDeadPIDDoNotFenceLaunch() throws {
        let root = try fixture()
        let state = root.appendingPathComponent("update-state")
        let lock = root.appendingPathComponent("update.lock")
        try FileManager.default.createDirectory(at: lock, withIntermediateDirectories: false)
        try write("2147483647\n", to: lock.appendingPathComponent("pid"))
        for phase in ["waiting", "preflight", "quiesce", "formula", "recovery-required", ""] {
            try write("op\n\(phase)\n", to: state)
            XCTAssertNoThrow(try BrainBarKegLaunch.whileIdle(root: root.path) {})
        }
        try write("\(getpid())\n", to: lock.appendingPathComponent("pid"))
        XCTAssertNil(try BrainBarKegLaunch.liveUpdatePID(root: root.path))
        XCTAssertNoThrow(try BrainBarKegLaunch.whileIdle(root: root.path) {})
        try FileManager.default.removeItem(at: lock)
        try write("old-op\n", to: state)
        XCTAssertNoThrow(try BrainBarKegLaunch.whileIdle(root: root.path) {})
    }

    func testUpdaterCannotAcquireExclusiveFlockDuringLaunch() throws {
        let root = try fixture()
        try BrainBarKegLaunch.whileIdle(root: root.path) {
            let contender = open(root.appendingPathComponent("update-custody.lock").path, O_RDWR | O_CLOEXEC)
            XCTAssertGreaterThanOrEqual(contender, 0)
            defer { close(contender) }
            XCTAssertEqual(flock(contender, LOCK_EX | LOCK_NB), -1)
            XCTAssertEqual(errno, EWOULDBLOCK)
        }
    }

    func testSearchReportsUpdatingAndReturnsFreshLocalResults() throws {
        let root = try fixture()
        try write("op\nformula\n", to: root.appendingPathComponent("update-state"))
        let updateLock = root.appendingPathComponent("update.lock")
        try FileManager.default.createDirectory(at: updateLock, withIntermediateDirectories: false)
        try write("\(getpid())\n", to: updateLock.appendingPathComponent("pid"))
        let custody = open(root.appendingPathComponent("update-custody.lock").path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        XCTAssertGreaterThanOrEqual(custody, 0)
        defer { close(custody) }
        XCTAssertEqual(flock(custody, LOCK_EX | LOCK_NB), 0)
        let dbPath = root.appendingPathComponent("brain.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        try db.insertChunk(id: "updating-search", content: "Local search while the keg is updating",
                           sessionId: "s1", project: "brainlayer", contentType: "assistant_text", importance: 7)
        let helper = HybridSearchHelperClient(
            socketPath: FileManager.default.temporaryDirectory
                .appendingPathComponent("bbk-" + String(UUID().uuidString.prefix(8))).path, dbPath: dbPath,
            pythonExecutable: "/usr/bin/false", updateRoot: root.path
        )
        let router = MCPRouter(hybridSearchClient: helper)
        router.setDatabase(db)
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        let response = try XCTUnwrap(router.handle([
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": ["query": "local search", "limit": 5]]
        ]))
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let reply = try XCTUnwrap(content.first?["text"] as? String)
        XCTAssertTrue(reply.contains(BrainBarKegLaunch.message), reply)
        XCTAssertTrue(reply.contains("Local search while the keg is updating"), reply)
        XCTAssertFalse(helper.isRunning)
    }

    func testCancelOnlySettlesOwnedWaitingReceipt() throws {
        let root = try fixture()
        let state = root.appendingPathComponent("update-state")
        try write("other\nwaiting\nWaiting\n", to: state)
        try BrainBarKegLaunch.cancelWaiting(root: root.path, operation: "op")
        XCTAssertTrue(try String(contentsOf: state, encoding: .utf8).hasPrefix("other\nwaiting\n"))
        try BrainBarKegLaunch.cancelWaiting(root: root.path, operation: "other")
        XCTAssertNoThrow(try BrainBarKegLaunch.whileIdle(root: root.path) {})
    }

    @MainActor func testResumedWaitingCanBeCancelledWithoutAnUpdateOffer() async throws {
        let root = try fixture()
        let state = root.appendingPathComponent("update-state")
        try write("op\nwaiting\nWaiting for a job\n", to: state)
        let suite = "update-test-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = BrainBarUpdates(installed: "2.0.0", stateRoot: root.path,
                                    defaults: defaults, feed: { "2.0.0" })
        model.resumeAttempt()
        await model.check()
        XCTAssertEqual(model.phase, .waiting)
        model.cancel()
        XCTAssertEqual(model.phase, .idle)
        XCTAssertNoThrow(try BrainBarKegLaunch.whileIdle(root: root.path) {})
    }

    @MainActor func testCancelObservesSettledReceipt() throws {
        let root = try fixture()
        let state = root.appendingPathComponent("update-state")
        let suite = "update-test-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = BrainBarUpdates(installed: "2.0.0", stateRoot: root.path, defaults: defaults, feed: { "2.0.0" })
        try write("op\nwaiting\nWaiting for backup\n", to: state)
        model.resumeAttempt()
        try write("op\nrecovery-required\nInspect the installed keg\n", to: state)
        model.cancel()
        XCTAssertEqual(model.phase, .failed)
        XCTAssertEqual(model.detail, "Inspect the installed keg")
    }

    @MainActor func testReceiptDuringCustodySettlesToSuccessAfterRelease() async throws {
        let root = try fixture()
        let state = root.appendingPathComponent("update-state")
        try write("op\nformula\nUpdating\n", to: state)
        let custody = open(root.appendingPathComponent("update-custody.lock").path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        XCTAssertGreaterThanOrEqual(custody, 0)
        defer { close(custody) }
        XCTAssertEqual(flock(custody, LOCK_EX | LOCK_NB), 0)
        let suite = "update-test-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = BrainBarUpdates(installed: "2.0.0", stateRoot: root.path, defaults: defaults, feed: { "2.0.0" })
        model.resumeAttempt()
        XCTAssertEqual(model.phase, .installing, "Custody is already held before the helper publishes its PID")
        await model.tick()
        XCTAssertEqual(model.phase, .installing)
        try write("op\nsuccess\n\n", to: state)
        XCTAssertEqual(flock(custody, LOCK_UN), 0)
        await model.tick()
        XCTAssertEqual(model.phase, .idle)
        XCTAssertEqual(model.detail, "Updated — relaunching")
    }

    @MainActor func testInstallerLookupReadsPackagedScriptDuringCustodyWithoutPython() async throws {
        let root = try fixture()
        let state = root.appendingPathComponent("update-state")
        try write("op\nformula\n", to: state)
        let helper = root.appendingPathComponent("python3.13/site-packages/brainlayer/launchd/brainbar-update.sh")
        try FileManager.default.createDirectory(at: helper.deletingLastPathComponent(), withIntermediateDirectories: true)
        try write("#!/bin/sh\nexit 0\n", to: helper)
        XCTAssertEqual(chmod(helper.path, 0o700), 0)
        let model = BrainBarUpdates(stateRoot: root.path)
        await model.prepareInstaller(venvLib: root.path)
        XCTAssertTrue(model.installerAvailable)
    }
}
