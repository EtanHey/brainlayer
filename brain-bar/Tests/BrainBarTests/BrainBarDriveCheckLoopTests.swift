import XCTest
@testable import BrainBar

/// BrainBar checks the Drive sign-in when the token file changes, and a check may itself save that
/// file. On 25 Dec 2026 each check started the next one, every 4.7 seconds, all day. These tests run
/// the real model and the real sampler on a real (invented) file, with the app's clock simulated.
@MainActor
final class BrainBarDriveCheckLoopTests: XCTestCase {
    /// Which `brainlayer` answers: the app and the command line can differ during an update.
    enum CommandLine: CaseIterable { case current, beforeSavedInode }

    private final class Clock: @unchecked Sendable { var date = Date(timeIntervalSince1970: 1_800_000_000) }

    /// An invented command line that saves as the real one does: by replacing the file.
    private final class FakeCommandLine: BrainLayerCLIRunning, @unchecked Sendable {
        let version: CommandLine
        let file: URL
        private let lock = NSLock()
        private var count = 0
        private var answer = "valid"
        private var movesDeadline = false
        /// Runs inside a check, before and after its save; the check waits for it.
        private var beforeSave: (@Sendable (Int) -> Void)?
        private var afterSave: (@Sendable (Int) -> Void)?

        init(_ version: CommandLine, file: URL) { (self.version, self.file) = (version, file) }

        var checks: Int { lock.withLock { count } }
        func set(state: String? = nil, movesDeadline: Bool? = nil,
                 beforeSave: (@Sendable (Int) -> Void)? = nil, afterSave: (@Sendable (Int) -> Void)? = nil) {
            lock.withLock {
                if let state { answer = state }
                if let movesDeadline { self.movesDeadline = movesDeadline }
                if let beforeSave { self.beforeSave = beforeSave }
                if let afterSave { self.afterSave = afterSave }
            }
        }

        func run(_ arguments: [String], timeout: TimeInterval) -> BrainLayerCLIResult? {
            let (number, before, after) = lock.withLock {
                count += 1
                return (count, beforeSave, afterSave)
            }
            before?(number)
            let (state, moves) = lock.withLock { (answer, movesDeadline) }
            let healthy = state == "valid" || state == "expiring"
            var report = #""state":"\#(state)""#
            switch version {
            case .beforeSavedInode:
                if healthy { try? Data("check \(number)".utf8).write(to: file, options: .atomic) }
            case .current where healthy:
                var saved = "null"
                if moves, (try? Data("deadline \(number)".utf8).write(to: file, options: .atomic)) != nil {
                    let attributes = try? FileManager.default.attributesOfItem(atPath: file.path)
                    saved = (attributes?[.systemFileNumber] as? NSNumber)?.stringValue ?? "null"
                    lock.withLock { movesDeadline = false }
                }
                report += #","saved_inode":\#(saved)"#
            case .current: break
            }
            after?(number)
            return .init(terminationStatus: 0, stdout: "{\(report)}\n")
        }
    }

    @MainActor
    private final class App {
        let clock = Clock()
        let model: BrainBarDriveAuthModel
        let sampler: DriveTokenStatusSampler

        init(runner: any BrainLayerCLIRunning, file: URL) {
            let clock = clock
            model = BrainBarDriveAuthModel(runner: runner, now: { clock.date })
            sampler = model.makeTokenSampler(readStamp: { DriveTokenStatusSampler.stamp(url: file) }, now: { clock.date })
        }

        /// The app's rhythm: a sample every 2 seconds and a check every 30 minutes.
        func run(seconds: Int) async {
            for second in stride(from: 2, through: seconds, by: 2) {
                clock.date += 2
                await sampler.sample()
                if second % 1_800 == 0 { await model.refreshStatus() }
            }
        }
    }

    private var directory: URL!
    private var file: URL { directory.appendingPathComponent("invented-token.json") }

    override func setUp() async throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("invented".utf8).write(to: file)
    }

    override func tearDown() async throws { try FileManager.default.removeItem(at: directory) }

    private func replaceFile(_ text: String = "someone else") throws {
        try Data(text.utf8).write(to: file, options: .atomic)
    }

    func test_a_healthy_hour_is_checked_at_launch_and_every_thirty_minutes() async {
        for version in CommandLine.allCases {
            let runner = FakeCommandLine(version, file: file)
            let app = App(runner: runner, file: file)
            await app.model.refreshStatus()
            await app.run(seconds: 3_598)
            XCTAssertEqual(runner.checks, 2, "\(version)")
            XCTAssertEqual(app.model.status.state, .valid)
        }
    }

    func test_a_check_that_saves_a_moved_deadline_is_not_followed() async {
        let runner = FakeCommandLine(.current, file: file)
        runner.set(movesDeadline: true)
        let app = App(runner: runner, file: file)
        await app.model.refreshStatus()
        await app.run(seconds: 60)
        XCTAssertEqual(runner.checks, 1)
    }

    func test_someone_elses_change_is_followed_once_within_a_few_seconds() async throws {
        for version in CommandLine.allCases {
            let runner = FakeCommandLine(version, file: file)
            runner.set(state: "invalid")
            let app = App(runner: runner, file: file)
            await app.model.refreshStatus()
            await app.run(seconds: 60)
            XCTAssertEqual(runner.checks, 1, "\(version)")
            for expected in 2...3 {
                try replaceFile()
                runner.set(state: "valid")
                await app.run(seconds: 4)
                XCTAssertEqual(runner.checks, expected, "\(version)")
                XCTAssertEqual(app.model.status.state, .valid, "\(version)")
                await app.run(seconds: 60)
                XCTAssertEqual(runner.checks, expected, "\(version)")
            }
        }
    }

    /// Holds the first check open, so the other change lands while it runs.
    private final class Latch: @unchecked Sendable {
        private let reached = DispatchSemaphore(value: 0)
        private let released = DispatchSemaphore(value: 0)
        func hold(_ check: Int) {
            guard check == 1 else { return }
            reached.signal()
            released.wait()
        }
        func waitUntilReached() async { await Task.detached { self.block() }.value }
        private func block() { reached.wait() }
        func release() { released.signal() }
    }

    /// Starts a check, replaces the file while the check is held, and returns the checks after a minute.
    private func checksWhenReplacedDuringACheck(_ runner: FakeCommandLine, _ latch: Latch) async throws -> Int {
        let app = App(runner: runner, file: file)
        let check = Task { await app.model.refreshStatus() }
        await latch.waitUntilReached()
        try replaceFile()
        await app.run(seconds: 10)
        XCTAssertEqual(runner.checks, 1, "nothing is decided while a check runs")
        latch.release()
        await check.value
        await app.run(seconds: 60)
        return runner.checks
    }

    func test_a_change_during_a_check_that_saved_nothing_is_followed_once() async throws {
        let latch = Latch(), runner = FakeCommandLine(.current, file: file)
        runner.set(beforeSave: { latch.hold($0) })
        let checks = try await checksWhenReplacedDuringACheck(runner, latch)
        XCTAssertEqual(checks, 2)
    }

    func test_a_change_after_the_checks_own_save_is_followed_once() async throws {
        let latch = Latch(), runner = FakeCommandLine(.current, file: file)
        runner.set(movesDeadline: true, afterSave: { latch.hold($0) })
        let checks = try await checksWhenReplacedDuringACheck(runner, latch)
        XCTAssertEqual(checks, 2)
    }

    /// The reconnect that matters most: the sign-in was refused, and the new one lands during that check.
    func test_a_reconnect_during_a_refused_check_is_followed_with_either_command_line() async throws {
        for version in CommandLine.allCases {
            let latch = Latch(), runner = FakeCommandLine(version, file: file)
            runner.set(state: "invalid", afterSave: { check in
                latch.hold(check)
                runner.set(state: "valid")
            })
            let checks = try await checksWhenReplacedDuringACheck(runner, latch)
            XCTAssertEqual(checks, 2, "\(version)")
        }
    }

    /// The older command line saves on top of the change it has just read, so its answer already covers it.
    func test_the_older_command_line_covers_a_change_before_its_own_save_and_does_not_loop() async throws {
        let latch = Latch(), runner = FakeCommandLine(.beforeSavedInode, file: file)
        runner.set(beforeSave: { latch.hold($0) })
        let checks = try await checksWhenReplacedDuringACheck(runner, latch)
        XCTAssertEqual(checks, 1)
    }

    /// Two checks overlap and the older one is the only one to read the reconnect. Its answer is
    /// dropped as overtaken, so its save must not count as already answered.
    func test_a_reconnect_read_only_by_an_overtaken_check_is_followed() async throws {
        for version in CommandLine.allCases {
            let latch = Latch(), runner = FakeCommandLine(version, file: file)
            runner.set(state: "invalid", beforeSave: { latch.hold($0) })
            let app = App(runner: runner, file: file)
            let older = Task { await app.model.refreshStatus() }
            await latch.waitUntilReached()
            await app.model.refreshStatus()
            try replaceFile()
            runner.set(state: "valid", movesDeadline: true)
            latch.release()
            await older.value
            XCTAssertEqual(app.model.status.state, .invalid, "the older answer is dropped: \(version)")
            await app.run(seconds: 4)
            XCTAssertEqual(app.model.status.state, .valid, "\(version)")
            await app.run(seconds: 60)
            XCTAssertEqual(runner.checks, 3, "\(version)")
        }
    }

    func test_what_a_check_saved_is_read_from_its_report() {
        func parse(_ json: String) -> DriveTokenSave { .parse(.init(terminationStatus: 0, stdout: json)) }
        XCTAssertEqual(parse(#"{"state":"valid","saved_inode":18446744073709551615}"#), .inode(.max))
        XCTAssertEqual(parse(#"{"state":"valid","saved_inode":null}"#), .nothing)
        XCTAssertEqual(parse(#"{"state":"expiring"}"#), .unreported)
        for state in ["invalid", "missing", "unknown"] { XCTAssertEqual(parse(#"{"state":"\#(state)"}"#), .nothing) }
        XCTAssertEqual(DriveTokenSave.parse(nil), .nothing)
    }

    /// The real command against a fake Google on loopback, with an invented token. It needs a Python with
    /// BrainLayer's packages, which the Swift CI job does not have; `tests/test_drive_refresh_persistence.py`
    /// holds the command's half there. BRAINLAYER_LOOP_TEST_PYTHON names the Python, _SRC the `src` to run
    /// (default: this checkout) and _SECONDS the simulated time.
    func test_the_real_command_and_the_real_sampler_settle() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let python = environment["BRAINLAYER_LOOP_TEST_PYTHON"] else {
            throw XCTSkip("set BRAINLAYER_LOOP_TEST_PYTHON to run the real command")
        }
        let checkout = (0..<4).reduce(URL(fileURLWithPath: #filePath)) { url, _ in url.deletingLastPathComponent() }
        let source = environment["BRAINLAYER_LOOP_TEST_SRC"] ?? checkout.appendingPathComponent("src").path
        let seconds = environment["BRAINLAYER_LOOP_TEST_SECONDS"].flatMap(Int.init) ?? 60
        let log = directory.appendingPathComponent("requests"), client = directory.appendingPathComponent("client.json")

        let google = Process()
        google.executableURL = URL(fileURLWithPath: python)
        google.arguments = ["-c", Self.fakeGoogle, client.path, log.path]
        let ready = Pipe()
        google.standardOutput = ready
        try google.run()
        defer { google.terminate(); google.waitUntilExit() }
        XCTAssertEqual(String(decoding: ready.fileHandleForReading.availableData, as: UTF8.self), "ready\n")

        try Data(#"{"access_token":"invented-0","refresh_token":"invented-refresh"}"#.utf8).write(to: file)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        let command = directory.appendingPathComponent("brainlayer")
        try Data("#!/bin/sh\nexec '\(python)' -c 'from brainlayer.cli import app; app()' \"$@\"\n".utf8).write(to: command)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
        let runner = ProcessBrainLayerCLIRunner(environment: [
            "PATH": "/usr/bin:/bin", "HOME": directory.path, "PYTHONPATH": source, "BRAINLAYER_CLI": command.path,
            "BRAINLAYER_DB": directory.appendingPathComponent("invented.db").path,
            "BRAINLAYER_JOB_ALERT_PATH": directory.appendingPathComponent("job-alerts.json").path,
            "BRAINLAYER_DRIVE_TOKEN_PATH": file.path, "BRAINLAYER_DRIVE_CLIENT_PATH": client.path,
        ], updateRoot: directory.path)

        let app = App(runner: runner, file: file)
        await app.model.refreshStatus()
        XCTAssertEqual(app.model.status.state, .valid, app.model.status.reason ?? "")
        await app.run(seconds: seconds)
        let requests = try String(contentsOf: log, encoding: .utf8).count
        print("DRIVE_LOOP simulated_seconds=\(seconds) requests_to_fake_google=\(requests)")
        XCTAssertEqual(requests, 1 + seconds / 1_800)

        try replaceFile(#"{"access_token":"invented-r","refresh_token":"invented-reconnect"}"#)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        await app.run(seconds: 30)
        XCTAssertEqual(try String(contentsOf: log, encoding: .utf8).count, requests + 1, "one check after a reconnect")
        XCTAssertEqual(app.model.status.state, .valid)
    }

    /// One byte per token request in the log; every reply carries a new access token and a real countdown.
    private static let fakeGoogle = """
    import http.server, json, sys, time
    deadline, count = time.time() + 5 * 86400, 0
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            global count
            self.rfile.read(int(self.headers["Content-Length"]))
            count += 1
            open(sys.argv[2], "a").write("x")
            body = json.dumps({"access_token": f"invented-{count}", "expires_in": 3599,
                               "refresh_token_expires_in": int(deadline - time.time())}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args): pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    json.dump({"installed": {"token_uri": f"http://127.0.0.1:{server.server_port}/token", "client_id": "invented",
                             "client_secret": "invented"}}, open(sys.argv[1], "w"))
    print("ready", flush=True)
    server.serve_forever()
    """
}
