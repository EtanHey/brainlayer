import BrainBarLifecycle
import Darwin
import Foundation
import XCTest
@testable import BrainBar

/// Every case asks twice, once by command and once with an invented control socket, and wants one answer.
final class SupervisorStatusSocketTests: XCTestCase {
    private static let running = #"{"configured":true,"error":"","exit_timeout":10,"failures":2,"interval":0,"last_exit_code":-15,"last_run_at":1784466000.123456,"next_run_at":null,"pause_owner":"","paused":false,"pid":4242,"starts":3}"#
    private static func reply(_ watch: String) -> String {
        #"{"components":{"hotlane":\#(running.replacingOccurrences(of: "4242", with: "5555")),"watch":\#(watch)}}"# + "\n"
    }
    private static func edited(_ from: String, _ to: String) -> String {
        running.replacingOccurrences(of: from, with: to)
    }

    private struct Fixture {
        let root: URL
        var socket: SupervisorStatusSocket
        var cli: String { root.appendingPathComponent("cli").path }
        var updateRoot: String { root.appendingPathComponent("update").path }

        /// How often the command was started since the last call.
        func takeStarts() -> Int {
            let log = root.appendingPathComponent("starts")
            defer { try? FileManager.default.removeItem(at: log) }
            return (try? String(contentsOf: log, encoding: .utf8))?.count ?? 0
        }

        func probe(_ label: String = "com.brainlayer.watch", over socket: SupervisorStatusSocket) -> LaunchctlWatcherProcessProbe {
            LaunchctlWatcherProcessProbe(label: label, commandRunner: { [cli, updateRoot] command in
                LaunchctlWatcherProcessProbe.run([cli] + command.dropFirst(), timeout: 5, updateRoot: updateRoot,
                                                 supervisorCLI: cli, supervisorSocket: socket)
            }, ownership: { .supervisor })
        }

        func jobsPage(over socket: SupervisorStatusSocket) -> BrainLayerLaunchdJobObservation? {
            BrainLayerLaunchdStatusProvider(commandRunner: { [cli, updateRoot] command in
                guard command.first == BrainBarSupervisorRuntime.cli else { return .init(terminationStatus: 113, output: "") }
                guard command.contains("watch") else { return .init(terminationStatus: 1, output: "") }
                let result = LaunchctlWatcherProcessProbe.run([cli] + command.dropFirst(), timeout: 5, updateRoot: updateRoot,
                                                              supervisorCLI: cli, supervisorSocket: socket)
                return .init(updateBlock: result.updateBlock, terminationStatus: result.terminationStatus, output: result.output)
            }, ownership: { .supervisor }, calendarHistory: { .empty }, calendarSchedule: { nil },
               calendarScheduleProblem: { nil }).sampleActivity()[.watch]
        }
    }

    /// `command` is what the installed command prints for the same state; nil is its failure.
    private func fixture(command: String?) throws -> Fixture {
        let root = brainBarTestTemporaryDirectory().appendingPathComponent("sss-" + UUID().uuidString.prefix(8))
        for name in ["", "s", "agents"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name), withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
        }
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        let output = command ?? #"{"error":"no"}"#
        try Data(output.utf8).write(to: root.appendingPathComponent("answer"))
        let cli = root.appendingPathComponent("cli")
        try Data("#!/bin/sh\nprintf x >> '\(root.path)/starts'\ncat '\(root.path)/answer'\nexit \(command == nil ? 1 : 0)\n".utf8)
            .write(to: cli)
        XCTAssertEqual(chmod(cli.path, 0o700), 0)
        return Fixture(root: root, socket: .init(path: root.appendingPathComponent("s/c.sock").path,
                                                 launchAgents: root.appendingPathComponent("agents").path))
    }

    private static func printed(_ runtime: String) -> String { #"{"source":"supervisor","runtime":\#(runtime)}"# }

    private func assertSameAsCommand(_ fixture: Fixture, _ expected: WatcherProcessProbeResult, commandStarts: Int,
                                     file: StaticString = #filePath, line: UInt = #line) {
        let nowhere = SupervisorStatusSocket(path: fixture.root.path + "/none/c.sock", launchAgents: fixture.socket.launchAgents)
        XCTAssertEqual(fixture.probe(over: nowhere).sample(), expected, file: file, line: line)
        let page = fixture.jobsPage(over: nowhere)
        _ = fixture.takeStarts()
        XCTAssertEqual(fixture.probe(over: fixture.socket).sample(), expected, file: file, line: line)
        XCTAssertEqual(fixture.takeStarts(), commandStarts, "probe", file: file, line: line)
        XCTAssertEqual(fixture.jobsPage(over: fixture.socket), page, file: file, line: line)
        XCTAssertEqual(fixture.takeStarts(), commandStarts, "jobs page", file: file, line: line)
    }

    func testAnsweredStatesNeedNoCommand() throws {
        for (runtime, expected) in [
            (Self.running, WatcherProcessProbeResult.running(pid: 4242)),
            (Self.edited(#""paused":false"#, #""paused":true"#), .absent),
            (Self.edited(#""configured":true"#, #""configured":false"#), .absent),
            (Self.edited("4242", "null"), .absent),
        ] {
            let fixture = try fixture(command: Self.printed(runtime))
            let server = try InventedSupervisor(at: fixture.socket.path) { _ in Self.reply(runtime) }
            defer { server.stop() }
            assertSameAsCommand(fixture, expected, commandStarts: 0)
            XCTAssertEqual(server.questions, Array(repeating: ["action": "status", "component": "watch", "owner": ""], count: 2))
        }
    }

    func testHotlaneAsksForItsOwnComponent() throws {
        let fixture = try fixture(command: nil)
        let server = try InventedSupervisor(at: fixture.socket.path) { _ in Self.reply(Self.running) }
        defer { server.stop() }
        XCTAssertEqual(fixture.probe("com.brainlayer.hotlane-brainbar", over: fixture.socket).sample(), .running(pid: 5555))
        XCTAssertEqual(fixture.takeStarts(), 0)
        XCTAssertEqual(server.questions.map { $0["component"] }, ["hotlane"])
    }

    func testUnusableAnswersAreAskedAgainByCommand() throws {
        let unavailable = WatcherProcessProbeResult.ownerUnknown("Supervisor watch status is unavailable")
        for (name, reply) in [
            ("unknown component", #"{"components":{"hotlane":\#(Self.running)}}"# + "\n"),
            ("error", #"{"error":"unknown action or component"}"# + "\n"),
            ("not JSON", "hello\n"),
            ("not an object", "[]\n"),
            ("unknown shape", Self.reply(Self.edited(#""paused":false"#, #""paused":"no""#))),
            ("impossible pid", Self.reply(Self.edited("4242", "1"))),
            ("negative starts", Self.reply(Self.edited(#""starts":3"#, #""starts":-3"#))),
            ("missing limit", Self.reply(Self.edited(#""exit_timeout":10,"#, ""))),
            ("no pid field", Self.reply(Self.edited(#""pid":4242,"#, ""))),
            ("neighbour without pid field", Self.reply(Self.running).replacingOccurrences(of: #""pid":5555,"#, with: "")),
            ("no interval value", Self.reply(Self.edited(#""interval":0"#, #""interval":null"#))),
            ("empty error beside the jobs", Self.reply(Self.running).replacingOccurrences(of: #"{"components""#, with: #"{"error":null,"components""#)),
            ("starts with a decimal", Self.reply(Self.edited(#""starts":3"#, #""starts":3.0"#))),
            ("pid with a decimal", Self.reply(Self.edited("4242", "4242.0"))),
            ("broken neighbour", Self.reply(Self.running).replacingOccurrences(of: "5555", with: "0")),
            ("cut in the middle", String(Self.reply(Self.running).dropLast(40))),
            ("no line end", String(Self.reply(Self.running).dropLast())),
            ("over the limit", Self.reply(Self.edited(#""error":"""#, #""error":"\#(String(repeating: "e", count: 65_537))""#))),
            ("nothing", ""),
        ] {
            let fixture = try fixture(command: nil)
            let server = try InventedSupervisor(at: fixture.socket.path) { _ in reply }
            defer { server.stop() }
            assertSameAsCommand(fixture, unavailable, commandStarts: 1)
            XCTAssertEqual(server.questions.count, 2, "\(name): the socket must have been asked first")
        }
    }

    func testOldPlistStillGoesToTheCommand() throws {
        let fixture = try fixture(command: #"{"source":"launchd","runtime":{"configured":true,"loaded":true,"pid":77}}"#)
        let server = try InventedSupervisor(at: fixture.socket.path) { _ in Self.reply(Self.running) }
        defer { server.stop() }
        try Data().write(to: URL(fileURLWithPath: fixture.socket.launchAgents + "/com.brainlayer.watch.plist"))
        assertSameAsCommand(fixture, .ownerUnknown("Supervisor watch status is unavailable"), commandStarts: 1)
        XCTAssertEqual(server.questions.count, 0)
    }

    func testUpdateInProgressStillReadsUpdating() throws {
        let fixture = try fixture(command: Self.printed(Self.running))
        let server = try InventedSupervisor(at: fixture.socket.path) { _ in Self.reply(Self.running) }
        defer { server.stop() }
        XCTAssertNoThrow(try BrainBarKegLaunch.whileIdle(root: fixture.updateRoot) {})
        let custody = open(fixture.updateRoot + "/update-custody.lock", O_RDWR | O_CLOEXEC)
        XCTAssertGreaterThanOrEqual(custody, 0)
        defer { close(custody) }
        XCTAssertEqual(flock(custody, LOCK_EX | LOCK_NB), 0)
        assertSameAsCommand(fixture, .ownerUnknown("BrainBar is updating"), commandStarts: 0)
        XCTAssertEqual(server.questions.count, 0)
    }

    func testMissingRefusedOrUnsafeSocketGoesToTheCommand() throws {
        let missing = try fixture(command: Self.printed(Self.running))
        assertSameAsCommand(missing, .running(pid: 4242), commandStarts: 1)

        let plainFile = try fixture(command: Self.printed(Self.running))
        try Data().write(to: URL(fileURLWithPath: plainFile.socket.path))
        XCTAssertEqual(chmod(plainFile.socket.path, 0o600), 0)
        assertSameAsCommand(plainFile, .running(pid: 4242), commandStarts: 1)

        let refused = try fixture(command: Self.printed(Self.running))
        try InventedSupervisor(at: refused.socket.path) { _ in "" }.stop()
        let asked = Date()
        XCTAssertNil(refused.socket.answer(to: ["jobs", "component", "watch", "status"]))
        XCTAssertLessThan(Date().timeIntervalSince(asked), 0.1, "A dead daemon costs one failed connect")
        assertSameAsCommand(refused, .running(pid: 4242), commandStarts: 1)

        for (folder, mode) in [(true, mode_t(0o750)), (false, mode_t(0o660))] {
            let open = try fixture(command: Self.printed(Self.running))
            let server = try InventedSupervisor(at: open.socket.path) { _ in Self.reply(Self.running) }
            defer { server.stop() }
            XCTAssertEqual(chmod(folder ? (open.socket.path as NSString).deletingLastPathComponent : open.socket.path, mode), 0)
            assertSameAsCommand(open, .running(pid: 4242), commandStarts: 1)
            XCTAssertEqual(server.questions.count, 0)
        }

        var linked = try fixture(command: Self.printed(Self.running))
        let server = try InventedSupervisor(at: linked.socket.path) { _ in Self.reply(Self.running) }
        defer { server.stop() }
        let link = linked.root.appendingPathComponent("link").path
        try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: linked.root.path + "/s")
        linked.socket = .init(path: link + "/c.sock", launchAgents: linked.socket.launchAgents)
        assertSameAsCommand(linked, .running(pid: 4242), commandStarts: 1)
        XCTAssertEqual(server.questions.count, 0)
    }

    func testSilentAndDrippingServersShareOneWholeCallLimit() throws {
        for drip in [false, true] {
            let fixture = try fixture(command: Self.printed(Self.running))
            let server = try InventedSupervisor(at: fixture.socket.path, drip: drip) { _ in nil }
            defer { server.stop() }
            let asked = Date()
            XCTAssertNil(fixture.socket.answer(to: ["jobs", "component", "watch", "status"]))
            let waited = Date().timeIntervalSince(asked)
            XCTAssertGreaterThan(waited, 0.2, "The server was there and was given its time")
            XCTAssertLessThan(waited, 1)
            assertSameAsCommand(fixture, .running(pid: 4242), commandStarts: 1)
        }
    }

    func testCancelledQuestionStartsNoCommand() async throws {
        var fixture = try fixture(command: Self.printed(Self.running))
        fixture.socket.timeout = 10
        let server = try InventedSupervisor(at: fixture.socket.path) { _ in nil }
        defer { server.stop() }
        let probe = fixture.probe(over: fixture.socket)
        let task = Task.detached { probe.sample() }
        let giveUp = Date().addingTimeInterval(5)
        while server.questions.isEmpty, Date() < giveUp { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(server.questions.count, 1)
        let cancelled = Date()
        task.cancel()
        let result = await task.value
        XCTAssertEqual(result, .ownerUnknown("Supervisor watch status is unavailable"))
        XCTAssertLessThan(Date().timeIntervalSince(cancelled), 1)
        XCTAssertEqual(fixture.takeStarts(), 0)
    }

    func testOnlyStatusIsEverAskedAtTheSocket() throws {
        let fixture = try fixture(command: nil)
        let server = try InventedSupervisor(at: fixture.socket.path) { _ in Self.reply(Self.running) }
        defer { server.stop() }
        for arguments in [["jobs", "component", "watch", "restart"], ["jobs", "component", "watch", "env"],
                          ["jobs", "component", "nobody", "status"], ["pause"], ["resume"],
                          ["jobs", "component", "watch", "status", "--socket", "x"], []] {
            XCTAssertNil(fixture.socket.answer(to: arguments), "\(arguments)")
        }
        XCTAssertEqual(server.questions.count, 0)
    }
}

/// A control socket that exists only in this test's folder. A nil reply never answers.
private final class InventedSupervisor: @unchecked Sendable {
    private let lock = NSLock()
    private var asked: [[String: String]] = []
    private var stopped = false
    private let listener: Int32

    var questions: [[String: String]] { lock.withLock { asked } }
    private var isStopped: Bool { lock.withLock { stopped } }

    init(at path: String, drip: Bool = false, reply: @escaping @Sendable ([String: String]) -> String?) throws {
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        try XCTSkipIf(bytes.count >= MemoryLayout.size(ofValue: address.sun_path), "Test folder path is too long for a socket")
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        let listener = socket(AF_UNIX, SOCK_STREAM, 0)
        self.listener = listener
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(listener, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard bound == 0, chmod(path, 0o600) == 0, listen(listener, 8) == 0 else { throw POSIXError(.EADDRNOTAVAIL) }
        Thread.detachNewThread { [self] in
            while true {
                let client = accept(listener, nil, nil)
                guard client >= 0, !isStopped else { return }
                Thread.detachNewThread { self.serve(client, drip: drip, reply: reply) }
            }
        }
    }

    private func serve(_ client: Int32, drip: Bool, reply: ([String: String]) -> String?) {
        defer { close(client) }
        var noSigPipe: Int32 = 1
        setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
        var line = Data(), byte: UInt8 = 0
        while read(client, &byte, 1) == 1, byte != 10 { line.append(byte) }
        guard let question = try? JSONSerialization.jsonObject(with: line) as? [String: String] else { return }
        lock.withLock { asked.append(question) }
        guard let text = reply(question) else {
            while !isStopped, !drip || write(client, " ", 1) == 1 { usleep(20_000) }
            return
        }
        let bytes = Array(text.utf8)
        var sent = 0
        while sent < bytes.count {
            let count = bytes[sent...].withUnsafeBytes { write(client, $0.baseAddress, $0.count) }
            guard count > 0 else { return }
            sent += count
        }
    }

    func stop() {
        guard lock.withLock({ stopped ? false : { stopped = true; return true }() }) else { return }
        shutdown(listener, SHUT_RDWR)
        close(listener)
    }
}
