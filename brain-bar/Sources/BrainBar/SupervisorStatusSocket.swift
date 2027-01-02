import BrainBarLifecycle
import Darwin
import Foundation

/// `brainlayer jobs component <name> status`, asked at the supervisor's own control socket.
struct SupervisorStatusSocket: Sendable {
    /// The jobs BrainBar asks about, and the plist that would still own each one.
    private static let labels = ["watch": "com.brainlayer.watch", "drain": "com.brainlayer.drain",
                                 "hotlane": "com.brainlayer.hotlane-brainbar"]

    let path: String
    let launchAgents: String
    /// For connecting, writing and reading together.
    var timeout: TimeInterval = 0.25

    static let live: Self = {
        let environment = ProcessInfo.processInfo.environment
        let home = environment["HOME"].flatMap { $0.isEmpty ? nil : $0 } ?? NSHomeDirectory()
        let override = environment["BRAINLAYER_SUPERVISOR_SOCKET"].flatMap { $0.isEmpty ? nil : $0 }
        return Self(path: override.map { ($0 as NSString).expandingTildeInPath }
                        ?? home + "/.local/share/brainlayer/supervisor/control.sock",
                    launchAgents: home + "/Library/LaunchAgents")
    }()

    /// The command line's own answer, or nil when only the command line can give it.
    func answer(to arguments: [String]) -> String? {
        guard arguments.count == 4, arguments[0] == "jobs", arguments[1] == "component", arguments[3] == "status",
              let label = Self.labels[arguments[2]], !legacyPlistMayExist(label), let line = ask(arguments[2])
        else { return nil }
        struct Reply: Decodable { let components: [String: BrainBarSupervisorRuntime] }
        struct Printed: Encodable { let source = "supervisor"; let runtime: BrainBarSupervisorRuntime }
        // The command refuses the whole answer when any component in it is malformed.
        guard let raw = (try? JSONSerialization.jsonObject(with: line)) as? [String: Any], raw["error"] == nil,
              let rows = raw["components"] as? [String: [String: Any]], rows.values.allSatisfy(Self.hasCommandFields),
              let reply = try? JSONDecoder().decode(Reply.self, from: line),
              reply.components.values.allSatisfy({ $0.isValid && ($0.exit_timeout ?? -1) >= 0 }),
              let runtime = reply.components[arguments[2]],
              let printed = try? JSONEncoder().encode(Printed(runtime: runtime)) else { return nil }
        return String(decoding: printed, as: UTF8.self)
    }

    /// What decoding cannot see: a field left out against one that is null, and 3.0 against 3.
    private static func hasCommandFields(_ row: [String: Any]) -> Bool {
        func isInteger(_ value: Any?) -> Bool { (value as? NSNumber).map { !CFNumberIsFloatType($0) } ?? false }
        return isInteger(row["starts"]) && (row["pid"] is NSNull || isInteger(row["pid"])) && !(row["interval"] is NSNull)
    }

    private func legacyPlistMayExist(_ label: String) -> Bool {
        var info = stat()
        return lstat(launchAgents + "/\(label).plist", &info) == 0 || errno != ENOENT
    }

    private static func isPrivate(_ path: String, _ kind: mode_t) -> Bool {
        var info = stat()
        return lstat(path, &info) == 0 && info.st_mode & S_IFMT == kind && info.st_uid == getuid() && info.st_mode & 0o077 == 0
    }

    private func ask(_ component: String) -> Data? {
        let deadline = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) + UInt64(timeout * 1_000_000_000)
        guard Self.isPrivate((path as NSString).deletingLastPathComponent, S_IFDIR), Self.isPrivate(path, S_IFSOCK) else { return nil }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var noSigPipe: Int32 = 1
        guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size)) == 0,
              fcntl(fd, F_SETFD, FD_CLOEXEC) == 0, fcntl(fd, F_SETFL, O_NONBLOCK) == 0 else { return nil }

        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { return nil }
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        let connected = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard connected == 0, SocketPeer.system.matchesUser(fd: fd, path: path) else { return nil }

        // Far below the socket's send buffer, so a short write means a broken peer.
        let question = Array(#"{"action":"status","component":"\#(component)","owner":""}"#.utf8) + [10]
        guard write(fd, question, question.count) == question.count else { return nil }
        return readLine(fd, until: deadline)
    }

    private func readLine(_ fd: Int32, until deadline: UInt64) -> Data? {
        var line = Data()
        var buffer = [UInt8](repeating: 0, count: 8192)
        while line.count < 65_537, !Task.isCancelled {
            let now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
            guard now < deadline else { return nil }
            var ready = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            // Short waits, so a cancelled probe is noticed.
            guard poll(&ready, 1, Int32(min((deadline - now) / 1_000_000 + 1, 20))) > 0 else { continue }
            let count = read(fd, &buffer, min(buffer.count, 65_537 - line.count))
            if count < 0, errno == EAGAIN || errno == EINTR { continue }
            guard count > 0 else { return nil }
            if let end = buffer[..<count].firstIndex(of: 10) {
                line.append(contentsOf: buffer[..<end])
                return line
            }
            line.append(contentsOf: buffer[..<count])
        }
        return nil
    }
}
