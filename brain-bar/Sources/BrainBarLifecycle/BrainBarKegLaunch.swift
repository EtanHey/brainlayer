import Darwin
import Foundation

/// Shared with the installer: readers hold the OS lock through spawn. The
/// installer excludes new launches before stopping the app and daemon.
public enum BrainBarKegLaunch {
    public static let message = "BrainBar is updating"
    public static let root = ProcessInfo.processInfo.environment["BRAINBAR_UPDATE_ROOT"]
        .flatMap { $0.isEmpty ? nil : $0 } ?? NSHomeDirectory() + "/Library/Application Support/BrainBar"

    public enum Blocked: LocalizedError, Equatable {
        case updating
        case custodyUnavailable

        public var errorDescription: String? {
            switch self {
            case .updating: BrainBarKegLaunch.message
            case .custodyUnavailable: "BrainBar update custody is unavailable"
            }
        }
    }

    public static func whileIdle<T>(root: String = root, _ launch: () throws -> T) throws -> T {
        try withLock(root: root, mode: LOCK_SH) {
            if let pidFile = try read(root + "/update.lock/pid") {
                guard let pid = Int32(pidFile.trimmingCharacters(in: .whitespacesAndNewlines)), pid > 1 else {
                    throw Blocked.custodyUnavailable
                }
                if kill(pid, 0) == 0 || errno == EPERM { throw Blocked.updating }
                guard errno == ESRCH else { throw Blocked.custodyUnavailable }
            }
            if let state = try read(root + "/update-state"),
               !["success", "failed", "cancelled"].contains(state.components(separatedBy: "\n").dropFirst().first ?? "") {
                throw Blocked.updating
            }
            return try launch()
        }
    }

    /// A waiting helper exits without mutating the keg. Only its own operation
    /// can settle the receipt, using the same exclusive lock as the installer.
    public static func cancelWaiting(root: String, operation: String) throws {
        try withLock(root: root, mode: LOCK_EX) {
            let lines = try read(root + "/update-state")?.components(separatedBy: "\n") ?? []
            guard lines.count >= 2, lines[0] == operation, lines[1] == "waiting" else { return }
            try Data("\(operation)\ncancelled\n\n".utf8)
                .write(to: URL(fileURLWithPath: root + "/update-state"), options: .atomic)
        }
    }

    private static func withLock<T>(root: String, mode: Int32, _ body: () throws -> T) throws -> T {
        do {
            try FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
        } catch { throw Blocked.custodyUnavailable }
        // Never unlink this file. All participants must lock the same inode.
        let fd = open(root + "/update-custody.lock", O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw Blocked.custodyUnavailable }
        defer { close(fd) }
        guard flock(fd, mode | LOCK_NB) == 0 else {
            throw errno == EWOULDBLOCK ? Blocked.updating : Blocked.custodyUnavailable
        }
        return try body()
    }

    private static func read(_ path: String) throws -> String? {
        do { return try String(contentsOfFile: path, encoding: .utf8) }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile { return nil }
        catch { throw Blocked.custodyUnavailable }
    }
}
