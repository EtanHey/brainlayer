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
            case .custodyUnavailable: "BrainBar couldn't check whether an update is running"
            }
        }
    }

    public static func whileIdle<T>(root: String = root, _ launch: () throws -> T) throws -> T {
        try withLock(root: root, mode: LOCK_SH, launch)
    }

    public static func liveUpdatePID(root: String = root) throws -> Int32? {
        do {
            return try whileIdle(root: root) { nil }
        } catch Blocked.updating {
            return try readOwnerPID(root: root)
        }
    }

    private static func readOwnerPID(root: String) throws -> Int32? {
        guard let text = try read(root + "/update.lock/pid", encoding: .ascii)?.trimmingCharacters(in: .whitespacesAndNewlines),
              text.utf8.count <= 10, text.utf8.allSatisfy({ (48...57).contains($0) }),
              let pid = Int32(text), pid > 1 else { return nil }
        if kill(pid, 0) == 0 || errno == EPERM { return pid }
        guard errno == ESRCH else { throw Blocked.custodyUnavailable }
        return nil
    }

    /// Read an idle receipt under shared custody so an installer cannot finish
    /// between reading its last step and deciding whether it is still active.
    public static func updateReceipt(root: String) throws -> (text: String?, active: Bool) {
        let path = root + "/update-state"
        do {
            return try whileIdle(root: root) { (try read(path), false) }
        } catch Blocked.updating {
            return (try read(path), true)
        }
    }

    /// A waiting helper exits without mutating the keg. Only its own operation
    /// can settle the receipt, using the same exclusive lock as the installer.
    @discardableResult
    public static func cancelWaiting(root: String, operation: String) throws -> String? {
        try withLock(root: root, mode: LOCK_EX) {
            let receipt = try read(root + "/update-state")
            let lines = receipt?.components(separatedBy: "\n") ?? []
            guard lines.count >= 2, lines[0] == operation else { return nil }
            guard lines[1] == "waiting" else { return receipt }
            try Data("\(operation)\ncancelled\n\n".utf8)
                .write(to: URL(fileURLWithPath: root + "/update-state"), options: .atomic)
            return nil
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

    private static func read(_ path: String, encoding: String.Encoding = .utf8) throws -> String? {
        do { return String(data: try Data(contentsOf: URL(fileURLWithPath: path)), encoding: encoding) }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile { return nil }
        catch { throw Blocked.custodyUnavailable }
    }
}
