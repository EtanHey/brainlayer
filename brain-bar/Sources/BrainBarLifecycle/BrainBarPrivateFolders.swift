import Darwin
import Foundation

/// Both executables can be the first to write under the data root.
public enum BrainBarPrivateFolders {
    public enum Root: String, CaseIterable {
        case data = ".local/share/brainlayer"
        case runtime = ".brainlayer"
    }

    public static func withRoot(_ root: Root, home: URL, _ body: (Int32) throws -> Void) throws {
        // HOME itself can be a link. Pin its target, then refuse links below it.
        let flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC
        var fd = Darwin.open(home.path, flags)
        guard fd >= 0 else { throw POSIXError(.init(rawValue: errno) ?? .EIO) }
        defer { Darwin.close(fd) }
        let parts = root.rawValue.components(separatedBy: "/")
        for (index, part) in parts.enumerated() {
            let mode: mode_t = index == parts.count - 1 ? 0o700 : 0o777
            if mkdirat(fd, part, mode) != 0 && errno != EEXIST {
                throw POSIXError(.init(rawValue: errno) ?? .EIO)
            }
            let next = openat(fd, part, flags | O_NOFOLLOW)
            guard next >= 0 else { throw POSIXError(.init(rawValue: errno) ?? .EIO) }
            Darwin.close(fd)
            fd = next
        }
        try body(fd)
    }

    public static func createDirectory(at directory: URL, home: URL) throws {
        let files = FileManager.default
        var isDirectory: ObjCBool = false
        if files.fileExists(atPath: directory.path, isDirectory: &isDirectory), isDirectory.boolValue { return }
        // BadgeStateReader can return a path relative to the physical home.
        homes: for base in [home, home.resolvingSymlinksInPath()] {
            for root in Root.allCases {
                let path = base.appendingPathComponent(root.rawValue).path
                if directory.path == path || directory.path.hasPrefix(path + "/") {
                    try withRoot(root, home: home) { _ in }
                    if directory.path == path { return }
                    break homes
                }
            }
        }
        try files.createDirectory(at: directory, withIntermediateDirectories: true)
    }
}
