import Darwin
import Foundation
import os

/// Check the connected socket once, before exchanging any frames.
package struct SocketPeer: Sendable {
    package static let system = SocketPeer { fd in
        var uid: uid_t = 0
        var gid: gid_t = 0
        guard getpeereid(fd, &uid, &gid) == 0 else { return nil }
        return uid
    }

    private let readUID: @Sendable (Int32) -> uid_t?
    private let report: @Sendable (String) -> Void
    private let refusals = OSAllocatedUnfairLock(initialState: [String: String]())

    package init(
        report: @escaping @Sendable (String) -> Void = { NSLog("%@", $0) },
        readUID: @escaping @Sendable (Int32) -> uid_t?
    ) {
        self.report = report
        self.readUID = readUID
    }

    package func matchesUser(fd: Int32, path: String) -> Bool {
        let uid = getuid()
        let peer = readUID(fd)
        let accepted = peer == uid
        let observed = peer.map { String($0) } ?? "unknown"
        let changed = refusals.withLock { active in
            if accepted {
                return active.removeValue(forKey: path) != nil
            }
            return active.updateValue(observed, forKey: path) != observed
        }
        if changed {
            let state = accepted ? "verified" : "refused"
            report("Socket peer \(state) path=\(path.debugDescription) uid=\(uid) peer_uid=\(observed)")
        }
        return accepted
    }
}
