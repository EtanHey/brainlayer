import BrainBarLifecycle
import Darwin
import Foundation

/// `brainlayer jobs component <name> status`, asked at the supervisor's own control socket.
struct SupervisorStatusSocket: Sendable {
    let path: String
    let launchAgents: String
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
    func answer(to arguments: [String]) -> String? { nil }
}
