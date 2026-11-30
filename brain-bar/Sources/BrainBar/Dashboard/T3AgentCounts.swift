import Foundation

/// One Mac as T3 sees it. `running` is nil when the count is unavailable.
struct MacAgents: Equatable, Sendable {
    let id: String
    let name: String
    let isThisMac: Bool
    let running: [AgentFamily: Int]?
}

struct T3AgentSnapshot: Equatable, Sendable {
    enum Source: Equatable, Sendable { case t3, processesOnly(reason: String) }
    let macs: [MacAgents]
    let source: Source
    let takenAt: Date
}

protocol T3AgentSource: Sendable {
    func snapshot() async -> T3AgentSnapshot
}
