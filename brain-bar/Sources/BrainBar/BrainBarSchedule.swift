import Combine
import Foundation

/// The CLI sends a local wall-clock time, independent of the date and the time zone of its next run.
struct BrainBarScheduleTime: Decodable, Equatable, Sendable {
    let hour: Int
    let minute: Int

    var wireValue: String { String(format: "%02d:%02d", hour, minute) }

    init(hour: Int, minute: Int) {
        self.hour = hour
        self.minute = minute
    }

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        let text = try value.decode(String.self)
        let parts = text.split(separator: ":")
        guard parts.count == 2, parts.allSatisfy({ part in
            part.utf8.count == 2 && part.utf8.allSatisfy { (48...57).contains($0) }
        }),
              let hour = Int(parts[0]), let minute = Int(parts[1]),
              (0...23).contains(hour), (0...59).contains(minute) else {
            throw DecodingError.dataCorruptedError(in: value, debugDescription: "Expected HH:MM")
        }
        self.init(hour: hour, minute: minute)
    }
}

struct BrainBarScheduleJob: Decodable, Equatable, Sendable {
    let id: String
    let label: String
    let title: String
    let enabled: Bool
    let time: BrainBarScheduleTime?
    let nextRun: Date?
    let editable: Bool
    let reason: String
}

@MainActor
final class BrainBarScheduleModel: ObservableObject {
    enum Change: Equatable, Sendable {
        case time(BrainBarScheduleTime)
        case enabled(Bool)

        var arguments: [String] {
            switch self {
            case let .time(value): ["--time", value.wireValue]
            case let .enabled(on): [on ? "--on" : "--off"]
            }
        }

        var isTime: Bool {
            if case .time = self { return true }
            return false
        }
    }

    struct Row: Equatable, Identifiable {
        var job: BrainBarScheduleJob
        /// Unsent edits in the order they were made, at most one per control: the CLI takes one flag per write.
        var pending: [Change] = []
        var inFlight: Change?
        /// Each control's own save error, keyed by `Change.isTime`. One control's failure or success never replaces or
        /// clears the other's, so a time that never saved stays reported after the switch saves.
        var errors: [Bool: String] = [:]
        var error: String? {
            let reasons = [errors[true], errors[false]].compactMap { $0 }
            guard let first = reasons.first else { return nil }
            return reasons.count == 2 && reasons[1] != first ? first + " " + reasons[1] : first
        }

        var id: String { job.id }
        var showsControls: Bool { job.editable && job.time != nil }
        var isWriting: Bool { inFlight != nil }
        var isSaving: Bool { !pending.isEmpty || isWriting }
        var readOnlyReason: String? {
            showsControls ? nil : BrainBarScheduleModel.reason(job.reason, fallback: "Schedule time is unavailable.")
        }
        /// Each control shows its own newest unconfirmed value, so a pending switch never hides the time being saved
        /// and a pending time never hides the switch being saved. A time save turns the job on, but the switch stays
        /// as confirmed until the CLI says so.
        private var unconfirmed: [Change] { [inFlight].compactMap { $0 } + pending }
        var time: BrainBarScheduleTime? {
            for case let .time(value) in unconfirmed.reversed() { return value }
            return job.time
        }
        var enabled: Bool {
            for case let .enabled(on) in unconfirmed.reversed() { return on }
            return job.enabled
        }
        var nextRun: Date? { enabled ? job.nextRun : nil }
    }

    @Published private(set) var rows: [Row] = []
    @Published private(set) var listError: String?
    private(set) var isUnsupported = false

    private let runner: (any BrainLayerCLIRunning)?
    private let debounce: Duration
    private var lastListAttempt: Date?
    private var isListing = false
    private var editGeneration = 0
    private var saves: [String: Task<Void, Never>] = [:]

    static let listArguments = ["schedule", "list", "--json"]
    nonisolated private static let timeout: TimeInterval = 20
    // The Jobs page's timestamps must roll over after a scheduled run, even when the window stays open.
    private static let listInterval: TimeInterval = 60

    init(runner: (any BrainLayerCLIRunning)?, debounce: Duration = .milliseconds(600)) {
        self.runner = runner
        self.debounce = debounce
    }

    func row(id: String) -> Row? { rows.first { $0.id == id } }
    func row(label: String) -> Row? { rows.first { $0.job.label == label } }

    func needsLoad(now: Date) -> Bool {
        runner != nil && !isUnsupported && !isListing && saves.isEmpty
            && lastListAttempt.map { now.timeIntervalSince($0) >= Self.listInterval } != false
    }

    func load(now: Date = Date()) async {
        guard let runner, needsLoad(now: now) else { return }
        isListing = true
        lastListAttempt = now
        let generation = editGeneration
        defer { isListing = false }

        let result = await Self.run(runner, Self.listArguments)
        guard generation == editGeneration else { return }
        if let result, result.terminationStatus != 0, !result.timedOut, result.updateBlock == nil,
           result.stderr.replacingOccurrences(of: #"\x1B\[[0-?]*[ -/]*[@-~]"#, with: "", options: .regularExpression)
            .contains("No such command 'schedule'") {
            // The process can report this only on the command-capability probe. Keep the 1.6.22 UI.
            isUnsupported = true
            rows = []
            listError = nil
            return
        }

        guard let result, result.terminationStatus == 0, !result.timedOut, result.updateBlock == nil,
              let list = Self.decode(ListReply.self, result.stdout), list.schema == 1,
              Set(list.jobs.map(\.id)).count == list.jobs.count else {
            listError = Self.failure(result, action: "read schedules")
            return
        }
        let previous = rows
        rows = list.jobs.map { job in
            let old = previous.first { $0.id == job.id }
            return Row(job: job, errors: old?.errors ?? [:])
        }
        listError = nil
    }

    func editTime(id: String, time: BrainBarScheduleTime) {
        guard let row = row(id: id), row.time != time else { return }
        queue(id: id, change: .time(time), delay: debounce)
    }

    func setEnabled(id: String, enabled: Bool) {
        guard let row = row(id: id), row.enabled != enabled else { return }
        queue(id: id, change: .enabled(enabled), delay: .zero)
    }

    func waitForSave(id: String) async {
        await saves[id]?.value
    }

    private func queue(id: String, change: Change, delay: Duration) {
        guard runner != nil,
              let index = rows.firstIndex(where: { $0.id == id }), rows[index].showsControls else { return }
        editGeneration += 1
        var row = rows[index]
        // A new edit dismisses its own control's error; the other control's error stays until that control saves.
        row.errors[change.isTime] = nil
        row.pending.removeAll { $0.isTime == change.isTime }
        row.pending.append(change)
        rows[index] = row
        guard !row.isWriting else { return }

        saves[id]?.cancel()
        saves[id] = Task { [weak self] in
            if delay > .zero {
                do { try await Task.sleep(for: delay) }
                catch { return }
            }
            guard !Task.isCancelled else { return }
            await self?.save(id: id)
        }
    }

    private func save(id: String) async {
        guard let runner, let index = rows.firstIndex(where: { $0.id == id }) else { return }
        var row = rows[index]
        while !row.pending.isEmpty, row.showsControls {
            let change = row.pending.removeFirst()
            row.inFlight = change
            rows[index] = row

            let result = await Self.run(runner, ["schedule", "set", id] + change.arguments + ["--json"])
            row = rows[index]
            let reply = result.flatMap { Self.decode(SetReply.self, $0.stdout) }
            let readback = reply?.job.flatMap { $0.id == id && $0.label == row.job.label ? $0 : nil }
            var failure: String?
            if let result, !result.timedOut, result.updateBlock == nil, let reply {
                switch (result.terminationStatus, reply.status, readback) {
                case (0, .ok, let job?):
                    row.job = job
                case (1, .error, let job):
                    if let job { row.job = job }
                    failure = Self.reason(reply.reason, fallback: "Couldn’t save this schedule.")
                default:
                    failure = Self.failure(result, action: "save this schedule")
                }
            } else {
                failure = Self.failure(result, action: "save this schedule")
            }
            // Each write settles only its own control's error: a successful Off keeps a failed time's reason shown.
            row.errors[change.isTime] = failure
        }
        row.pending = []
        row.inFlight = nil
        saves[id] = nil
        rows[index] = row
    }

    private struct ListReply: Decodable {
        let schema: Int
        let jobs: [BrainBarScheduleJob]
    }

    private struct SetReply: Decodable {
        enum Status: String, Decodable { case ok, error }
        let status: Status
        let job: BrainBarScheduleJob?
        let reason: String?
    }

    nonisolated private static func reason(_ value: String?, fallback: String) -> String {
        let text = value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !text.isEmpty else { return fallback }
        return String(SecretScrubber.scrub(text).text.prefix(300))
    }

    private static func failure(_ result: BrainLayerCLIResult?, action: String) -> String {
        let fallback = "Couldn’t \(action)."
        guard let result else { return "Couldn’t \(action). The brainlayer CLI is unavailable." }
        if let blocked = result.updateBlock { return blocked.localizedDescription }
        if result.timedOut { return "Couldn’t \(action). The brainlayer CLI timed out." }
        let details = DriveAuthJSON.lastObject(in: result.stdout)
        return reason(details?["reason"] as? String, fallback: fallback)
    }

    private static func decode<T: Decodable>(_ type: T.Type, _ output: String) -> T? {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        decoder.dateDecodingStrategy = .custom { decoder in
            let value = try decoder.singleValueContainer()
            guard let date = BackupLogReader.isoDate(try value.decode(String.self)) else {
                throw DecodingError.dataCorruptedError(in: value, debugDescription: "Expected an ISO 8601 timestamp")
            }
            return date
        }
        return try? decoder.decode(type, from: Data(output.utf8))
    }

    private static func run(_ runner: any BrainLayerCLIRunning, _ arguments: [String]) async -> BrainLayerCLIResult? {
        await Task.detached(priority: .utility) { runner.run(arguments, timeout: timeout) }.value
    }
}
