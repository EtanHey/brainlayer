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
        let parts = text.split(separator: ":", omittingEmptySubsequences: false)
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

/// IDs of the ten user-facing rows. The same CLI also reports jobs managed by the scheduler.
enum BrainBarScheduleID: String, Sendable {
    case backupDaily = "backup-daily"
    case jsonlBackup = "jsonl-backup"
    case maintenanceNightly = "maintenance-nightly"
    case maintenanceWeekly = "maintenance-weekly"
    case decay
    case repairFTS = "repair-fts"
    case walCheckpoint = "wal-checkpoint"
    case watch, hotlane, drain
}

struct BrainBarScheduleJob: Decodable, Equatable, Sendable {
    let id: String
    let title: String
    let cadence: String
    let weekday: Int?
    let time: BrainBarScheduleTime?
    let enabled: Bool?
    let nextRun: Date?
    let revision: String?
    let editable: Bool
    let reason: String
    let executionState: String?

    var isResident: Bool { cadence == "always-running" }
    var isWeekly: Bool { cadence == "weekly" }

    var editorValues: BrainBarScheduleModel.Values? {
        guard editable, let revision, !revision.isEmpty, let time, let enabled else { return nil }
        switch (cadence, weekday) {
        case ("daily", nil):
            return .init(time: time, weekday: nil, enabled: enabled)
        case ("weekly", let day?) where (1...7).contains(day):
            return .init(time: time, weekday: day, enabled: enabled)
        default:
            return nil
        }
    }

    func withoutReadback(reason: String) -> Self {
        .init(id: id, title: title, cadence: cadence, weekday: nil, time: nil, enabled: nil, nextRun: nil,
              revision: nil, editable: false, reason: reason, executionState: nil)
    }
}

struct BrainBarLegacySchedule: Decodable, Equatable, Identifiable {
    let id: String
    let enabled: Bool?
    let time: BrainBarScheduleTime?
    let nextRun: Date?
    let reason: String
}

struct BrainBarScheduleSafeguard: Decodable, Equatable {
    let id: String
    let intervalSeconds: Int
    let reason: String
}

@MainActor
final class BrainBarScheduleModel: ObservableObject {
    struct Values: Equatable, Sendable {
        var time: BrainBarScheduleTime
        var weekday: Int?
        var enabled: Bool
    }

    struct Draft: Equatable {
        let revision: String
        var values: Values

        func arguments(comparedTo saved: Values) -> [String] {
            var arguments: [String] = []
            if values.time != saved.time { arguments += ["--time", values.time.wireValue] }
            if let day = values.weekday, day != saved.weekday { arguments += ["--weekday", String(day)] }
            if values.enabled != saved.enabled { arguments.append(values.enabled ? "--on" : "--off") }
            return arguments
        }
    }

    struct Row: Equatable, Identifiable {
        var job: BrainBarScheduleJob
        var draft: Draft?
        var isSaving = false
        var error: String?

        var id: String { job.id }
        var showsControls: Bool { job.editorValues != nil }
        var canSave: Bool {
            guard !isSaving, let saved = job.editorValues, let draft else { return false }
            return draft.values != saved
        }
        var time: BrainBarScheduleTime? { draft?.values.time ?? job.time }
        var weekday: Int? { draft?.values.weekday ?? job.weekday }
        var enabled: Bool? { draft?.values.enabled ?? job.enabled }
        var nextRun: Date? { !isSaving && job.enabled == true ? job.nextRun : nil }
        var readOnlyReason: String? {
            showsControls ? nil : BrainBarScheduleModel.reason(job.reason, fallback: "Schedule time is unavailable.")
        }
    }

    @Published private(set) var rows: [Row] = []
    @Published private(set) var legacy: [BrainBarLegacySchedule]?
    @Published private(set) var safeguard: BrainBarScheduleSafeguard?
    @Published private(set) var listError: String?

    private let runner: (any BrainLayerCLIRunning)?
    private var lastListAttempt: Date?
    private var isListing = false
    private var writeGeneration = 0
    var readsSchedules: Bool { runner != nil }

    static let listArguments = ["schedule", "list", "--schema", "2", "--json"]
    static let legacyArguments = ["schedule", "list", "--json"]
    nonisolated private static let timeout: TimeInterval = 20
    private static let listInterval: TimeInterval = 60

    init(runner: (any BrainLayerCLIRunning)?) {
        self.runner = runner
    }

    func row(id: String) -> Row? { rows.first { $0.id == id } }
    func row(id: BrainBarScheduleID) -> Row? { row(id: id.rawValue) }

    func needsLoad(now: Date) -> Bool {
        runner != nil && !isListing && !rows.contains(where: \.isSaving)
            && lastListAttempt.map { now.timeIntervalSince($0) >= Self.listInterval } != false
    }

    func load(now: Date = Date()) async {
        guard let runner, needsLoad(now: now) else { return }
        isListing = true
        lastListAttempt = now
        let generation = writeGeneration
        defer { isListing = false }

        let result = await Self.run(runner, Self.listArguments)
        guard generation == writeGeneration else { return }
        if let result, !result.timedOut, result.updateBlock == nil {
            let list = Self.decode(ListReply.self, result.stdout)
            if result.terminationStatus == 0,
               let list, list.schema == 2, list.status == .ok,
               let jobs = list.jobs?.compactMap(\.job), Set(jobs.map(\.id)).count == jobs.count {
                let previous = Dictionary(uniqueKeysWithValues: rows.map { ($0.id, $0) })
                rows = jobs.map { job in
                    let previousRow = previous[job.id]
                    // A missing readback stays uncertain until every attempted value is observed.
                    let probingSave = previousRow?.job.revision == nil
                        && previousRow?.draft != nil && previousRow?.error != nil
                    let draft = previousRow?.draft.flatMap { draft in
                        if probingSave { return job.editorValues == draft.values ? nil : draft }
                        return job.editorValues.map { $0 != draft.values } == true ? draft : nil
                    }
                    let error = probingSave
                        ? (draft == nil ? nil : previousRow?.error)
                        : (previousRow?.job.revision == job.revision ? previousRow?.error : nil)
                    return Row(job: job, draft: draft, error: error)
                }
                legacy = nil
                safeguard = list.safeguards?.first { $0.id == "wal-checkpoint-fallback" && $0.intervalSeconds > 0 }
                listError = nil
                return
            }
            if result.terminationStatus == 1, let list, list.schema == 2, list.status == .error {
                rows = []
                legacy = nil
                safeguard = nil
                listError = Self.reason(list.reason, fallback: "Couldn’t read schedules.")
                return
            }
            if Self.refusesV2(result) {
                let legacyResult = await Self.run(runner, Self.legacyArguments)
                guard generation == writeGeneration else { return }
                if let legacyResult, !legacyResult.timedOut, legacyResult.updateBlock == nil,
                   let list = Self.decode(LegacyList.self, legacyResult.stdout), list.schema == 1 {
                    rows = []
                    legacy = list.jobs
                    safeguard = nil
                    listError = nil
                    return
                }
                listError = Self.failure(legacyResult, action: "read schedules")
                return
            }
        }
        listError = Self.failure(result, action: "read schedules")
    }

    func editTime(id: String, time: BrainBarScheduleTime) {
        edit(id: id) { $0.time = time }
    }

    func setEnabled(id: String, enabled: Bool) {
        edit(id: id) { $0.enabled = enabled }
    }

    func setWeekday(id: String, weekday: Int) {
        guard (1...7).contains(weekday), row(id: id)?.job.isWeekly == true else { return }
        edit(id: id) { $0.weekday = weekday }
    }

    func discardEdits() {
        for index in rows.indices where !rows[index].isSaving {
            var row = rows[index]
            guard row.draft != nil || row.error != nil else { continue }
            row.draft = nil
            row.error = nil
            rows[index] = row
        }
    }

    private func edit(id: String, _ update: (inout Values) -> Void) {
        guard let index = rows.firstIndex(where: { $0.id == id }),
              !rows[index].isSaving, let original = rows[index].job.editorValues,
              let revision = rows[index].job.revision else { return }
        var row = rows[index]
        var draft = row.draft ?? Draft(revision: revision, values: original)
        let previous = draft.values
        update(&draft.values)
        guard draft.values != previous else { return }
        row.draft = draft.values == original ? nil : draft
        row.error = nil
        rows[index] = row
    }

    @discardableResult
    func save(id: String) -> Task<Void, Never>? {
        guard let runner, let index = rows.firstIndex(where: { $0.id == id }),
              rows[index].canSave, let saved = rows[index].job.editorValues,
              let draft = rows[index].draft else { return nil }
        writeGeneration += 1
        rows[index].isSaving = true
        rows[index].error = nil
        let arguments = ["schedule", "set", id, "--schema", "2"] + draft.arguments(comparedTo: saved)
            + ["--if-revision", draft.revision, "--json"]
        return Task {
            let result = await Self.run(runner, arguments)
            finishSave(id: id, index: index, result: result)
        }
    }

    private func finishSave(id: String, index: Int, result: BrainLayerCLIResult?) {
        // Lists cannot replace these rows while a save is in flight.
        var row = rows[index]
        row.isSaving = false
        let fallback = Self.failure(result, action: "save this schedule")
        if let result, !result.timedOut, result.updateBlock == nil,
           let reply = Self.decode(SetReply.self, result.stdout), reply.schema == 2 {
            let readback = reply.job.flatMap { $0.id == id ? $0 : nil }
            switch (result.terminationStatus, reply.status, readback) {
            case (0, .ok, let job?):
                row.job = job
                row.draft = nil
            case (1, .error, let job):
                if let job, job.revision != row.draft?.revision { row.draft = nil }
                let failure = Self.reason(reply.reason, fallback: fallback)
                row.job = job ?? row.job.withoutReadback(reason: failure)
                row.error = failure
            default:
                row.job = row.job.withoutReadback(reason: fallback)
                row.error = fallback
            }
        } else {
            row.job = row.job.withoutReadback(reason: fallback)
            row.error = fallback
        }
        rows[index] = row
        if row.job.enabled == nil {
            // Probe on the next normal refresh following an unverified write.
            lastListAttempt = nil
        }
    }

    private enum Status: String, Decodable { case ok, error }

    private struct ListReply: Decodable {
        let schema: Int
        let status: Status
        let jobs: [ListedJob]?
        let safeguards: [BrainBarScheduleSafeguard]?
        let reason: String?
    }

    private struct ListedJob: Decodable {
        private enum Keys: String, CodingKey { case id }
        let job: BrainBarScheduleJob?

        init(from decoder: Decoder) throws {
            let fields = try decoder.container(keyedBy: Keys.self)
            let id = try fields.decode(String.self, forKey: .id)
            // Skip unknown rows before reading any fields specific to today's UI.
            job = BrainBarScheduleID(rawValue: id) == nil ? nil : try BrainBarScheduleJob(from: decoder)
        }
    }

    private struct SetReply: Decodable {
        let schema: Int
        let status: Status
        let job: BrainBarScheduleJob?
        let reason: String?
    }

    private struct LegacyList: Decodable {
        let schema: Int
        let jobs: [BrainBarLegacySchedule]
    }

    private static func refusesV2(_ result: BrainLayerCLIResult) -> Bool {
        if result.terminationStatus == 0 {
            return Self.decode(LegacyList.self, result.stdout)?.schema == 1
        }
        let stderr = result.stderr.replacingOccurrences(of: #"\x1B\[[0-?]*[ -/]*[@-~]"#, with: "",
                                                      options: .regularExpression)
        return stderr.contains("No such option: --schema") || stderr.contains("Unsupported schedule schema")
    }

    nonisolated static func reason(_ value: String?, fallback: String) -> String {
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

    nonisolated private static func run(_ runner: any BrainLayerCLIRunning, _ arguments: [String]) async -> BrainLayerCLIResult? {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                continuation.resume(returning: runner.run(arguments, timeout: timeout))
            }
        }
    }
}
