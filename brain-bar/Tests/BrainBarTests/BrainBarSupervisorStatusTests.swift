import Darwin
import Foundation
import XCTest
@testable import BrainBar

final class BrainBarSupervisorStatusTests: XCTestCase {
    private func journal(_ phase: String) throws -> URL {
        let canonical = try XCTUnwrap(realpath(brainBarTestTemporaryDirectory().path, nil))
        defer { free(canonical) }
        let root = URL(fileURLWithPath: String(cString: canonical))
            .appendingPathComponent("brainbar-owner-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                               attributes: [.posixPermissions: 0o700])
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("migration.json")
        try Data("{\"phase\":\"\(phase)\"}".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        return url
    }

    func testInstallerOwnershipPhasesAndRollback() throws {
        for phase in ["migrating", "migrated", "reverting"] {
            XCTAssertEqual(BrainBarJobOwnership.read(journalURL: try journal(phase)), .supervisor)
        }
        for phase in ["reverted", "rolled_back"] {
            XCTAssertEqual(BrainBarJobOwnership.read(journalURL: try journal(phase)), .legacy)
        }
        let missing = try journal("migrated").deletingLastPathComponent().appendingPathComponent("missing")
        XCTAssertEqual(BrainBarJobOwnership.read(journalURL: missing, daemonProbe: { 113 }), .legacy)
    }

    func testMissingJournalRequiresProvenDaemonAbsence() throws {
        let missing = try journal("migrated").deletingLastPathComponent().appendingPathComponent("missing.json")
        let statuses: [Int32?] = [nil, 0, 1, 113]
        for status in statuses {
            let owner = BrainBarJobOwnership.read(journalURL: missing, daemonProbe: { status })
            if status == 113 { XCTAssertEqual(owner, .legacy) }
            else if case .unknown = owner {} else { XCTFail("Unproven absence must stay unknown") }
        }
    }

    @MainActor
    func testMissingJournalWithSupervisorEvidenceCannotLookHealthy() throws {
        let root = try journal("migrated").deletingLastPathComponent()
        let missing = root.appendingPathComponent("missing.json")
        for manifestPresent in [false, true] {
            if manifestPresent {
                let manifest = root.appendingPathComponent("jobs.json")
                try Data("{}".utf8).write(to: manifest)
                try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: manifest.path)
            }
            let owner = BrainBarJobOwnership.read(journalURL: missing, daemonProbe: {
                manifestPresent ? 113 : 0
            })
            guard case .unknown = owner else { return XCTFail("Conflicting supervisor evidence must remain uncertain") }
            let provider = BrainLayerLaunchdStatusProvider(commandRunner: { _ in
                .init(terminationStatus: 0, output: "pid = 42\nlast exit code = 0")
            }, ownership: { owner })
            var inputs = BrainBarStatusSnapshotTests.healthy()
            inputs.observations = provider.sampleActivity()
            let (snapshot, surfaces) = BrainBarStatusSnapshotTests.assertAgree(inputs, dot: false, "mixed ownership")
            XCTAssertFalse(snapshot.notices.isEmpty)
            XCTAssertNotEqual(surfaces.dashboard.headline, "All good")
        }
    }

    func testRealShapedLargeMigrationJournalKeepsOwnershipAndStillBoundsReads() throws {
        let url = try journal("migrated")
        // The live journal stores rollback file payloads and a serialized manifest, not only phase.
        // Match its key structure with harmless placeholders rather than copying owner contents.
        let payload = String(repeating: "fixture rollback bytes ", count: 1000)
        let row: [String: Any] = ["schema_version": 1, "phase": "migrated", "components": [:],
            "files": ["com.brainlayer.watch.plist": payload, "com.brainlayer.drain.plist": payload],
            "states": [:], "keg": "../Cellar/brainlayer/fixture", "archive": "fixture/archive",
            "group_custody": [:], "published_files": ["fixture-supervisor.plist": payload,
                "com.brainlayer.maintenance.plist": payload], "published_sha256": [:],
            "configuration_sha256": [:], "daemon_pinned": payload, "manifest_bytes": payload,
            "manifest_sha256": String(repeating: "0", count: 64)]
        let data = try JSONSerialization.data(withJSONObject: row)
        XCTAssertGreaterThan(data.count, 117_580)
        try data.write(to: url)
        XCTAssertEqual(BrainBarJobOwnership.read(journalURL: url), .supervisor)
        let oversized = try JSONSerialization.data(withJSONObject: ["phase": "migrated",
            "manifest_bytes": String(repeating: "x", count: 4 * 1024 * 1024)])
        try oversized.write(to: url)
        guard case .unknown = BrainBarJobOwnership.read(journalURL: url) else {
            return XCTFail("Even large rollback journals must have a finite bound")
        }
    }

    func testInterruptedSkippedCalendarRowsKeepPreviousResultsWithoutPoisoningOtherSteps() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        try Data("""
        {"event":"finished","step":"jsonl-backup","ts":1784466000,"status":"ok","returncode":0}
        {"event":"finished","step":"backup-daily","ts":1784466100,"status":"failed","returncode":1}
        {"event":"finished","step":"jsonl-backup","ts":1784466200,"status":"skipped","returncode":null}
        {"event":"finished","step":"decay","ts":1784466201,"status":"skipped","returncode":null}

        """.utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
        let history = BrainBarCalendarHistory.read(directory: directory)
        XCTAssertNil(history.error)
        XCTAssertEqual(history.runs["jsonl-backup"]?.code, 0)
        XCTAssertEqual(history.runs["jsonl-backup"]?.at, Date(timeIntervalSince1970: 1784466000))
        XCTAssertEqual(history.runs["backup-daily"]?.code, 1)
        XCTAssertNil(history.runs["decay"])
    }

    func testReorderedCalendarKeepsMaintenanceAndJSONLResultsBeforeLongDailyUpload() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let file = directory.appendingPathComponent("runs.jsonl")
        try Data("""
        {"event":"runner","ts":1784466000,"scheduled_date":"2026-07-19"}
        {"event":"spawn","step":"index","ts":1784466001,"pid":4241}
        {"event":"finished","step":"index","ts":1784466060,"status":"ok","returncode":0}
        {"event":"spawn","step":"maintenance-weekly","ts":1784466100,"pid":4242}
        {"event":"finished","step":"maintenance-weekly","ts":1784466160,"status":"ok","returncode":0,"replaces":"maintenance-nightly"}
        {"event":"spawn","step":"jsonl-backup","ts":1784466200,"pid":4243}
        {"event":"finished","step":"jsonl-backup","ts":1784466260,"status":"ok","returncode":0}
        {"event":"spawn","step":"backup-daily","ts":1784466300,"pid":4244}

        """.utf8).write(to: file)
        for dailyFinished in [false, true] {
            if dailyFinished {
                let handle = try FileHandle(forWritingTo: file)
                try handle.seekToEnd()
                try handle.write(contentsOf: Data("""
                {"event":"finished","step":"backup-daily","ts":1784480700,"status":"failed","returncode":1}

                """.utf8))
                try handle.close()
            }
            let history = BrainBarCalendarHistory.read(directory: directory)
            XCTAssertNil(history.error)
            XCTAssertEqual(history.runs["maintenance-weekly"]?.startedAt, Date(timeIntervalSince1970: 1784466100))
            XCTAssertEqual(history.runs["jsonl-backup"]?.startedAt, Date(timeIntervalSince1970: 1784466200))
            let observations = Self.supervised(history: history).sampleActivity()
            XCTAssertEqual(observations[.maintenanceWeekly]?.lastExitCode, 0)
            XCTAssertEqual(observations[.maintenanceWeekly]?.ownerNote, "com.brainlayer.maintenance · last result: ok")
            XCTAssertEqual(observations[.maintenanceNightly]?.calendarCoveredByWeeklyAt, Date(timeIntervalSince1970: 1784466160))
            XCTAssertEqual(observations[.jsonlBackup]?.lastExitCode, 0)
            XCTAssertEqual(observations[.jsonlBackup]?.loadState, .loaded)
            if dailyFinished {
                guard case .failed = observations[.backupDaily]?.loadState else {
                    return XCTFail("Daily upload failure must stay attached to the daily step")
                }
            }
        }
    }

    @MainActor
    func testFailedCalendarStepCannotBeGreenOnJobsOrBackups() throws {
        for (status, code) in [("failed", Int32(1)), ("failed", 0), ("ok", 9)] {
            let history = BrainBarCalendarHistory(runs: Dictionary(uniqueKeysWithValues:
                ["jsonl-backup", "index", "maintenance-nightly"].map {
                    ($0, .init(at: Date(timeIntervalSince1970: 1784466000), code: code, status: status))
                }))
            let observations = Self.supervised(history: history).sampleActivity()
            guard case .failed = observations[.jsonlBackup]?.loadState else {
                XCTFail("A failed result or nonzero exit must not be loaded/green"); continue
            }
            XCTAssertEqual(observations[.jsonlBackup]?.backupScheduleLine?.tone, .red)
            for group in [BrainLayerLaunchdJobGroup.ingest, .maintenance, .backups] {
                XCTAssertEqual(group.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                    observations: observations, formatDate: { $0.description }).health, .unhealthy)
            }
        }
    }

    func testCalendar75WithoutVerifiedDeliberateReasonIsAttentionNotFailedOrGreen() {
        let history = BrainBarCalendarHistory(runs: ["jsonl-backup":
            .init(at: Date(), code: 75, status: "deferred")])
        let observations = Self.supervised(history: history).sampleActivity()
        XCTAssertEqual(observations[.jsonlBackup]?.loadState, .loaded)
        XCTAssertEqual(observations[.jsonlBackup]?.backupScheduleLine?.tone, .neutral)
        XCTAssertTrue(observations[.jsonlBackup]?.backupScheduleLine?.text.contains("Deferred") == true)
        XCTAssertEqual(BrainLayerLaunchdJobGroup.backups.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
            observations: observations, formatDate: { $0.description }).health.title, "Deferred")
    }

    func testRecordedWindowReasonAndWeeklySubstitutionReachJobs() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let file = directory.appendingPathComponent("runs.jsonl")
        for (reason, expected) in [
            ("index-overran-window", "Indexing ran past the 04:00–06:00 window"),
            ("quiet-window-missed", "The 04:00–06:00 maintenance window was missed"),
        ] {
            try Data("""
            {"event":"finished","step":"maintenance-weekly","ts":1784466060,"status":"deferred","returncode":75,"reason":"\(reason)","replaces":"maintenance-nightly"}

            """.utf8).write(to: file)
            let observations = Self.supervised(history: BrainBarCalendarHistory.read(directory: directory)).sampleActivity()
            let status = BrainLayerLaunchdJobGroup.maintenance.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                observations: observations, formatDate: { _ in "today" })
            XCTAssertEqual(status.health, .deferred)
            XCTAssertTrue(status.attentionReason?.contains(expected) == true)
            XCTAssertFalse(status.attentionReason?.contains("reason unavailable") == true)
            XCTAssertTrue(status.note?.contains("Nightly skipped: weekly scheduled instead") == true)
        }
        try Data("""
        {"event":"runner","ts":1784465900,"scheduled_date":"2026-07-19"}
        {"event":"spawn","step":"maintenance-weekly","ts":1784466000,"pid":4242}
        {"event":"finished","step":"maintenance-weekly","ts":1784466060,"status":"ok","returncode":0,"replaces":"maintenance-nightly"}

        """.utf8).write(to: file)
        let observations = Self.supervised(history: BrainBarCalendarHistory.read(directory: directory)).sampleActivity()
        let status = BrainLayerLaunchdJobGroup.maintenance.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
            observations: observations, formatDate: { _ in "today" })
        // 2026-10-21: an ok weekly that replaced the nightly covers it; the card is healthy.
        XCTAssertEqual(status.health, .healthy)
        XCTAssertNil(status.attentionReason)
        XCTAssertTrue(status.note?.contains("Nightly covered by weekly") == true)
        XCTAssertEqual(status.noteTone, .info)
        // A subsequent nightly run must clear the earlier substitution note.
        let nightly = "{\"event\":\"finished\",\"step\":\"maintenance-nightly\",\"ts\":1784552460,\"status\":\"ok\",\"returncode\":0}\n"
        let handle = try FileHandle(forWritingTo: file)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(nightly.utf8))
        try handle.close()
        let recovered = Self.supervised(history: BrainBarCalendarHistory.read(directory: directory)).sampleActivity()
        let recoveredStatus = BrainLayerLaunchdJobGroup.maintenance.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
            observations: recovered, formatDate: { _ in "today" })
        XCTAssertFalse(recoveredStatus.note?.contains("Nightly skipped") == true)
        XCTAssertFalse(recoveredStatus.note?.contains("covered by weekly") == true)
    }

    func testIndexDeferralJournalReasonsAreNeutralButFailuresRemainAttention() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let logs = directory.appendingPathComponent("logs")
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        for (reason, code, expected) in [("resident-writer-busy", 75, "resident writer busy"),
                                         ("maintenance-window", 75, "maintenance window"),
                                         ("resident-writer-busy", 1, ""), ("invented", 75, "")] {
            try Data("""
            {"event":"spawn","step":"index","ts":1784466000,"pid":4242}
            {"event":"finished","step":"index","ts":1784466060,"status":"\(code == 75 ? "deferred" : "failed")","returncode":\(code),"reason":"\(reason)"}

            """.utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
            let observations = Self.supervised(history: BrainBarCalendarHistory.read(directory: directory), logs: logs).sampleActivity()
            let status = BrainLayerLaunchdJobGroup.ingest.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                observations: observations, formatDate: { _ in "today" })
            if expected.isEmpty {
                XCTAssertTrue([BrainLayerLaunchdGroupHealth.unhealthy, .deferred].contains(status.health))
            } else {
                XCTAssertEqual(status.health, .skipped)
                XCTAssertTrue(status.attentionReason?.contains("Deferred — " + expected) == true)
                XCTAssertEqual(observations[.index]?.backupScheduleLine?.text, "Deferred — " + expected)
            }
        }
    }

    func testLegacyIndexDeferralRequiresThisRunsAllowlistedStdout() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let logs = directory.appendingPathComponent("logs")
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        let start = Date(timeIntervalSince1970: 1784466000)
        let run = BrainBarCalendarHistory.Run(at: start.addingTimeInterval(60), code: 75, status: "deferred", startedAt: start)
        for (line, current) in [("INDEX_DEFERRED resident_writer_busy", true),
                                ("INDEX_DEFERRED maintenance_window=04:00-06:00", true),
                                ("INDEX_DEFERRED resident_writer_busy", false), ("INDEX_DEFERRED invented", true)] {
            let path = logs.appendingPathComponent("index.out.log")
            try Data((line + "\n").utf8).write(to: path)
            try FileManager.default.setAttributes([.modificationDate: current ? run.at : start.addingTimeInterval(-600)], ofItemAtPath: path.path)
            let observations = Self.supervised(history: .init(runs: ["index": run]), logs: logs).sampleActivity()
            let status = BrainLayerLaunchdJobGroup.ingest.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                observations: observations, formatDate: { _ in "today" })
            XCTAssertEqual(status.health == .skipped, current && !line.contains("invented"))
        }
    }

    func testConfiguredOffDoesNotPromoteAbsentOrHistoricalJobEvidence() {
        var settings = BrainLayerConfig.defaultConfig.launchdJobs
        settings[.watch]?.enabled = false
        settings[.index]?.enabled = false
        let observations: [BrainLayerLaunchdJob: BrainLayerLaunchdJobObservation] = [
            .watch: .stateOnly(.unloaded), .index: .stateOnly(.failed("previous exit 1"))]
        let status = BrainLayerLaunchdJobGroup.ingest.status(settings: settings,
            observations: observations, formatDate: { _ in "today" })
        XCTAssertEqual(status.health, .skipped)
        XCTAssertNil(status.attentionReason)
    }

    func testLaunchdDisabledNeverRunCalendarJobNeedsAttention() {
        let provider = BrainLayerLaunchdStatusProvider(commandRunner: { command in
            .init(terminationStatus: 0, output: command.contains("print-disabled")
                ? "\"com.brainlayer.jsonl-backup\" => true" : "runs = 0")
        }, ownership: { .supervisor }, calendarHistory: { .empty },
        calendarSchedule: { DateComponents(hour: 3, minute: 0) }, calendarIsDisabled: { _ in false })
        let observations = provider.sampleActivity()
        XCTAssertEqual(observations[.jsonlBackup]?.calendarDisabled, true)
        XCTAssertEqual(BrainLayerLaunchdJobGroup.backups.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
            observations: observations, formatDate: { _ in "today" }).health, .unhealthy)
    }

    func testQueueDeferralWithoutSpawnKeepsTheExistingExplanation() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        for job in [BrainLayerLaunchdJob.maintenanceNightly, .maintenanceWeekly, .repairFTS] {
            let step = job.launchdLabel.replacingOccurrences(of: "com.brainlayer.", with: "")
            try Data("""
            {"event":"finished","step":"\(step)","ts":1784466060,"status":"deferred","returncode":75,"reason":"recent-queue-write"}

            """.utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
            let observations = Self.supervised(history: BrainBarCalendarHistory.read(directory: directory)).sampleActivity()
            let observation = try XCTUnwrap(observations[job])
            XCTAssertNil(observation.calendarStartedAt)
            if job == .repairFTS {
                XCTAssertEqual(observation.calendarDeferralVerdict, .unexplained("no run start is on record"))
            } else {
                XCTAssertEqual(observation.calendarDeferralVerdict, .deferred("new memories were still being written"))
            }
        }
    }

    func testWindowAttributionRequiresRecordedReasonAndNoSpawn() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let logs = directory.appendingPathComponent("logs", isDirectory: true)
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        for (reason, spawn) in [("", false), ("invented", false), ("index-overran-window", true)] {
            let prefix = spawn ? "{\"event\":\"spawn\",\"step\":\"maintenance-weekly\",\"ts\":1784466000,\"pid\":4242}\n" : ""
            try Data((prefix + """
            {"event":"finished","step":"maintenance-weekly","ts":1784466060,"status":"deferred","returncode":75,"reason":"\(reason)"}

            """).utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
            let observations = Self.supervised(history: BrainBarCalendarHistory.read(directory: directory), logs: logs).sampleActivity()
            let status = BrainLayerLaunchdJobGroup.maintenance.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                observations: observations, formatDate: { _ in "today" })
            XCTAssertTrue(status.attentionReason?.contains("reason unavailable") == true)
            XCTAssertFalse(status.attentionReason?.contains("Indexing ran past") == true)
        }
    }

    func testDisabledNoSpawnCalendar75NeedsAttentionUnlessConfiguredOff() {
        let history = BrainBarCalendarHistory(runs: ["jsonl-backup": .init(at: Date(), code: 75, status: "deferred")])
        let observations = Self.supervised(history: history, disabled: true).sampleActivity()
        XCTAssertEqual(observations[.jsonlBackup]?.backupScheduleLine?.text, "Skipped — it is turned off")
        XCTAssertEqual(observations[.jsonlBackup]?.backupScheduleLine?.tone, .neutral)
        XCTAssertEqual(BrainLayerLaunchdJobGroup.backups.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
            observations: observations, formatDate: { $0.description }).health, .unhealthy)
        var settings = BrainLayerConfig.defaultConfig.launchdJobs
        settings[.jsonlBackup]?.enabled = false
        settings[.backupDaily]?.enabled = false
        XCTAssertEqual(BrainLayerLaunchdJobGroup.backups.status(settings: settings,
            observations: observations, formatDate: { $0.description }).health, .skipped)
    }

    func testCalendarDeliberateDeferralRequiresThisSpawnedRunsNewestAbortRecord() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let logs = directory.appendingPathComponent("logs")
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        let start = Date(timeIntervalSince1970: 1784466000)
        let end = start.addingTimeInterval(60)
        try Data("""
        {"event":"spawn","step":"maintenance-nightly","ts":1784466000,"pid":4242}
        {"event":"finished","step":"maintenance-nightly","ts":1784466060,"status":"deferred","returncode":75}
        {"event":"spawn","step":"jsonl-backup","ts":1784466000,"pid":4243}
        {"event":"finished","step":"jsonl-backup","ts":1784466060,"status":"deferred","returncode":75}

        """.utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
        let history = BrainBarCalendarHistory.read(directory: directory)
        XCTAssertEqual(history.runs["maintenance-nightly"]?.startedAt, start)
        let reasons = ["outside quiet window: now=08:00 start_hour=4 duration_minutes=120",
            "recent queue write activity: 2 file(s) modified recently", "queue depth growing: before=1 after=2",
            "unexpected writer holds brainlayer db: pid=42 command=fixture fd=3u",
            "quiet window leaves no time for a bounded maintenance hold", "failed to resume services"]
        for (index, reason) in reasons.enumerated() {
            for name in ["maintenance-nightly", "jsonl-backup"] {
                let log = logs.appendingPathComponent("\(name).out.log")
                try JSONSerialization.data(withJSONObject: ["status": "aborted", "reason": reason]).write(to: log)
                try FileManager.default.setAttributes([.modificationDate: end], ofItemAtPath: log.path)
            }
            let observations = Self.supervised(history: history, logs: logs).sampleActivity()
            let deliberate = index < 5
            XCTAssertEqual(observations[.jsonlBackup]?.backupScheduleLine?.tone, .neutral)
            XCTAssertTrue(observations[.jsonlBackup]?.backupScheduleLine?.text.hasPrefix(deliberate ? "Skipped" : "Deferred") == true)
            for group in [BrainLayerLaunchdJobGroup.maintenance, .backups] {
                XCTAssertEqual(group.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                    observations: observations, formatDate: { $0.description }).health, deliberate ? .skipped : .deferred)
            }
        }
        let log = logs.appendingPathComponent("jsonl-backup.out.log")
        try JSONSerialization.data(withJSONObject: ["status": "aborted", "reason": reasons[0]]).write(to: log)
        // An older run's allowlisted reason, or an unfinished later run, is not verification.
        for stamp in [start.addingTimeInterval(-30), end.addingTimeInterval(30)] {
            try FileManager.default.setAttributes([.modificationDate: stamp], ofItemAtPath: log.path)
            XCTAssertEqual(Self.supervised(history: history, logs: logs).sampleActivity()[.jsonlBackup]?.backupScheduleLine?.tone, .neutral)
        }
        try FileManager.default.setAttributes([.modificationDate: end], ofItemAtPath: log.path)
        var noSpawn = history
        noSpawn.runs["jsonl-backup"]?.startedAt = nil
        XCTAssertEqual(Self.supervised(history: noSpawn, logs: logs).sampleActivity()[.jsonlBackup]?.backupScheduleLine?.tone, .neutral)
    }

    /// #1040: a record that names its run is correlated on the calendar's receipt id, not the log's
    /// mtime, and its structured outcome decides Skipped without any reason-text allowlist.
    func testCalendarAbortRecordCorrelatesOnRunIDAndStructuredOutcome() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let logs = directory.appendingPathComponent("logs")
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        let runID = String(repeating: "a", count: 32)
        try Data("""
        {"event":"spawn","step":"maintenance-nightly","ts":1784466000,"pid":4242,"maintenance_run_id":"\(runID)"}
        {"event":"finished","step":"maintenance-nightly","ts":1784466060,"status":"deferred","returncode":75,"maintenance_run_id":"\(runID)"}

        """.utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
        let history = BrainBarCalendarHistory.read(directory: directory)
        XCTAssertEqual(history.runs["maintenance-nightly"]?.runID, runID)
        let log = logs.appendingPathComponent("maintenance-nightly.out.log")
        func health(recordRunID: String, outcome: String, mtime: Date) throws -> BrainLayerLaunchdGroupHealth {
            try JSONSerialization.data(withJSONObject: ["status": "deferred", "outcome": outcome, "exit_code": 75,
                "run_id": recordRunID, "reason": "a deferral wording no allowlist knows"]).write(to: log)
            try FileManager.default.setAttributes([.modificationDate: mtime], ofItemAtPath: log.path)
            return BrainLayerLaunchdJobGroup.maintenance.status(settings: BrainLayerConfig.defaultConfig.launchdJobs,
                observations: Self.supervised(history: history, logs: logs).sampleActivity(), formatDate: { $0.description }).health
        }
        // Touched long after the run (e.g. a copy or rotation): the run id still proves it is this run's.
        let lateTouch = Date(timeIntervalSince1970: 1784466000 + 6 * 3_600)
        XCTAssertEqual(try health(recordRunID: runID, outcome: "deferred", mtime: lateTouch), .skipped)
        // In the mtime window but naming another run: not this run's evidence.
        let inWindow = Date(timeIntervalSince1970: 1784466060)
        XCTAssertNotEqual(try health(recordRunID: String(repeating: "b", count: 32), outcome: "deferred", mtime: inWindow), .skipped)
        XCTAssertNotEqual(try health(recordRunID: runID, outcome: "failed", mtime: inWindow), .skipped)
    }

    func testMalformedLinkedOrPublicJournalCannotClaimAnOwner() throws {
        let malformed = try journal("migrated")
        try Data("not JSON".utf8).write(to: malformed)
        let linked = malformed.deletingLastPathComponent().appendingPathComponent("linked")
        try FileManager.default.createSymbolicLink(at: linked, withDestinationURL: malformed)
        let publicFile = try journal("migrated")
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: publicFile.path)
        for url in [malformed, linked, publicFile, try journal("unknown-phase")] {
            guard case let .unknown(reason) = BrainBarJobOwnership.read(journalURL: url) else {
                XCTFail("Untrusted journal must not become legacy or supervisor: \(url)")
                continue
            }
            XCTAssertTrue(reason.localizedCaseInsensitiveContains("can't determine job owner"))
        }
    }

    func testSupervisedComponentUsesPinnedJSONStatusAndRetainsPID() {
        let provider = BrainLayerLaunchdStatusProvider(
            commandRunner: { command in
                if command.first == "/opt/homebrew/opt/brainlayer/bin/brainlayer" {
                    XCTAssertEqual(Array(command.dropFirst().prefix(2)), ["jobs", "component"])
                    XCTAssertEqual(command.last, "status")
                    return .init(terminationStatus: 0, output: """
                    {"source":"supervisor","runtime":{"configured":true,"paused":false,"pid":4242,
                    "starts":3,"failures":0,"last_exit_code":0,"last_run_at":1784466000,
                    "next_run_at":null,"error":null}}
                    """)
                }
                return .init(terminationStatus: 113, output: "could not find service")
            },
            runRecordDate: { _ in nil }, schedule: { _ in nil },
            ownership: { .supervisor }, calendarHistory: { .empty }
        )
        let watch = provider.sampleActivity()[.watch]
        XCTAssertEqual(watch?.loadState, .running)
        XCTAssertEqual(watch?.pid, 4242)
        XCTAssertEqual(watch?.runs, 3)
        XCTAssertEqual(watch?.ownership, .supervisor)
    }

    func testUnknownOwnerFailsClosedInsteadOfUnloadedOrGreen() {
        let provider = BrainLayerLaunchdStatusProvider(
            commandRunner: { _ in XCTFail("Unknown ownership must not query a legacy label"); return .init(terminationStatus: 113, output: "") },
            ownership: { .unknown("Can't determine job owner: malformed journal") }
        )
        for observation in provider.sampleActivity().values {
            XCTAssertTrue(observation.loadState.title.contains("Can't determine job owner"))
            XCTAssertNotEqual(observation.loadState, .running)
            XCTAssertNotEqual(observation.loadState, .unloaded)
        }
    }

    func testLegacyOwnerKeepsLaunchctlBehavior() {
        let provider = BrainLayerLaunchdStatusProvider(
            commandRunner: { command in
                XCTAssertEqual(command.first, "/bin/launchctl")
                return .init(terminationStatus: 0, output: "pid = 4242\nruns = 2\nlast exit code = 0")
            },
            runRecordDate: { _ in nil }, schedule: { _ in nil }, ownership: { .legacy }
        )
        XCTAssertEqual(provider.sample()[.watch], .running)
    }

    static func supervised(history: BrainBarCalendarHistory = .empty, logs: URL? = nil, disabled: Bool = false) -> BrainLayerLaunchdStatusProvider {
        BrainLayerLaunchdStatusProvider(commandRunner: { command in
            if command.first == "/bin/launchctl" {
                if command.contains("print") { XCTAssertTrue(["/com.brainlayer.maintenance", "/com.brainlayer.daemon"].contains { command.last!.hasSuffix($0) }) }
                return .init(terminationStatus: 0, output: "runs = 0")
            }
            return .init(terminationStatus: 0, output: """
            {"source":"supervisor","runtime":{"configured":true,"paused":false,"pid":4242,
            "starts":3,"failures":0,"last_exit_code":0,"last_run_at":1784466000}}
            """)
        }, now: { Date(timeIntervalSince1970: 1784466000) }, ownership: { .supervisor },
        calendarHistory: { history }, calendarSchedule: { DateComponents(hour: 3, minute: 0) },
        calendarLogsDirectory: { logs ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/brainlayer") },
        calendarIsDisabled: { _ in disabled })
    }

    func testCalendarBeforeFirstRunUsesParentScheduleAndDoesNotBorrowParentExit() {
        let observations = Self.supervised().sampleActivity()
        for job in [BrainLayerLaunchdJob.backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            let value = observations[job]
            XCTAssertEqual(value?.loadState, .loaded)
            XCTAssertEqual(value?.runs, 0)
            XCTAssertNil(value?.lastExitCode)
            XCTAssertNotNil(value?.nextRunAt)
            XCTAssertTrue(value?.ownerNote?.contains("Scheduled, not yet run under the supervisor") == true)
        }
    }

    func testCalendarReadsOnlyLatestStepResultsAndFailsClosedOnBrokenHistory() throws {
        let url = try journal("migrated")
        let directory = url.deletingLastPathComponent()
        let historyURL = directory.appendingPathComponent("runs.jsonl")
        try Data("""
        {"event":"finished","step":"backup-daily","ts":1784466000,"status":"ok","returncode":0}
        {"event":"finished","step":"backup-daily","ts":1784466100,"status":"failed","returncode":1}
        {"event":"finished","step":"jsonl-backup","ts":1784466200,"status":"deferred","returncode":75}

        """.utf8).write(to: historyURL)
        let history = BrainBarCalendarHistory.read(directory: directory)
        XCTAssertEqual(history.runs["backup-daily"]?.code, 1)
        let observations = Self.supervised(history: history).sampleActivity()
        XCTAssertEqual(observations[.backupDaily]?.lastExitCode, 1)
        XCTAssertEqual(observations[.jsonlBackup]?.lastExitCode, 75)
        try Data("incomplete newest line".utf8).write(to: historyURL)
        XCTAssertNotNil(BrainBarCalendarHistory.read(directory: directory).error)
    }

    func testWatcherUsesSupervisorPIDAndUnknownOwnerCannotBeRevivedByHeartbeat() {
        let probe = LaunchctlWatcherProcessProbe(commandRunner: { command in
            XCTAssertEqual(command, [BrainBarSupervisorRuntime.cli, "jobs", "component", "watch", "status"])
            return .init(terminationStatus: 0, output: """
            {"source":"supervisor","runtime":{"configured":true,"paused":false,"pid":4242,"starts":1,"failures":0}}
            """)
        }, ownership: { .supervisor })
        XCTAssertEqual(probe.sample(), .running(pid: 4242))
        let owner = WatcherLaunchdEvidence(process: .ownerUnknown("Can't determine job owner"))
        let now = Date()
        let health = WatcherHealthStatus.derive(launchd: owner,
            file: .readable(.init(updatedAt: now, pollCount: 50)), now: now)
        guard case .unknown = health else { return XCTFail("Heartbeat must not erase an untrusted owner") }
    }

    func testPausedFailedAndMalformedSupervisorResultsNeverBecomeUnloaded() {
        for (runtime, expected) in [
            ("{\"configured\":true,\"paused\":true,\"pid\":null,\"starts\":0,\"failures\":0}", BrainLayerLaunchdLoadState.paused),
            ("{\"configured\":true,\"paused\":false,\"pid\":null,\"starts\":1,\"failures\":1,\"last_exit_code\":9}", .failed("last exit 9")),
        ] {
            let provider = BrainLayerLaunchdStatusProvider(commandRunner: { _ in
                .init(terminationStatus: 0, output: "{\"source\":\"supervisor\",\"runtime\":\(runtime)}")
            }, ownership: { .supervisor }, calendarHistory: { .empty })
            XCTAssertEqual(provider.sample()[.watch], expected)
        }
        let broken = BrainLayerLaunchdStatusProvider(commandRunner: { _ in .init(terminationStatus: 0, output: "broken") },
            ownership: { .supervisor }, calendarHistory: { .empty })
        guard case .probeError = broken.sample()[.watch] else { return XCTFail("Broken status cannot become green") }
    }

    func testHotlaneProbeUsesItsOwnSupervisorComponentInsteadOfWatcherPID() {
        let probe = LaunchctlWatcherProcessProbe(label: "com.brainlayer.hotlane-brainbar", commandRunner: { command in
            XCTAssertEqual(command, [BrainBarSupervisorRuntime.cli, "jobs", "component", "hotlane", "status"])
            return .init(terminationStatus: 0, output: """
            {"source":"supervisor","runtime":{"configured":true,"paused":false,"pid":5555,"starts":1,"failures":0}}
            """)
        }, ownership: { .supervisor })
        XCTAssertEqual(probe.sample(), .running(pid: 5555))
    }

    func testSameProviderReReadsOwnershipAfterRollback() throws {
        let url = try journal("migrated")
        let provider = BrainLayerLaunchdStatusProvider(commandRunner: { command in
            if command.first == BrainBarSupervisorRuntime.cli {
                return .init(terminationStatus: 0, output: """
                {"source":"supervisor","runtime":{"configured":true,"paused":false,"pid":4242,"starts":1,"failures":0}}
                """)
            }
            return .init(terminationStatus: 113, output: "Could not find service")
        }, runRecordDate: { _ in nil }, schedule: { _ in nil }, ownership: { .read(journalURL: url) },
        calendarHistory: { .empty })
        XCTAssertEqual(provider.sample()[.watch], .running)
        try Data("{\"phase\":\"rolled_back\"}".utf8).write(to: url)
        XCTAssertEqual(provider.sample()[.watch], .unloaded)
    }

    func testUnknownOwnerDoesNotProduceAnAllChecksPassBackupBadge() throws {
        let fixture = try XCTUnwrap(Bundle.module.url(forResource: "observability-main-58849a70",
            withExtension: "json", subdirectory: "Fixtures"))
        guard case let .readable(document) = ObservabilityReader.read(url: fixture) else {
            return XCTFail("Fixture must be readable")
        }
        let checks = BrainBarBackupChecks.derive(document.backups, now: Date(),
            jobStatus: .init(text: "Can't determine job owner", tone: .neutral))
        XCTAssertTrue(checks.scheduleUnknown)
        XCTAssertEqual(checks.summary, "Job schedule unknown")
        XCTAssertEqual(checks.checks.first { $0.id == "job" }?.tone, .neutral)
    }

    @MainActor
    func testRealJobsBackupsAndAdvancedRendersShowSupervisorTruth() throws {
        let url = try journal("migrated")
        let root = url.deletingLastPathComponent()
        let store = BrainLayerConfigStore(configURL: root.appendingPathComponent("brainlayer.env"))
        try store.save(.defaultConfig)
        let observations = Self.supervised().sampleActivity()
        let fixture = try XCTUnwrap(Bundle.module.url(forResource: "observability-main-58849a70",
            withExtension: "json", subdirectory: "Fixtures"))
        let model = BrainBarSettingsViewModel(workspace: BrainBarRecordingWorkspace(), store: store,
            initialLaunchdObservations: observations, refreshStatusOnLoad: false,
            initialObservabilityResult: ObservabilityReader.read(url: fixture),
            initialWatcherHealth: .readable(.init(updatedAt: Date(), pollCount: 50)))
        XCTAssertTrue(model.launchdStatusTitle(.watch).contains("PID 4242"))
        XCTAssertFalse(model.backupChecks!.details.contains { $0.value.localizedCaseInsensitiveContains("not loaded") })
        XCTAssertTrue(model.presentedBackupSchedules.allSatisfy { $0.cadence.contains("com.brainlayer.maintenance") })
        for section in [BrainBarSettingsSection.jobs, .backups, .advanced] {
            let output = ProcessInfo.processInfo.environment["BRAINBAR_SUPERVISOR_RENDER_DIR"].map { URL(fileURLWithPath: $0) } ?? root
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            let text = try BrainBarRenderHarness.renderSettingsText(model, section: section, directory: output)
            try text.write(to: output.appendingPathComponent("supervised-\(section.rawValue).txt"), atomically: true, encoding: .utf8)
            XCTAssertFalse(text.localizedCaseInsensitiveContains("Unloaded"), text)
            XCTAssertFalse(text.localizedCaseInsensitiveContains("not loaded"), text)
            XCTAssertFalse(text.localizedCaseInsensitiveContains("no LaunchAgents"), text)
            if section == .backups { XCTAssertTrue(text.localizedCaseInsensitiveContains("maintenance"), text) }
            // Exact PID is asserted on the model above; hosted-runner OCR can misread the final digit.
            if section == .advanced { XCTAssertTrue(text.contains("PID 424"), text) }
        }
    }

    // MARK: S5 — a schedule or probe error never erases known history

    private func weeklyTwice76(_ directory: URL) throws -> BrainBarCalendarHistory {
        try Data("""
        {"event":"finished","step":"maintenance-weekly","ts":1784379600,"status":"failed","returncode":76,"replaces":"maintenance-nightly"}
        {"event":"finished","step":"backup-daily","ts":1784380000,"status":"ok","returncode":0}
        {"event":"finished","step":"maintenance-weekly","ts":1784466000,"status":"failed","returncode":76,"replaces":"maintenance-nightly"}
        {"event":"finished","step":"index","ts":1784466050,"status":"failed","returncode":1}
        {"event":"finished","step":"index","ts":1784466060,"status":"deferred","returncode":75}
        {"event":"finished","step":"jsonl-backup","ts":1784466070,"status":"failed","returncode":1}
        {"event":"finished","step":"jsonl-backup","ts":1784466080,"status":"ok","returncode":0}

        """.utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
        return BrainBarCalendarHistory.read(directory: directory)
    }

    private func provider(history: BrainBarCalendarHistory, parentStatus: Int32 = 0,
                          schedule: DateComponents? = nil, problem: String? = nil) -> BrainLayerLaunchdStatusProvider {
        BrainLayerLaunchdStatusProvider(commandRunner: { command in
            if command.first == "/bin/launchctl" {
                return .init(terminationStatus: command.contains("print") ? parentStatus : 0, output: "runs = 1")
            }
            return .init(terminationStatus: 0, output: """
            {"source":"supervisor","runtime":{"configured":true,"paused":false,"pid":4242,
            "starts":3,"failures":0,"last_exit_code":0,"last_run_at":1784466000}}
            """)
        }, now: { Date(timeIntervalSince1970: 1784466100) }, ownership: { .supervisor },
        calendarHistory: { history }, calendarSchedule: { schedule }, calendarScheduleProblem: { problem },
        calendarIsDisabled: { _ in false })
    }

    func testSampleCarriesHistoryDamageWithoutChangingRunCounts() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        _ = try weeklyTwice76(directory)
        let url = directory.appendingPathComponent("runs.jsonl")
        var data = try Data(contentsOf: url)
        data.append(Data(#"{"event":"finished","step":"backup-daily","ts":1784466100,"status":"failed","returncode":"torn"}"#.utf8))
        data.append(10)
        try data.write(to: url)
        let history = BrainBarCalendarHistory.read(directory: directory)
        XCTAssertEqual(history.skippedLineCount, 1)
        let observations = Self.supervised(history: history, logs: directory).sampleActivity()
        for job in [BrainLayerLaunchdJob.index, .backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            XCTAssertEqual(observations[job]?.calendarHistoryDamaged, true)
        }
        XCTAssertNil(observations[.watch]?.calendarHistoryDamaged)
        XCTAssertEqual(observations[.backupDaily]?.calendarConsecutiveFailures, 0)
        let policies: [(BrainBarCalendarHistory, Bool)] = [(.empty, false), (.init(error: "Read failed"), true), (.init(truncated: true), true)]
        for (value, expected) in policies {
            XCTAssertEqual(Self.supervised(history: value, logs: directory).sampleActivity()[.backupDaily]?.calendarHistoryDamaged, expected)
        }
        XCTAssertNil(BrainLayerLaunchdJobObservation.stateOnly(.unknown).calendarHistoryDamaged)
    }

    func testCalendarHistoryCountsConsecutiveFailuresPerStepAndDeferralsDoNotReset() throws {
        let history = try weeklyTwice76(try journal("migrated").deletingLastPathComponent())
        XCTAssertEqual(history.runs["maintenance-weekly"]?.consecutiveFailures, 2)
        XCTAssertEqual(history.runs["backup-daily"]?.consecutiveFailures, 0)
        XCTAssertEqual(history.runs["index"]?.consecutiveFailures, 1, "exit 75 is a deferral, not a run that reset the streak")
        XCTAssertEqual(history.runs["jsonl-backup"]?.consecutiveFailures, 0, "a clean run resets the streak")
    }

    func testMissingScheduleKeepsExit76HistoryInsteadOfClaimingNoRun() throws {
        let history = try weeklyTwice76(try journal("migrated").deletingLastPathComponent())
        let weekly = provider(history: history, schedule: nil).sampleActivity()[.maintenanceWeekly]
        XCTAssertEqual(weekly?.lastExitCode, 76)
        XCTAssertEqual(weekly?.lastRunAt, Date(timeIntervalSince1970: 1784466000))
        XCTAssertNil(weekly?.nextRunAt)
        XCTAssertEqual(weekly?.calendarConsecutiveFailures, 2)
        XCTAssertEqual(weekly?.calendarScheduleUncertainty, "Maintenance calendar schedule unavailable")
        guard case .failed = weekly?.loadState else { return XCTFail("exit 76 must stay a failure: \(String(describing: weekly))") }
        XCTAssertFalse(weekly?.ownerNote?.contains("not yet run") == true, weekly?.ownerNote ?? "")
        let observations = provider(history: history, schedule: nil).sampleActivity()
        let status = BrainLayerLaunchdJobGroup.maintenance.status(settings: [:], observations: observations,
            formatDate: { _ in "Oct 26 02:00" })
        XCTAssertFalse(status.lastRunText.contains("Not yet run under the supervisor"), status.lastRunText)
        XCTAssertFalse(status.lastRunText.contains("Awaiting first scheduled run"), status.lastRunText)
        XCTAssertTrue(status.lastRunText.contains("Weekly Oct 26 02:00"), status.lastRunText)
    }

    func testParentProbeFailureKeepsHistoryAndAttachesUncertainty() throws {
        let history = try weeklyTwice76(try journal("migrated").deletingLastPathComponent())
        let observations = provider(history: history, parentStatus: 1, schedule: DateComponents(hour: 3, minute: 15)).sampleActivity()
        XCTAssertEqual(observations[.maintenanceWeekly]?.lastExitCode, 76)
        XCTAssertEqual(observations[.backupDaily]?.lastExitCode, 0)
        XCTAssertEqual(observations[.backupDaily]?.calendarScheduleUncertainty, "Maintenance calendar status unavailable")
        XCTAssertEqual(observations[.backupDaily]?.loadState, .loaded)
    }

    func testStepWithoutHistoryAndUnreadableScheduleIsUnknownNotFirstRun() throws {
        let history = try weeklyTwice76(try journal("migrated").deletingLastPathComponent())
        let observations = provider(history: history, schedule: nil).sampleActivity()
        guard case .probeError = observations[.maintenanceNightly]?.loadState else {
            return XCTFail("no run + no schedule is unknown: \(String(describing: observations[.maintenanceNightly]))")
        }
        let status = BrainLayerLaunchdJobGroup.maintenance.status(settings: [:], observations: observations,
            formatDate: { _ in "date" })
        XCTAssertTrue(status.lastRunText.contains("Nightly Last run unavailable"), status.lastRunText)
    }

    func testJSONArrayMaintenancePlistIsMalformedConfigurationAndMissingIsNot() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        let plist = directory.appendingPathComponent("com.brainlayer.maintenance.plist")
        XCTAssertNil(BrainLayerLaunchdStatusProvider.scheduleProblem(label: "com.brainlayer.maintenance", in: directory),
                     "a missing plist is not a malformed one")
        try Data(#"["/Users/x/.local/lib/brainlayer/BrainLayer Maintenance","-m","brainlayer","maintenance-calendar"]"#.utf8)
            .write(to: plist)
        let problem = try XCTUnwrap(BrainLayerLaunchdStatusProvider.scheduleProblem(label: "com.brainlayer.maintenance", in: directory))
        XCTAssertTrue(problem.contains("com.brainlayer.maintenance.plist"), problem)
        let valid: [String: Any] = ["Label": "com.brainlayer.maintenance", "StartCalendarInterval": ["Hour": 3, "Minute": 15]]
        try PropertyListSerialization.data(fromPropertyList: valid, format: .xml, options: 0).write(to: plist)
        XCTAssertNil(BrainLayerLaunchdStatusProvider.scheduleProblem(label: "com.brainlayer.maintenance", in: directory))

        let history = try weeklyTwice76(directory)
        let observations = provider(history: history, schedule: nil, problem: problem).sampleActivity()
        for job in [BrainLayerLaunchdJob.index, .backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            XCTAssertEqual(observations[job]?.calendarScheduleProblem, problem, "\(job)")
        }
        var inputs = BrainBarStatusSnapshotTests.healthy()
        inputs.observations = observations
        let snapshot = BrainBarStatusSnapshot.derive(inputs)
        XCTAssertFalse(snapshot.needsAttention)
        XCTAssertTrue(snapshot.notices.contains { $0.component == .configuration }, "\(snapshot.notices)")
    }


    // MARK: R2-2 — an earned failure streak survives a deferral until a proven success

    private func snapshot(_ lines: [String], in directory: URL) throws -> BrainBarStatusSnapshot {
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: directory.appendingPathComponent("runs.jsonl"))
        let history = BrainBarCalendarHistory.read(directory: directory)
        XCTAssertNil(history.error)
        var inputs = BrainBarStatusSnapshotTests.healthy()
        let sampled = Self.supervised(history: history).sampleActivity()
        for job in [BrainLayerLaunchdJob.index, .backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            inputs.observations?[job] = sampled[job]
        }
        return BrainBarStatusSnapshot.derive(inputs)
    }

    private func finished(_ step: String, _ offset: Int, _ status: String, _ code: Int, replaces: String? = nil) -> String {
        let extra = replaces.map { #","replaces":"\#($0)""# } ?? ""
        return #"{"event":"finished","step":"\#(step)","ts":\#(1784466000 - 1000 + offset),"status":"\#(status)","returncode":\#(code)\#(extra)}"#
    }

    func testMaintenanceHistorySurvivesADeferralWithoutSettingTheDot() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        for step in ["maintenance-weekly", "maintenance-nightly"] {
            var lines = [finished(step, 1, "failed", 76),
                #"{"event":"summary","kind":"nightly","scheduled_date":"2026-10-24","failed":1,"ts":1784465001}"#,
                finished(step, 2, "failed", 76),
                #"{"event":"summary","kind":"nightly","scheduled_date":"2026-10-25","failed":1,"ts":1784465002}"#]
            XCTAssertFalse(try snapshot(lines, in: directory).needsAttention)
            lines.append(finished(step, 4, "deferred", 75))
            let deferred = try snapshot(lines, in: directory)
            XCTAssertFalse(deferred.needsAttention, "a nightly streak is history, not an outcome")
            let text = try XCTUnwrap(deferred.notices.first { $0.component == .maintenance }?.text)
            XCTAssertTrue(text.contains("nightly runs have had problems 2 nights in a row"), text)
            lines.append(finished(step, 5, "ok", 0))
            lines.append(#"{"event":"summary","kind":"nightly","scheduled_date":"2026-10-26","failed":0,"ts":1784465005}"#)
            XCTAssertFalse(try snapshot(lines, in: directory).needsAttention)
        }
    }

    func testIndexFailureNoticeSurvivesADeferralUntilASuccess() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        var lines = [finished("index", 1, "failed", 1), finished("index", 2, "failed", 1), finished("index", 3, "deferred", 75)]
        let deferred = try snapshot(lines, in: directory)
        XCTAssertFalse(deferred.needsAttention)
        XCTAssertTrue(deferred.notices.contains { $0.jobs == [.index] })
        lines.append(finished("index", 4, "ok", 0))
        XCTAssertFalse(try snapshot(lines, in: directory).needsAttention)
    }

    func testSingleDeferralIsNeutralTwoFailuresDotAndWeeklyCoverageRecovers() throws {
        let directory = try journal("migrated").deletingLastPathComponent()
        XCTAssertFalse(try snapshot([finished("maintenance-weekly", 1, "deferred", 75)], in: directory).needsAttention)
        XCTAssertFalse(try snapshot([finished("maintenance-weekly", 1, "failed", 76), finished("maintenance-weekly", 2, "failed", 76)],
                                    in: directory).needsAttention, "the original two-exit-76 case")
        let covered = (1...3).map { finished("maintenance-nightly", $0, "failed", 1) } + [
            #"{"event":"runner","ts":1784465100,"scheduled_date":"2026-07-19"}"#,
            #"{"event":"spawn","step":"maintenance-weekly","ts":1784465110,"pid":4242}"#,
            finished("maintenance-weekly", 120, "ok", 0, replaces: "maintenance-nightly"),
        ]
        let snapshot = try snapshot(covered, in: directory)
        XCTAssertFalse(snapshot.needsAttention, "a successful weekly that covered the nightly resolves it: \(snapshot.issues)")
    }
}
