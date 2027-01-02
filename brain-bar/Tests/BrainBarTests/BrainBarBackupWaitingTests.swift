import AppKit
import XCTest
@testable import BrainBar

@MainActor final class BrainBarBackupWaitingTests: XCTestCase {
    private static let prefix = "job_alert:backup waiting behind the heavy-work gate since "
    private static let timestamp = "2026-11-30T03:44:36+02:00"
    private static let disk = prefix + timestamp + ": disk space needs 59.120 GiB, has 45.892 GiB (peak plus 40 GiB host floor)"
    private static let diskSentence = "Backup waiting: needs 59 GiB free, has 46, since 03:44"
    private static let zone = TimeZone(identifier: "Asia/Jerusalem")!

    private func checks(_ error: String?) throws -> BrainBarBackupChecks {
        let data = try JSONSerialization.data(withJSONObject: [
            "state": "measured", "reason": "", "inputs": [],
            "error_type": error as Any? ?? NSNull(),
        ])
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let backups = try decoder.decode(ObservabilityDocument.Backups.self, from: data)
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = Self.zone
        return .derive(backups, now: BrainBarDesignFixture.now, calendar: calendar)
    }

    func testDiskWaitReadsFreeSpaceAndTimeInAmber() throws {
        let result = try checks(Self.disk)
        XCTAssertEqual(result.alert, Self.diskSentence)
        XCTAssertEqual(result.alertTone, .amber)
    }

    func testOtherGateReasonsReadInPlainWords() throws {
        let lock = "heavy lock held by another lane (never cleared by backup)"
        let slots = lock + ": .m4-heavy.lock: "
        let second = ", .m4-heavy-2.lock: "
        let reused = "recorded holder pid=2147483647 not running (pid reused)"
        let long = slots + reused + second + reused
        XCTAssertTrue(try XCTUnwrap(DriveAuthJSON.sanitized(long)).hasSuffix("…"))
        let busy = "another heavy job is running"
        let stopped = "a stopped job still holds a heavy slot"
        let cases = [
            (lock, busy),
            (slots + "holder unknown" + second + "holder unknown", busy),
            (slots + "pid=12 running" + second + "pid=34 not running", stopped),
            (slots + reused + second + "holder unknown", stopped),
            (long, stopped),
            (slots + "pid=12 running" + second + "holder unk…", busy),
            (lock + ": unrelated", lock + ": unrelated"),
            ("swap 2.50 GiB (under 2), load 12.50 (under 12)", "this Mac is busy"),
            ("memory pressure level 2 (under 2), load 7.40 (under 12)", "this Mac is busy"),
            ("memory pressure level 4 (under 2), load 3.00 (under 12)", "this Mac is busy"),
            ("memory pressure level 4 (under 2.5), load 3.00 (under 12.5)", "this Mac is busy"),
            ("memory pressure level 4 (under 1e-05), load 3.00 (under 1e+06)", "this Mac is busy"),
            ("memory pressure level unavailable (CalledProcessError)", "memory pressure level unavailable (CalledProcessError)"),
            ("calendar admission deadline elapsed during resource probe", "the backup window closed"),
            ("storage pool says: retry after inspection", "storage pool says: retry after inspection"),
        ]
        for (cause, words) in cases {
            let result = try checks(Self.prefix + Self.timestamp + ": " + cause)
            XCTAssertEqual(result.alert, "Backup waiting: \(words), since 03:44")
            XCTAssertEqual(result.alertTone, .amber)
        }
    }

    func testMalformedWaitKeepsRawTextAndUnrelatedAlertsKeepTheirBehavior() throws {
        let raw = Self.prefix + "an unknown time: producer details"
        XCTAssertEqual(try checks(raw).alert, String(raw.dropFirst("job_alert:".count)))
        XCTAssertEqual(try checks(raw).alertTone, .amber)
        XCTAssertNil(try checks(nil).alert)
        XCTAssertNil(try checks(nil).alertTone)
        let failure = try checks("job_alert:Database backup failed; check the backup log")
        XCTAssertEqual(failure.alert, "Database backup failed; check the backup log")
        XCTAssertEqual(failure.alertTone, .red)
    }

    func testWaitReplacesDriveStatusAndSuppressesStaleProgressUntilCleared() throws {
        var inputs = BrainBarDesignFixture.inputs(.uploadSnapshotRed)
        let progress = try XCTUnwrap(inputs.backupProgress)
        inputs.capture.timeZone = Self.zone
        let before = NDPipelineState.make(inputs)
        XCTAssertTrue(NDPipelineChart.showsProgress(before, progress: progress))
        XCTAssertEqual(before.status[.drive]?.severity, .red)

        inputs.backupWaiting = BrainBarBackupWaiting(Self.disk)
        let waiting = NDPipelineState.make(inputs)
        XCTAssertEqual(waiting.backupWaitingSentence, Self.diskSentence)
        XCTAssertFalse(waiting.faults.contains(.drive))
        XCTAssertFalse(NDPipelineChart.showsProgress(waiting, progress: progress))
        let visible = NDPipelineChart.drawingState(waiting, progress: progress)
        XCTAssertEqual(visible.status[.drive], .init(text: "Backup waiting", severity: .orange))

        let store = NDStore(fixture: inputs, page: .backups)
        let lane = try XCTUnwrap(NDBackupsPage(store: store).lanes(store.model).first { $0.id == "backup_offsite" })
        XCTAssertFalse(lane.strong)
        XCTAssertNil(lane.stalledFrom)

        inputs.backupWaiting = nil
        XCTAssertEqual(NDPipelineState.make(inputs), before)
    }

    func testLateDriveCopyRemainsAnAmberNoticeWhileBackupWaits() throws {
        var inputs = BrainBarDesignFixture.inputs(.uploadSnapshotRed)
        inputs.capture.timeZone = Self.zone
        inputs.capture.upload = nil
        inputs.backupProgress = nil
        inputs.backupWaiting = try XCTUnwrap(BrainBarBackupWaiting(Self.disk))
        let store = NDStore(fixture: inputs, page: .backups)
        let presentation = store.r1

        XCTAssertEqual(presentation.headline, "The Google Drive copy is late")
        XCTAssertEqual(presentation.headlineTone, .warn)
        XCTAssertEqual(presentation.headlineDetail, Self.diskSentence)
        XCTAssertEqual(presentation.redCount, 0)
        XCTAssertEqual(presentation.pipeline.treatment(.drive), .notice)

        let item = try XCTUnwrap(presentation.items.first { $0.concerns.contains("backup_offsite") })
        XCTAssertEqual(item.severity, .orange)
        XCTAssertEqual(item.detail, Self.diskSentence)
        XCTAssertNil(item.action)

        let lane = try XCTUnwrap(NDBackupsPage(store: store).lanes(store.model).first { $0.id == "backup_offsite" })
        XCTAssertEqual(lane.number.tone, .warn)
        XCTAssertFalse(lane.strong)
    }

    func testDriveSpokenLabelKeepsSignedOutFaultBeforeWaitingReason() throws {
        var inputs = BrainBarDesignFixture.inputs(.uploadDriveSignedOut)
        inputs.capture.timeZone = Self.zone
        inputs.backupWaiting = try XCTUnwrap(BrainBarBackupWaiting(Self.disk))
        let store = NDStore(fixture: inputs, page: .backups)
        let pipeline = store.r1.pipeline
        XCTAssertEqual(pipeline.status[.drive]?.severity, .red)
        let label = NDPipelineChart.stationSpokenLabel(.drive, state: pipeline)
        XCTAssertEqual(label, "Google Drive. signed out. " + Self.diskSentence)

        let lane = try XCTUnwrap(NDBackupsPage(store: store).lanes(store.model).first { $0.id == "backup_offsite" })
        XCTAssertTrue(lane.accessibility.hasSuffix(Self.diskSentence))

        let calm = NDPipelineState.make(BrainBarDesignFixture.inputs(.calm))
        XCTAssertEqual(NDPipelineChart.stationSpokenLabel(.drive, state: calm), "Google Drive")
    }

    func testUnverifiedDriveCopyStaysRedWhileBackupWaits() throws {
        typealias Fixture = BrainBarDesignFixture
        let cases: [(String, Double?)] = [("no verified copy on record", nil), ("red holds until positive evidence", 3600)]
        for (note, age) in cases {
            let unverified = BrainBarHealthVerdict.Check(name: "backup_offsite", state: .red,
                                                        ageS: age, thresholdS: 78 * 3600, note: note)
            var inputs = Fixture.inputs(.calm)
            inputs.capture = Fixture.capture(Fixture.replacing(Fixture.calmChecks(), unverified), dot: .red)
            inputs.capture.driveAuthModel = .valid
            inputs.backupWaiting = try XCTUnwrap(BrainBarBackupWaiting(Self.disk))
            let store = NDStore(fixture: inputs, page: .backups)
            let presentation = store.r1
            XCTAssertEqual(presentation.pipeline.treatment(.drive), .fault, note)
            XCTAssertEqual(NDBackupsPage.headerItem(presentation.items)?.severity, .red, note)
        }
    }

    func testBackupsHeaderPrefersRedTranscriptsOverAmberBackupWait() throws {
        typealias Fixture = BrainBarDesignFixture
        let offsite = Fixture.check("backup_offsite", .red, age: 80 * 3600, limit: 78 * 3600)
        let transcripts = Fixture.check("transcripts", .red, age: 90 * 3600, limit: 78 * 3600)
        let checks = Fixture.replacing(Fixture.replacing(Fixture.calmChecks(), offsite), transcripts)
        var inputs = Fixture.inputs(.calm)
        inputs.capture = Fixture.capture(checks, dot: .red)
        inputs.capture.driveAuthModel = .valid
        inputs.backupWaiting = try XCTUnwrap(BrainBarBackupWaiting(Self.disk))
        let store = NDStore(fixture: inputs, page: .backups)
        let items = store.r1.items
        XCTAssertTrue(items.contains { $0.concerns == ["backup_offsite"] && $0.severity == .orange })
        let header = try XCTUnwrap(NDBackupsPage.headerItem(items))
        XCTAssertEqual(header.severity, .red)
        XCTAssertTrue(header.concerns.contains("transcripts"))
    }

    func testRenderRequestedBackupWait() throws {
        guard let output = ProcessInfo.processInfo.environment["BACKUP_WAIT_RENDER_DIR"] else { return }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var inputs = BrainBarDesignFixture.inputs(.uploadSnapshotRed)
        inputs.capture.upload = nil
        inputs.backupProgress = nil
        inputs.capture.timeZone = Self.zone
        inputs.backupWaiting = BrainBarBackupWaiting(Self.disk)
        for (suffix, appearance) in NDRenderHarness.appearances {
            for page in [NDPage.backups, .overview] {
                _ = try NDRenderHarness.window(NDStore(fixture: inputs, page: page),
                                               name: "\(page.rawValue)-\(suffix)",
                                               appearance: appearance, in: directory)
            }
        }
    }
}
