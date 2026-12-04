import AppKit
import ApplicationServices
import CoreGraphics
import SwiftUI
import XCTest
@testable import BrainBar

@MainActor
final class BrainBarScheduleBehaviorTests: XCTestCase {
    func testReadOnlyJobShowsReasonAndCannotBeChanged() async throws {
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            XCTAssertEqual(arguments, ["schedule", "list", "--json"])
            return Self.list(Self.parent(), Self.interval)
        })
        await model.load()

        let backup = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertTrue(backup.showsControls)
        let interval = try XCTUnwrap(model.row(id: "checkpoint"))
        XCTAssertFalse(interval.showsControls)
        XCTAssertEqual(interval.readOnlyReason, "Runs on an interval.")
        model.setEnabled(id: interval.id, enabled: false)
        await model.waitForSave(id: interval.id)
        XCTAssertEqual(model.row(id: interval.id), interval)
    }

    func testErrorUsesReturnedScheduleAndReason() async throws {
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            if arguments == ["schedule", "list", "--json"] { return Self.list(Self.parent()) }
            XCTAssertEqual(arguments, ["schedule", "set", "backup", "--time", "16:30", "--json"])
            return Self.reply(Self.parent(time: "13:45", nextRun: "2026-11-15T13:45:00+02:00"),
                              error: "The maintenance window is busy.")
        }, debounce: .zero)
        await model.load()
        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        await model.waitForSave(id: "backup")

        let row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertFalse(row.isSaving)
        XCTAssertEqual(row.time?.wireValue, "13:45")
        XCTAssertEqual(row.nextRun, ISO8601DateFormatter().date(from: "2026-11-15T13:45:00+02:00"))
        XCTAssertEqual(row.error, "The maintenance window is busy.")
    }

    func testOnlyNonzeroMissingCommandOnStderrDisablesTheProbe() async {
        let diagnostic = "No such command 'schedule'."
        let cases: [(BrainLayerCLIResult, Bool)] = [
            (.init(terminationStatus: 2, stdout: "", stderr: diagnostic), true),
            (.init(terminationStatus: 0, stdout: "", stderr: diagnostic), false),
            (.init(terminationStatus: 2, stdout: diagnostic), false),
            (.init(terminationStatus: 1, stdout: #"{"reason":"Could not read launchd."}"#, stderr: "Unexpected failure"), false),
        ]
        for (result, unsupported) in cases {
            let model = BrainBarScheduleModel(runner: FakeScheduleCLI { _, _ in result })
            await model.load()

            XCTAssertEqual(model.isUnsupported, unsupported)
            XCTAssertEqual(model.needsLoad(now: .distantFuture), !unsupported)
            XCTAssertEqual(model.listError == nil, unsupported)
            XCTAssertTrue(model.rows.isEmpty)
            if result.terminationStatus == 1 {
                XCTAssertEqual(model.listError, "Could not read launchd.")
            }
        }
    }

    func testArrowBurstSavesLastTimeAndShowsOptimisticStateWhileWaitingForCLI() async throws {
        let gate = ScheduleReplyGate()
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, timeout in
            if arguments == ["schedule", "list", "--json"] { return Self.list(Self.parent()) }
            XCTAssertEqual(arguments, ["schedule", "set", "backup", "--time", "16:30", "--json"])
            XCTAssertEqual(timeout, 20)
            XCTAssertFalse(Thread.isMainThread)
            return gate.hold(Self.reply(Self.parent(time: "16:31", nextRun: "2026-11-15T16:31:00+02:00")))
        }, debounce: .milliseconds(25))
        await model.load()

        model.editTime(id: "backup", time: .init(hour: 16, minute: 29))
        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        defer { gate.release.signal() }
        let started = await gate.hasStarted()
        XCTAssertTrue(started)
        let pending = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertTrue(pending.isSaving)
        XCTAssertTrue(pending.isWriting)
        XCTAssertEqual(pending.time?.wireValue, "16:30")

        gate.release.signal()
        await model.waitForSave(id: "backup")
        XCTAssertFalse(try XCTUnwrap(model.row(id: "backup")).isSaving)
        XCTAssertEqual(model.row(id: "backup")?.time?.wireValue, "16:31")
    }

    func testNewestEditDuringSaveWaitsForFirstReplyAndShowsSecondReadback() async throws {
        let first = ScheduleReplyGate()
        let second = ScheduleReplyGate()
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent())
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return first.hold(Self.reply(Self.parent(time: "16:31", nextRun: "2026-11-15T16:31:00+02:00")))
            case ["schedule", "set", "backup", "--time", "18:30", "--json"]:
                return second.hold(Self.reply(Self.parent(time: "18:31", nextRun: "2026-11-15T18:31:00+02:00")))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        }, debounce: .zero)
        await model.load()
        defer { first.release.signal(); second.release.signal() }

        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        let firstStarted = await first.hasStarted()
        XCTAssertTrue(firstStarted)
        model.editTime(id: "backup", time: .init(hour: 17, minute: 30))
        model.editTime(id: "backup", time: .init(hour: 18, minute: 30))
        XCTAssertEqual(model.row(id: "backup")?.time?.wireValue, "18:30")
        XCTAssertFalse(second.hasStartedImmediately())

        first.release.signal()
        let secondStarted = await second.hasStarted()
        XCTAssertTrue(secondStarted)
        XCTAssertEqual(model.row(id: "backup")?.job.time?.wireValue, "16:31")
        XCTAssertEqual(model.row(id: "backup")?.time?.wireValue, "18:30")
        XCTAssertTrue(try XCTUnwrap(model.row(id: "backup")).isSaving)
        second.release.signal()
        await model.waitForSave(id: "backup")
        XCTAssertEqual(model.row(id: "backup")?.time?.wireValue, "18:31")
        XCTAssertFalse(try XCTUnwrap(model.row(id: "backup")).isSaving)
    }

    // CodeRabbit on #1957: a pending switch must not hide the time being saved, and a pending time must not hide the
    // switch being saved. Each control shows its own newest unconfirmed value.
    func testEachControlKeepsItsOwnUnconfirmedValue() async throws {
        let time = ScheduleReplyGate()
        let off = ScheduleReplyGate()
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent())
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return time.hold(Self.reply(Self.parent(time: "16:30", nextRun: "2026-11-15T16:30:00+02:00")))
            case ["schedule", "set", "backup", "--off", "--json"]:
                return off.hold(Self.reply(Self.parent(time: "16:30", enabled: false, nextRun: nil)))
            case ["schedule", "set", "backup", "--time", "17:00", "--json"]:
                return Self.reply(Self.parent(time: "17:00", nextRun: "2026-11-15T17:00:00+02:00"))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        }, debounce: .zero)
        await model.load()
        defer { time.release.signal(); off.release.signal() }

        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        let timeStarted = await time.hasStarted()
        XCTAssertTrue(timeStarted)
        model.setEnabled(id: "backup", enabled: false)
        var row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertEqual(row.time?.wireValue, "16:30", "The pending switch hid the time being saved")
        XCTAssertFalse(row.enabled)

        time.release.signal()
        let offStarted = await off.hasStarted()
        XCTAssertTrue(offStarted)
        model.editTime(id: "backup", time: .init(hour: 17, minute: 0))
        row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertFalse(row.enabled, "The pending time hid the switch being saved")
        XCTAssertEqual(row.time?.wireValue, "17:00")

        off.release.signal()
        await model.waitForSave(id: "backup")
        row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertFalse(row.isSaving)
        XCTAssertEqual(row.time?.wireValue, "17:00")
        XCTAssertTrue(row.enabled, "A saved time turns the schedule on")
    }

    // A time still waiting out its debounce is sent before a switch flipped right after it, not dropped.
    func testSwitchRightAfterATimeEditSendsBoth() async throws {
        let calls = ScheduleCalls()
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            calls.add(arguments)
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent())
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return Self.reply(Self.parent(time: "16:30", nextRun: "2026-11-15T16:30:00+02:00"))
            case ["schedule", "set", "backup", "--off", "--json"]:
                // Read back whichever time the fake CLI last saved, so a dropped time write cannot pass unseen.
                let saved = calls.all.last { $0.contains("--time") }?[4] ?? "14:00"
                return Self.reply(Self.parent(time: saved, enabled: false, nextRun: nil))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        }, debounce: .seconds(5))
        await model.load()

        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        model.setEnabled(id: "backup", enabled: false)
        await model.waitForSave(id: "backup")

        XCTAssertEqual(calls.all.dropFirst().map { $0.dropFirst(3).first }, ["--time", "--off"])
        let row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertEqual(row.time?.wireValue, "16:30")
        XCTAssertFalse(row.enabled)
    }

    // Review of 99954ee12: a successful Off must not wipe the reason a time write just failed for.
    func testFailedTimeKeepsItsErrorThroughASuccessfulSwitch() async throws {
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent())
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return Self.reply(Self.parent(), error: "The maintenance window is busy.")
            case ["schedule", "set", "backup", "--off", "--json"]:
                return Self.reply(Self.parent(enabled: false, nextRun: nil))
            case ["schedule", "set", "backup", "--on", "--json"]:
                return Self.reply(Self.parent())
            case ["schedule", "set", "backup", "--time", "17:00", "--json"]:
                return Self.reply(Self.parent(time: "17:00", nextRun: "2026-11-15T17:00:00+02:00"))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        }, debounce: .milliseconds(50))
        await model.load()

        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        model.setEnabled(id: "backup", enabled: false)
        await model.waitForSave(id: "backup")
        var row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertEqual(row.error, "The maintenance window is busy.")
        XCTAssertEqual(row.time?.wireValue, "14:00")
        XCTAssertFalse(row.enabled)

        model.setEnabled(id: "backup", enabled: true)
        await model.waitForSave(id: "backup")
        XCTAssertEqual(model.row(id: "backup")?.error, "The maintenance window is busy.",
                       "Switching does not dismiss the time's error")
        model.editTime(id: "backup", time: .init(hour: 17, minute: 0))
        XCTAssertNil(model.row(id: "backup")?.error, "A new time edit dismisses the time's error")
        await model.waitForSave(id: "backup")
        row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertNil(row.error)
        XCTAssertEqual(row.time?.wireValue, "17:00")
    }

    // Review R2 of 989daf2cb: when both queued writes fail, the switch's error must not replace the time's, and a
    // successful switch retry must still report that the time never saved.
    func testBothFailuresThenASwitchRetryStillReportTheUnsavedTime() async throws {
        let offFails = ScheduleFlag()
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent())
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return Self.reply(Self.parent(), error: "The time could not be saved.")
            case ["schedule", "set", "backup", "--off", "--json"]:
                return offFails.isSet ? Self.reply(Self.parent(), error: "The switch could not be saved.")
                    : Self.reply(Self.parent(enabled: false, nextRun: nil))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        }, debounce: .milliseconds(50))
        await model.load()

        offFails.set(true)
        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        model.setEnabled(id: "backup", enabled: false)
        await model.waitForSave(id: "backup")
        var row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertEqual(row.error, "The time could not be saved. The switch could not be saved.")
        XCTAssertTrue(row.enabled)

        offFails.set(false)
        model.setEnabled(id: "backup", enabled: false)
        await model.waitForSave(id: "backup")
        row = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertFalse(row.enabled)
        XCTAssertEqual(row.time?.wireValue, "14:00")
        XCTAssertEqual(row.error, "The time could not be saved.", "The retried switch hid that 16:30 never saved")
    }

#if DEBUG
    // CodeRabbit on #1957: a stalled Drive lane draws no next-run marker, so its Next cell must not promise a time.
    // Healthy lanes keep the scheduled time, and an Off schedule still reads Off.
    func testStalledDriveLaneShowsNoScheduledNextTime() async throws {
        func lanes(_ fixture: BrainBarDesignFixture.Name, enabled: Bool) async -> [NDBackupsPage.Lane] {
            let store = NDStore(fixture: BrainBarDesignFixture.inputs(fixture), scheduleRunner: FakeScheduleCLI { arguments, _ in
                arguments == ["schedule", "list", "--json"]
                    ? Self.list(Self.parent(enabled: enabled, nextRun: enabled ? "2026-11-15T14:00:00+02:00" : nil)) : nil
            }, scheduleDebounce: .zero)
            await store.schedule.load()
            return NDBackupsPage(store: store).lanes(store.model)
        }

        let stalled = await lanes(.driveSignedOut, enabled: true)
        let drive = try XCTUnwrap(stalled.first { $0.id == "backup_offsite" })
        XCTAssertNotNil(drive.stalledFrom)
        XCTAssertFalse(drive.events.contains { $0.kind == .next })
        XCTAssertNil(drive.scheduledNextText, "A stalled lane promised a next run its rail does not draw")
        XCTAssertFalse(drive.accessibility.contains(BrainBarMenuPresenter.SurfaceSay.nextRunAt("")), "VoiceOver promised a next run on a stalled lane")
        let local = try XCTUnwrap(stalled.first { $0.id == "backup_local" })
        XCTAssertNotNil(local.scheduledNextText)
        XCTAssertTrue(local.accessibility.contains(BrainBarMenuPresenter.SurfaceSay.nextRunAt("")))

        let off = await lanes(.driveSignedOut, enabled: false)
        let offDrive = try XCTUnwrap(off.first { $0.id == "backup_offsite" })
        XCTAssertEqual(offDrive.scheduledNextText, "Off")
        XCTAssertTrue(offDrive.accessibility.hasSuffix(BrainBarMenuPresenter.SurfaceSay.off), "VoiceOver still says the schedule is off")
    }
#endif

    func testTurningOffClearsTheNextRunAndTurningOnUsesTheStoredTime() async throws {
        let model = BrainBarScheduleModel(runner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent())
            case ["schedule", "set", "backup", "--off", "--json"]:
                return Self.reply(Self.parent(enabled: false, nextRun: nil))
            case ["schedule", "set", "backup", "--on", "--json"]:
                return Self.reply(Self.parent())
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return Self.reply(Self.parent(time: "16:30", nextRun: "2026-11-15T16:30:00+02:00"))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        })

        await model.load()
        model.setEnabled(id: "backup", enabled: false)
        XCTAssertEqual(model.row(id: "backup")?.nextRunText(now: .now), "Off")
        await model.waitForSave(id: "backup")
        let off = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertNil(off.nextRun)
        XCTAssertEqual(off.nextRunText(now: .now), "Off")
        XCTAssertEqual(off.time?.wireValue, "14:00")

        model.setEnabled(id: "backup", enabled: true)
        await model.waitForSave(id: "backup")
        XCTAssertEqual(model.row(id: "backup")?.enabled, true)
        XCTAssertNotNil(model.row(id: "backup")?.nextRun)

        model.setEnabled(id: "backup", enabled: false)
        await model.waitForSave(id: "backup")
        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        let pending = try XCTUnwrap(model.row(id: "backup"))
        XCTAssertTrue(pending.isSaving)
        XCTAssertEqual(pending.time?.wireValue, "16:30")
        XCTAssertFalse(pending.enabled, "The switch stays off until the CLI confirms the time save")
        XCTAssertNil(pending.nextRun)
        await model.waitForSave(id: "backup")
        XCTAssertEqual(model.row(id: "backup")?.enabled, true)
        XCTAssertNotNil(model.row(id: "backup")?.nextRun)
    }

#if DEBUG
    func testBackupsAndJobsShareOneParentScheduleAndItsReadback() async throws {
        let readback = "2026-11-15T16:31:00+02:00"
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), scheduleRunner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent(), Self.interval)
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return Self.reply(Self.parent(time: "16:31", nextRun: readback))
            default:
                return nil
            }
        }, scheduleDebounce: .zero)
        await store.schedule.load()
        XCTAssertEqual(store.backupScheduleRows.map(\.id), ["backup"])
        XCTAssertNotNil(store.ownSchedule(for: .walCheckpoint))
        XCTAssertNil(store.ownSchedule(for: .backupDaily))

        store.schedule.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        XCTAssertTrue(try XCTUnwrap(store.backupScheduleRows.first).isSaving)
        XCTAssertTrue(try XCTUnwrap(store.scheduleForLane(.maintenanceNightly)).isSaving)
        await store.schedule.waitForSave(id: "backup")

        let next = try XCTUnwrap(ISO8601DateFormatter().date(from: readback))
        let hours = next.timeIntervalSince(store.inputs.capture.now) / 3600
        let backups = NDBackupsPage(store: store).lanes(store.model)
        XCTAssertEqual(backups.count, 4)
        XCTAssertTrue(backups.allSatisfy { $0.events.contains { $0.kind == .next && $0.hours == hours } })
        let jobs = NDJobsPage(store: store).lanes(store.model)
        let nightly = try XCTUnwrap(jobs.first { $0.job == .maintenanceNightly })
        XCTAssertEqual(nightly.events.first { $0.kind == .next }?.hours, hours)
    }

    func testRenderScheduleProofWhenRequested() async throws {
        let path = try XCTUnwrapOrSkip(ProcessInfo.processInfo.environment["BRAINBAR_SCHEDULE_RENDER_DIR"])
        XCTAssertTrue(NSString(string: path).isAbsolutePath)
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        print("Schedule render preflight: screenCapture=\(CGPreflightScreenCaptureAccess()) accessibility=\(AXIsProcessTrusted())")
        NSApplication.shared.setActivationPolicy(.prohibited)

        let gate = ScheduleReplyGate()
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), scheduleRunner: FakeScheduleCLI { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                return Self.list(Self.parent(), Self.interval)
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                return gate.hold(Self.reply(Self.parent(time: "16:31", nextRun: "2026-11-15T16:31:00+02:00")))
            case ["schedule", "set", "backup", "--time", "17:00", "--json"]:
                return Self.reply(Self.parent(time: "16:31", nextRun: "2026-11-15T16:31:00+02:00"),
                                  error: "The maintenance window is busy.")
            case ["schedule", "set", "backup", "--off", "--json"]:
                return Self.reply(Self.parent(time: "16:31", enabled: false, nextRun: nil))
            default:
                XCTFail("Unexpected CLI arguments: \(arguments)")
                return nil
            }
        }, scheduleDebounce: .zero)

        try capture(store, page: .backups, state: "before", directory: directory)
        try capture(store, page: .jobs, state: "before", directory: directory)
        await store.schedule.load()
        XCTAssertTrue(try XCTUnwrap(store.schedule.row(id: "backup")).showsControls)
        try capture(store, page: .backups, state: "rest", directory: directory)
        try capture(store, page: .jobs, state: "rest", directory: directory)

        store.schedule.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        defer { gate.release.signal() }
        let started = await gate.hasStarted()
        XCTAssertTrue(started)
        XCTAssertTrue(try XCTUnwrap(store.schedule.row(id: "backup")).isSaving)
        try capture(store, page: .backups, state: "saving", directory: directory)
        gate.release.signal()
        await store.schedule.waitForSave(id: "backup")
        XCTAssertEqual(store.schedule.row(id: "backup")?.time?.wireValue, "16:31")
        try capture(store, page: .backups, state: "saved", directory: directory)

        store.schedule.editTime(id: "backup", time: .init(hour: 17, minute: 0))
        await store.schedule.waitForSave(id: "backup")
        XCTAssertNotNil(store.schedule.row(id: "backup")?.error)
        try capture(store, page: .backups, state: "error", directory: directory)

        store.schedule.setEnabled(id: "backup", enabled: false)
        await store.schedule.waitForSave(id: "backup")
        XCTAssertEqual(store.schedule.row(id: "backup")?.nextRunText(now: .now), "Off")
        try capture(store, page: .backups, state: "off", directory: directory)
    }

    private func capture(_ store: NDStore, page: NDPage, state: String, directory: URL) throws {
        let pageView = page == .jobs ? AnyView(NDJobsPage(store: store)) : AnyView(NDBackupsPage(store: store))
        let size = NSSize(width: NDGrid.windowWidth, height: 500)
        let view = pageView.padding(NDGrid.pageSide)
            .frame(width: size.width, height: size.height, alignment: .topLeading)
            .background(ND.bg)
            .environment(\.ndPalette, .window)
        for (theme, appearance) in NDRenderHarness.appearances {
            let still = try NDRenderHarness.host(view, size: size, appearance: appearance)
            try NDRenderHarness.write(still, name: "\(page.rawValue)-\(state)-\(theme)", in: directory)
        }
    }

    private func XCTUnwrapOrSkip(_ value: String?) throws -> String {
        guard let value else { throw XCTSkip("Set BRAINBAR_SCHEDULE_RENDER_DIR to capture offscreen schedule states.") }
        return value
    }
#endif

    nonisolated private static func parent(time: String = "14:00", enabled: Bool = true,
                                           nextRun: String? = "2026-11-15T14:00:00+02:00") -> String {
        """
        {"id":"backup","label":"com.brainlayer.maintenance","title":"Maintenance and backups","enabled":\(enabled), "time":"\(time)",
        "next_run":\(nextRun.map { #""\#($0)""# } ?? "null"),"editable":true,"source":"setting","reason":""}
        """
    }

    nonisolated private static let interval = """
    {"id":"checkpoint","label":"com.brainlayer.wal-checkpoint","title":"WAL checkpoint","enabled":true,"time":null,
    "next_run":null,"editable":false,"source":"default","reason":"Runs on an interval."}
    """

    nonisolated private static func list(_ jobs: String...) -> BrainLayerCLIResult {
        .init(terminationStatus: 0, stdout: """
        {"schema":1,"jobs":[\(jobs.joined(separator: ","))]}
        """)
    }

    nonisolated private static func reply(_ job: String, error: String? = nil) -> BrainLayerCLIResult {
        if let error {
            return .init(terminationStatus: 1, stdout: """
            {"status":"error","reason":"\(error)","job":\(job)}
            """)
        }
        return .init(terminationStatus: 0, stdout: """
        {"status":"ok","job":\(job)}
        """)
    }
}

private struct FakeScheduleCLI: BrainLayerCLIRunning {
    let response: @Sendable ([String], TimeInterval) -> BrainLayerCLIResult?

    func run(_ arguments: [String], timeout: TimeInterval) -> BrainLayerCLIResult? {
        response(arguments, timeout)
    }
}

private final class ScheduleFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    func set(_ newValue: Bool) { lock.withLock { value = newValue } }
    var isSet: Bool { lock.withLock { value } }
}

private final class ScheduleCalls: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [[String]] = []

    func add(_ arguments: [String]) { lock.withLock { items.append(arguments) } }
    var all: [[String]] { lock.withLock { items } }
}

private struct ScheduleReplyGate: Sendable {
    let started = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)

    func hasStarted() async -> Bool {
        await Task.detached { waitForStart() }.value
    }

    private func waitForStart() -> Bool { started.wait(timeout: .now() + 5) == .success }

    func hasStartedImmediately() -> Bool { started.wait(timeout: .now()) == .success }

    func hold(_ response: BrainLayerCLIResult) -> BrainLayerCLIResult {
        started.signal()
        _ = release.wait(timeout: .now() + 15)
        return response
    }
}
