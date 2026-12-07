import CoreGraphics
import XCTest
@testable import BrainBar

@MainActor
final class BrainBarScheduleBehaviorTests: XCTestCase {
    nonisolated private static let unavailable = BrainLayerCLIResult(terminationStatus: 1, stdout: """
    {
      "schema": 2,
      "status": "error",
      "code": "unavailable",
      "reason": "The independent scheduler is unavailable."
    }
    """)

    func testWeeklySaveSendsFinalDraftAndHidesNextRunUntilReadback() async throws {
        let fixture = try ScheduleFixture()
        let saved = try fixture.reply(id: "maintenance-weekly", patch: [
            "weekday": 1, "time": "19:15", "next_run": NSNull(), "enabled": false, "revision": "example-12",
        ])
        let gate = ScheduleReplyGate()
        let runner = ScheduleRunner { args in
            if args.contains("list") { return .init(terminationStatus: 0, stdout: fixture.list) }
            return gate.hold(.init(terminationStatus: 0, stdout: saved))
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        let id = "maintenance-weekly"
        model.setWeekday(id: id, weekday: 1)
        model.setEnabled(id: id, enabled: false)
        model.editTime(id: id, time: .init(hour: 19, minute: 0))
        model.editTime(id: id, time: .init(hour: 19, minute: 15))
        XCTAssertEqual(runner.commands.count, 1)
        XCTAssertEqual(NDScheduleText.saved(try XCTUnwrap(model.row(id: id)).job), "On · Sunday 04:10")

        let save = try XCTUnwrap(model.save(id: id))
        defer { gate.release.signal() }
        let started = await gate.hasStarted()
        XCTAssertTrue(started)
        let saving = try XCTUnwrap(model.row(id: id))
        XCTAssertTrue(saving.isSaving)
        XCTAssertFalse(saving.canSave)
        XCTAssertEqual(next(saving), "—")
        XCTAssertNil(saving.nextRun)
        XCTAssertNil(model.save(id: id))
        XCTAssertFalse(model.needsLoad(now: .distantFuture))
        XCTAssertEqual(runner.commands.last,
                       ["schedule", "set", id, "--schema", "2", "--time", "19:15", "--weekday", "1", "--off",
                        "--if-revision", "example-4", "--json"])
        gate.release.signal()
        await save.value
        let off = try XCTUnwrap(model.row(id: id))
        XCTAssertEqual(NDScheduleText.saved(off.job), "Off · Monday 19:15")
        XCTAssertEqual(off.job.revision, "example-12")
        XCTAssertEqual(next(off), "Off")
    }

    func testStaleRevisionUsesReturnedJobAndDoesNotRetry() async throws {
        let fixture = try ScheduleFixture()
        let runner = ScheduleRunner { args in
            if args.contains("list") { return .init(terminationStatus: 0, stdout: fixture.list) }
            return .init(terminationStatus: 1, stdout: fixture.stale)
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        let id = "jsonl-backup"
        model.editTime(id: id, time: .init(hour: 16, minute: 30))
        await model.save(id: id)?.value
        let row = try XCTUnwrap(model.row(id: id))
        XCTAssertEqual(row.error, "This schedule changed. Review the saved values before saving again.")
        XCTAssertEqual(row.time?.wireValue, "19:20")
        XCTAssertEqual(row.job.revision, "example-11")
        XCTAssertFalse(row.canSave)
        XCTAssertNil(model.save(id: id))
        XCTAssertEqual(runner.commands.filter { $0.contains("set") }.count, 1)
        await model.load(now: .distantFuture)
        XCTAssertEqual(model.row(id: id)?.job.revision, "example-2")
        XCTAssertNil(model.row(id: id)?.error)
    }

    func testFailedSaveWithoutReadbackDoesNotClaimOffOrRetry() async throws {
        let fixture = try ScheduleFixture()
        let runner = ScheduleRunner { args in
            if args.contains("list") { return .init(terminationStatus: 0, stdout: fixture.list) }
            return .init(terminationStatus: 1, stdout: """
            {"schema":2,"status":"error","code":"unavailable","reason":"Refresh Jobs for the current schedule.","job":null}
            """)
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        let id = "jsonl-backup"
        model.setEnabled(id: id, enabled: false)
        await model.save(id: id)?.value
        let row = try XCTUnwrap(model.row(id: id))
        XCTAssertNil(row.job.enabled)
        XCTAssertFalse(row.showsControls)
        XCTAssertEqual(row.error, "Refresh Jobs for the current schedule.")
        XCTAssertEqual(NDScheduleText.saved(row.job), "Schedule unknown")
        XCTAssertEqual(next(row), "—")
        XCTAssertNil(model.save(id: id))
        XCTAssertEqual(runner.commands.filter { $0.contains("set") }.count, 1)
        await model.load()
        XCTAssertTrue(try XCTUnwrap(model.row(id: id)).showsControls)
        let reloaded = try XCTUnwrap(model.row(id: id))
        XCTAssertEqual(reloaded.error, "Refresh Jobs for the current schedule.")
        XCTAssertEqual(reloaded.enabled, false)
        XCTAssertEqual(reloaded.draft?.revision, "example-2")
        XCTAssertTrue(reloaded.canSave)
        XCTAssertEqual(runner.commands.filter { $0.contains("set") }.count, 1)
    }

    func testBusyReadbackKeepsDraftAndRetriesTheSameRevision() async throws {
        let fixture = try ScheduleFixture()
        let id = "jsonl-backup"
        var reply = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(fixture.reply(id: id, patch: [:]).utf8)
        ) as? [String: Any])
        reply["status"] = "error"
        reply["code"] = "busy"
        reply["reason"] = "Try again after maintenance finishes."
        let busy = try ScheduleFixture.encode(reply)
        let command = ["schedule", "set", id, "--schema", "2", "--time", "16:30",
                       "--if-revision", "example-2", "--json"]
        let list = BrainBarScheduleModel.listArguments
        let runner = ScheduleRunner { args in
            if args == list { return .init(terminationStatus: 0, stdout: fixture.list) }
            return args == command ? .init(terminationStatus: 1, stdout: busy) : nil
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        model.editTime(id: id, time: .init(hour: 16, minute: 30))
        await model.save(id: id)?.value
        let failed = try XCTUnwrap(model.row(id: id))
        XCTAssertEqual(failed.time?.wireValue, "16:30")
        XCTAssertEqual(failed.job.time?.wireValue, "18:45")
        XCTAssertEqual(failed.error, "Try again after maintenance finishes.")
        XCTAssertTrue(failed.canSave)
        await model.save(id: id)?.value
        XCTAssertEqual(runner.commands, [BrainBarScheduleModel.listArguments, command, command])
        model.editTime(id: id, time: .init(hour: 17, minute: 0))
        XCTAssertNil(model.row(id: id)?.error)
    }

    func testTimedOutSaveKeepsDraftAndErrorUntilReloadConfirmsAttemptedValues() async throws {
        for landed in [false, true] {
            let fixture = try ScheduleFixture()
            let id = "maintenance-weekly"
            let reloaded = try fixture.list(updating: id, patch: landed
                ? ["time": "19:15", "weekday": 1, "enabled": false, "revision": "saved-revision"]
                : ["time": "19:15", "weekday": 1])
            let afterSave = DispatchSemaphore(value: 0)
            let command = ["schedule", "set", id, "--schema", "2", "--time", "19:15", "--weekday", "1", "--off",
                           "--if-revision", "example-4", "--json"]
            let retryCommand = ["schedule", "set", id, "--schema", "2", "--off",
                                "--if-revision", "example-4", "--json"]
            let list = BrainBarScheduleModel.listArguments
            let runner = ScheduleRunner { args in
                if args == command || args == retryCommand {
                    afterSave.signal()
                    return .init(terminationStatus: 1, stdout: "", timedOut: true)
                }
                guard args == list else { return nil }
                let reply = afterSave.wait(timeout: .now()) == .success ? reloaded : fixture.list
                return .init(terminationStatus: 0, stdout: reply)
            }
            let model = BrainBarScheduleModel(runner: runner)
            await model.load()
            model.editTime(id: id, time: .init(hour: 19, minute: 15))
            model.setWeekday(id: id, weekday: 1)
            model.setEnabled(id: id, enabled: false)
            await model.save(id: id)?.value
            let uncertain = try XCTUnwrap(model.row(id: id))
            XCTAssertNil(uncertain.job.enabled)
            XCTAssertEqual(next(uncertain), "—")
            XCTAssertEqual(uncertain.draft?.revision, "example-4")
            XCTAssertEqual(uncertain.time?.wireValue, "19:15")
            XCTAssertEqual(uncertain.error, "Couldn’t save this schedule. The brainlayer CLI timed out.")
            await model.load()
            let row = try XCTUnwrap(model.row(id: id))
            XCTAssertEqual(row.time?.wireValue, "19:15")
            XCTAssertEqual(row.weekday, 1)
            XCTAssertEqual(row.enabled, false)
            XCTAssertEqual(runner.commands, [list, command, list])
            if landed {
                XCTAssertNil(row.draft)
                XCTAssertNil(row.error)
                XCTAssertEqual(row.job.revision, "saved-revision")
                XCTAssertFalse(row.canSave)
            } else {
                XCTAssertEqual(row.draft?.revision, "example-4")
                XCTAssertEqual(row.error, uncertain.error)
                XCTAssertTrue(row.canSave)
                let retry = try XCTUnwrap(model.save(id: id))
                await retry.value
                XCTAssertEqual(runner.commands, [list, command, list, retryCommand])
                model.discardEdits()
                XCTAssertNil(model.row(id: id)?.draft)
                XCTAssertNil(model.row(id: id)?.error)
            }
        }
    }

    func testTimedOutSaveReloadingReadOnlyJobShowsItsReason() async throws {
        let fixture = try ScheduleFixture()
        let id = "jsonl-backup"
        let reloaded = try fixture.list(updating: id, patch: [
            "editable": false, "reason": "This schedule is managed elsewhere.",
        ])
        let afterSave = DispatchSemaphore(value: 0)
        let list = BrainBarScheduleModel.listArguments
        let command = ["schedule", "set", id, "--schema", "2", "--off",
                       "--if-revision", "example-2", "--json"]
        let runner = ScheduleRunner { args in
            if args == command {
                afterSave.signal()
                return .init(terminationStatus: 1, stdout: "", timedOut: true)
            }
            guard args == list else { return nil }
            let reply = afterSave.wait(timeout: .now()) == .success ? reloaded : fixture.list
            return .init(terminationStatus: 0, stdout: reply)
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        model.setEnabled(id: id, enabled: false)
        await model.save(id: id)?.value
        XCTAssertNotNil(model.row(id: id)?.draft)
        XCTAssertNotNil(model.row(id: id)?.error)
        await model.load()
        let row = try XCTUnwrap(model.row(id: id))
        XCTAssertNil(row.draft)
        XCTAssertNil(row.error)
        XCTAssertFalse(row.showsControls)
        XCTAssertFalse(row.canSave)
        XCTAssertEqual(row.readOnlyReason, "This schedule is managed elsewhere.")
        XCTAssertNil(model.save(id: id))
        XCTAssertEqual(runner.commands, [list, command, list])
    }

    func testListRefreshDoesNotRebaseAnUnsentRevision() async throws {
        let fixture = try ScheduleFixture()
        let refreshed = try fixture.list(updating: "jsonl-backup", patch: ["revision": "new-revision", "time": "17:25"])
        let useRefreshed = DispatchSemaphore(value: 0)
        let runner = ScheduleRunner { args in
            if args.contains("set") { return .init(terminationStatus: 1, stdout: fixture.stale) }
            let list = useRefreshed.wait(timeout: .now()) == .success ? refreshed : fixture.list
            return .init(terminationStatus: 0, stdout: list)
        }
        let model = BrainBarScheduleModel(runner: runner)
        let now = Date()
        await model.load(now: now)
        let id = "jsonl-backup"
        model.editTime(id: id, time: .init(hour: 16, minute: 30))
        useRefreshed.signal()
        await model.load(now: now.addingTimeInterval(61))
        XCTAssertEqual(model.row(id: id)?.job.time?.wireValue, "17:25")
        XCTAssertEqual(model.row(id: id)?.time?.wireValue, "16:30")
        await model.save(id: id)?.value
        XCTAssertEqual(runner.commands.last,
                       ["schedule", "set", id, "--schema", "2", "--time", "16:30", "--if-revision", "example-2", "--json"])
    }

    func testSelectingOldTimeAfterRefreshKeepsDraftAndReportsConflict() async throws {
        let fixture = try ScheduleFixture()
        let id = "jsonl-backup"
        let initial = try fixture.list(updating: id, patch: ["time": "16:30"])
        let refreshed = try fixture.list(updating: id, patch: ["time": "18:00", "revision": "example-11"])
        let stale = fixture.stale.replacingOccurrences(of: "19:20", with: "18:00")
        let command = ["schedule", "set", id, "--schema", "2", "--time", "16:30", "--if-revision", "example-2", "--json"]
        let listCommand = BrainBarScheduleModel.listArguments
        let useRefreshed = DispatchSemaphore(value: 0)
        let runner = ScheduleRunner { args in
            if args == command { return .init(terminationStatus: 1, stdout: stale) }
            guard args == listCommand else { return nil }
            let list = useRefreshed.wait(timeout: .now()) == .success ? refreshed : initial
            return .init(terminationStatus: 0, stdout: list)
        }
        let model = BrainBarScheduleModel(runner: runner)
        let now = Date()
        await model.load(now: now)
        XCTAssertEqual(model.row(id: id)?.time?.wireValue, "16:30")
        model.editTime(id: id, time: .init(hour: 17, minute: 0))
        useRefreshed.signal()
        await model.load(now: now.addingTimeInterval(61))
        XCTAssertEqual(model.row(id: id)?.job.time?.wireValue, "18:00")
        XCTAssertEqual(model.row(id: id)?.time?.wireValue, "17:00")

        model.editTime(id: id, time: .init(hour: 16, minute: 30))
        XCTAssertEqual(model.row(id: id)?.time?.wireValue, "16:30")
        XCTAssertTrue(try XCTUnwrap(model.row(id: id)).canSave)
        let save = try XCTUnwrap(model.save(id: id))
        await save.value

        XCTAssertEqual(runner.commands, [listCommand, listCommand, command])
        XCTAssertEqual(model.row(id: id)?.time?.wireValue, "18:00")
        XCTAssertEqual(model.row(id: id)?.error, "This schedule changed. Review the saved values before saving again.")
    }

    func testLeavingEitherPageDropsUnsentEdits() async throws {
        let fixture = try ScheduleFixture()
        let runner = ScheduleRunner { _ in .init(terminationStatus: 0, stdout: fixture.list) }
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .jobs, scheduleRunner: runner)
        await store.schedule.load()
        store.schedule.editTime(id: "jsonl-backup", time: .init(hour: 19, minute: 45))
        XCTAssertTrue(try XCTUnwrap(store.scheduleForLane(.jsonlBackup)).canSave)
        store.page = .backups
        XCTAssertEqual(store.scheduleForLane(.jsonlBackup)?.time?.wireValue, "18:45")
        store.schedule.setEnabled(id: "backup-daily", enabled: false)
        store.page = .jobs
        XCTAssertEqual(store.scheduleForLane(.backupDaily)?.enabled, true)
        XCTAssertEqual(runner.commands, [BrainBarScheduleModel.listArguments])
    }

    func testTwoRowsCanSaveConcurrentlyAndKeepTheirOwnReadback() async throws {
        let fixture = try ScheduleFixture()
        let databaseReply = try fixture.reply(id: "backup-daily", patch: ["time": "17:01", "revision": "database-saved"])
        let sessionsGate = ScheduleReplyGate()
        let databaseGate = ScheduleReplyGate()
        let runner = ScheduleRunner { args in
            switch args.dropFirst(2).first {
            case "jsonl-backup":
                return sessionsGate.hold(.init(terminationStatus: 0, stdout: fixture.save))
            case "backup-daily":
                return databaseGate.hold(.init(terminationStatus: 0, stdout: databaseReply))
            default:
                return .init(terminationStatus: 0, stdout: fixture.list)
            }
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        let sessions = "jsonl-backup", database = "backup-daily"
        model.editTime(id: sessions, time: .init(hour: 16, minute: 30))
        model.editTime(id: database, time: .init(hour: 17, minute: 0))
        let saveSessions = try XCTUnwrap(model.save(id: sessions))
        defer { sessionsGate.release.signal() }
        let saveDatabase = try XCTUnwrap(model.save(id: database))
        defer { databaseGate.release.signal() }

        let sessionsStarted = await sessionsGate.hasStarted()
        let databaseStarted = await databaseGate.hasStarted()
        XCTAssertTrue(sessionsStarted && databaseStarted)
        XCTAssertTrue(try XCTUnwrap(model.row(id: sessions)).isSaving)
        XCTAssertTrue(try XCTUnwrap(model.row(id: database)).isSaving)

        databaseGate.release.signal()
        await saveDatabase.value
        XCTAssertTrue(try XCTUnwrap(model.row(id: sessions)).isSaving)
        XCTAssertEqual(model.row(id: database)?.time?.wireValue, "17:01")
        XCTAssertFalse(model.needsLoad(now: .distantFuture))

        sessionsGate.release.signal()
        await saveSessions.value
        XCTAssertEqual(model.row(id: sessions)?.time?.wireValue, "16:31")
        XCTAssertEqual(model.row(id: database)?.time?.wireValue, "17:01")
        XCTAssertTrue(model.needsLoad(now: .distantFuture))
        XCTAssertEqual(runner.commands.count, 3)
    }

    func testLeavingPageKeepsAnInFlightSaveAndDiscardsOtherDrafts() async throws {
        let fixture = try ScheduleFixture()
        let gate = ScheduleReplyGate()
        let runner = ScheduleRunner { args in
            if args.contains("list") { return .init(terminationStatus: 0, stdout: fixture.list) }
            return gate.hold(.init(terminationStatus: 1, stdout: fixture.stale))
        }
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .jobs, scheduleRunner: runner)
        await store.schedule.load()
        let id = "jsonl-backup"
        store.schedule.editTime(id: id, time: .init(hour: 16, minute: 30))
        store.schedule.editTime(id: "backup-daily", time: .init(hour: 17, minute: 0))
        let save = try XCTUnwrap(store.schedule.save(id: id))
        defer { gate.release.signal() }
        let started = await gate.hasStarted()
        XCTAssertTrue(started)

        store.page = .backups
        XCTAssertTrue(try XCTUnwrap(store.scheduleForLane(.jsonlBackup)).isSaving)
        XCTAssertEqual(store.scheduleForLane(.backupDaily)?.time?.wireValue, "16:30")
        gate.release.signal()
        await save.value
        XCTAssertEqual(store.scheduleForLane(.jsonlBackup)?.time?.wireValue, "19:20")
        XCTAssertNotNil(store.scheduleForLane(.jsonlBackup)?.error)

        store.page = .jobs
        XCTAssertNil(store.scheduleForLane(.jsonlBackup)?.error)
        XCTAssertEqual(store.scheduleForLane(.jsonlBackup)?.time?.wireValue, "19:20")
        XCTAssertEqual(runner.commands.count, 2)
    }

    func testReturningToSavedValuesClearsTheDraft() async throws {
        let fixture = try ScheduleFixture()
        let runner = ScheduleRunner { _ in .init(terminationStatus: 0, stdout: fixture.list) }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        let id = "jsonl-backup"
        model.setEnabled(id: id, enabled: false)
        XCTAssertTrue(try XCTUnwrap(model.row(id: id)).canSave)
        model.setEnabled(id: id, enabled: true)
        XCTAssertFalse(try XCTUnwrap(model.row(id: id)).canSave)
        XCTAssertNil(model.save(id: id))
        XCTAssertEqual(runner.commands, [BrainBarScheduleModel.listArguments])
    }

    func testWeeklyNextDateAndResidentReasonAreFromWireData() async throws {
        let fixture = try ScheduleFixture()
        let list = try fixture.list(updating: "maintenance-weekly", patch: [
            "weekday": 7, "time": "14:00", "next_run": "2026-12-13T14:00:00+02:00", "execution_state": "delayed",
        ])
        let model = BrainBarScheduleModel(runner: ScheduleRunner { _ in .init(terminationStatus: 0, stdout: list) })
        await model.load()
        let weekly = try XCTUnwrap(model.row(id: .maintenanceWeekly))
        XCTAssertEqual(NDScheduleText.saved(weekly.job), "On · Sunday 14:00")
        XCTAssertEqual(next(weekly), "Sun 13 Dec")
        XCTAssertEqual(weekly.job.executionState, "delayed")
        XCTAssertEqual(next(try XCTUnwrap(model.row(id: .decay))), "Off")
        for id in [BrainBarScheduleID.watch, .hotlane, .drain] {
            let resident = try XCTUnwrap(model.row(id: id))
            XCTAssertEqual(NDScheduleText.saved(resident.job), "Always running")
            XCTAssertEqual(resident.readOnlyReason, "This service runs continuously.")
            XCTAssertFalse(resident.showsControls)
            XCTAssertNil(resident.time)
        }
    }

    func testUnknownIDsAndFieldsAreIgnoredAndUnknownEnabledStaysUnknown() async throws {
        let fixture = try ScheduleFixture()
        let list = try fixture.list(updating: "repair-fts", patch: [
            "enabled": NSNull(), "time": NSNull(), "next_run": NSNull(), "revision": NSNull(), "editable": false,
            "reason": "Schedule unavailable.", "future": ["new": "field"],
        ], extras: [["id": "index", "schema": 99], ["id": "p0-counter", "cadence": "daily"],
                    ["id": "future-job", "enabled": "new format"]])
        let model = BrainBarScheduleModel(runner: ScheduleRunner { _ in .init(terminationStatus: 0, stdout: list) })
        await model.load()
        XCTAssertEqual(model.rows.count, 10)
        XCTAssertEqual(model.safeguard?.id, "wal-checkpoint-fallback")
        XCTAssertEqual(model.safeguard?.intervalSeconds, 900)
        let row = try XCTUnwrap(model.row(id: .repairFTS))
        XCTAssertNil(row.enabled)
        XCTAssertEqual(row.readOnlyReason, "Schedule unavailable.")
        XCTAssertFalse(row.showsControls)
        XCTAssertEqual(NDScheduleText.saved(row.job), "Schedule unknown")
        XCTAssertEqual(next(row), "—")
    }

    func testV2RefusalFallsBackToOneReadOnlyLegacySummary() async throws {
        let runner = ScheduleRunner { args in
            if args.contains("--schema") {
                return .init(terminationStatus: 2, stdout: "", stderr: "No such option: --schema")
            }
            return .init(terminationStatus: 0, stdout: """
            {"schema":1,"jobs":[{"id":"backup","title":"Maintenance and backups","label":"com.brainlayer.maintenance",
            "enabled":true,"time":"14:00","next_run":"2026-12-05T14:00:00+02:00","editable":true,"reason":""}]}
            """)
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        XCTAssertTrue(model.rows.isEmpty)
        let legacy = try XCTUnwrap(model.legacy?.first)
        XCTAssertEqual(model.legacy?.count, 1)
        XCTAssertEqual(NDScheduleText.legacy(legacy), "On · Daily at 14:00")
        model.setEnabled(id: legacy.id, enabled: false)
        XCTAssertNil(model.save(id: legacy.id))
        XCTAssertEqual(runner.commands, [BrainBarScheduleModel.listArguments, BrainBarScheduleModel.legacyArguments])
    }

    func testStructuredV2UnavailableRemovesEditorsWithoutFallingBackToV1() async throws {
        let fixture = try ScheduleFixture()
        let schedulerBecameUnavailable = DispatchSemaphore(value: 0)
        let runner = ScheduleRunner { _ in
            if schedulerBecameUnavailable.wait(timeout: .now()) == .success { return Self.unavailable }
            return .init(terminationStatus: 0, stdout: fixture.list)
        }
        let model = BrainBarScheduleModel(runner: runner)
        let now = Date()
        await model.load(now: now)
        XCTAssertTrue(try XCTUnwrap(model.row(id: .backupDaily)).showsControls)
        model.setEnabled(id: "backup-daily", enabled: false)
        schedulerBecameUnavailable.signal()
        await model.load(now: now.addingTimeInterval(61))
        XCTAssertEqual(model.listError, "The independent scheduler is unavailable.")
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.legacy)
        XCTAssertNil(model.save(id: "backup-daily"))
        XCTAssertEqual(runner.commands, [BrainBarScheduleModel.listArguments, BrainBarScheduleModel.listArguments])
    }

    func testBackupCopyAndJobPurposesContainNoFixedCadence() {
        typealias Say = BrainBarMenuPresenter.SurfaceSay
        let clock = #"\b\d{1,2}:\d{2}\b"#
        let cadence = #"\b(?:every|nightly|daily|weekly|night)\b"#
        let example = "Runs every night at 9:30"
        XCTAssertNotNil(example.range(of: clock, options: .regularExpression))
        XCTAssertNotNil(example.range(of: cadence, options: [.regularExpression, .caseInsensitive]))
        XCTAssertTrue(Say.backupsDetail.lowercased().contains("a copy of your memory database"))
        XCTAssertTrue(Say.backupsDetail.contains("your chat sessions"))
        let purposes = Say.jobHelp.values.sorted()
        for purpose in purposes {
            XCTAssertNil(purpose.range(of: cadence, options: [.regularExpression, .caseInsensitive]), purpose)
        }
        let copy = purposes + [Say.backupsDetail, Say.laneDrive, Say.laneConversations, Say.laneCheckHelp]
        for line in copy {
            XCTAssertFalse(line.localizedCaseInsensitiveContains("snapshot"), line)
            XCTAssertNil(line.range(of: clock, options: .regularExpression), line)
        }
    }

    #if DEBUG
    func testStalledDriveLaneDoesNotPromiseTheDatabaseRun() async throws {
        let fixture = try ScheduleFixture()
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.driveSignedOut),
                            scheduleRunner: ScheduleRunner { _ in .init(terminationStatus: 0, stdout: fixture.list) })
        await store.schedule.load()
        let lanes = NDBackupsPage(store: store).lanes(store.model)
        let drive = try XCTUnwrap(lanes.first { $0.id == "backup_offsite" })
        XCTAssertNotNil(drive.stalledFrom)
        XCTAssertFalse(drive.events.contains { $0.kind == .next })
        XCTAssertNil(drive.scheduledNextText)
        XCTAssertFalse(drive.accessibility.contains("Next run"))
        let local = try XCTUnwrap(lanes.first { $0.id == "backup_local" })
        XCTAssertTrue(local.events.contains { $0.kind == .next })
        XCTAssertTrue(local.accessibility.contains("Next run"))
        XCTAssertEqual(store.scheduleForLane(.backupDaily)?.time?.wireValue, "16:30")
        XCTAssertEqual(store.scheduleForLane(.jsonlBackup)?.time?.wireValue, "18:45")
    }

    func testRenderScheduleStills() async throws {
        guard let output = ProcessInfo.processInfo.environment["BRAINBAR_SCHEDULE_RENDER_DIR"] else {
            throw XCTSkip("Set BRAINBAR_SCHEDULE_RENDER_DIR for the offscreen stills.")
        }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        print("Schedule render preflight: screenCapture=\(CGPreflightScreenCaptureAccess())")
        let unavailableStore = NDStore(fixture: try renderInputs(), page: .jobs,
                                       scheduleRunner: ScheduleRunner { _ in Self.unavailable })
        await unavailableStore.schedule.load()
        XCTAssertEqual(unavailableStore.schedule.listError, "The independent scheduler is unavailable.")
        XCTAssertTrue(unavailableStore.schedule.rows.isEmpty)
        try BrainBarRenderHarness.renderSchedulePage(unavailableStore, page: .jobs, state: "unavailable", in: directory)
        let fixture = try ScheduleFixture()
        let list = try fixture.list(updating: "wal-checkpoint", patch: ["enabled": false, "next_run": NSNull()])
        let id = "jsonl-backup"
        for stale in [false, true] {
            let gate = ScheduleReplyGate()
            let runner = ScheduleRunner { args in
                if args.contains("list") { return .init(terminationStatus: 0, stdout: list) }
                return gate.hold(.init(terminationStatus: stale ? 1 : 0, stdout: stale ? fixture.stale : fixture.save))
            }
            let store = NDStore(fixture: try renderInputs(), page: .jobs, scheduleRunner: runner)
            await store.schedule.load()
            if !stale {
                try BrainBarRenderHarness.renderSchedulePage(store, page: .jobs, state: "rest", in: directory)
                try BrainBarRenderHarness.renderSchedulePage(store, page: .backups, state: "rest", in: directory)
            }
            store.schedule.editTime(id: id, time: .init(hour: 16, minute: 30))
            if !stale { try BrainBarRenderHarness.renderSchedulePage(store, page: .jobs, state: "edited", in: directory) }
            let save = try XCTUnwrap(store.schedule.save(id: id))
            defer { gate.release.signal() }
            let started = await gate.hasStarted()
            XCTAssertTrue(started)
            if !stale { try BrainBarRenderHarness.renderSchedulePage(store, page: .jobs, state: "saving", in: directory) }
            gate.release.signal()
            await save.value
            try BrainBarRenderHarness.renderSchedulePage(store, page: .jobs, state: stale ? "stale" : "saved", in: directory)
        }
    }

    func testRenderBackupsScheduleErrorStills() async throws {
        guard let output = ProcessInfo.processInfo.environment["BRAINBAR_SCHEDULE_RENDER_DIR"] else {
            throw XCTSkip("Set BRAINBAR_SCHEDULE_RENDER_DIR for the offscreen stills.")
        }
        let fixture = try ScheduleFixture()
        let runner = ScheduleRunner { args in
            if args.contains("list") { return .init(terminationStatus: 0, stdout: fixture.list) }
            return .init(terminationStatus: 1, stdout: fixture.stale)
        }
        let store = NDStore(fixture: try renderInputs(), page: .backups, scheduleRunner: runner)
        await store.schedule.load()
        store.schedule.editTime(id: "jsonl-backup", time: .init(hour: 16, minute: 30))
        await store.schedule.save(id: "jsonl-backup")?.value
        XCTAssertNotNil(store.scheduleForLane(.jsonlBackup)?.error)
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try BrainBarRenderHarness.renderSchedulePage(store, page: .backups, state: "stale", in: directory)
    }

    func testLiveWorktreeCLIResponseDecodes() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_SCHEDULE_LIVE_REPLY"],
              let value = ProcessInfo.processInfo.environment["BRAINBAR_SCHEDULE_LIVE_STATUS"],
              let status = Int32(value) else {
            throw XCTSkip("Set the read-only schedule list capture and its exit status.")
        }
        let output = try String(contentsOfFile: path, encoding: .utf8)
        let runner = ScheduleRunner { _ in .init(terminationStatus: status, stdout: output) }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        XCTAssertEqual(runner.commands, [BrainBarScheduleModel.listArguments])
        if status == 0 {
            XCTAssertEqual(model.rows.count, 10)
            XCTAssertEqual(model.safeguard?.intervalSeconds, 900)
            XCTAssertNil(model.listError)
        } else {
            let reply = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(output.utf8)) as? [String: Any])
            XCTAssertEqual(reply["schema"] as? Int, 2)
            XCTAssertEqual(reply["status"] as? String, "error")
            XCTAssertEqual(model.listError, try XCTUnwrap(reply["reason"] as? String))
            XCTAssertTrue(model.rows.isEmpty)
        }
    }

    private func renderInputs() throws -> NDInputs {
        var inputs = BrainBarDesignFixture.inputs(.calm)
        let now = try XCTUnwrap(BackupLogReader.isoDate("2026-12-05T12:00:00+02:00"))
        let offset = now.timeIntervalSince(inputs.capture.now)
        inputs.capture.now = now
        inputs.capture.timeZone = try XCTUnwrap(TimeZone(identifier: "Asia/Jerusalem"))
        inputs.newestLocalCopyAt = inputs.newestLocalCopyAt?.addingTimeInterval(offset)
        inputs.jobs = inputs.jobs?.map { original in
            var job = original
            job.lastRun = job.lastRun?.addingTimeInterval(offset)
            return job
        }
        if case var .read(lanes) = inputs.backupHistory {
            let logs: [WritableKeyPath<NDBackupLanes, [NDAttempt]?>] = [\.local, \.drive, \.conversations, \.integrity]
            for log in logs {
                lanes[keyPath: log] = lanes[keyPath: log]?.map { attempt in
                    .init(at: attempt.at.addingTimeInterval(offset), ok: attempt.ok, isErrorEvent: attempt.isErrorEvent)
                }
            }
            inputs.backupHistory = .read(lanes)
        }
        return inputs
    }
    #endif

    private func next(_ row: BrainBarScheduleModel.Row) -> String {
        let now = BackupLogReader.isoDate("2026-12-06T23:59:00+02:00") ?? .distantPast
        return NDScheduleText.nextRun(row, now: now, timeZone: TimeZone(identifier: "Asia/Jerusalem") ?? .gmt)
    }
}

private struct ScheduleReplyGate: Sendable {
    let started = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)

    func hasStarted() async -> Bool {
        await Task.detached { waitForStart() }.value
    }

    private func waitForStart() -> Bool { started.wait(timeout: .now() + 5) == .success }

    func hold(_ response: BrainLayerCLIResult) -> BrainLayerCLIResult {
        started.signal()
        _ = release.wait(timeout: .now() + 15)
        return response
    }
}
