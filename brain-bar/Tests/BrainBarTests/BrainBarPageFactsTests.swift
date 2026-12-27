import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// `NDPageFacts` against real layouts: equal facts must mean equal heights, and every fact must count.
@MainActor
final class BrainBarPageFactsTests: XCTestCase {
    private typealias Fixture = BrainBarDesignFixture
    private var layouts: [NDPage] = []

    override func tearDown() async throws { await MainActor.run { NDPageHeightProbe.measured = nil } }

    private func count() { NDPageHeightProbe.measured = { [weak self] page in self?.layouts.append(page) } }

    private func measure(_ heights: NDPageHeights, _ store: NDStore, _ facts: [NDPageFacts]? = nil) -> [NDPage] {
        layouts = []
        autoreleasepool { _ = heights.contents(store, facts: facts ?? NDPageHeights.facts(store, pages: NDPage.allCases)) }
        return layouts
    }

    private static let long = String(repeating: "This backup needs more room than this disk has left right now. ", count: 5)
    private static let waiting = BrainBarJobAlerts.observabilityPrefix
        + "backup waiting behind the heavy-work gate since 2026-11-15T03:00:00Z: "

    private func waitingOn(_ cause: String) -> BrainBarBackupWaiting? { BrainBarBackupWaiting(Self.waiting + cause) }

    private func fault(_ text: String, job: BrainLayerLaunchdJob = .maintenanceNightly) -> NDExtra {
        NDExtra(id: "test.fault", level: .fault, text: text, thing: .upkeep, jobs: [job])
    }

    /// Every kind of input the pages read, changed on top of a fixture: those that move a height and those that must not.
    private func variants() -> [(String, (inout NDInputs) -> Void)] {
        [
            ("as it is", { _ in }),
            ("later traffic", { $0 = Fixture.ticked($0, step: 7) }),
            ("another count", { $0.memories = 1; $0.searchable = 0.5; $0.savesWaiting = 9; $0.localCopiesKept = 1 }),
            ("no jobs read", { $0.jobs = nil }),
            ("fewer jobs", { $0.jobs = $0.jobs.map { Array($0.prefix(4)) } }),
            ("older runs", { i in i.jobs = i.jobs?.map { j in var j = j; j.lastRun = j.lastRun?.addingTimeInterval(-90_000); return j } }),
            ("history unread", { $0.backupHistory = .unread }),
            ("one log unread", { i in
                if case var .read(lanes) = i.backupHistory { lanes.conversations = nil; i.backupHistory = .read(lanes) }
            }),
            ("reconnecting", { $0.driveReconnecting = true }),
            ("backup waits", { [self] in $0.backupWaiting = waitingOn("another reason") }),
            ("backup waits, long", { [self] in $0.backupWaiting = waitingOn(Self.long) }),
            ("upload further", { i in i.backupProgress?.confirmed = 93 }),
            ("upload undated", { i in i.backupProgress?.startedAt = nil; i.backupProgress?.lastGoodAt = nil }),
            ("no copy to reveal", { $0.canRevealLocalCopy.toggle(); $0.newestLocalCopyAt = nil }),
            ("short fault", { [self] in $0.extras = [fault("A job stopped.")] }),
            ("long fault", { [self] in $0.extras = [fault(Self.long)] }),
        ]
    }

    /// Two moments with the same facts have the same height, on every page: over all fixtures, all variants, without and
    /// with the schedule's rows, its error and its legacy list. This is what makes it safe not to measure.
    func testEqualFactsMeanEqualHeights() async throws {
        var heights: [(facts: NDPageFacts, height: CGFloat, name: String)] = []
        var compared = 0
        func check(_ store: NDStore, _ name: String) {
            for facts in NDPageHeights.facts(store, pages: NDPage.allCases) {
                let height = autoreleasepool { NDPageHeight.content(store, page: facts.page) }
                if let same = heights.first(where: { $0.facts == facts }) {
                    compared += 1
                    XCTAssertEqual(height, same.height, "\(facts.page): \(name) has the facts of \(same.name)")
                } else {
                    heights.append((facts, height, name))
                }
            }
        }
        let schedules = try await stores()
        for fixture in Fixture.Name.allCases {
            for (variant, change) in variants() {
                var inputs = Fixture.inputs(fixture)
                change(&inputs)
                check(NDStore(fixture: inputs), "\(fixture.rawValue), \(variant)")
            }
            for (name, store) in schedules {
                store.setInputsForTesting(Fixture.inputs(fixture))
                check(store, "\(fixture.rawValue), schedule \(name)")
            }
        }
        print("page-height facts: \(heights.count) different, \(compared) compared with an equal one, "
            + "\(Set(heights.map(\.height)).count) heights")
        XCTAssertGreaterThan(compared, 300)
        XCTAssertGreaterThan(Set(heights.map(\.height)).count, 20)
    }

    /// Stores whose schedule is in each state its rows can show.
    private func stores() async throws -> [(String, NDStore)] {
        let fixture = try ScheduleFixture()
        func store(_ status: Int32, _ list: String) async -> NDStore {
            let store = NDStore(fixture: Fixture.inputs(.calm), scheduleRunner: ScheduleRunner { args in
                if args.contains("set") { return .init(terminationStatus: 1, stdout: fixture.stale) }
                return .init(terminationStatus: status, stdout: list)
            })
            await store.schedule.load()
            return store
        }
        let rows = await store(0, fixture.list)
        let later = await store(0, try fixture.list(updating: "backup-daily", patch: ["next_run": "2026-11-17T16:30:00+02:00"]))
        let readOnly = await store(0, try fixture.list(updating: "backup-daily", patch: ["editable": false, "reason": Self.long]))
        let delayed = await store(0, try fixture.list(updating: "backup-daily", patch: ["execution_state": "delayed"]))
        let error = await store(1, #"{"schema":2,"status":"error","code":"unavailable","reason":"\#(Self.long)"}"#)
        let edited = await store(0, fixture.list)
        edited.schedule.editTime(id: "jsonl-backup", time: .init(hour: 16, minute: 30))
        let refused = await store(0, fixture.list)
        refused.schedule.editTime(id: "jsonl-backup", time: .init(hour: 16, minute: 30))
        await refused.schedule.save(id: "jsonl-backup")?.value
        // An older CLI answers with its one daily job.
        let legacy = await store(0, #"{"schema":1,"jobs":[{"id":"backup-daily","enabled":true,"time":"14:00","next_run":null,"reason":""}]}"#)
        XCTAssertNotNil(legacy.schedule.legacy)
        let named = [("legacy", legacy), ("rows", rows), ("later run", later), ("read only", readOnly), ("delayed", delayed), ("error", error),
                     ("edited", edited), ("refused", refused)]
        XCTAssertFalse(rows.schedule.rows.isEmpty)
        XCTAssertEqual(readOnly.schedule.row(id: .backupDaily)?.showsControls, false)
        XCTAssertNotNil(error.schedule.listError)
        XCTAssertNotNil(refused.schedule.row(id: .jsonlBackup)?.error)
        return named
    }

    /// Each fact, changed alone, is measured once, and not again. The count below fails when a fact is added without a row.
    func testEachFactChangedAloneIsMeasuredOnce() throws {
        let store = NDStore(fixture: Fixture.inputs(.calm))
        let heights = NDPageHeights()
        count()
        XCTAssertEqual(measure(heights, store), NDPage.allCases)
        XCTAssertEqual(measure(heights, store), [], "nothing changed")
        var facts = try XCTUnwrap(NDPageHeights.facts(store, pages: [.jobs]).first)
        let legacy = try JSONDecoder().decode([BrainBarLegacySchedule].self,
                                              from: Data(#"[{"id":"a","enabled":false,"reason":""}]"#.utf8))
        let item = NDR1.Item(id: "a", severity: .red, title: "A", detail: nil, action: nil, strip: nil, concerns: [])
        let inputs = store.inputs
        let changes: [(String, (inout NDPageFacts) -> Void)] = [
            ("machine", { $0.machine.scale += 1 }), ("machine", { $0.machine.textSize += 2 }),
            ("machine", { $0.machine.locale = Locale(identifier: "he_IL@hours=h12") }),
            ("headline", { $0.headline = "Another headline" }), ("headlineMark", { $0.headlineMark.toggle() }),
            ("headlineDetail", { $0.headlineDetail = "Another detail" }), ("problemRows", { $0.problemRows += 1 }),
            ("backupWaiting", { $0.backupWaiting = "Backup waiting" }),
            ("upload", { $0.upload = .init(started: true, lastGood: false) }), ("upload", { $0.upload?.lastGood = true }),
            ("unreadRecord", { $0.unreadRecord.toggle() }), ("lanes", { $0.lanes.removeLast() }),
            ("safeguardInterval", { $0.safeguardInterval = 900 }),
            ("fault", { $0.fault = NDPageFacts.Fault(item, inputs) }),
            ("fault", { $0.fault?.title = "B" }), ("fault", { $0.fault?.detail = "C" }), ("fault", { $0.fault?.action = "D" }),
            ("fault", { $0.fault?.waiting = true }), ("scheduleError", { $0.scheduleError = "E" }),
            ("legacySchedules", { $0.legacySchedules = legacy }),
        ]
        for (name, change) in changes {
            change(&facts)
            XCTAssertEqual(measure(heights, store, [facts]), [.jobs], name)
            XCTAssertEqual(measure(heights, store, [facts]), [], name)
        }
        let named = Set(changes.map(\.0)).union(["page", "schedules"]) // these two: the pages here, the rows below
        XCTAssertEqual(named, Set(Mirror(reflecting: facts).children.compactMap(\.label)))
    }

    /// The same through the store: what really changes reaches the facts, and only the page it is on is measured.
    func testARealChangeMeasuresOnlyThePagesItIsOn() async throws {
        let store = NDStore(fixture: Fixture.inputs(.calm))
        let heights = NDPageHeights()
        count()
        _ = measure(heights, store)
        func expect(_ pages: [NDPage], _ name: String, _ change: (inout NDInputs) -> Void) {
            var inputs = Fixture.inputs(.calm)
            change(&inputs)
            store.setInputsForTesting(inputs)
            XCTAssertEqual(measure(heights, store), pages, name)
            store.setInputsForTesting(Fixture.inputs(.calm))
            XCTAssertEqual(measure(heights, store), pages, "\(name), and back")
        }
        expect([], "words, counts and waves") { $0 = Fixture.ticked($0, step: 3); $0.memories = 4 }
        expect([.jobs], "a lane less") { $0.jobs?.removeLast() }
        expect([.backups], "a log that cannot be read") { $0.backupHistory = .unread }
        expect([.overview, .backups], "a waiting backup") { [self] in $0.backupWaiting = waitingOn("another reason") }
        expect([.overview, .jobs], "a failing night") { $0 = Fixture.inputs(.nightlyFailing) }
        expect([.overview, .backups], "Drive signed out") { $0 = Fixture.inputs(.driveSignedOut) }
        expect([.backups], "an upload starts") { $0.backupProgress = Fixture.inputs(.uploadProgress).backupProgress }

        // The schedule's rows, on both pages that show them; an edit on the page that has that row.
        let fixture = try ScheduleFixture()
        let scheduled = NDStore(fixture: Fixture.inputs(.calm),
                                scheduleRunner: ScheduleRunner { _ in .init(terminationStatus: 0, stdout: fixture.list) })
        let kept = NDPageHeights()
        _ = measure(kept, scheduled)
        await scheduled.schedule.load()
        XCTAssertEqual(measure(kept, scheduled), [.backups, .jobs], "the schedule's rows arrive")
        await scheduled.schedule.load(now: .distantFuture)
        XCTAssertEqual(measure(kept, scheduled), [], "the same rows, read again")
        scheduled.schedule.editTime(id: "maintenance-weekly", time: .init(hour: 5, minute: 0))
        XCTAssertEqual(measure(kept, scheduled), [.jobs])
    }

    func testTheUnreadRecordFactIsTheLegendsOwn() {
        for name in Fixture.Name.allCases {
            for (variant, change) in variants() {
                var inputs = Fixture.inputs(name)
                change(&inputs)
                let store = NDStore(fixture: inputs)
                let legend = NDBackupsPage.legend(NDBackupsPage(store: store).lanes(store.model))
                XCTAssertEqual(NDBackupsPage.hasUnreadRecord(inputs.backupHistory),
                               legend.contains(BrainBarMenuPresenter.SurfaceSay.unreadRecord), "\(name.rawValue), \(variant)")
            }
        }
    }

    /// Light and dark are not facts: they lay out the same.
    func testLightAndDarkHaveOneHeight() {
        let app = NSApplication.shared
        let appearance = app.appearance
        defer { app.appearance = appearance }
        for name in Fixture.Name.allCases {
            let store = NDStore(fixture: Fixture.inputs(name))
            for page in NDPage.allCases {
                app.appearance = NSAppearance(named: .aqua)
                let light = autoreleasepool { NDPageHeight.content(store, page: page) }
                app.appearance = NSAppearance(named: .darkAqua)
                XCTAssertEqual(NDPageHeight.content(store, page: page), light, "\(name.rawValue) \(page)")
            }
        }
    }
}
