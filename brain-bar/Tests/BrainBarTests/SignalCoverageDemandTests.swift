import Foundation
import XCTest
@testable import BrainBar

/// The text counts read every note and both indexes, so they are taken only while something shows them.
@MainActor
final class SignalCoverageDemandTests: XCTestCase {
    private final class Provider: @unchecked Sendable {
        private let lock = NSLock()
        private var calls: [Bool] = []
        /// Runs inside the first count, on its background thread.
        var duringFirst: @Sendable () -> Void = {}
        var duringNext: @Sendable () -> Void = {}
        var textCountsFail = false
        var asked: [Bool] { lock.withLock { calls } }

        func fetch(_ text: Bool) throws -> BrainDatabase.SignalCoverageSnapshot {
            let isFirst = lock.withLock { calls.append(text); return calls.count == 1 }
            if isFirst { duringFirst() }
            else { duringNext() }
            if text, textCountsFail { throw CocoaError(.fileReadUnknown) }
            return text
                ? .init(eligibleChunkCount: 10, vectorIndexedChunkCount: 7, ftsIndexedChunkCount: 10, trigramIndexedChunkCount: 9)
                : .init(eligibleChunkCount: 10, vectorIndexedChunkCount: 7)
        }
    }

    private final class Menu { var needsText = true }
    private final class Clock { var now = Date(timeIntervalSince1970: 1_798_000_000) }

    private func makeCollector(_ provider: Provider, clock: Clock? = nil) -> StatsCollector {
        let hot = DashboardStats(
            chunkCount: 10, enrichedChunkCount: 0, pendingEnrichmentCount: 0, enrichmentPercent: 0,
            enrichmentRatePerMinute: 0, databaseSizeBytes: 1, recentActivityBuckets: [], recentEnrichmentBuckets: [],
            signalEligibleChunkCount: 0, signalCoverageIsAvailable: false)
        return StatsCollector(
            dbPath: FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString)/x.db").path,
            daemonMonitor: DaemonHealthMonitor(targetPID: 0), agentActivityMonitor: .synthetic,
            statsRefreshCoalesceInterval: 0, nowProvider: { clock?.now ?? Date() }, dashboardStatsProvider: { hot },
            signalCoverageProvider: provider.fetch,
            signalCoverageStartDelay: 0)
    }

    private func keywordCoverage(_ collector: StatsCollector) -> Double? {
        BrainBarMenuLiveCapture.capture(
            status: .checking, verdictAwakeAgeS: nil, wakeCatchUpPending: false, driveAuth: nil, backups: .notRead,
            backupsNotice: nil, watcher: nil, watcherAwakeAgeS: nil, observations: nil, stats: collector.stats,
            now: Date(), timeZone: .current).keywordCoverage
    }

    private func refresh(_ collector: StatsCollector, force: Bool = false) async {
        collector.refresh(force: force)
        await collector.waitForFixtureRefresh()
        await collector.waitForFixtureRefresh()  // a count may have asked for the one after it
    }

    func testAtRestTheTextIndexesAreNotCountedAndReadAsNotMeasured() async {
        let provider = Provider(), collector = makeCollector(provider)
        defer { collector.stop() }
        await refresh(collector, force: true)
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [false, false])
        XCTAssertTrue(collector.stats.signalCoverageIsAvailable)
        XCTAssertEqual(collector.stats.vectorCoveragePercent, 70, accuracy: 0.001)
        XCTAssertEqual(collector.vectorCheck.count, 3)
        XCTAssertFalse(collector.stats.textCoverageIsAvailable)
        XCTAssertNil(keywordCoverage(collector), "Not measured: neither 0 nor 1")
        let shown = BrainBarCoveragePresentation(
            indexedCount: collector.stats.ftsIndexedChunkCount, eligibleCount: collector.stats.ftsEligibleChunkCount,
            isAvailable: collector.stats.textCoverageIsAvailable)
        XCTAssertFalse(shown.percentText.contains("%"), shown.percentText)
    }

    func testTheMenuGetsItsCountBeforeTheNextIntervalAndVectorRoundsKeepItsTime() async {
        let provider = Provider(), clock = Clock(), collector = makeCollector(provider, clock: clock)
        defer { collector.stop() }
        await refresh(collector, force: true)
        let menu = Menu()
        collector.menuNeedsTextCoverage = { menu.needsText }
        await refresh(collector)
        XCTAssertEqual(provider.asked, [false, true], "A need must not wait out the 300 s interval")
        XCTAssertEqual(keywordCoverage(collector), 1)
        await refresh(collector)
        XCTAssertEqual(provider.asked, [false, true], "Once counted, the interval holds again")
        menu.needsText = false
        let countedAt = clock.now
        clock.now += 60
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [false, true, false])
        XCTAssertEqual(keywordCoverage(collector), 1)
        XCTAssertEqual(collector.lastTextCoverageMeasuredAt, countedAt)
        XCTAssertEqual(collector.lastSignalCoverageMeasuredAt, clock.now)
    }

    func testATextCountOlderThanAnHourIsNoLongerShown() async {
        let provider = Provider(), clock = Clock(), collector = makeCollector(provider, clock: clock)
        defer { collector.stop() }
        let menu = Menu()
        collector.menuNeedsTextCoverage = { menu.needsText }
        await refresh(collector, force: true)
        menu.needsText = false
        let countedAt = clock.now
        clock.now = countedAt + 3_600
        await refresh(collector, force: true)
        XCTAssertEqual(keywordCoverage(collector), 1)
        XCTAssertEqual(collector.lastTextCoverageMeasuredAt, countedAt)
        clock.now = countedAt + 3_601
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [true, false, false])
        XCTAssertNil(keywordCoverage(collector))
        XCTAssertNil(collector.lastTextCoverageMeasuredAt)
        XCTAssertTrue(collector.stats.signalCoverageIsAvailable)
        XCTAssertEqual(collector.stats.vectorBacklogCount, 3)
    }

    func testTextRecountKeepsTheLastMeasurementUntilFailure() async {
        let provider = Provider(), clock = Clock(), collector = makeCollector(provider, clock: clock)
        defer { collector.stop() }
        collector.menuNeedsTextCoverage = { true }
        await refresh(collector, force: true)
        XCTAssertEqual(keywordCoverage(collector), 1)
        let countedAt = clock.now
        clock.now += 60
        provider.duringNext = {
            DispatchQueue.main.sync {
                MainActor.assumeIsolated {
                    XCTAssertTrue(collector.stats.textCoverageIsAvailable)
                    XCTAssertEqual(collector.lastTextCoverageMeasuredAt, countedAt)
                }
            }
        }
        provider.textCountsFail = true
        await refresh(collector, force: true)
        XCTAssertFalse(collector.stats.textCoverageIsAvailable)
        XCTAssertNil(collector.lastTextCoverageMeasuredAt)
        XCTAssertNil(keywordCoverage(collector))
        XCTAssertEqual(collector.stats.vectorBacklogCount, 3)
        provider.duringNext = {}
        provider.textCountsFail = false
        await refresh(collector, force: true)
        XCTAssertEqual(keywordCoverage(collector), 1)
        XCTAssertEqual(collector.lastTextCoverageMeasuredAt, clock.now)
    }

    func testReplacementInvalidatesTheOldTextCountBeforeTheNextResult() async throws {
        let provider = Provider(), collector = makeCollector(provider)
        let file = URL(fileURLWithPath: collector.databasePathForObservability)
        let directory = file.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { collector.stop(); try? FileManager.default.removeItem(at: directory) }
        try Data("first".utf8).write(to: file)
        collector.setShowsTextCoverage(true)
        await refresh(collector, force: true)
        XCTAssertTrue(collector.stats.textCoverageIsAvailable)
        try Data("second".utf8).write(to: file, options: .atomic)
        provider.duringNext = {
            DispatchQueue.main.sync {
                MainActor.assumeIsolated {
                    XCTAssertFalse(collector.stats.textCoverageIsAvailable)
                    XCTAssertNil(collector.lastTextCoverageMeasuredAt)
                }
            }
        }
        await refresh(collector)
        XCTAssertEqual(provider.asked, [true, true])
        XCTAssertTrue(collector.stats.textCoverageIsAvailable)
    }

    func testClosingDetailsCancelsOnlyWhenTheMenuDoesNotNeedTheRound() async {
        for menuNeedsText in [false, true] {
            let provider = Provider(), collector = makeCollector(provider)
            defer { collector.stop() }
            collector.menuNeedsTextCoverage = { menuNeedsText }
            collector.setShowsTextCoverage(true)
            provider.duringFirst = {
                DispatchQueue.main.sync { MainActor.assumeIsolated { collector.setShowsTextCoverage(false) } }
                XCTAssertEqual(Task.isCancelled, !menuNeedsText)
            }
            await refresh(collector, force: true)
            XCTAssertEqual(collector.stats.textCoverageIsAvailable, menuNeedsText)
            XCTAssertFalse(collector.isSignalCoverageRefreshing)
            collector.setShowsTextCoverage(true)
            await collector.waitForFixtureRefresh()
            XCTAssertTrue(collector.stats.textCoverageIsAvailable)
            XCTAssertEqual(provider.asked, menuNeedsText ? [true] : [true, true])
        }
    }

    func testStopDuringTextCountCancelsAndDiscardsTheResult() async {
        let provider = Provider(), collector = makeCollector(provider)
        collector.menuNeedsTextCoverage = { true }
        provider.duringFirst = {
            DispatchQueue.main.sync {
                MainActor.assumeIsolated {
                    XCTAssertFalse(collector.stats.textCoverageIsAvailable)
                    collector.stop()
                }
            }
            XCTAssertTrue(Task.isCancelled)
        }
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [true])
        XCTAssertFalse(collector.stats.textCoverageIsAvailable)
        XCTAssertNil(collector.lastSignalCoverageMeasuredAt)
    }

    func testOpeningTheClassicDetailsDuringACountCountsTheTextIndexesNext() async {
        let provider = Provider(), collector = makeCollector(provider)
        defer { collector.stop() }
        provider.duringFirst = { DispatchQueue.main.sync { MainActor.assumeIsolated { collector.setShowsTextCoverage(true) } } }
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [false, true])
        XCTAssertTrue(collector.stats.textCoverageIsAvailable)
        XCTAssertEqual(collector.stats.trigramBacklogCount, 1)
        collector.setShowsTextCoverage(false)
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [false, true, false])
    }

    /// The stalled row can stand for hours, and its check can come and go. Before, every round took the text counts:
    /// one every 300 s, 25 of them in these two hours.
    func testTheTextCountsNeverRunMoreOftenThanTheRoundsDo() async {
        for comesAndGoes in [false, true] {
            let provider = Provider(), clock = Clock(), collector = makeCollector(provider, clock: clock)
            defer { collector.stop() }
            let menu = Menu()
            collector.menuNeedsTextCoverage = { menu.needsText }
            for _ in 0...240 {
                await refresh(collector)
                if comesAndGoes { menu.needsText.toggle() }
                clock.now += 30
            }
            let counts = provider.asked.filter { $0 }.count
            XCTAssertLessThanOrEqual(counts, 25)
            XCTAssertGreaterThan(counts, 5)
            if !comesAndGoes { XCTAssertEqual(provider.asked, Array(repeating: true, count: 25)) }
        }
    }

    func testOpeningTheDetailsAgainAndAgainDoesNotRepeatACountThatFails() async {
        let provider = Provider(), clock = Clock(), collector = makeCollector(provider, clock: clock)
        defer { collector.stop() }
        provider.textCountsFail = true
        await refresh(collector, force: true)
        for _ in 0..<5 {
            collector.setShowsTextCoverage(true)
            await collector.waitForFixtureRefresh()
            collector.setShowsTextCoverage(false)
        }
        XCTAssertEqual(provider.asked, [false, true])
        XCTAssertNotNil(collector.lastSignalCoverageError)
    }

    /// Whenever a full keyword count would put the exact-words sentence in the menu, the app asks for that count.
    func testTheExactWordsSentenceNeverMissesItsCount() throws {
        var shown = 0
        for row in try BrainBarMenuPresentationTests.loadCases() {
            var capture = try BrainBarMenuCases.capture(row["inputs"] as! [String: Any])
            capture.keywordCoverage = 1
            let says = BrainBarMenuPresenter.present(capture).rows.contains {
                $0.strings.contains { $0.contains("Agents can still find every memory by exact words.") }
            }
            capture.keywordCoverage = nil
            if says {
                shown += 1
                XCTAssertTrue(BrainBarMenuPresenter.needsKeywordCoverage(capture), "\(row["id"] ?? "?")")
            }
        }
        XCTAssertGreaterThan(shown, 0)
    }
}
