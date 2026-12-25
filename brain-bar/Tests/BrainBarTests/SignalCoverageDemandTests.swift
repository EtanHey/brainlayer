import Foundation
import XCTest
@testable import BrainBar

/// The two text-index counts read their indexes whole, so they are counted only while something shows them.
@MainActor
final class SignalCoverageDemandTests: XCTestCase {
    private final class Provider: @unchecked Sendable {
        private let lock = NSLock()
        private var calls: [Bool] = []
        /// Runs inside the first count, on its background thread.
        var duringFirst: @Sendable () -> Void = {}
        var asked: [Bool] { lock.withLock { calls } }

        func fetch(_ text: Bool) -> BrainDatabase.SignalCoverageSnapshot {
            let isFirst = lock.withLock { calls.append(text); return calls.count == 1 }
            if isFirst { duringFirst() }
            return text
                ? .init(eligibleChunkCount: 10, vectorIndexedChunkCount: 7, ftsIndexedChunkCount: 10, trigramIndexedChunkCount: 9)
                : .init(eligibleChunkCount: 10, vectorIndexedChunkCount: 7)
        }
    }

    private final class Menu { var needsText = true }

    private func makeCollector(_ provider: Provider) -> StatsCollector {
        let hot = DashboardStats(
            chunkCount: 10, enrichedChunkCount: 0, pendingEnrichmentCount: 0, enrichmentPercent: 0,
            enrichmentRatePerMinute: 0, databaseSizeBytes: 1, recentActivityBuckets: [], recentEnrichmentBuckets: [],
            signalEligibleChunkCount: 0, signalCoverageIsAvailable: false)
        return StatsCollector(
            dbPath: FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString)/x.db").path,
            daemonMonitor: DaemonHealthMonitor(targetPID: 0), agentActivityMonitor: .synthetic,
            statsRefreshCoalesceInterval: 0, dashboardStatsProvider: { hot }, signalCoverageProvider: provider.fetch,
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

    func testTheMenuGetsItsCountBeforeTheNextIntervalAndLosesItAfter() async {
        let provider = Provider(), collector = makeCollector(provider)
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
        await refresh(collector, force: true)
        XCTAssertEqual(provider.asked, [false, true, false])
        XCTAssertNil(keywordCoverage(collector), "An old count must not pass for a current one")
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
