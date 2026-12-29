import Foundation
import XCTest
@testable import BrainBar

final class BrainBarOnePagePresentationTests: XCTestCase {
    func testActiveQueueDirectionsContainNoRetiredStatus() {
        for status in [DashboardQueueStatus.growing, .draining, .stable, .backlogged, .unavailable, .empty] {
            let presentation = BrainBarQueueDirectionPresentation.derive(status)
            XCTAssertEqual(presentation.label, "Queue \(status.label)")
            XCTAssertFalse(presentation.label.localizedCaseInsensitiveContains("enrich"))
        }
    }

    @MainActor
    func testRenderFixtureRetainsHistoricalMetadataCount() {
        let collector = BrainBarDashboardFixture.makeCollector(stats: BrainBarDashboardFixture.growingQueueStats)
        let flow = DashboardFlowSummary.derive(
            daemon: collector.daemon,
            stats: collector.stats,
            now: BrainBarDashboardFixture.fetchedAt
        )
        XCTAssertEqual(flow.queue.status, .growing)
        XCTAssertEqual(flow.queue.storeDepth, collector.stats.pendingStoreQueueDepth)
    }

    @MainActor
    func testHealthyPresentationNamesIndexedChunksAndSeparatesAgentWrites() throws {
        let now = BrainBarOnePageTestFixture.now
        let result = try BrainBarOnePageTestFixture.healthyResult()
        let presentation = try makePresentation(result: result, now: now)

        XCTAssertEqual(presentation.status.headline, "All good")
        XCTAssertNil(presentation.status.reason)
        XCTAssertEqual(presentation.status.tone, .green)
        XCTAssertEqual(presentation.backupLines.map(\.tone), [.green, .green])
        XCTAssertTrue(presentation.backupLines[0].text.hasPrefix("Database · Drive · last good today"))
        XCTAssertTrue(presentation.backupLines[1].text.hasPrefix("Transcripts · Drive · last good today"))
        XCTAssertFalse(presentation.backupLines.map(\.text).joined().contains("iCloud"))
        XCTAssertEqual(presentation.totalIndexedChunks, 797_727)
        XCTAssertEqual(presentation.indexedToday, 7)
        XCTAssertNil(presentation.indexedTodayUnavailableText)
        XCTAssertEqual(presentation.agentWritesText, "brain_store calls by agents, last 24 h")
    }

    @MainActor
    func testStaleObservabilityNeverReportsZeroTodayOrCurrentAgentWrites() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.staleResult(),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertNil(presentation.indexedToday)
        XCTAssertEqual(
            presentation.indexedTodayUnavailableText,
            "not measured yet today"
        )
        // #965: agent writes are a live DB count, so a stale observability document does not
        // make them stale.
        XCTAssertEqual(presentation.agentWritesCount, 175)
        XCTAssertEqual(presentation.agentWritesText, "brain_store calls by agents, last 24 h")
    }

    @MainActor
    func testSameDayObservabilityPastCadenceIsUnavailable() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.staleSameDayResult(),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertEqual(presentation.indexedToday, 99)
        XCTAssertEqual(
            presentation.indexedTodayUnavailableText,
            "as of 14:45 (stale)"
        )
        XCTAssertEqual(presentation.agentWritesCount, 175, "#965: live from the DB, not the stale document")
        XCTAssertEqual(presentation.agentWritesText, "brain_store calls by agents, last 24 h")
        XCTAssertEqual(presentation.agentWritesDetailText(locale: Locale(identifier: "en_US")), "175")
    }

    @MainActor
    func testStaleUnmeasuredDocumentShowsNoInventedCounts() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.staleUnmeasuredResult(),
            now: BrainBarOnePageTestFixture.now
        )
        XCTAssertNil(presentation.indexedToday)
        XCTAssertEqual(presentation.indexedTodayUnavailableText, "not measured yet today")
        // #965: agent writes come from the DB, not this unmeasured document.
        XCTAssertEqual(presentation.agentWritesCount, 175)
        XCTAssertEqual(presentation.agentWritesText, "brain_store calls by agents, last 24 h")
    }

    @MainActor
    func testFailedStoresReadPreservesDeadlineAndHandlesEmptyReason() throws {
        for reason in ["database query deadline exceeded (20s budget)", "  "] {
            let presentation = try makePresentation(
                result: BrainBarOnePageTestFixture.unmeasuredResult(reason: reason),
                now: BrainBarOnePageTestFixture.now)
            XCTAssertNil(presentation.indexedToday)
            XCTAssertEqual(presentation.indexedTodayUnavailableText,
                reason == "  " ? "Indexed today unavailable: stores measurement unavailable"
                    : "Indexed today could not be read: \(reason)")
        }
    }

    @MainActor
    func testGeneratedAtTrustMatrixNeverRendersUntrustworthyValues() throws {
        let now = Date(timeIntervalSince1970: 1_789_419_780) // 2026-09-15 00:03:00 Asia/Jerusalem
        let missing = try BrainBarOnePageTestFixture.invalidGeneratedAtResult(.missing)
        let null = try BrainBarOnePageTestFixture.invalidGeneratedAtResult(.null)
        let unparseable = try BrainBarOnePageTestFixture.invalidGeneratedAtResult(.unparseable)
        let cases: [(
            name: String,
            result: ObservabilityReadResult,
            reachabilityNote: String,
            indexedReason: String,
            agentWritesText: String
        )] = [
            (
                "stale",
                try BrainBarOnePageTestFixture.result(generatedAt: now.addingTimeInterval(-901)),
                "A decoded document can exceed the two-cadence age bound.",
                "not measured yet today",
                "brain_store calls by agents, last 24 h"
            ),
            (
                "future-dated",
                try BrainBarOnePageTestFixture.result(generatedAt: now.addingTimeInterval(300)),
                "Clock skew can decode to a generated_at later than now.",
                "observability generated_at is in the future",
                "brain_store calls by agents, last 24 h"
            ),
            (
                "missing",
                missing.result,
                "The non-optional Date cannot be constructed; ObservabilityReader returns unreadable.",
                missing.reason,
                "brain_store calls by agents, last 24 h"
            ),
            (
                "null",
                null.result,
                "The non-optional Date cannot decode null; ObservabilityReader returns unreadable.",
                null.reason,
                "brain_store calls by agents, last 24 h"
            ),
            (
                "unparseable",
                unparseable.result,
                "The custom ISO-8601 decoder rejects invalid text before a document exists.",
                unparseable.reason,
                "brain_store calls by agents, last 24 h"
            ),
            (
                "epoch-sentinel",
                try BrainBarOnePageTestFixture.result(generatedAt: Date(timeIntervalSince1970: 0)),
                "A syntactically valid epoch sentinel can decode but is not trustworthy evidence.",
                "observability generated_at is zero or epoch sentinel",
                "brain_store calls by agents, last 24 h"
            ),
            (
                "pre-midnight-today-scope",
                try BrainBarOnePageTestFixture.result(generatedAt: now.addingTimeInterval(-300)),
                "Fresh evidence from 23:58 is outside the 00:03 today window but valid for rolling 24 h.",
                "not measured yet today",
                "brain_store calls by agents, last 24 h"
            ),
        ]

        for item in cases {
            let context = "\(item.name): \(item.reachabilityNote)"
            let presentation = try makePresentation(result: item.result, now: now)
            XCTAssertNil(presentation.indexedToday, context)
            XCTAssertEqual(
                presentation.indexedTodayUnavailableText,
                ["stale", "pre-midnight-today-scope"].contains(item.name)
                    ? item.indexedReason : "Indexed today unavailable: \(item.indexedReason)",
                context
            )
            XCTAssertEqual(presentation.agentWritesText, item.agentWritesText, context)
            // #965: agent writes are live from the DB, so no observability state changes them.
            XCTAssertEqual(presentation.agentWritesCount, 175, context)
        }
    }

    @MainActor
    func testUnmeasuredAgentActivityRaisesTopStripAlert() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.healthyResult(),
            now: BrainBarOnePageTestFixture.now,
            agentActivity: .unavailable("ps capture failed")
        )

        XCTAssertEqual(presentation.status.headline, "1 thing needs you")
        XCTAssertEqual(presentation.status.reason, "Agent activity could not be measured.")
        XCTAssertEqual(presentation.status.tone, .amber)
        XCTAssertEqual(presentation.attentionItems, ["Agent activity could not be measured."])
    }

    @MainActor
    func testBackupFailureOutranksUnmeasuredAgentActivityInTopStrip() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.unverifiedResult(),
            now: BrainBarOnePageTestFixture.now,
            agentActivity: .unavailable("ps capture failed")
        )

        XCTAssertEqual(presentation.status.headline, "2 things need you")
        XCTAssertTrue(presentation.status.reason?.hasPrefix("Last transcript upload (NOT verified):") == true)
        XCTAssertEqual(presentation.status.tone, .amber)
        XCTAssertEqual(presentation.attentionItems.count, 2)
    }

    @MainActor
    func testBackupFailureOutranksSnapshotStatesInTopStrip() throws {
        let cases: [(SnapshotFreshnessState, String)] = [
            (.loading, "1 thing needs you"),
            (.stale(ageSeconds: 61), "2 things need you"),
            (.error(message: "Fixture fetch failed", lastSuccessAgeSeconds: 15), "2 things need you"),
        ]

        for (snapshotFreshness, expectedHeadline) in cases {
            let presentation = try makePresentation(
                result: BrainBarOnePageTestFixture.unverifiedResult(),
                now: BrainBarOnePageTestFixture.now,
                snapshotFreshness: snapshotFreshness
            )

            XCTAssertEqual(presentation.status.headline, expectedHeadline)
            XCTAssertTrue(
                presentation.status.reason?.hasPrefix("Last transcript upload (NOT verified):") == true,
                "Backup reason must outrank \(snapshotFreshness)."
            )
            XCTAssertEqual(presentation.status.tone, .amber)
            XCTAssertEqual(presentation.attentionItems.count, expectedHeadline == "1 thing needs you" ? 1 : 2)
        }
    }

    @MainActor
    func testLoadingSnapshotDoesNotPromoteStatsDerivedHeroUnknowns() throws {
        let collector = StatsCollector(
            dbPath: "/dev/null",
            daemonMonitor: DaemonHealthMonitor(targetPID: getpid()),
            agentActivityMonitor: .synthetic
        )
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.healthyResult(),
            now: BrainBarOnePageTestFixture.now,
            agentActivity: .unavailable("not sampled yet"),
            snapshotFreshness: .loading,
            collector: collector
        )

        XCTAssertEqual(presentation.status.headline, "Checking…")
        XCTAssertNil(presentation.status.reason)
        XCTAssertEqual(presentation.status.tone, .neutral)
    }

    @MainActor
    func testBackupFailureIsStructurallyFirstAcrossEveryOperatorState() throws {
        for operatorState in BrainBarDashboardFixture.OperatorState.allCases {
            let collector = BrainBarDashboardFixture.makeCollector(operatorState)
            let presentation = try makePresentation(
                result: BrainBarOnePageTestFixture.unverifiedResult(),
                now: BrainBarOnePageTestFixture.now,
                snapshotFreshness: collector.snapshotFreshnessState,
                collector: collector
            )

            XCTAssertTrue(
                presentation.status.reason?.hasPrefix("Last transcript upload (NOT verified):") == true,
                "Backup failure must remain first for \(operatorState)."
            )
            XCTAssertEqual(presentation.status.tone, .amber)
        }
    }

    @MainActor
    func testNewTodayCountsHourlyBucketsSinceLocalMidnight() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.todayBoundaryResult(),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertEqual(presentation.indexedToday, 7)
    }

    @MainActor
    func testMissingHourlyBucketsDoesNotSubstituteRollingWindowOrCollectorCount() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.missingHourlyBucketsResult(),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertNil(presentation.indexedToday)
    }

    @MainActor
    func testIndexedTodayOverflowIsUnavailableInsteadOfTrapping() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.overflowingTodayResult(),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertNil(presentation.indexedToday)
        XCTAssertEqual(
            presentation.indexedTodayUnavailableText,
            "Indexed today unavailable: hourly observability count overflow"
        )
    }

    @MainActor
    func testUnverifiedBackupTimestampIsNotCalledLastGood() throws {
        let presentation = try makePresentation(
            result: BrainBarOnePageTestFixture.unverifiedResult(),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertEqual(presentation.backupLines.map(\.tone), [.red, .red])
        XCTAssertTrue(presentation.backupLines.allSatisfy { $0.text.hasSuffix("no verified copy") })
        XCTAssertFalse(presentation.backupLines.map(\.text).joined().contains("last good"))
    }

    @MainActor
    func testLoadingObservabilityIsNeutralInsteadOfAThingNeedingAttention() throws {
        let presentation = try makePresentation(
            result: .unreadable("Loading observability data."),
            now: BrainBarOnePageTestFixture.now
        )

        XCTAssertEqual(presentation.status.headline, "Checking…")
        XCTAssertNil(presentation.status.reason)
        XCTAssertEqual(presentation.status.tone, .neutral)
    }

    @MainActor
    func testCalendarFailuresPreventAllGoodUsingJobsVerdict() throws {
        for group in BrainLayerLaunchdJobGroup.allCases {
            var observations = Dictionary(uniqueKeysWithValues: BrainLayerLaunchdJob.allCases.map {
                ($0, BrainLayerLaunchdJobObservation(loadState: $0 == .watch ? .running : .loaded, runs: 1,
                    lastExitCode: 0, lastRunAt: BrainBarOnePageTestFixture.now,
                    nextRunAt: nil, isContinuous: false, ownership: .supervisor))
            })
            let failedJob = try XCTUnwrap(group.jobs.last)
            observations[failedJob] = .init(loadState: .loaded, runs: 1, lastExitCode: 1,
                lastRunAt: BrainBarOnePageTestFixture.now, nextRunAt: nil,
                isContinuous: false, ownership: .supervisor)
            let jobsVerdict = group.status(settings: [:], observations: observations, formatDate: { _ in "today" })
            XCTAssertEqual(jobsVerdict.health, .unhealthy)
            let url = brainBarTestTemporaryDirectory().appendingPathComponent("jobs-\(UUID().uuidString).env")
            defer { try? FileManager.default.removeItem(at: url) }
            let store = BrainLayerConfigStore(configURL: url)
            try store.save(.defaultConfig)
            let now = BrainBarOnePageTestFixture.now
            let model = BrainBarSettingsViewModel(workspace: BrainBarRecordingWorkspace(), store: store,
                launchdStatusProvider: StaticBrainLayerLaunchdStatusProvider(states: [:]),
                embeddingResidencyProbe: StaticBrainBarEmbeddingResidencyProbe(state: .unmeasurable),
                initialLaunchdObservations: observations, refreshStatusOnLoad: false, now: { now },
                initialWatcherHealth: .readable(.init(updatedAt: now, pollCount: 50)))
            let snapshot = model.publishedStatus
            let presentation = try makePresentation(result: BrainBarOnePageTestFixture.healthyResult(),
                now: now, statusVerdict: snapshot.verdict)
            let reason = try XCTUnwrap(model.groupStatus(group).attentionReason)
            // Every failed calendar step is visible, without a dot from per-step legacy history.
            XCTAssertNotEqual(presentation.status.headline, "All good")
            XCTAssertEqual(presentation.status.headline, "Status notice")
            XCTAssertTrue(presentation.status.reason?.contains(reason) == true)
            XCTAssertEqual(presentation.attentionItems, [])
            XCTAssertEqual(presentation.status.tone, .neutral)
            XCTAssertTrue(snapshot.verdict.notices.contains(reason), "\(snapshot.verdict.notices)")
            XCTAssertEqual(model.groupStatus(group).health, .notice)
        }
    }

    @MainActor
    func testCalendarFailureRemainsActionableWhileObservabilityLoads() throws {
        let reasons = ["Index failed with exit 1", "Maintenance missed its window"]
        let presentation = try makePresentation(
            result: .unreadable("Loading observability data."),
            now: BrainBarOnePageTestFixture.now,
            snapshotFreshness: .live(ageSeconds: 0),
            jobAttentionReasons: reasons,
            heroResult: BrainBarOnePageTestFixture.healthyResult()
        )
        XCTAssertEqual(presentation.status.tone, .amber)
        XCTAssertEqual(presentation.status.reason, reasons.first)
        XCTAssertEqual(presentation.attentionItems, reasons)
    }

    @MainActor
    func testMeasuredBackupFailureOutranksJobFailureWhileObservabilityLoads() throws {
        let jobReason = "Index failed with exit 1"
        let presentation = try makePresentation(
            result: .unreadable("Loading observability data."),
            now: BrainBarOnePageTestFixture.now,
            snapshotFreshness: .live(ageSeconds: 0),
            jobAttentionReasons: [jobReason],
            heroResult: BrainBarOnePageTestFixture.unverifiedResult()
        )
        XCTAssertEqual(presentation.status.tone, .amber)
        XCTAssertTrue(presentation.status.reason?.hasPrefix("Last transcript upload (NOT verified):") == true)
        XCTAssertEqual(presentation.attentionItems.first, presentation.status.reason)
        XCTAssertTrue(presentation.attentionItems.contains(jobReason))
    }

    @MainActor
    func testCalendarCheckingIsNeutralUntilFirstSample() throws {
        let presentation = try makePresentation(result: BrainBarOnePageTestFixture.healthyResult(),
            now: BrainBarOnePageTestFixture.now, jobsChecking: true)
        XCTAssertEqual(presentation.status.headline, "Checking…")
        XCTAssertEqual(presentation.status.tone, .neutral)
        XCTAssertTrue(presentation.attentionItems.isEmpty)
        let failed = try makePresentation(result: BrainBarOnePageTestFixture.healthyResult(),
            now: BrainBarOnePageTestFixture.now, jobAttentionReasons: ["Index failed"], jobsChecking: true)
        XCTAssertEqual(failed.status.tone, .amber)
    }

    @MainActor
    func testCalendarRecoveryClearsDashboardAttention() throws {
        let status = BrainLayerLaunchdGroupStatus(health: .healthy, attentionReason: nil,
            lastRunText: "today", nextRunText: "tomorrow")
        let presentation = try makePresentation(result: BrainBarOnePageTestFixture.healthyResult(),
            now: BrainBarOnePageTestFixture.now, jobAttentionReasons: [status.attentionReason].compactMap { $0 })
        XCTAssertEqual(presentation.status.headline, "All good")
        XCTAssertTrue(presentation.attentionItems.isEmpty)
    }

    @MainActor
    private func makePresentation(
        result: ObservabilityReadResult,
        now: Date,
        agentActivity: AgentActivitySnapshot = BrainBarDashboardFixture.agentActivity,
        snapshotFreshness: SnapshotFreshnessState? = nil,
        collector providedCollector: StatsCollector? = nil,
        jobAttentionReasons: [String] = [],
        heroResult: ObservabilityReadResult? = nil,
        jobsChecking: Bool = false,
        statusVerdict: BrainBarStatusVerdict? = nil
    ) throws -> BrainBarOnePagePresentation {
        let collector = providedCollector ?? BrainBarDashboardFixture.makeCollector(watcherHeartbeatAt: now)
        let flow = DashboardFlowSummary.derive(
            daemon: collector.daemon,
            stats: collector.stats,
            now: now
        )
        let hero = BrainBarHeroPresentation.derive(
            flow: flow,
            stats: collector.stats,
            backupTruth: BrainBarHeroBackupTruth.derive(
                from: heroResult ?? result,
                now: now,
                cadence: .known(300)
            ),
            locale: Locale(identifier: "en_US")
        )
        return BrainBarOnePagePresentation.derive(
            snapshotFreshness: snapshotFreshness ?? collector.snapshotFreshnessState,
            hero: hero,
            observability: result,
            stats: collector.stats,
            agentActivity: agentActivity,
            now: now,
            jobAttentionReasons: jobAttentionReasons,
            jobsChecking: jobsChecking,
            calendar: BrainBarOnePageTestFixture.calendar,
            locale: Locale(identifier: "en_US"),
            observabilityCadence: .known(300),
            statusVerdict: statusVerdict
        )
    }
}

enum BrainBarOnePageTestFixture {
    enum InvalidGeneratedAtShape {
        case missing
        case null
        case unparseable
    }

    private enum FixtureError: Error {
        case expectedUnreadableGeneratedAt
        case bundledDocumentUnreadable(String)
    }

    static let now = Date(timeIntervalSince1970: 1_789_387_200) // 2026-09-14 12:00:00Z
    static var calendar: Calendar {
        var value = Calendar(identifier: .gregorian)
        value.timeZone = TimeZone(identifier: "Asia/Jerusalem")!
        value.locale = Locale(identifier: "en_US")
        return value
    }

    static func healthyResult() throws -> ObservabilityReadResult {
        .readable(try document(byHour: [
            .init(hour: Date(timeIntervalSince1970: 1_789_333_200), count: 2),
            .init(hour: Date(timeIntervalSince1970: 1_789_383_600), count: 5),
        ]))
    }

    static func dashboardResult(indexedToday: Int) throws -> ObservabilityReadResult {
        .readable(try document(byHour: [.init(hour: now, count: indexedToday)]))
    }

    static func overflowingTodayResult() throws -> ObservabilityReadResult {
        .readable(try document(byHour: [
            .init(hour: now.addingTimeInterval(-60), count: Int.max),
            .init(hour: now, count: 1),
        ]))
    }

    static func todayBoundaryResult() throws -> ObservabilityReadResult {
        .readable(try document(byHour: [
            .init(hour: Date(timeIntervalSince1970: 1_789_329_600), count: 11),
            .init(hour: Date(timeIntervalSince1970: 1_789_333_200), count: 2),
            .init(hour: Date(timeIntervalSince1970: 1_789_383_600), count: 5),
        ]))
    }

    static func missingHourlyBucketsResult() throws -> ObservabilityReadResult {
        .readable(try document(byHour: nil))
    }

    static func unverifiedResult() throws -> ObservabilityReadResult {
        .readable(try document(byHour: [], backupsVerified: false))
    }

    static func staleResult() throws -> ObservabilityReadResult {
        .readable(try document(
            byHour: [],
            generatedAt: Date(timeIntervalSince1970: 1_789_332_600)
        ))
    }

    static func staleSameDayResult() throws -> ObservabilityReadResult {
        .readable(try document(
            byHour: [.init(hour: now.addingTimeInterval(-900), count: 99)],
            generatedAt: now.addingTimeInterval(-900)
        ))
    }

    static func unmeasuredResult(reason: String) throws -> ObservabilityReadResult {
        .readable(try document(byHour: nil, measured: false, storesReason: reason))
    }

    static func staleUnmeasuredResult() throws -> ObservabilityReadResult {
        .readable(try document(byHour: nil, generatedAt: now.addingTimeInterval(-900), measured: false))
    }

    static func result(generatedAt: Date) throws -> ObservabilityReadResult {
        .readable(try document(
            byHour: [.init(hour: generatedAt, count: 9)],
            generatedAt: generatedAt
        ))
    }

    static func invalidGeneratedAtResult(
        _ shape: InvalidGeneratedAtShape
    ) throws -> (result: ObservabilityReadResult, reason: String) {
        let sourceURL = try XCTUnwrap(Bundle.module.url(
            forResource: "observability-main-58849a70",
            withExtension: "json",
            subdirectory: "Fixtures"
        ))
        let source = try Data(contentsOf: sourceURL)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: source) as? [String: Any])
        switch shape {
        case .missing:
            object.removeValue(forKey: "generated_at")
        case .null:
            object["generated_at"] = NSNull()
        case .unparseable:
            object["generated_at"] = "not-a-date"
        }

        let url = brainBarTestTemporaryDirectory()
            .appendingPathComponent("brainbar-generated-at-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        let result = ObservabilityReader.read(url: url)
        guard case let .unreadable(reason) = result else {
            throw FixtureError.expectedUnreadableGeneratedAt
        }
        return (result, reason)
    }

    private static func document(
        byHour: [ObservabilityDocument.HourBucket]?,
        generatedAt: Date = now,
        backupsVerified: Bool = true,
        measured: Bool = true,
        storesReason: String = "no sample"
    ) throws -> ObservabilityDocument {
        let url = try XCTUnwrap(Bundle.module.url(
            forResource: "observability-main-58849a70",
            withExtension: "json",
            subdirectory: "Fixtures"
        ))
        let base: ObservabilityDocument
        switch ObservabilityReader.read(url: url) {
        case let .readable(document): base = document
        case let .unreadable(reason): throw FixtureError.bundledDocumentUnreadable(reason)
        }
        return ObservabilityDocument(
            schemaVersion: base.schemaVersion,
            generatedAt: generatedAt,
            dbPath: base.dbPath,
            windowHours: base.windowHours,
            stores: .init(
                state: measured ? "measured" : "unmeasurable",
                reason: measured ? "" : storesReason,
                inputs: [],
                totalChunks: measured ? 797_727 : nil,
                inWindow: measured ? .init(count: 18, byHour: byHour) : nil
            ),
            emitters: .init(
                state: measured ? "measured" : "unmeasurable",
                reason: measured ? "" : "no sample",
                inputs: [],
                byEmitter: measured ? [.init(emitter: "mcp", countInWindow: 175)] : nil,
                bySourceClass: base.emitters.bySourceClass,
                hiddenFromDefaultSearch: base.emitters.hiddenFromDefaultSearch
            ),
            authorUnknown: base.authorUnknown,
            backups: .init(
                state: "measured",
                reason: "",
                inputs: [],
                freshness: "fresh",
                thresholdHours: 36,
                retentionInvariant: "PASS",
                survivingArchives30D: 3,
                errorType: nil,
                lastVerifiedUpload: .init(
                    at: generatedAt.addingTimeInterval(-3_600),
                    ageHours: 1,
                    archiveId: "transcripts-verified",
                    verified: backupsVerified
                ),
                dbSnapshot: .init(
                    lastAt: generatedAt.addingTimeInterval(-7_200),
                    destination: "brainlayer-verified.db.gz",
                    verified: backupsVerified
                ),
                launchd: .init(
                    label: "com.brainlayer.jsonl-backup",
                    bootstrapped: true,
                    disabledDirPresent: false
                )
            )
        )
    }
}
