import XCTest
@testable import BrainBar

final class BrainBarDashboardHeroTests: XCTestCase {
    @MainActor
    private func fixtureFlow(
        watcher state: WatcherFlowState = .flowing,
        status: WatcherHealthStatus? = nil,
        ingressStatus: DashboardFlowLaneStatus? = nil
    ) -> DashboardFlowSummary {
        let baseline = DashboardFlowSummary.derive(
            daemon: BrainBarDashboardFixture.daemon,
            stats: BrainBarDashboardFixture.stats,
            now: BrainBarDashboardFixture.fetchedAt
        )
        let ingress = ingressStatus.map { status in
            DashboardFlowLane(
                name: baseline.ingress.name,
                status: status,
                statusText: baseline.ingress.statusText,
                windowLabel: baseline.ingress.windowLabel,
                activityWindowMinutes: baseline.ingress.activityWindowMinutes,
                rateText: baseline.ingress.rateText,
                volumeText: baseline.ingress.volumeText,
                lastEventText: baseline.ingress.lastEventText,
                values: baseline.ingress.values,
                sparklineLabel: baseline.ingress.sparklineLabel,
                latestBucketName: baseline.ingress.latestBucketName,
                accentColor: baseline.ingress.accentColor,
                primarySeriesLabel: baseline.ingress.primarySeriesLabel,
                secondaryValues: baseline.ingress.secondaryValues,
                secondarySeriesLabel: baseline.ingress.secondarySeriesLabel,
                secondaryAccentColor: baseline.ingress.secondaryAccentColor,
                tertiaryValues: baseline.ingress.tertiaryValues,
                tertiarySeriesLabel: baseline.ingress.tertiarySeriesLabel,
                tertiaryAccentColor: baseline.ingress.tertiaryAccentColor
            )
        } ?? baseline.ingress
        return DashboardFlowSummary(
            headline: baseline.headline,
            detail: baseline.detail,
            windowLabel: baseline.windowLabel,
            allCommits: baseline.allCommits,
            ingress: ingress,
            agentWriteReadability: baseline.agentWriteReadability,
            queue: baseline.queue,
            watcherFlowState: state,
            watcherStatus: status ?? baseline.watcherStatus,
            watcherStatusReason: (status ?? baseline.watcherStatus).reasonText(now: BrainBarDashboardFixture.fetchedAt),
            hasWatcherEvidence: status != nil || baseline.hasWatcherEvidence
        )
    }

    private func healthyBackups() -> ObservabilityBackupStatus {
        let green = ObservabilityStatusLine(text: "verified", tone: .green)
        return .init(
            upload: green,
            snapshot: green,
            job: green,
            freshness: green,
            retention: green,
            archives: green,
            error: nil
        )
    }

    private func readableDocument() throws -> ObservabilityDocument {
        let url = try XCTUnwrap(Bundle.module.url(
            forResource: "observability-main-58849a70",
            withExtension: "json",
            subdirectory: "Fixtures"
        ))
        return try ObservabilityReader.read(url: url).requiredFixtureDocument()
    }

    private func document(
        generatedAt: Date,
        backups: ObservabilityDocument.Backups
    ) throws -> ObservabilityDocument {
        let base = try readableDocument()
        return ObservabilityDocument(
            schemaVersion: base.schemaVersion,
            generatedAt: generatedAt,
            dbPath: base.dbPath,
            windowHours: base.windowHours,
            stores: base.stores,
            emitters: base.emitters,
            authorUnknown: base.authorUnknown,
            backups: backups
        )
    }

    private func measuredBackups(at date: Date) -> ObservabilityDocument.Backups {
        .init(
            state: "measured",
            reason: "",
            inputs: [],
            freshness: "fresh",
            thresholdHours: 36,
            retentionInvariant: "PASS",
            survivingArchives30D: 3,
            errorType: nil,
            lastVerifiedUpload: .init(
                at: date,
                ageHours: 2,
                archiveId: "transcripts-2026-09-14.tar.zst",
                verified: true
            ),
            dbSnapshot: .init(
                lastAt: date,
                destination: "brainlayer-2026-09-14.db.gz",
                verified: true
            ),
            launchd: .init(
                label: "com.brainlayer.jsonl-backup",
                bootstrapped: true,
                disabledDirPresent: false
            )
        )
    }

    @MainActor
    func testHeroShowsHealthBackupsAndIndexedCountsWithoutEnrichment() {
        let stats = BrainBarDashboardFixture.stats
        let flow = DashboardFlowSummary.derive(
            daemon: BrainBarDashboardFixture.daemon,
            stats: stats,
            now: BrainBarDashboardFixture.fetchedAt
        )
        let backups = ObservabilityDocument.Backups(
            state: "measured",
            reason: "",
            inputs: [],
            freshness: "fresh",
            thresholdHours: 36,
            retentionInvariant: "PASS",
            survivingArchives30D: 3,
            errorType: nil,
            lastVerifiedUpload: .init(
                at: BrainBarDashboardFixture.fetchedAt,
                ageHours: 2,
                archiveId: "transcripts-2026-09-14.tar.zst",
                verified: true
            ),
            dbSnapshot: .init(
                lastAt: BrainBarDashboardFixture.fetchedAt,
                destination: "brainlayer-2026-09-14.db.gz",
                verified: true
            ),
            launchd: .init(
                label: "com.brainlayer.jsonl-backup",
                bootstrapped: true,
                disabledDirPresent: false
            )
        )
        let sharedBackupStatus = ObservabilityPresentation.backupStatus(
            for: backups,
            locale: Locale(identifier: "en_US"), now: BrainBarDashboardFixture.fetchedAt
        )

        let hero = BrainBarHeroPresentation.derive(
            flow: flow,
            stats: stats,
            backupTruth: .measured(sharedBackupStatus),
            locale: Locale(identifier: "en_US")
        )

        XCTAssertEqual(hero.healthTitle, "Health")
        XCTAssertEqual(hero.backupsTitle, "Backups")
        XCTAssertEqual(hero.indexedTitle, "Indexed")
        XCTAssertEqual(hero.healthVerdict, "Healthy")
        XCTAssertEqual(hero.healthTone, .green)
        XCTAssertEqual(hero.dbBackup, sharedBackupStatus.snapshot)
        XCTAssertEqual(hero.transcriptBackup, sharedBackupStatus.upload)
        XCTAssertEqual(hero.indexedInWindow, "67 chunk rows indexed in last 1h")
        XCTAssertEqual(hero.totalIndexed, "297,412 chunk rows total")

        let renderedHeroText = [
            hero.healthTitle,
            hero.healthVerdict,
            hero.healthReason,
            hero.backupsTitle,
            hero.dbBackup.text,
            hero.transcriptBackup.text,
            hero.indexedTitle,
            hero.indexedInWindow,
            hero.totalIndexed,
        ].joined(separator: "\n")
        XCTAssertFalse(renderedHeroText.localizedCaseInsensitiveContains("enrich"))
        XCTAssertFalse(renderedHeroText.contains("188,204"))
        XCTAssertFalse(renderedHeroText.contains("12,840"))
    }

    @MainActor
    func testBackupFailureMakesHealthRed() {
        let healthy = healthyBackups()
        let failure = ObservabilityStatusLine(text: "DB snapshot verification failed", tone: .red)
        let failed = ObservabilityBackupStatus(
            upload: healthy.upload,
            snapshot: failure,
            job: healthy.job,
            freshness: healthy.freshness,
            retention: healthy.retention,
            archives: healthy.archives,
            error: nil
        )

        let hero = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: .measured(failed),
            locale: Locale(identifier: "en_US")
        )

        XCTAssertEqual(hero.healthTone, .red)
        XCTAssertEqual(hero.healthReason, failure.text)
    }

    @MainActor
    func testStoppedAndDegradedWatcherMakeHealthRedWithTheSharedReason() {
        let now = BrainBarDashboardFixture.fetchedAt
        let statuses: [WatcherHealthStatus] = [
            .stopped(reason: "Watcher is not running (launchd reports com.brainlayer.watch is not running)."),
            .degraded(
                issues: [WatcherHealthIssue(what: "2 transcript files could not be ingested", since: now.addingTimeInterval(-7_200), action: "See file_ingestion_failures")],
                heartbeatAt: now.addingTimeInterval(-70)
            ),
        ]
        for status in statuses {
            let hero = BrainBarHeroPresentation.derive(
                flow: fixtureFlow(status: status),
                stats: BrainBarDashboardFixture.stats,
                backupTruth: .measured(healthyBackups())
            )
            XCTAssertEqual(hero.healthVerdict, "Needs attention", "status=\(status)")
            XCTAssertEqual(hero.healthTone, .red, "status=\(status)")
            XCTAssertEqual(hero.healthReason, status.reasonText(now: now), "the hero shows the one shared reason")
        }
    }

    @MainActor
    func testUnavailableIngressMakesHealthRed() {
        let hero = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(ingressStatus: .unavailable),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: .measured(healthyBackups())
        )

        XCTAssertEqual(hero.healthTone, .red)
        XCTAssertEqual(hero.healthReason, "Ingest health is unavailable.")
    }

    @MainActor
    func testUnknownWatcherHealthAndUnverifiedFlowMakeHealthAmber() {
        let unknown = WatcherHealthStatus.unknown(reason: "Watcher is running, but its health file is missing at /x.")
        let hero = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(status: unknown),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: .measured(healthyBackups())
        )
        XCTAssertEqual(hero.healthTone, .amber)
        XCTAssertEqual(hero.healthReason, "Watcher is running, but its health file is missing at /x.")

        let unverified = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(watcher: .runningFlowUnverified),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: .measured(healthyBackups())
        )
        XCTAssertEqual(unverified.healthTone, .amber)
    }

    @MainActor
    func testUnmeasurableBackupsUseCardWordingInsteadOfInventingMissingRecords() throws {
        let reason = "unmeasurable — backup log unreadable"
        let backups = ObservabilityDocument.Backups(
            state: "unmeasurable",
            reason: "backup log unreadable",
            inputs: [],
            freshness: nil,
            thresholdHours: nil,
            retentionInvariant: nil,
            survivingArchives30D: nil,
            errorType: nil,
            lastVerifiedUpload: nil,
            dbSnapshot: nil,
            launchd: nil
        )
        let truth = BrainBarHeroBackupTruth.derive(
            from: .readable(try document(generatedAt: BrainBarDashboardFixture.fetchedAt, backups: backups)),
            now: BrainBarDashboardFixture.fetchedAt,
            cadence: .known(300)
        )
        let hero = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: truth
        )

        XCTAssertEqual(hero.dbBackup, .init(text: reason, tone: .neutral))
        XCTAssertEqual(hero.transcriptBackup, .init(text: reason, tone: .neutral))
        XCTAssertEqual(hero.healthReason, reason)
        XCTAssertFalse(hero.dbBackup.text.contains("No verified"))
        XCTAssertFalse(hero.transcriptBackup.text.contains("No verified"))
    }

    @MainActor
    func testStaleBackupDocumentCapsOtherwiseHealthyHeroAtAmber() throws {
        let generatedAt = BrainBarDashboardFixture.fetchedAt
        let document = try document(
            generatedAt: generatedAt,
            backups: measuredBackups(at: generatedAt)
        )
        let now = document.generatedAt.addingTimeInterval(20 * 60)
        let truth = BrainBarHeroBackupTruth.derive(
            from: .readable(document),
            now: now,
            cadence: .known(300)
        )
        let hero = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: truth
        )

        XCTAssertEqual(hero.healthTone, .amber)
        XCTAssertTrue(hero.healthReason.contains("20m old"))
    }

    @MainActor
    func testLoadingObservabilityIsCheckingNotRed() {
        let truth = BrainBarHeroBackupTruth.derive(
            from: .unreadable("Loading observability data."),
            now: BrainBarDashboardFixture.fetchedAt,
            cadence: .known(300)
        )
        let hero = BrainBarHeroPresentation.derive(
            flow: fixtureFlow(),
            stats: BrainBarDashboardFixture.stats,
            backupTruth: truth
        )

        XCTAssertEqual(hero.healthTone, .amber)
        XCTAssertEqual(hero.healthVerdict, "Checking health")
        XCTAssertEqual(hero.healthReason, "Loading observability data.")
    }
}

struct UnreadableObservabilityFixture: Error {
    let reason: String
}

extension ObservabilityReadResult {
    /// For fixtures that always ship with the tests or the app: an unreadable one fails the test.
    func requiredFixtureDocument() throws -> ObservabilityDocument {
        switch self {
        case let .readable(document): return document
        case let .unreadable(reason): throw UnreadableObservabilityFixture(reason: reason)
        }
    }
}
