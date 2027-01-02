// BrainDatabase.swift — SQLite database layer for BrainBar.
//
// Wraps SQLite3 directly. BrainBar now keeps its pub/sub metadata in the main
// BrainLayer database so agent state and chunk writes share one durable store.

import Darwin
import BrainBarLifecycle
import CryptoKit
import Foundation
import SQLite3

final class BrainDatabase: @unchecked Sendable {
    struct OpenConfiguration: Sendable, Equatable {
        let busyTimeoutMillis: Int32
        let readOnly: Bool
        let runMigrations: Bool

        init(busyTimeoutMillis: Int32 = 30_000, readOnly: Bool = false, runMigrations: Bool = true) {
            self.busyTimeoutMillis = max(1, busyTimeoutMillis)
            self.readOnly = readOnly
            self.runMigrations = runMigrations
        }
    }

    static let dashboardDidChangeNotification = "com.brainlayer.brainbar.database-changed"
    private static let previewExpression = """
        trim(substr(replace(replace(replace(coalesce(nullif(summary, ''), content), char(10), ' '), char(13), ' '), char(9), ' '), 1, 220))
    """
    private static let ftsColumns = "content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id UNINDEXED"
    private static let ftsOptions = "prefix='2 3 4', tokenize='unicode61 remove_diacritics 2'"
    private static let trigramFTSOptions = "tokenize='trigram'"
    private static let synchronousTrigramBackfillChunkLimit = 10_000
    static let maximumTrigramMaintenanceBatchSize = 10_000
    private static let defaultPendingStoreMaxLines = 10_000
    private static let pendingStoreMaxLinesEnv = "BRAINBAR_PENDING_STORES_MAX_LINES"
    private static let fallbackReplayGitsRootEnv = "BRAINBAR_FALLBACK_REPLAY_GITS_ROOT"
    private static let brainLayerQueueDirEnv = "BRAINLAYER_QUEUE_DIR"
    private static let agentWriteSourceWhereClause = "COALESCE(LOWER(TRIM(source)), '') IN ('mcp', 'manual', 'digest', 'precompact-hook', 'brain_store', 'pending', 'fallback', 'fallback-replay')"
    private static let lexicalDefenseReplacements: [String: [String]] = [:]
    /// Optional per-user aliases from outside the app (#995); the packaged table above stays empty.
    var userLexicalAliases = LexicalDefenseUserAliases(claimedSurfaces: Set(BrainDatabase.lexicalDefenseReplacements.keys))

    enum TrigramStartupRepairDecision: Equatable {
        case noRepairNeeded
        case rebuildSynchronously
        case skipBackfill
    }

    struct TrigramMaintenanceProgress: Sendable, Equatable {
        enum State: String, Sendable, Equatable {
            case running
            case done
            case cancelled
            case failed
        }

        let state: State
        let processed: Int
        let total: Int
        let etaSeconds: Double?

        var metadata: [String: Any] {
            var payload: [String: Any] = [
                "state": state.rawValue,
                "processed": processed,
                "total": total,
            ]
            if let etaSeconds {
                payload["eta_seconds"] = etaSeconds
            }
            return payload
        }
    }

    struct SignalCoverageSnapshot: Sendable, Equatable {
        let eligibleChunkCount: Int
        let ftsEligibleChunkCount: Int
        let vectorIndexedChunkCount: Int
        let ftsIndexedChunkCount: Int
        let trigramIndexedChunkCount: Int
        /// False when only the vector share was counted: the three text counts are then 0 and mean nothing.
        let hasTextCounts: Bool

        init(eligibleChunkCount: Int, vectorIndexedChunkCount: Int) {
            self.eligibleChunkCount = eligibleChunkCount
            self.vectorIndexedChunkCount = vectorIndexedChunkCount
            ftsEligibleChunkCount = 0
            ftsIndexedChunkCount = 0
            trigramIndexedChunkCount = 0
            hasTextCounts = false
        }

        init(eligibleChunkCount: Int, ftsEligibleChunkCount: Int? = nil,
             vectorIndexedChunkCount: Int, ftsIndexedChunkCount: Int, trigramIndexedChunkCount: Int) {
            self.eligibleChunkCount = eligibleChunkCount
            self.ftsEligibleChunkCount = ftsEligibleChunkCount ?? eligibleChunkCount
            self.vectorIndexedChunkCount = vectorIndexedChunkCount
            self.ftsIndexedChunkCount = ftsIndexedChunkCount
            self.trigramIndexedChunkCount = trigramIndexedChunkCount
            hasTextCounts = true
        }
    }

    /// "Agent writes (24 h)" (#965, Etan's ruling A): BrainLayer AGENT `brain_store` writes only.
    /// Measured, or unknown with the reason, never a silent 0.
    enum BrainStoreWriteCount: Sendable, Equatable {
        case measured(Int)
        case unknown(String)
    }

    /// Every BrainBar `brain_store` path writes `source = 'mcp'`: the direct store, the busy-DB
    /// queue, the backup-snapshot deferral and the pending-queue drain (MCPRouter.handleBrainStore).
    /// Watcher-ingested transcripts, hooks (`precompact-hook`), `digest`, the `brainlayer store` CLI
    /// (`manual`) and Python replays (`pending`, `fallback-replay`) write other sources and are
    /// not counted. Enrichment updates existing rows and never creates one.
    /// The hot-currentness benchmark enqueues synthetic chunks through the same queue: it writes
    /// `source = 'benchmark'`, and the rows it wrote earlier as `mcp` carry its `benchmark_label`
    /// metadata key, which brain_store never sets (#1026 review B1). Malformed metadata is not
    /// a benchmark marker, so it cannot fail the query.
    static let brainStoreWriteWhereClause = """
        COALESCE(LOWER(TRIM(source)), '') = 'mcp' \
        AND (CASE WHEN json_valid(metadata) THEN json_type(metadata, '$.benchmark_label') END) IS NULL
        """
    static let brainStoreWriteWindowHours = 24

    /// New chunks agents stored with `brain_store` in the rolling 24 h ending at `now`, by
    /// `created_at` (any stored timestamp format, normalised to UTC epoch seconds).
    func brainStoreWriteCount(now: Date = Date()) -> BrainStoreWriteCount {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { return .unknown("database not open") }
        do {
            let columns = try tableColumns(name: "chunks", on: db)
            for column in ["source", "created_at", "metadata"] where !columns.contains(column) {
                return .unknown("chunks.\(column) column missing")
            }
            let cutoff = now.addingTimeInterval(-Double(Self.brainStoreWriteWindowHours) * 3_600)
            // Both window edges at the stored precision, not whole seconds (#1026 review B2).
            let epoch = Self.normalizedUnixEpochSQL(for: "created_at", subsecond: true)
            let sql = """
                SELECT COUNT(*) FROM chunks
                WHERE created_at IS NOT NULL AND created_at >= ?
                  AND \(Self.brainStoreWriteWhereClause)
                  AND (\(epoch)) BETWEEN ? AND ?
                """
            var stmt: OpaquePointer?
            let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
            guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
            defer { sqlite3_finalize(stmt) }
            let lowerBound = cutoff.addingTimeInterval(-Self.dashboardTimestampIndexLookbackPaddingSeconds)
            bindText(Self.dashboardTimestampIndexCutoffFormatter.string(from: lowerBound), to: stmt, index: 1)
            sqlite3_bind_double(stmt, 2, cutoff.timeIntervalSince1970)
            sqlite3_bind_double(stmt, 3, now.timeIntervalSince1970)
            let step = sqlite3_step(stmt)
            guard step == SQLITE_ROW else { throw DBError.step(step) }
            return .measured(Int(sqlite3_column_int64(stmt, 0)))
        } catch {
            return .unknown("brain_store count query failed: \(error)")
        }
    }

    struct DashboardStats: Sendable, Equatable {
        let chunkCount: Int
        // Compatibility slots for old synthetic snapshots; live UI readers do not query them.
        let enrichedChunkCount: Int
        let failedEnrichmentCount: Int
        let skippedEnrichmentCount: Int
        let pendingEnrichmentCount: Int
        let enrichmentPercent: Double
        let enrichmentRatePerMinute: Double
        let databaseSizeBytes: Int64
        let recentActivityBuckets: [Int]
        let recentAgentWriteBuckets: [Int]
        let agentWriteReadability: MetricEvidenceReadability
        let recentWatcherWriteBuckets: [Int]
        let recentEnrichmentBuckets: [Int]
        let recentWriteFiveMinuteCount: Int
        let recentEnrichmentFiveMinuteCount: Int
        let activityWindowMinutes: Int
        let bucketCount: Int
        let liveWindowMinutes: Int
        let lastWriteAt: Date?
        let lastEnrichedAt: Date?
        let signalEligibleChunkCount: Int
        let ftsEligibleChunkCount: Int
        let vectorIndexedChunkCount: Int
        let ftsIndexedChunkCount: Int
        let trigramIndexedChunkCount: Int
        let signalCoverageIsAvailable: Bool
        /// Whether the text-index counts were measured with the vector share. When false their numbers mean nothing.
        let textCoverageIsAvailable: Bool
        let pendingStoreQueueDepth: Int
        let pendingStoreFlushQueueDepth: Int
        let pendingStoreOldestQueuedAt: Date?
        let pendingStoreFlushRatePerMinute: Double
        /// watcher-health.json beside the resolved DB, read by `WatcherHealthReader` (#966).
        /// nil only where nothing sampled it (tests, previews).
        let watcherHealth: WatcherHealthFileRead?
        let replayDebtBreakdown: ReplayDebtBreakdown
        let watcherProcessProbeResult: WatcherProcessProbeResult?
        let watcherRecentDistinctChunkCount: Int
        let watcherFlowReadability: MetricEvidenceReadability
        let brainStoreWrites: BrainStoreWriteCount

        init(
            chunkCount: Int,
            enrichedChunkCount: Int,
            failedEnrichmentCount: Int = 0,
            skippedEnrichmentCount: Int = 0,
            pendingEnrichmentCount: Int,
            enrichmentPercent: Double,
            enrichmentRatePerMinute: Double,
            databaseSizeBytes: Int64,
            recentActivityBuckets: [Int],
            recentAgentWriteBuckets: [Int]? = nil,
            agentWriteReadability: MetricEvidenceReadability? = nil,
            recentWatcherWriteBuckets: [Int]? = nil,
            recentEnrichmentBuckets: [Int],
            recentWriteFiveMinuteCount: Int = 0,
            recentEnrichmentFiveMinuteCount: Int = 0,
            activityWindowMinutes: Int = 30,
            bucketCount: Int = 12,
            liveWindowMinutes: Int = 1,
            lastWriteAt: Date? = nil,
            lastEnrichedAt: Date? = nil,
            signalEligibleChunkCount: Int? = nil,
            ftsEligibleChunkCount: Int? = nil,
            vectorIndexedChunkCount: Int = 0,
            ftsIndexedChunkCount: Int = 0,
            trigramIndexedChunkCount: Int = 0,
            signalCoverageIsAvailable: Bool = true,
            textCoverageIsAvailable: Bool? = nil,
            pendingStoreQueueDepth: Int = 0,
            pendingStoreFlushQueueDepth: Int? = nil,
            pendingStoreOldestQueuedAt: Date? = nil,
            pendingStoreFlushRatePerMinute: Double = 0,
            watcherHealth: WatcherHealthFileRead? = nil,
            replayDebtBreakdown: ReplayDebtBreakdown? = nil,
            watcherProcessProbeResult: WatcherProcessProbeResult? = nil,
            watcherRecentDistinctChunkCount: Int? = nil,
            watcherFlowReadability: MetricEvidenceReadability? = nil,
            brainStoreWrites: BrainStoreWriteCount = .unknown("not measured")
        ) {
            self.brainStoreWrites = brainStoreWrites
            self.chunkCount = chunkCount
            self.enrichedChunkCount = enrichedChunkCount
            self.failedEnrichmentCount = failedEnrichmentCount
            self.skippedEnrichmentCount = skippedEnrichmentCount
            self.pendingEnrichmentCount = pendingEnrichmentCount
            self.enrichmentPercent = enrichmentPercent
            self.enrichmentRatePerMinute = enrichmentRatePerMinute
            self.databaseSizeBytes = databaseSizeBytes
            self.recentActivityBuckets = recentActivityBuckets
            self.recentAgentWriteBuckets = recentAgentWriteBuckets
                ?? Array(repeating: 0, count: recentActivityBuckets.count)
            self.agentWriteReadability = agentWriteReadability
                ?? (recentAgentWriteBuckets == nil ? .unreadable("agent-origin flow evidence not supplied") : .readable)
            self.recentWatcherWriteBuckets = recentWatcherWriteBuckets ?? Array(repeating: 0, count: recentActivityBuckets.count)
            self.recentEnrichmentBuckets = recentEnrichmentBuckets
            self.recentWriteFiveMinuteCount = recentWriteFiveMinuteCount
            self.recentEnrichmentFiveMinuteCount = recentEnrichmentFiveMinuteCount
            self.activityWindowMinutes = activityWindowMinutes
            self.bucketCount = bucketCount
            self.liveWindowMinutes = liveWindowMinutes
            self.lastWriteAt = lastWriteAt
            self.lastEnrichedAt = lastEnrichedAt
            self.signalEligibleChunkCount = signalEligibleChunkCount ?? chunkCount
            self.ftsEligibleChunkCount = ftsEligibleChunkCount ?? self.signalEligibleChunkCount
            self.vectorIndexedChunkCount = vectorIndexedChunkCount
            self.ftsIndexedChunkCount = ftsIndexedChunkCount
            self.trigramIndexedChunkCount = trigramIndexedChunkCount
            self.signalCoverageIsAvailable = signalCoverageIsAvailable
            self.textCoverageIsAvailable = textCoverageIsAvailable ?? signalCoverageIsAvailable
            self.pendingStoreQueueDepth = pendingStoreQueueDepth
            self.pendingStoreFlushQueueDepth = pendingStoreFlushQueueDepth ?? pendingStoreQueueDepth
            self.pendingStoreOldestQueuedAt = pendingStoreOldestQueuedAt
            self.pendingStoreFlushRatePerMinute = pendingStoreFlushRatePerMinute
            self.watcherHealth = watcherHealth
            self.replayDebtBreakdown = replayDebtBreakdown ?? ReplayDebtBreakdown.legacy(
                totalDepth: pendingStoreQueueDepth,
                pendingStoreDepth: pendingStoreFlushQueueDepth ?? pendingStoreQueueDepth,
                oldestQueuedAt: pendingStoreOldestQueuedAt
            )
            self.watcherProcessProbeResult = watcherProcessProbeResult
            self.watcherRecentDistinctChunkCount = watcherRecentDistinctChunkCount
                ?? self.recentWatcherWriteBuckets.reduce(0, +)
            self.watcherFlowReadability = watcherFlowReadability
                ?? (recentWatcherWriteBuckets == nil ? .unreadable("watcher flow evidence not supplied") : .readable)
        }

        var recentWriteCount: Int {
            recentActivityBuckets.reduce(0, +)
        }

        var recentAgentWriteCount: Int {
            recentAgentWriteBuckets.reduce(0, +)
        }

        var recentWatcherWriteCount: Int {
            recentWatcherWriteBuckets.reduce(0, +)
        }

        var recentEnrichmentCount: Int {
            recentEnrichmentBuckets.reduce(0, +)
        }

        var pendingStoreReplayDebtDepth: Int {
            max(pendingStoreQueueDepth - pendingStoreFlushQueueDepth, 0)
        }

        var writeRatePerMinute: Double {
            guard activityWindowMinutes > 0 else { return 0 }
            return Double(recentWriteCount) / Double(activityWindowMinutes)
        }

        // Vector rows have no completion timestamp. Enrichment completions do
        // not measure hot-lane embedding throughput or backlog drain.
        var vectorNetDrainRatePerHour: Double? { nil }

        var vectorBacklogETAHours: Double? {
            guard vectorBacklogCount > 0, let rate = vectorNetDrainRatePerHour, rate > 0 else { return nil }
            return Double(vectorBacklogCount) / rate
        }

        func eventIsLive(_ date: Date?, now: Date = Date()) -> Bool {
            guard let date else { return false }
            let liveWindowSeconds = max(Double(liveWindowMinutes) * 60, 0)
            return now.timeIntervalSince(date) < liveWindowSeconds
        }

        func hasRecentWriteActivity(now: Date = Date()) -> Bool {
            eventIsLive(lastWriteAt, now: now) || recentWriteCount > 0
        }

        func hasRecentEnrichmentActivity(now: Date = Date()) -> Bool {
            eventIsLive(lastEnrichedAt, now: now) || recentEnrichmentCount > 0
        }

        var vectorBacklogCount: Int {
            max(signalEligibleChunkCount - vectorIndexedChunkCount, 0)
        }

        var ftsBacklogCount: Int {
            max(ftsEligibleChunkCount - ftsIndexedChunkCount, 0)
        }

        var trigramBacklogCount: Int {
            max(ftsEligibleChunkCount - trigramIndexedChunkCount, 0)
        }

        var vectorCoveragePercent: Double {
            coveragePercent(indexedCount: vectorIndexedChunkCount)
        }

        var ftsCoveragePercent: Double {
            coveragePercent(indexedCount: ftsIndexedChunkCount, eligibleCount: ftsEligibleChunkCount)
        }

        var trigramCoveragePercent: Double {
            coveragePercent(indexedCount: trigramIndexedChunkCount, eligibleCount: ftsEligibleChunkCount)
        }

        private func coveragePercent(indexedCount: Int, eligibleCount: Int? = nil) -> Double {
            let denominator = eligibleCount ?? signalEligibleChunkCount
            guard denominator > 0 else { return 100 }
            return (Double(indexedCount) / Double(denominator)) * 100
        }

        /// Returns a copy whose per-series buckets + activity window are replaced
        /// with REAL windowed data (the shared Live/3h/24h selector). Everything
        /// else (counts, coverage, queue, last-event) is preserved so the lanes
        /// re-derive their volume/rate text from the wider window while the rest
        /// of the dashboard stays consistent.
        func withWindowedPipelineBuckets(_ buckets: PipelineWindowBuckets) -> DashboardStats {
            DashboardStats(
                chunkCount: chunkCount,
                enrichedChunkCount: enrichedChunkCount,
                failedEnrichmentCount: failedEnrichmentCount,
                skippedEnrichmentCount: skippedEnrichmentCount,
                pendingEnrichmentCount: pendingEnrichmentCount,
                enrichmentPercent: enrichmentPercent,
                enrichmentRatePerMinute: enrichmentRatePerMinute,
                databaseSizeBytes: databaseSizeBytes,
                recentActivityBuckets: buckets.allWriteBuckets,
                recentAgentWriteBuckets: buckets.agentWriteBuckets,
                agentWriteReadability: buckets.agentWriteReadability,
                recentWatcherWriteBuckets: buckets.watcherWriteBuckets,
                recentEnrichmentBuckets: buckets.enrichmentBuckets,
                recentWriteFiveMinuteCount: recentWriteFiveMinuteCount,
                recentEnrichmentFiveMinuteCount: recentEnrichmentFiveMinuteCount,
                activityWindowMinutes: buckets.activityWindowMinutes,
                bucketCount: buckets.bucketCount,
                liveWindowMinutes: liveWindowMinutes,
                lastWriteAt: lastWriteAt,
                lastEnrichedAt: lastEnrichedAt,
                signalEligibleChunkCount: signalEligibleChunkCount,
                ftsEligibleChunkCount: ftsEligibleChunkCount,
                vectorIndexedChunkCount: vectorIndexedChunkCount,
                ftsIndexedChunkCount: ftsIndexedChunkCount,
                trigramIndexedChunkCount: trigramIndexedChunkCount,
                signalCoverageIsAvailable: signalCoverageIsAvailable,
                textCoverageIsAvailable: textCoverageIsAvailable,
                pendingStoreQueueDepth: pendingStoreQueueDepth,
                pendingStoreFlushQueueDepth: pendingStoreFlushQueueDepth,
                pendingStoreOldestQueuedAt: pendingStoreOldestQueuedAt,
                pendingStoreFlushRatePerMinute: pendingStoreFlushRatePerMinute,
                watcherHealth: watcherHealth,
                replayDebtBreakdown: replayDebtBreakdown,
                watcherProcessProbeResult: watcherProcessProbeResult,
                watcherRecentDistinctChunkCount: watcherRecentDistinctChunkCount,
                watcherFlowReadability: buckets.watcherFlowReadability,
                brainStoreWrites: brainStoreWrites
            )
        }

        func withPendingStoreFlushRate(_ rate: Double) -> DashboardStats {
            DashboardStats(
                chunkCount: chunkCount,
                enrichedChunkCount: enrichedChunkCount,
                failedEnrichmentCount: failedEnrichmentCount,
                skippedEnrichmentCount: skippedEnrichmentCount,
                pendingEnrichmentCount: pendingEnrichmentCount,
                enrichmentPercent: enrichmentPercent,
                enrichmentRatePerMinute: enrichmentRatePerMinute,
                databaseSizeBytes: databaseSizeBytes,
                recentActivityBuckets: recentActivityBuckets,
                recentAgentWriteBuckets: recentAgentWriteBuckets,
                agentWriteReadability: agentWriteReadability,
                recentWatcherWriteBuckets: recentWatcherWriteBuckets,
                recentEnrichmentBuckets: recentEnrichmentBuckets,
                recentWriteFiveMinuteCount: recentWriteFiveMinuteCount,
                recentEnrichmentFiveMinuteCount: recentEnrichmentFiveMinuteCount,
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                liveWindowMinutes: liveWindowMinutes,
                lastWriteAt: lastWriteAt,
                lastEnrichedAt: lastEnrichedAt,
                signalEligibleChunkCount: signalEligibleChunkCount,
                ftsEligibleChunkCount: ftsEligibleChunkCount,
                vectorIndexedChunkCount: vectorIndexedChunkCount,
                ftsIndexedChunkCount: ftsIndexedChunkCount,
                trigramIndexedChunkCount: trigramIndexedChunkCount,
                signalCoverageIsAvailable: signalCoverageIsAvailable,
                textCoverageIsAvailable: textCoverageIsAvailable,
                pendingStoreQueueDepth: pendingStoreQueueDepth,
                pendingStoreFlushQueueDepth: pendingStoreFlushQueueDepth,
                pendingStoreOldestQueuedAt: pendingStoreOldestQueuedAt,
                pendingStoreFlushRatePerMinute: rate,
                watcherHealth: watcherHealth,
                replayDebtBreakdown: replayDebtBreakdown,
                watcherProcessProbeResult: watcherProcessProbeResult,
                watcherRecentDistinctChunkCount: watcherRecentDistinctChunkCount,
                watcherFlowReadability: watcherFlowReadability,
                brainStoreWrites: brainStoreWrites
            )
        }

        func withWatcherProcessProbeResult(_ result: WatcherProcessProbeResult) -> DashboardStats {
            DashboardStats(
                chunkCount: chunkCount,
                enrichedChunkCount: enrichedChunkCount,
                failedEnrichmentCount: failedEnrichmentCount,
                skippedEnrichmentCount: skippedEnrichmentCount,
                pendingEnrichmentCount: pendingEnrichmentCount,
                enrichmentPercent: enrichmentPercent,
                enrichmentRatePerMinute: enrichmentRatePerMinute,
                databaseSizeBytes: databaseSizeBytes,
                recentActivityBuckets: recentActivityBuckets,
                recentAgentWriteBuckets: recentAgentWriteBuckets,
                agentWriteReadability: agentWriteReadability,
                recentWatcherWriteBuckets: recentWatcherWriteBuckets,
                recentEnrichmentBuckets: recentEnrichmentBuckets,
                recentWriteFiveMinuteCount: recentWriteFiveMinuteCount,
                recentEnrichmentFiveMinuteCount: recentEnrichmentFiveMinuteCount,
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                liveWindowMinutes: liveWindowMinutes,
                lastWriteAt: lastWriteAt,
                lastEnrichedAt: lastEnrichedAt,
                signalEligibleChunkCount: signalEligibleChunkCount,
                ftsEligibleChunkCount: ftsEligibleChunkCount,
                vectorIndexedChunkCount: vectorIndexedChunkCount,
                ftsIndexedChunkCount: ftsIndexedChunkCount,
                trigramIndexedChunkCount: trigramIndexedChunkCount,
                signalCoverageIsAvailable: signalCoverageIsAvailable,
                textCoverageIsAvailable: textCoverageIsAvailable,
                pendingStoreQueueDepth: pendingStoreQueueDepth,
                pendingStoreFlushQueueDepth: pendingStoreFlushQueueDepth,
                pendingStoreOldestQueuedAt: pendingStoreOldestQueuedAt,
                pendingStoreFlushRatePerMinute: pendingStoreFlushRatePerMinute,
                watcherHealth: watcherHealth,
                replayDebtBreakdown: replayDebtBreakdown,
                watcherProcessProbeResult: result,
                watcherRecentDistinctChunkCount: watcherRecentDistinctChunkCount,
                watcherFlowReadability: watcherFlowReadability,
                brainStoreWrites: brainStoreWrites
            )
        }

        func withWatcherHealth(_ health: WatcherHealthFileRead?) -> DashboardStats {
            DashboardStats(
                chunkCount: chunkCount,
                enrichedChunkCount: enrichedChunkCount,
                failedEnrichmentCount: failedEnrichmentCount,
                skippedEnrichmentCount: skippedEnrichmentCount,
                pendingEnrichmentCount: pendingEnrichmentCount,
                enrichmentPercent: enrichmentPercent,
                enrichmentRatePerMinute: enrichmentRatePerMinute,
                databaseSizeBytes: databaseSizeBytes,
                recentActivityBuckets: recentActivityBuckets,
                recentAgentWriteBuckets: recentAgentWriteBuckets,
                agentWriteReadability: agentWriteReadability,
                recentWatcherWriteBuckets: recentWatcherWriteBuckets,
                recentEnrichmentBuckets: recentEnrichmentBuckets,
                recentWriteFiveMinuteCount: recentWriteFiveMinuteCount,
                recentEnrichmentFiveMinuteCount: recentEnrichmentFiveMinuteCount,
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                liveWindowMinutes: liveWindowMinutes,
                lastWriteAt: lastWriteAt,
                lastEnrichedAt: lastEnrichedAt,
                signalEligibleChunkCount: signalEligibleChunkCount,
                ftsEligibleChunkCount: ftsEligibleChunkCount,
                vectorIndexedChunkCount: vectorIndexedChunkCount,
                ftsIndexedChunkCount: ftsIndexedChunkCount,
                trigramIndexedChunkCount: trigramIndexedChunkCount,
                signalCoverageIsAvailable: signalCoverageIsAvailable,
                textCoverageIsAvailable: textCoverageIsAvailable,
                pendingStoreQueueDepth: pendingStoreQueueDepth,
                pendingStoreFlushQueueDepth: pendingStoreFlushQueueDepth,
                pendingStoreOldestQueuedAt: pendingStoreOldestQueuedAt,
                pendingStoreFlushRatePerMinute: pendingStoreFlushRatePerMinute,
                watcherHealth: health,
                replayDebtBreakdown: replayDebtBreakdown,
                watcherProcessProbeResult: watcherProcessProbeResult,
                watcherRecentDistinctChunkCount: watcherRecentDistinctChunkCount,
                watcherFlowReadability: watcherFlowReadability,
                brainStoreWrites: brainStoreWrites
            )
        }

        func withSignalCoverage(_ coverage: SignalCoverageSnapshot) -> DashboardStats {
            DashboardStats(
                chunkCount: chunkCount,
                enrichedChunkCount: enrichedChunkCount,
                failedEnrichmentCount: failedEnrichmentCount,
                skippedEnrichmentCount: skippedEnrichmentCount,
                pendingEnrichmentCount: pendingEnrichmentCount,
                enrichmentPercent: enrichmentPercent,
                enrichmentRatePerMinute: enrichmentRatePerMinute,
                databaseSizeBytes: databaseSizeBytes,
                recentActivityBuckets: recentActivityBuckets,
                recentAgentWriteBuckets: recentAgentWriteBuckets,
                agentWriteReadability: agentWriteReadability,
                recentWatcherWriteBuckets: recentWatcherWriteBuckets,
                recentEnrichmentBuckets: recentEnrichmentBuckets,
                recentWriteFiveMinuteCount: recentWriteFiveMinuteCount,
                recentEnrichmentFiveMinuteCount: recentEnrichmentFiveMinuteCount,
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                liveWindowMinutes: liveWindowMinutes,
                lastWriteAt: lastWriteAt,
                lastEnrichedAt: lastEnrichedAt,
                signalEligibleChunkCount: coverage.eligibleChunkCount,
                ftsEligibleChunkCount: coverage.ftsEligibleChunkCount,
                vectorIndexedChunkCount: coverage.vectorIndexedChunkCount,
                ftsIndexedChunkCount: coverage.ftsIndexedChunkCount,
                trigramIndexedChunkCount: coverage.trigramIndexedChunkCount,
                signalCoverageIsAvailable: true,
                textCoverageIsAvailable: coverage.hasTextCounts,
                pendingStoreQueueDepth: pendingStoreQueueDepth,
                pendingStoreFlushQueueDepth: pendingStoreFlushQueueDepth,
                pendingStoreOldestQueuedAt: pendingStoreOldestQueuedAt,
                pendingStoreFlushRatePerMinute: pendingStoreFlushRatePerMinute,
                watcherHealth: watcherHealth,
                replayDebtBreakdown: replayDebtBreakdown,
                watcherProcessProbeResult: watcherProcessProbeResult,
                watcherRecentDistinctChunkCount: watcherRecentDistinctChunkCount,
                watcherFlowReadability: watcherFlowReadability,
                brainStoreWrites: brainStoreWrites
            )
        }

        var signalCoverageSnapshot: SignalCoverageSnapshot? {
            guard signalCoverageIsAvailable else { return nil }
            guard textCoverageIsAvailable else {
                return SignalCoverageSnapshot(
                    eligibleChunkCount: signalEligibleChunkCount, vectorIndexedChunkCount: vectorIndexedChunkCount)
            }
            return SignalCoverageSnapshot(
                eligibleChunkCount: signalEligibleChunkCount,
                ftsEligibleChunkCount: ftsEligibleChunkCount,
                vectorIndexedChunkCount: vectorIndexedChunkCount,
                ftsIndexedChunkCount: ftsIndexedChunkCount,
                trigramIndexedChunkCount: trigramIndexedChunkCount
            )
        }
    }

    struct PendingStoreQueueSnapshot: Sendable, Equatable {
        let depth: Int
        let oldestQueuedAt: Date?
        let identityKeys: Set<String>

        init(depth: Int, oldestQueuedAt: Date?, identityKeys: Set<String> = []) {
            self.depth = depth
            self.oldestQueuedAt = oldestQueuedAt
            self.identityKeys = identityKeys
        }

        func merged(with other: PendingStoreQueueSnapshot) -> PendingStoreQueueSnapshot {
            let oldest: Date?
            switch (oldestQueuedAt, other.oldestQueuedAt) {
            case (.some(let left), .some(let right)):
                oldest = min(left, right)
            case (.some(let left), .none):
                oldest = left
            case (.none, .some(let right)):
                oldest = right
            case (.none, .none):
                oldest = nil
            }
            let duplicateCount = identityKeys.intersection(other.identityKeys).count
            return PendingStoreQueueSnapshot(
                depth: max(0, depth + other.depth - duplicateCount),
                oldestQueuedAt: oldest,
                identityKeys: identityKeys.union(other.identityKeys)
            )
        }
    }

    struct ReplayDebtBreakdown: Sendable, Equatable {
        enum Source: String, Sendable, Equatable, CaseIterable {
            case pendingStores
            case durableQueue
            case repositoryFallback

            var label: String {
                switch self {
                case .pendingStores: return "pending stores"
                case .durableQueue: return "durable queue"
                case .repositoryFallback: return "repository fallback"
                }
            }
        }

        struct Component: Sendable, Equatable {
            let source: Source
            let snapshot: PendingStoreQueueSnapshot
            let readability: MetricEvidenceReadability
        }

        let pendingStores: Component
        let durableQueue: Component
        let repositoryFallback: Component

        var components: [Component] {
            [pendingStores, durableQueue, repositoryFallback]
        }

        var deduplicatedSnapshot: PendingStoreQueueSnapshot {
            pendingStores.snapshot
                .merged(with: durableQueue.snapshot)
                .merged(with: repositoryFallback.snapshot)
        }

        var deduplicatedTotal: Int { deduplicatedSnapshot.depth }
        var oldestQueuedAt: Date? { deduplicatedSnapshot.oldestQueuedAt }
        var isPartial: Bool { components.contains { !$0.readability.isReadable } }
        var unreadableSources: [Source] {
            components.compactMap { $0.readability.isReadable ? nil : $0.source }
        }

        var detailText: String {
            var parts = components.map { "\($0.source.label): \($0.snapshot.depth)" }
            parts.append("deduplicated total: \(deduplicatedTotal)")
            if isPartial {
                parts.append("partial; unreadable: \(unreadableSources.map(\.label).joined(separator: ", "))")
            }
            return parts.joined(separator: "; ")
        }

        static func legacy(totalDepth: Int, pendingStoreDepth: Int, oldestQueuedAt: Date?) -> ReplayDebtBreakdown {
            let pending = PendingStoreQueueSnapshot(
                depth: pendingStoreDepth,
                oldestQueuedAt: oldestQueuedAt
            )
            let fallback = PendingStoreQueueSnapshot(
                depth: max(totalDepth - pendingStoreDepth, 0),
                oldestQueuedAt: oldestQueuedAt
            )
            return ReplayDebtBreakdown(
                pendingStores: Component(source: .pendingStores, snapshot: pending, readability: .readable),
                durableQueue: Component(
                    source: .durableQueue,
                    snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                    readability: .readable
                ),
                repositoryFallback: Component(
                    source: .repositoryFallback,
                    snapshot: fallback,
                    readability: .readable
                )
            )
        }
    }

    /// The pipeline series (all commits / agent stores / JSONL watcher / enrichment)
    /// bucketed over an ARBITRARY window — the data primitive behind the shared
    /// Live(30m)/3h/24h selector. Unlike `DashboardStats` (which is pinned to the
    /// resting window), this is a lightweight windowed re-fetch the dashboard
    /// asks for when the timeframe changes, so 3h/24h show REAL historical DB
    /// data rather than relabeling the live buckets.
    struct PipelineWindowBuckets: Sendable, Equatable {
        let activityWindowMinutes: Int
        let bucketCount: Int
        let allWriteBuckets: [Int]
        let agentWriteBuckets: [Int]
        let agentWriteReadability: MetricEvidenceReadability = .readable
        let watcherWriteBuckets: [Int]
        let enrichmentBuckets: [Int]
        let watcherFlowReadability: MetricEvidenceReadability

        let allWriteContract = DashboardMetricContract.chunkRows
        let agentWriteContract = DashboardMetricContract.agentOriginChunks
        let watcherWriteContract = DashboardMetricContract.watcherIngestedChunks

        var allWriteTotal: Int { allWriteBuckets.reduce(0, +) }
        var agentTotal: Int { agentWriteBuckets.reduce(0, +) }
        var watcherTotal: Int { watcherWriteBuckets.reduce(0, +) }
        var enrichmentTotal: Int { enrichmentBuckets.reduce(0, +) }
    }

    private struct WatcherIngestSnapshot {
        let buckets: [Int]
        let readability: MetricEvidenceReadability

        var total: Int { buckets.reduce(0, +) }
    }

    struct SubscriberRecord: Sendable {
        let agentID: String
        let generation: Int
        let connectionState: String
        let tags: [String]
        let lastDeliveredSeq: Int64
        let lastAckedSeq: Int64
        let lastConnectedAt: String?
        let disconnectedAt: String?
    }

    struct StoredChunk: Sendable, Equatable {
        let chunkID: String
        let rowID: Int64
        let contentIntegrity: StoredContentIntegrity?
        /// Which write actually happened. Without it a suppressed duplicate is
        /// indistinguishable from a fresh insert, which is what had agents
        /// re-storing the same memory.
        let outcome: StoreOutcome

        init(
            chunkID: String,
            rowID: Int64,
            contentIntegrity: StoredContentIntegrity?,
            outcome: StoreOutcome = .stored
        ) {
            self.chunkID = chunkID
            self.rowID = rowID
            self.contentIntegrity = contentIntegrity
            self.outcome = outcome
        }
    }

    struct StoredContentIntegrity: Sendable, Equatable {
        let expectedCharacters: Int
        let storedCharacters: Int
        let expectedBytes: Int
        let storedBytes: Int
    }

    struct StoredChunkDetails: Sendable, Equatable {
        let content: String
        let contentUTF8: Data
        let tags: [String]
        let importance: Int

        init(content: String, contentUTF8: Data? = nil, tags: [String], importance: Int) {
            self.content = content
            self.contentUTF8 = contentUTF8 ?? Data(content.utf8)
            self.tags = tags
            self.importance = importance
        }
    }

    struct FlushedPendingStore: Sendable {
        let storedChunk: StoredChunk
        /// The queued item's own tags, scrubbed and masked. A repeat's row can hold others.
        let tags: [String]
    }

    enum StoreWriteOutcome: Sendable, Equatable {
        case stored(StoredChunk)
        case queued(queueID: String, queuedAt: String, chunkID: String, reason: String)
    }

    struct PendingStoreItem: Codable, Sendable {
        let content: String
        let tags: [String]
        let importance: Int
        let source: String
        let project: String?
        let queueID: String?
        let supersedes: String?
        let queuedAt: String?
        let telemetry: DeferredStoreTelemetry.Origin?
        let createdAt: String?
        let chunkID: String?
        let conversationID: String?
        // Providers redacted when the item was queued. The queued content is
        // already scrubbed, so replay would otherwise find nothing to record.
        let secretScrubRedactions: [String]?
        let secretScrubQuarantineCount: Int?
        // #655 Part B: the caller's self-reported model. Absent on records queued
        // before this field existed, which replay exactly as they did before.
        let callerModel: String?
        /// Present once content and tags went through the personal-number mask, so a replay
        /// does not run it again. Never written while the mask is off.
        let numbersMasked: Bool?

        enum CodingKeys: String, CodingKey {
            case content
            case tags
            case importance
            case source
            case project
            case supersedes
            case queueID = "queue_id"
            case queuedAt = "queued_at"
            case telemetry
            case createdAt = "created_at"
            case chunkID = "chunk_id"
            case conversationID = "conversation_id"
            case secretScrubRedactions = "secret_scrub_redactions"
            case secretScrubQuarantineCount = "secret_scrub_quarantine_count"
            case callerModel = "caller_model"
            case numbersMasked = "numbers_masked"
        }

        init(
            content: String,
            tags: [String],
            importance: Int,
            source: String,
            project: String? = nil,
            queueID: String? = nil,
            queuedAt: String? = nil,
            telemetry: DeferredStoreTelemetry.Origin? = nil,
            createdAt: String? = nil,
            chunkID: String? = nil,
            conversationID: String? = nil,
            secretScrubRedactions: [String]? = nil,
            secretScrubQuarantineCount: Int? = nil,
            callerModel: String? = nil,
            numbersMasked: Bool? = nil,
            supersedes: String? = nil
        ) {
            self.content = content
            self.tags = tags
            self.importance = importance
            self.source = source
            self.project = project
            self.supersedes = supersedes
            self.queueID = queueID
            self.queuedAt = queuedAt
            self.telemetry = telemetry
            self.createdAt = createdAt
            self.chunkID = chunkID
            self.conversationID = conversationID
            self.secretScrubRedactions = secretScrubRedactions
            self.secretScrubQuarantineCount = secretScrubQuarantineCount
            self.callerModel = BrainDatabase.normalizedCallerModel(callerModel)
            self.numbersMasked = numbersMasked
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            content = try container.decode(String.self, forKey: .content)
            tags = try container.decodeIfPresent([String].self, forKey: .tags) ?? []
            importance = try container.decodeIfPresent(Int.self, forKey: .importance) ?? 5
            source = try container.decodeIfPresent(String.self, forKey: .source) ?? "mcp"
            project = try container.decodeIfPresent(String.self, forKey: .project)
            supersedes = try container.decodeIfPresent(String.self, forKey: .supersedes)
            // Distinguish a missing member from an explicit null when pinning
            // the raw JSON. A duplicate member could give readers different IDs.
            queueID = container.contains(.queueID)
                ? (try container.decodeIfPresent(String.self, forKey: .queueID) ?? "") : nil
            queuedAt = try container.decodeIfPresent(String.self, forKey: .queuedAt)
            telemetry = try container.decodeIfPresent(DeferredStoreTelemetry.Origin.self, forKey: .telemetry)
            createdAt = try container.decodeIfPresent(String.self, forKey: .createdAt)
            chunkID = try container.decodeIfPresent(String.self, forKey: .chunkID)
            conversationID = try container.decodeIfPresent(String.self, forKey: .conversationID)
            secretScrubRedactions = try container.decodeIfPresent([String].self, forKey: .secretScrubRedactions)
            secretScrubQuarantineCount = try container.decodeIfPresent(Int.self, forKey: .secretScrubQuarantineCount)
            // Lenient on purpose: a malformed model on a queued line drops the model,
            // never the memory. A strict decode would strand the whole line.
            callerModel = BrainDatabase.normalizedCallerModel(
                try? container.decodeIfPresent(String.self, forKey: .callerModel)
            )
            numbersMasked = try? container.decodeIfPresent(Bool.self, forKey: .numbersMasked)
        }

        /// This item with content and tags scrubbed and the findings folded in.
        /// Idempotent, so it is safe on an item that was scrubbed when queued.
        func scrubbed() -> PendingStoreItem {
            var metadata: [String: Any] = [:]
            if let secretScrubRedactions { metadata["secret_scrub_redactions"] = secretScrubRedactions }
            if let secretScrubQuarantineCount { metadata["secret_scrub_quarantine_count"] = secretScrubQuarantineCount }
            let result = SecretScrubber.scrubForStorage(
                content: content, tags: tags, metadata: metadata,
                numbersMasked: numbersMasked == true ? [.content, .tags] : []
            )
            return PendingStoreItem(
                content: result.content,
                tags: result.tags,
                importance: importance,
                source: source,
                project: project,
                queueID: queueID,
                queuedAt: queuedAt,
                telemetry: telemetry,
                createdAt: createdAt,
                chunkID: chunkID,
                conversationID: conversationID,
                secretScrubRedactions: result.metadata["secret_scrub_redactions"] as? [String],
                secretScrubQuarantineCount: result.metadata["secret_scrub_quarantine_count"] as? Int,
                // The mark below does not cover this one, so it is masked every time.
                callerModel: callerModel.map(PersonalNumberMask.forStorage),
                numbersMasked: numbersMasked == true || PersonalNumberMask.isEnabled ? true : nil,
                supersedes: supersedes
            )
        }

        /// The findings as store() metadata, so a replayed row records them too.
        var scrubMetadata: [String: Any] {
            var metadata: [String: Any] = [:]
            if let secretScrubRedactions { metadata["secret_scrub_redactions"] = secretScrubRedactions }
            if let secretScrubQuarantineCount { metadata["secret_scrub_quarantine_count"] = secretScrubQuarantineCount }
            return metadata
        }

        /// Everything a replayed row records: scrub findings plus caller model provenance,
        /// so a replayed row carries the same metadata a direct store would have.
        var replayMetadata: [String: Any] {
            scrubMetadata.merging(BrainDatabase.callerModelMetadata(callerModel)) { current, _ in current }
        }
    }

    /// Longest caller-reported model accepted, in Unicode scalars. Mirrors the
    /// `caller_model` maxLength advertised on the brain_store inputSchema.
    static let callerModelMaxLength = 128

    /// The caller's self-reported model, trimmed, or nil when it cannot be trusted as one.
    /// Nothing is inferred: absent, blank, over-long, control/format characters, the
    /// `<synthetic>` placeholder, or anything the secret scrubber would touch → unknown.
    static func normalizedCallerModel(_ raw: String?) -> String? {
        guard let model = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !model.isEmpty else {
            return nil
        }
        guard model.unicodeScalars.count <= callerModelMaxLength, model != "<synthetic>" else {
            return nil
        }
        for scalar in model.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .control, .format, .lineSeparator, .paragraphSeparator, .surrogate, .privateUse, .unassigned:
                return nil
            default:
                continue
            }
        }
        let scrubbed = SecretScrubber.scrub(model)
        guard scrubbed.text == model, scrubbed.quarantineCount == 0 else {
            return nil
        }
        return model
    }

    /// Authoring-model provenance for a brain_store row. Written only when the caller
    /// supplied a valid model; never the enrichment_model / enrichment_backend columns.
    static func callerModelMetadata(_ raw: String?) -> [String: Any] {
        guard let model = normalizedCallerModel(raw) else { return [:] }
        return ["model": model, "model_source": "caller_self_reported"]
    }

    private var db: OpaquePointer?
    private let path: String
    /// dev/inode of the file this connection opened, captured right after open. A later path
    /// check compares against THIS, never against whatever the pathname names at request time.
    private(set) var openedFileIdentity: FileIdentity?
    private let openConfiguration: OpenConfiguration
    // Keep every handle borrow locked until its statements are finalized; close()
    // takes this same lock. Recursive because reads also run inside transactions.
    private let transactionLock = NSRecursiveLock()
    private var explicitTransactionIsOpen = false
    private var injectionRecipientIdentityCache: [String: InjectionRecipientIdentity] = [:]
    private var injectionRecipientIdentityCacheLoadedAt = Date.distantPast
    var failNextStoreAfterInsertForTesting = false
    var failNextStoreWithBusyForTesting = false
    var pendingStoreSyncForTesting: ((Int32) throws -> Void)?
    var pendingStoreDirectorySyncForTesting: ((URL) throws -> Void)?
    /// Replaces the barrier that makes replayed commits durable before the queue drops their rows.
    var pendingStoreReplayDurabilityBarrierForTesting: (() throws -> Void)?
#if DEBUG
    /// Runs inside the durability barrier after it resolved SQLite's file handle and before it
    /// calls xSync on it: the exact window a concurrent close() must not be able to free it in.
    var commitDurabilityBarrierWillSyncForTesting: (() throws -> Void)?
    func hasStoredQueuedItemForTesting(queueID: String) throws -> Bool {
        try hasStoredQueuedItem(queueID: queueID)
    }
    /// True when another thread holds transactionLock, the lock close() needs to free the handle.
    func transactionLockIsHeldElsewhereForTesting() -> Bool {
        guard transactionLock.try() else { return true }
        transactionLock.unlock()
        return false
    }
    var observeStorePolicyForTesting: ((Int32, Int) -> Void)?
    @TaskLocal static var appendWaitingForTesting: (@Sendable () -> Void)?
    @TaskLocal static var afterOpenForTesting: (@Sendable () throws -> Void)?
    var beforeSchemaForTesting: ((BrainDatabase) throws -> Void)?
    var onStoreTransactionForTesting: (() -> Void)?
    var onBackupStagingCreatedForTesting: (() -> Void)?
#endif
    private static let pendingStoreFileLock = NSLock()
    /// Queue folders this process has locked a queue in. One of them that is missing was moved or deleted.
    private final class SeenFolders: @unchecked Sendable {
        private let lock = NSLock()
        private var paths = Set<String>()
        func contains(_ folder: URL) -> Bool { lock.withLock { paths.contains(folder.standardizedFileURL.path) } }
        func insert(_ folder: URL) { lock.withLock { _ = paths.insert(folder.standardizedFileURL.path) } }
    }
    private static let queueFoldersSeen = SeenFolders()
    // The file mutex is process-wide. A waiter must be visible without taking
    // that mutex, including when the append uses a different database handle.
    private final class AppendWaiters: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        func enter() { lock.withLock { count += 1 } }
        func leave() { lock.withLock { count -= 1 } }
        var isWaiting: Bool { lock.withLock { count > 0 } }
    }
    private static let appendWaiters = AppendWaiters()
    private var openState = false
    private(set) var isOpen: Bool {
        get {
            transactionLock.lock()
            defer { transactionLock.unlock() }
            return openState
        }
        set {
            transactionLock.lock()
            defer { transactionLock.unlock() }
            openState = newValue
        }
    }
    private(set) var lastOpenError: Error?
    private static let maximumConversationContextPerSide = 40
    /// Mirrors src/brainlayer/source_visibility.py (OPT_IN_ / ALWAYS_HIDDEN_SOURCE_CLASSES).
    static let optInHiddenSourceClasses = ["desktop", SearchResult.thinkingSourceClass]
    static let alwaysHiddenSourceClasses = ["brain-worker"]
    private static let maximumConversationContentCharacters = 4_000

    init(path: String, openConfiguration: OpenConfiguration = OpenConfiguration()) {
        self.path = path
        self.openConfiguration = openConfiguration
        openAndConfigure()
    }

    struct MissingStore: LocalizedError {
        let path: String
        var errorDescription: String? {
            var info = stat()
            let reason = stat(path, &info) != 0 ? "is missing" :
                (info.st_size == 0 ? "is empty" : "is not a BrainLayer store")
            return "The file at \(path) \(reason). Nothing in the database was changed. "
                + "See docs/backup-strategy.md to start fresh or restore a backup (move -wal and -shm aside first)."
        }
    }

    // Share the drain's empty sentinel. Only ENOENT permits bootstrap, never
    // an inaccessible marker or a dangling link.
    static func hasStoreMarker(_ path: String) -> Bool {
        guard path != ":memory:" else { return false }
        var info = stat()
        return lstat(path + ".drain-seen", &info) == 0 || errno != ENOENT
    }

    static func storeFileMissing(_ path: String) -> Bool {
        var info = stat()
        return stat(path, &info) != 0 || info.st_size == 0
    }

    private var marked = false

    private func rememberExistingStore() throws {
        do { try rememberStore() }
        catch DBError.storeChanged { throw DBError.storeChanged }
        catch {
            NSLog("[BrainBar] Store at %@ is open but unmarked. Will retry on save: %@", path, String(describing: error))
        }
    }

    private func rememberStore() throws {
        guard !marked, !openConfiguration.readOnly, path != ":memory:" else { return }
        guard currentFileIdentity != nil else { throw DBError.storeChanged }
        let fd = Darwin.open(path + ".drain-seen", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
        if fd >= 0 {
            Darwin.close(fd)
            try Self.syncQueueDirectory(URL(fileURLWithPath: path).deletingLastPathComponent())
        } else if errno != EEXIST {
            throw DBError.exec(SQLITE_IOERR, "Could not mark the store at \(path)")
        }
        marked = true
    }

    private func openAndConfigure() {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        do {
            // Never label a handle with a replacement's identity. On first creation
            // reopen the new file so even that handle has two matching observations.
            marked = false
            for attempt in 0..<3 {
                let before = FileIdentity(path: path)
                marked = marked || Self.hasStoreMarker(path)
                if marked && (before == nil || Self.storeFileMissing(path)) { throw MissingStore(path: path) }
                let create = attempt == 0 && !marked && before == nil && !openConfiguration.readOnly
                if attempt > 0 && before == nil { continue }
                do {
                    db = try openConnection(path: path, create: create)
                } catch {
                    if before != FileIdentity(path: path) { continue }
                    throw error
                }
#if DEBUG
                try Self.afterOpenForTesting?()
#endif
                if path == ":memory:" { break }
                let after = FileIdentity(path: path)
                if let before, before == after {
                    openedFileIdentity = before
                    break
                }
                sqlite3_close(db)
                db = nil
            }
            guard db != nil else { throw DBError.storeChanged }
            // Check before journal_mode=WAL can initialize a zero-byte file.
            if marked {
                sqlite3_busy_timeout(db, openConfiguration.busyTimeoutMillis)
                guard try scalarInt("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks')") == 1
                else { throw MissingStore(path: path) }
            }
            NSLog("[BrainBar] Connection opened, configuring...")
            try configureConnection(db)
#if DEBUG
            try beforeSchemaForTesting?(self)
#endif
            NSLog("[BrainBar] Connection configured, checking schema...")
            if openConfiguration.readOnly {
                NSLog("[BrainBar] Read-only connection - skipping schema migration checks")
                lastOpenError = nil
                isOpen = true
                return
            }
            // Leave planner statistics to ordinary Python opens. A limited ANALYZE
            // can replace accurate estimates and keep optimize from collecting them.
            // AIDEV-NOTE: Skip ensureSchema if chunks table already exists (Python creates all tables).
            // CREATE TABLE IF NOT EXISTS still acquires a RESERVED lock which blocks on watch agent.
            if try tableExists("chunks") {
                NSLog("[BrainBar] Schema already exists — skipping ensureSchema")
                if openConfiguration.runMigrations {
                    try ensureMigrations()
                } else {
                    NSLog("[BrainBar] Startup migrations disabled for this connection")
                }
            } else {
                guard !marked else { throw MissingStore(path: path) }
                try ensureSchema()
                NSLog("[BrainBar] Schema created")
            }
            if !marked, try scalarInt("SELECT EXISTS(SELECT 1 FROM chunks)") != 0 {
                try rememberExistingStore()
            }
            lastOpenError = nil
            isOpen = true
            NSLog("[BrainBar] Database ready")
        } catch {
            if let db {
                sqlite3_close(db)
                self.db = nil
            }
            openedFileIdentity = nil
            isOpen = false
            lastOpenError = error
            NSLog("[BrainBar] Failed to open/configure database at %@: %@", path, String(describing: error))
        }
    }

    func reopenIfNeeded() {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard !isOpen else { return }
        openAndConfigure()
    }

    // tableExists defined at line ~237 (existing method)

    private func ensureSchema() throws {
        if (try? tableExists("chunks")) != true {
            try execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    source_file TEXT NOT NULL DEFAULT 'brainbar',
                    project TEXT,
                    content_type TEXT DEFAULT 'assistant_text',
                    value_type TEXT,
                    char_count INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'claude_code',
                    sender TEXT,
                    language TEXT,
                    conversation_id TEXT,
                    position INTEGER,
                    context_summary TEXT,
                    tags TEXT DEFAULT '[]',
                    tag_confidence REAL,
                    summary TEXT,
                    preview_text TEXT,
                    resolved_query TEXT,
                    key_facts TEXT,
                    resolved_queries TEXT,
                    importance REAL DEFAULT 5,
                    intent TEXT,
                    enriched_at TEXT,
                    enrich_status TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    aggregated_into TEXT,
                    brick_id TEXT,
                    source_uri TEXT,
                    status TEXT DEFAULT 'active',
                    ingested_at INTEGER,
                    topic_cluster TEXT,
                    content_hash TEXT,
                    chunk_origin TEXT DEFAULT 'user_explicit',
                    seen_count INTEGER DEFAULT 1,
                    last_seen_at TEXT,
                    content_class TEXT DEFAULT 'knowledge',
                    dedupe_hash TEXT,
                    simhash TEXT,
                    simhash_band_0 TEXT,
                    simhash_band_1 TEXT,
                    simhash_band_2 TEXT,
                    simhash_band_3 TEXT
                )
            """)
        }

        try ensureChunkColumns()
        try ensurePreviewTextTriggers()
        try rebuildFTSTableIfNeeded()
        try rebuildTrigramFTSTable()
        try backfillPreviewText()

        try execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_created_at
            ON chunks(created_at)
        """)
        try execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_enrich_status
            ON chunks(enrich_status)
        """)

        try ensurePendingStoreQueueIndex()

        try ensureAuxiliarySchema()
    }

    private func ensureAuxiliarySchema() throws {
        try execute("""
            CREATE TABLE IF NOT EXISTS brainbar_agents (
                agent_id TEXT PRIMARY KEY,
                generation INTEGER NOT NULL DEFAULT 1,
                connection_state TEXT NOT NULL DEFAULT 'disconnected',
                last_connected_at TEXT,
                disconnected_at TEXT,
                last_delivered_seq INTEGER NOT NULL DEFAULT 0,
                last_acked_seq INTEGER NOT NULL DEFAULT 0
            )
        """)

        try execute("""
            CREATE TABLE IF NOT EXISTS brainbar_subscriptions (
                agent_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                subscribed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                PRIMARY KEY (agent_id, tag),
                FOREIGN KEY (agent_id) REFERENCES brainbar_agents(agent_id) ON DELETE CASCADE
            ) WITHOUT ROWID
        """)

        try execute("""
            CREATE INDEX IF NOT EXISTS idx_brainbar_subscriptions_tag
            ON brainbar_subscriptions(tag)
        """)

        try execute("""
            CREATE TABLE IF NOT EXISTS kg_entities (
                id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                name TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                description TEXT,
                importance REAL DEFAULT 0.5,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE(entity_type, name)
            )
        """)
        try ensureKGEntityColumns()

        try execute("""
            CREATE TABLE IF NOT EXISTS kg_relations (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                properties TEXT DEFAULT '{}',
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE(source_id, target_id, relation_type)
            )
        """)
        try ensureKGRelationColumns()

        try execute("""
            CREATE TABLE IF NOT EXISTS kg_entity_chunks (
                entity_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                relevance REAL DEFAULT 1.0,
                PRIMARY KEY (entity_id, chunk_id)
            )
        """)

        try execute("""
            CREATE TABLE IF NOT EXISTS kg_entity_aliases (
                alias TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                alias_type TEXT DEFAULT 'name',
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                valid_from TEXT,
                valid_to TEXT,
                PRIMARY KEY (alias, entity_id)
            )
        """)

        try execute("""
            CREATE INDEX IF NOT EXISTS idx_kg_ec_entity
            ON kg_entity_chunks(entity_id)
        """)

        try execute("""
            CREATE INDEX IF NOT EXISTS idx_kg_alias_lookup
            ON kg_entity_aliases(alias COLLATE NOCASE)
        """)

        try execute("""
            CREATE INDEX IF NOT EXISTS idx_kg_alias_entity
            ON kg_entity_aliases(entity_id)
        """)

        try execute("""
            CREATE TABLE IF NOT EXISTS injection_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                query TEXT NOT NULL,
                chunk_ids TEXT NOT NULL DEFAULT '[]',
                token_count INTEGER NOT NULL DEFAULT 0,
                mode TEXT NOT NULL DEFAULT 'normal'
            )
        """)

        try execute("""
            CREATE INDEX IF NOT EXISTS idx_injection_events_session_timestamp
            ON injection_events(session_id, timestamp DESC)
        """)
        try ensureInjectionEventColumns()

        // Filtered VIEW excludes co_occurs_with noise from KG queries
        try execute("""
            CREATE VIEW IF NOT EXISTS kg_relations_typed AS
            SELECT id, source_id, target_id, relation_type, properties, created_at
            FROM kg_relations
            WHERE relation_type != 'co_occurs_with'
        """)
    }

    /// Lightweight migrations that run even when the full schema already exists.
    /// Safe to call repeatedly — all statements use IF NOT EXISTS.
    private func ensureMigrations() throws {
        // PR 1: Filtered VIEW for KG relations (excludes co_occurs_with)
        try execute("""
            CREATE VIEW IF NOT EXISTS kg_relations_typed AS
            SELECT id, source_id, target_id, relation_type, properties, created_at
            FROM kg_relations
            WHERE relation_type != 'co_occurs_with'
        """)

        try ensureChunkColumns()
        try execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_enrich_status
            ON chunks(enrich_status)
        """)
        try ensurePendingStoreQueueIndex()
        try ensureKGEntityColumns()
        try ensureKGRelationColumns()
        try ensureKGEntityAliasTable()
        try ensureInjectionEventColumns()
        try rebuildFTSTableIfNeeded()
        try rebuildTrigramFTSTableIfNeeded()
    }

    func close() {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        if let db {
            sqlite3_close(db)
            self.db = nil
        }
        openedFileIdentity = nil
        isOpen = false
    }

    struct FileIdentity: Equatable {
        let device: Int64
        let inode: Int64

        init?(path: String) {
            var info = stat()
            guard stat(path, &info) == 0 else { return nil }
            device = Int64(info.st_dev)
            inode = Int64(info.st_ino)
        }
    }

    var databasePath: String { path }
    static let storeChangedMessage = "Database not available. The store file changed or is missing. Restart BrainBar after restoring the store."
    static let backupIdentityMismatchPrefix = "BrainBar database identity mismatch"

    /// Why `expectedPath` is not the database this connection has open, or nil when it is.
    /// The open file must still be at the served path (not moved, replaced or unlinked), and
    /// `expectedPath` must name that same dev/inode. A missing path never matches.
    func openDatabaseIdentityMismatch(expectedPath: String) -> String? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let opened = openedFileIdentity else { return "the open database identity is unknown" }
        guard FileIdentity(path: path) == opened else {
            return "the open database was moved, replaced or unlinked from \(path) since it was opened"
        }
        let candidate = expectedPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if candidate.utf8.elementsEqual(path.utf8) { return nil } // The served path was just checked.
        guard !candidate.isEmpty, FileIdentity(path: candidate) == opened else {
            return "expected_db_path \(expectedPath) is not the open database"
        }
        return nil
    }

    // A restored file can still be incomplete. Leave all handles in place until the original
    // returns or the server supplies fresh connections. Never run startup CREATE/migrations here.
    var currentFileIdentity: FileIdentity? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard openDatabaseIdentityMismatch(expectedPath: path) == nil else { return nil }
        return openedFileIdentity
    }

    // SQLite can notice a rename before the next explicit identity check, even at BEGIN.
    // Only classify failures from the database itself, never I/O on the queue or backup files.
    private func sqliteFailure(_ error: DBError) -> DBError {
        guard let code = error.sqliteCode, code & 0xff == SQLITE_IOERR else { return error }
        return currentFileIdentity == nil ? .storeChanged : error
    }

    func vacuumInto(targetPath: String, expectedDatabasePath: String? = nil) throws -> Int64 {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        if let expectedDatabasePath, let mismatch = openDatabaseIdentityMismatch(expectedPath: expectedDatabasePath) {
            throw DBError.exec(SQLITE_MISUSE, "\(Self.backupIdentityMismatchPrefix): \(mismatch)")
        }
        let trimmedTarget = targetPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedTarget.isEmpty else {
            throw DBError.exec(SQLITE_MISUSE, "target_path is required")
        }

        let targetURL = URL(fileURLWithPath: trimmedTarget).standardizedFileURL
        let sourceURL = URL(fileURLWithPath: path).standardizedFileURL
        guard targetURL.path != sourceURL.path else {
            throw DBError.exec(SQLITE_MISUSE, "refusing to VACUUM INTO the live database path")
        }

        try FileManager.default.createDirectory(
            at: targetURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        guard !FileManager.default.fileExists(atPath: targetURL.path) else {
            throw DBError.exec(SQLITE_CANTOPEN, "backup target already exists: \(targetURL.path)")
        }
        let completionMarkerURL = URL(fileURLWithPath: targetURL.path + ".complete")
        guard !FileManager.default.fileExists(atPath: completionMarkerURL.path) else {
            throw DBError.exec(SQLITE_CANTOPEN, "backup completion marker already exists: \(completionMarkerURL.path)")
        }

        // VACUUM creates its file inside this writer's exclusive private directory. Acquire
        // and pin that inode before publishing any caller-visible raw or completion receipt.
        let staging = targetURL.deletingLastPathComponent()
            .appendingPathComponent(".brainbar-vacuum-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700]
        )
        let stagedRaw = staging.appendingPathComponent("raw.db")
        var rawFD: Int32 = -1
        var owned = stat()
        let stagedReceipt = staging.appendingPathComponent("receipt.json")
        var receiptIdentity: FileIdentity?
        let ownerURL = staging.appendingPathComponent("owner.json")
        var ownerIdentity: FileIdentity?
        defer {
            var current = stat()
            if rawFD >= 0, lstat(stagedRaw.path, &current) == 0,
               current.st_dev == owned.st_dev, current.st_ino == owned.st_ino {
                unlink(stagedRaw.path)
            }
            if let receiptIdentity, FileIdentity(path: stagedReceipt.path) == receiptIdentity {
                unlink(stagedReceipt.path)
            }
            if let ownerIdentity, FileIdentity(path: ownerURL.path) == ownerIdentity,
               lstat(stagedRaw.path, &current) != 0, errno == ENOENT {
                unlink(ownerURL.path)
            }
            // Never recursively remove unexpected entries, including a peer replacement.
            if rmdir(staging.path) != 0 {
                NSLog("[BrainBar] Retaining unconfirmed private backup files at %@", staging.path)
            }
            if rawFD >= 0 { Darwin.close(rawFD) }
        }
        // A disconnect does not stop SQLite. Bind an interrupted private copy to
        // this kernel process birth and the exact attempt that reserved its growth.
        var process = proc_bsdinfo()
        let size = Int32(MemoryLayout.size(ofValue: process))
        guard proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &process, size) == size else {
            throw DBError.exec(SQLITE_IOERR, "unable to identify private backup writer")
        }
        let owner: [String: Any] = [
            "pid": getpid(), "start": "\(process.pbi_start_tvsec):\(process.pbi_start_tvusec)",
            "target": targetURL.lastPathComponent,
        ]
        try JSONSerialization.data(withJSONObject: owner, options: .sortedKeys)
            .write(to: ownerURL, options: .withoutOverwriting)
        ownerIdentity = FileIdentity(path: ownerURL.path)
#if DEBUG
        onBackupStagingCreatedForTesting?()
#endif

        var stmt: OpaquePointer?
        let prepareRC = sqlite3_prepare_v2(db, "VACUUM INTO ?", -1, &stmt, nil)
        guard prepareRC == SQLITE_OK, let stmt else { throw DBError.prepare(prepareRC) }
        defer { sqlite3_finalize(stmt) }

        bindText(stagedRaw.path, to: stmt, index: 1)
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_DONE else {
            throw DBError.exec(stepRC, String(cString: sqlite3_errmsg(db)))
        }

        rawFD = open(stagedRaw.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard rawFD >= 0, fstat(rawFD, &owned) == 0 else {
            throw DBError.exec(SQLITE_IOERR, "unable to pin private backup target; retained at \(stagedRaw.path)")
        }
        var written = stat()
        var named = stat()
        guard fstat(rawFD, &written) == 0, written.st_size > 0,
              lstat(stagedRaw.path, &named) == 0,
              named.st_dev == owned.st_dev, named.st_ino == owned.st_ino else {
            throw DBError.exec(SQLITE_IOERR, "private backup target identity changed")
        }
        try syncBackupTarget(targetURL, fileDescriptor: rawFD)
        try FileManager.default.linkItem(at: stagedRaw, to: targetURL)
        let receipt: [String: Any] = [
            "schema_version": 1, "target_path": targetURL.path,
            "target_dev": Int64(owned.st_dev), "target_ino": Int64(owned.st_ino)
        ]
        try JSONSerialization.data(withJSONObject: receipt, options: .sortedKeys)
            .write(to: stagedReceipt, options: .withoutOverwriting)
        receiptIdentity = FileIdentity(path: stagedReceipt.path)
        try FileManager.default.linkItem(at: stagedReceipt, to: completionMarkerURL)
        try syncBackupTarget(targetURL, fileDescriptor: rawFD)
        return Int64(written.st_size)
    }

    private func syncBackupTarget(_ targetURL: URL, fileDescriptor: Int32) throws {
        guard fsync(fileDescriptor) == 0 else {
            throw DBError.exec(SQLITE_IOERR, "unable to fsync backup target: \(targetURL.path)")
        }

        let directoryURL = targetURL.deletingLastPathComponent()
        let directoryDescriptor = open(directoryURL.path, O_RDONLY | O_CLOEXEC)
        guard directoryDescriptor >= 0 else {
            throw DBError.exec(SQLITE_IOERR, "unable to open backup directory for fsync: \(directoryURL.path)")
        }
        defer { Darwin.close(directoryDescriptor) }
        guard fsync(directoryDescriptor) == 0 else {
            throw DBError.exec(SQLITE_IOERR, "unable to fsync backup directory: \(directoryURL.path)")
        }
    }

    private static let allowedPragmas: Set<String> = [
        "journal_mode", "journal_size_limit", "wal_autocheckpoint", "busy_timeout", "cache_size", "synchronous",
        "wal_checkpoint", "page_count", "page_size", "freelist_count"
    ]

    func pragma(_ name: String) throws -> String {
        guard Self.allowedPragmas.contains(name) else {
            throw DBError.invalidPragma(name)
        }
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "PRAGMA \(name)", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        let step = sqlite3_step(stmt)
        guard step == SQLITE_ROW else {
            guard step == SQLITE_DONE else { throw sqliteFailure(.step(step)) }
            throw DBError.noResult
        }
        guard let cStr = sqlite3_column_text(stmt, 0) else { throw DBError.noResult }
        return String(cString: cStr)
    }

    func tableExists(_ name: String) throws -> Bool {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let sql = "SELECT count(*) FROM sqlite_master WHERE type IN ('table','view') AND name = ?"
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        bindText(name, to: stmt, index: 1)
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW else { throw sqliteFailure(.step(stepRC)) }
        return sqlite3_column_int(stmt, 0) > 0
    }

    func insertChunk(
        id: String,
        content: String,
        sessionId: String,
        project: String,
        contentType: String,
        importance: Int,
        sender: String? = nil,
        tags: String = "[]",
        createdAt: String? = nil
    ) throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        if try !tableExists("chunks") {
            guard !marked else { throw MissingStore(path: path) }
            try ensureSchema()
        }
        if !marked, try scalarInt("SELECT EXISTS(SELECT 1 FROM chunks)") != 0 {
            try rememberExistingStore()
        } else {
            try rememberStore()
        }
        let createdAt = createdAt ?? Self.timestamp()
        let sql = """
            INSERT OR REPLACE INTO chunks (
                id, content, metadata, source_file, project, content_type,
                importance, conversation_id, sender, char_count, tags, summary,
                preview_text, created_at, brick_id, source_uri, status, ingested_at
            )
            VALUES (?, ?, '{}', 'brainbar', ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, 'brainbar', 'active', CAST(strftime('%s', 'now') AS INTEGER))
        """
        try runWriteStatement(on: db, sql: sql, retries: 3) { stmt in
            bindText(id, to: stmt, index: 1)
            bindText(content, to: stmt, index: 2)
            bindText(project, to: stmt, index: 3)
            bindText(contentType, to: stmt, index: 4)
            sqlite3_bind_int(stmt, 5, Int32(importance))
            bindText(sessionId, to: stmt, index: 6)
            if let sender {
                bindText(sender, to: stmt, index: 7)
            } else {
                sqlite3_bind_null(stmt, 7)
            }
            sqlite3_bind_int(stmt, 8, Int32(content.count))
            bindText(tags, to: stmt, index: 9)
            bindText(Self.previewText(summary: "", content: content), to: stmt, index: 10)
            bindText(createdAt, to: stmt, index: 11)
            bindText(id, to: stmt, index: 12)
        }
    }

    /// What a search found, and whether it got to look everywhere.
    struct SearchOutcome {
        enum Incomplete: Equatable {
            case timeLimit
            case databaseError(Int32)
        }

        var rows: [[String: Any]] = []
        /// Only rows surviving alias deduplication and the page limit count as delivered.
        var maxRowID: Int64 {
            Int64(rows.lazy.compactMap { $0["rowid"] as? Int }.max() ?? 0)
        }
        /// Nil when every statement ran to its end. Otherwise `rows` is only what was found before.
        var incomplete: Incomplete?
    }

    /// Stops a connection's running statement once its time is up. SQLite calls the handler on the
    /// searching thread, so nothing can outlive the search or hit the connection's next user.
    /// It is a cooperative limit: a stretch of work SQLite does not check can still run over it.
    private final class StatementDeadline {
        /// Virtual-machine steps between checks. Measured 2026-12-24 on the 16 GB store: 1000 left
        /// up to 2.0 s between checks, 100 left up to 0.8 s.
        private static let stepsPerCheck: Int32 = 100
        private let uptimeNanoseconds: UInt64
        /// Whether the limit cost the search anything. A search that ends late, but in full, did not stop.
        private(set) var stoppedWork = false

        /// Asked only while there is work left, which the caller leaves undone if this is true.
        func stops() -> Bool {
            if !stoppedWork { stoppedWork = DispatchTime.now().uptimeNanoseconds >= uptimeNanoseconds }
            return stoppedWork
        }

        init(seconds: TimeInterval) {
            uptimeNanoseconds = DispatchTime.now().uptimeNanoseconds + UInt64(max(0, seconds) * 1_000_000_000)
        }

        func install(on db: OpaquePointer) {
            sqlite3_progress_handler(db, Self.stepsPerCheck, { context in
                guard let context else { return 0 }
                return Unmanaged<StatementDeadline>.fromOpaque(context).takeUnretainedValue().stops() ? 1 : 0
            }, Unmanaged.passUnretained(self).toOpaque())
        }
    }

    /// Search with no time limit that throws on any database error; an unread search also moves the
    /// subscriber's delivery watermark.
    func search(
        query: String,
        limit: Int,
        project: String? = nil,
        source: String? = nil,
        tag: String? = nil,
        importanceMin: Double? = nil,
        created: SearchDateRange? = nil,
        subscriberID: String? = nil,
        unreadOnly: Bool = false,
        includeHiddenSourceClasses: Bool = false
    ) throws -> [[String: Any]] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard db != nil else { throw DBError.notOpen }
        let subscriber = unreadOnly ? try subscriberID.flatMap { try subscription(agentID: $0) } : nil
        let outcome = try search(
            query: query,
            limit: limit,
            project: project,
            source: source,
            tag: tag,
            importanceMin: importanceMin,
            created: created,
            subscriber: subscriber,
            unreadOnly: unreadOnly,
            includeHiddenSourceClasses: includeHiddenSourceClasses,
            timeLimit: nil
        )
        if case .databaseError(let code) = outcome.incomplete { throw sqliteFailure(.step(code)) }
        if unreadOnly, let subscriberID, outcome.maxRowID > 0 {
            try markDelivered(agentID: subscriberID, seq: outcome.maxRowID)
        }
        return outcome.rows
    }

    /// Search that stops at about `timeLimit` seconds and says so. It only reads, so it can run on a
    /// read-only connection. For an unread search the caller looks up the subscriber and marks
    /// the messages delivered, because both of those need the writable one.
    func search(
        query: String,
        limit: Int,
        project: String?,
        source: String?,
        tag: String?,
        importanceMin: Double?,
        created: SearchDateRange? = nil,
        subscriber: SubscriberRecord?,
        unreadOnly: Bool,
        includeHiddenSourceClasses: Bool,
        timeLimit: TimeInterval?
    ) throws -> SearchOutcome {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let deadline = timeLimit.map(StatementDeadline.init(seconds:))
        deadline?.install(on: db)
        defer { if deadline != nil { sqlite3_progress_handler(db, 0, nil, nil) } }

        var outcome = SearchOutcome()
        do {
            try collectSearchRows(
                into: &outcome,
                query: query,
                limit: limit,
                project: project,
                source: source,
                tag: tag,
                importanceMin: importanceMin,
                created: created,
                subscriber: subscriber,
                unreadOnly: unreadOnly,
                includeHiddenSourceClasses: includeHiddenSourceClasses,
                deadline: deadline
            )
        } catch {
            if case DBError.storeChanged = error { throw error }
            // Keep what was already found and say why it is not all. With nothing found and time
            // left, the error itself is the answer.
            if deadline?.stops() != true {
                guard !outcome.rows.isEmpty, let code = (error as? DBError)?.sqliteCode else { throw error }
                outcome.incomplete = .databaseError(code)
            }
        }
        if deadline?.stoppedWork == true { outcome.incomplete = .timeLimit }
        return outcome
    }

    private func collectSearchRows(
        into outcome: inout SearchOutcome,
        query: String,
        limit: Int,
        project: String?,
        source: String?,
        tag: String?,
        importanceMin: Double?,
        created: SearchDateRange?,
        subscriber: SubscriberRecord?,
        unreadOnly: Bool,
        includeHiddenSourceClasses: Bool,
        deadline: StatementDeadline?
    ) throws {
        let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)

        let subscribedTags = unreadOnly ? subscriber?.tags ?? [] : []
        let ackFloor = unreadOnly ? subscriber?.lastAckedSeq ?? 0 : 0

        if !unreadOnly,
           let exact = try exactChunkIDSearchResult(
               query: trimmedQuery,
               limit: limit,
               project: project,
               source: source,
               tag: tag,
               importanceMin: importanceMin,
               created: created,
               includeHiddenSourceClasses: includeHiddenSourceClasses
           ) {
            outcome.rows = exact
            return
        }

        // A statement that failed left work undone, so with the time up the limit is the reason.
        func stopped(_ code: Int32) throws {
            if case .storeChanged = sqliteFailure(.step(code)) { throw DBError.storeChanged }
            outcome.incomplete = deadline?.stops() == true ? .timeLimit : .databaseError(code)
        }

        var seenChunkIDs = Set<String>()
        func addFile(_ name: String?) throws {
            guard let name, outcome.rows.count < limit, deadline?.stops() != true else { return }
            var found = SearchOutcome()
            let code = try fileSearch(name, project: project, limit: limit,
                                      includeHidden: includeHiddenSourceClasses, into: &found)
            appendDeduped(found.rows, to: &outcome.rows, seenChunkIDs: &seenChunkIDs, limit: limit)
            if code != SQLITE_DONE { try stopped(code) }
        }
        let filtered = unreadOnly || limit <= 0 || tag != nil || importanceMin != nil || created != nil
            || normalizedSourceFilter(source) != nil
        let files = filtered ? nil : Self.questionFiles(trimmedQuery)
        try addFile(files?.whole)

        let expansion = try expandedSearchQueries(trimmedQuery, deadline: deadline)
        if let code = expansion.failure { try stopped(code) }
        let expandedQueries = expansion.variants

        func add(_ found: (rows: [[String: Any]], endCode: Int32)) throws {
            if found.endCode != SQLITE_DONE { try stopped(found.endCode) }
            appendDeduped(found.rows, to: &outcome.rows, seenChunkIDs: &seenChunkIDs, limit: limit)
        }

        for expandedQuery in expandedQueries {
            if deadline?.stops() == true { return }
            try add(runFTSSearch(
                tableName: "chunks_fts",
                matchQuery: sanitizeFTS5Query(expandedQuery),
                limit: max(limit, 1),
                project: project,
                source: source,
                tag: tag,
                importanceMin: importanceMin,
                created: created,
                subscribedTags: subscribedTags,
                ackFloor: ackFloor,
                unreadOnly: unreadOnly,
                includeHiddenSourceClasses: includeHiddenSourceClasses,
                deadline: deadline
            ))
            if outcome.rows.count >= limit { break }
        }
        // "lantern.py crash" asks about the crash: notes with both words come first.
        try addFile(files?.part)

        let trigramQueries = expandedQueries.map(sanitizeTrigramFTS5Query).filter { !$0.isEmpty }
        if outcome.rows.count < limit, !trigramQueries.isEmpty {
            if deadline?.stops() == true { return }
            guard try tableExists("chunks_fts_trigram") else { return }
            for trigramQuery in trigramQueries {
                if deadline?.stops() == true { return }
                try add(runFTSSearch(
                    tableName: "chunks_fts_trigram",
                    matchQuery: trigramQuery,
                    limit: max(limit, 1),
                    project: project,
                    source: source,
                    tag: tag,
                    importanceMin: importanceMin,
                    created: created,
                    subscribedTags: subscribedTags,
                    ackFloor: ackFloor,
                    unreadOnly: unreadOnly,
                    includeHiddenSourceClasses: includeHiddenSourceClasses,
                    deadline: deadline
                ))
                if outcome.rows.count >= limit { break }
            }
        }
    }

    /// Keep the helper's extension list. `whole`: the question is only about this file, so its
    /// newest mentions come first. `part`: the file is one of two words and only fills up after
    /// the word search. Longer topical questions keep their normal word ranking.
    private static func questionFiles(_ query: String) -> (whole: String?, part: String?)? {
        let extensions = "py js ts tsx jsx rs go java c cpp h hpp rb php swift kt scala sh bash zsh yaml yml json toml ini cfg conf xml html css scss md txt sql prisma graphql dockerfile makefile gitignore env lock"
        func isFile(_ value: String) -> Bool {
            guard let dot = value.lastIndex(of: "."), dot != value.startIndex else { return false }
            let suffix = value[value.index(after: dot)...].lowercased()
            return extensions.split(separator: " ").contains(Substring(suffix))
        }
        let words = query.split(whereSeparator: \.isWhitespace)
        let punctuation = CharacterSet(charactersIn: "?!.,:;")
        let trimmed = query.trimmingCharacters(in: punctuation)
        func unquote(_ value: String) -> String {
            guard value.count >= 2, let first = value.first, first == value.last,
                  "\"'`".contains(first) else { return value }
            return String(value.dropFirst().dropLast())
        }
        if words.count > 2 {
            for prefix in ["what happened in ", "history of ", "changes to ", "what changed in ", "מה קרה "] {
                guard trimmed.lowercased().hasPrefix(prefix) else { continue }
                let rest = String(trimmed.dropFirst(prefix.count))
                let name = unquote(rest)
                guard name != rest || !name.contains(where: \.isWhitespace) else { return nil }
                return isFile(name) ? (name, nil) : nil
            }
            return nil
        }
        let quoted = unquote(trimmed)
        if quoted != trimmed, isFile(quoted) { return (quoted, nil) }
        for word in words {
            var name = unquote(String(word).trimmingCharacters(in: punctuation))
            for (left, right) in [("(", ")"), ("[", "]")] {
                if name.hasPrefix(left), !name.contains(right) { name.removeFirst() }
                if name.hasSuffix(right), !name.contains(left) { name.removeLast() }
                if name.hasPrefix(left), name.hasSuffix(right) { name = String(name.dropFirst().dropLast()) }
            }
            if isFile(name) {
                // "desk lamp.py" can be one name with a space, or "about lamp.py".
                if words.count == 1 { return (name, nil) }
                return (word == words.last && isFile(trimmed) ? trimmed : nil, name)
            }
        }
        return nil
    }

    /// Match the phrase in the word index, then verify punctuation literally. The
    /// path index can answer equality only. A suffix lookup would read every edit.
    private func fileSearch(
        _ name: String, project: String?, limit: Int, includeHidden: Bool, into outcome: inout SearchOutcome
    ) throws -> Int32 {
        guard let db else { throw DBError.notOpen }
        let visible = try searchableChunkWhereClause(alias: "c", includeOptInHiddenSources: includeHidden)
        let hasPaths = try scalarInt("""
            SELECT count(*) FROM sqlite_master WHERE type='index'
            AND tbl_name='file_interactions' AND name='idx_file_interactions_path'
            """) > 0
        // Git overlay writes session-level actions without a chunk. For a linked
        // action the original note must still exist and be visible in this project.
        let edits = hasPaths ? """
            UNION ALL
            SELECT * FROM (
                SELECT id, 'file-interaction-' || id,
                       'Stored edit (cannot be opened as a note) — ' || action || ' ' || file_path,
                       file_path, project, 'file', 0, timestamp, NULL, '[]', session_id,
                       'file_interactions', NULL
                FROM (
                    SELECT i.*, row_number() OVER (
                        PARTITION BY i.project, i.session_id, i.action
                        ORDER BY julianday(i.timestamp) DESC, i.id DESC
                    ) AS occurrence
                    FROM file_interactions i INDEXED BY idx_file_interactions_path
                    WHERE i.file_path = ?2 AND i.action IN ('edit', 'write')
                      AND (?3 IS NULL OR i.project = ?3)
                      AND (i.chunk_id IS NULL OR EXISTS (
                          SELECT 1 FROM chunks c WHERE c.id = i.chunk_id AND \(visible)
                          AND (c.project IS NULL OR c.project = i.project)
                      ))
                ) WHERE occurrence = 1
                ORDER BY julianday(timestamp) DESC, id DESC LIMIT (?4 + 1) / 2
            )
            """ : ""
        // Bound literal checks to recent index hits. Older mentions can still come through word search.
        let sql = """
            SELECT * FROM (
                SELECT c.rowid, c.id, c.content, c.source_file, c.project, c.content_type, c.importance,
                       c.created_at AS event_time, c.summary, c.tags, c.conversation_id, c.source,
                       \(try sourceClassSelectExpression(on: db))
                FROM (
                    SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ?1 ORDER BY rowid DESC LIMIT 500
                ) f CROSS JOIN chunks c ON c.id = f.chunk_id
                WHERE \(visible) AND (?3 IS NULL OR c.project = ?3 OR c.project IS NULL)
                  AND (lower(' ' || c.content || ' ') GLOB lower(?5)
                       OR lower(' ' || c.summary || ' ') GLOB lower(?5))
                \(edits)
            ) ORDER BY julianday(event_time) DESC, 1 DESC LIMIT ?4
            """
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText("\"" + name.replacingOccurrences(of: "\"", with: "\"\"") + "\"", to: stmt, index: 1)
        bindText(name, to: stmt, index: 2)
        if let project { bindText(project, to: stmt, index: 3) }
        sqlite3_bind_int64(stmt, 4, Int64(limit))
        // Check boundaries only on FTS hits. "index ts" and "index.tsx" may
        // occur in the same note without that note ever naming index.ts.
        let literal = name.replacingOccurrences(of: "[", with: "[[]")
            .replacingOccurrences(of: "*", with: "[*]").replacingOccurrences(of: "?", with: "[?]")
        bindText("*[^a-z0-9_-]\(literal)[^a-z0-9_-]*", to: stmt, index: 5)
        var code = sqlite3_step(stmt)
        while code == SQLITE_ROW {
            outcome.rows.append(searchRow(from: stmt, score: 0, sourceClassColumn: 12))
            code = sqlite3_step(stmt)
        }
        return code
    }

    private func runFTSSearch(
        tableName: String,
        matchQuery: String,
        limit: Int,
        project: String?,
        source: String?,
        tag: String?,
        importanceMin: Double?,
        created: SearchDateRange?,
        subscribedTags: [String],
        ackFloor: Int64,
        unreadOnly: Bool,
        includeHiddenSourceClasses: Bool = false,
        deadline: StatementDeadline? = nil
    ) throws -> (rows: [[String: Any]], endCode: Int32) {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let allowedTables = ["chunks_fts", "chunks_fts_trigram"]
        guard allowedTables.contains(tableName) else { throw DBError.exec(SQLITE_ERROR, "invalid FTS table") }

        let filterTags = tag.map { [$0] } ?? (unreadOnly ? subscribedTags : [])
        let sourceFilter = normalizedSourceFilter(source)
        var conditions = [
            try searchableChunkWhereClause(alias: "c", includeOptInHiddenSources: includeHiddenSourceClasses),
        ]
        if project != nil { conditions.append("(c.project = ? OR c.project IS NULL)") }
        if sourceFilter != nil { conditions.append("c.source = ?") }
        if !filterTags.isEmpty { conditions.append(Self.tagFilter(count: filterTags.count)) }
        if importanceMin != nil { conditions.append("c.importance >= ?") }
        let dateConditions = created?.conditions(column: "c.created_at") ?? []
        conditions += dateConditions.map(\.sql)
        if unreadOnly { conditions.append("c.rowid > ?") }

        let columns = """
            c.rowid, c.id, c.content, c.source_file, c.project, c.content_type, c.importance,
            c.created_at, c.summary, c.tags, c.conversation_id, c.source, f.rank,
            \(try sourceClassSelectExpression(on: db))
        """
        func bindFilters(to stmt: OpaquePointer?, from first: Int32) -> Int32 {
            var index = first
            if let project {
                bindText(project, to: stmt, index: index)
                index += 1
            }
            if let sourceFilter {
                bindText(sourceFilter, to: stmt, index: index)
                index += 1
            }
            for filterTag in filterTags {
                bindText(filterTag, to: stmt, index: index)
                index += 1
            }
            if let importanceMin {
                sqlite3_bind_double(stmt, index, importanceMin)
                index += 1
            }
            for value in dateConditions.flatMap(\.values) {
                bindText(value, to: stmt, index: index)
                index += 1
            }
            if unreadOnly {
                sqlite3_bind_int64(stmt, index, ackFloor)
                index += 1
            }
            return index
        }

        if !unreadOnly, let tag, let tagMatch = Self.tagMatchExpression(tag, trigram: tableName == "chunks_fts_trigram"),
           let found = try runTagFirstSearch(
               on: db, tableName: tableName, matchQuery: matchQuery, tagMatch: tagMatch, limit: limit,
               columns: columns, conditions: conditions, bindFilters: { _ = bindFilters(to: $0, from: 2) },
               deadline: deadline
           ) {
            return found
        }

        // Unread mode needs contiguous rowid ordering for watermark semantics.
        // Normal search uses FTS5 BM25 rank for relevance ordering.
        let orderByClause = unreadOnly ? "c.rowid ASC" : "f.rank"
        let sql = """
            SELECT \(columns)
            FROM \(tableName) f
            JOIN chunks c ON c.id = f.chunk_id
            WHERE \(tableName) MATCH ? AND \(conditions.joined(separator: " AND "))
            ORDER BY \(orderByClause)
            LIMIT ?
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        bindText(matchQuery, to: stmt, index: 1)
        sqlite3_bind_int(stmt, bindFilters(to: stmt, from: 2), Int32(limit))

        var results: [[String: Any]] = []
        var endCode = sqlite3_step(stmt)
        while endCode == SQLITE_ROW {
            // FTS5 rank is negative (lower = better match). Negate for a positive score.
            let rawRank = sqlite3_column_double(stmt, 12)
            let score = max(0, -rawRank)
            results.append(searchRow(from: stmt, score: score, sourceClassColumn: 13))
            endCode = sqlite3_step(stmt)
        }

        return (results, endCode)
    }

    /// Above this many rows with the words and the tag, one ranked statement finds enough of them soon.
    /// A negative number always takes that statement; tests compare the two ways with it.
    var tagFirstRowLimit = 200_000

    /// Match the TEXT affinity of chunk_tags.tag on insertion from json_each. SQL NULL
    /// never matches. A malformed row or a non-array has no searchable tags.
    private static func tagFilter(count: Int) -> String {
        let placeholders = Array(repeating: "?", count: count).joined(separator: ", ")
        return """
            EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(c.tags) THEN c.tags END) AS t
                    WHERE typeof(t.key) = 'integer' AND CAST(t.value AS TEXT) IN (\(placeholders)))
            """
    }

    /// An FTS5 expression every row with this tag matches, and some others. Nil if there is none.
    /// The quotes around the tag separate words in `chunks_fts` and are part of the text in the trigram
    /// index, which needs three characters.
    private static func tagMatchExpression(_ tag: String, trigram: Bool) -> String? {
        // Numbers can have other spellings (15e-1), booleans become 1 or 0, and
        // nested JSON is compacted. A quoted raw tag cannot cover those values.
        let integer = Int64(tag).map { $0 != 0 && $0 != 1 && String($0) == tag } ?? false
        guard integer || Double(tag) == nil, tag.first != "[", tag.first != "{" else { return nil }
        if integer && trigram && tag.count < 3 { return nil }
        // Both / and \/ separate unicode61 words. Other short escapes need ranked search.
        let scalars = tag.unicodeScalars
        guard !scalars.contains(where: { $0.value < 32 || "\"\\".unicodeScalars.contains($0) }),
              scalars.contains(where: { scalar in
            guard let age = scalar.properties.age, age <= (3, 2) else { return false }
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter, .decimalNumber:
                return true
            default:
                return false
            }
        }) else { return nil }
        // FTS holds raw JSON. A nonliteral spelling must contain a \uXXXX escape for
        // at least one UTF-16 unit of the tag. The backslash starts a new unicode61
        // word. Trigrams include it. The exact predicate above rejects false positives.
        let prefixes = Set(tag.utf16.map { String($0 >> 12, radix: 16) })
        let escapes = prefixes.sorted().map { trigram ? "\"\\u\($0)\"" : "\"u\($0)\"*" }
        // The bare integer occurs in both [2026] and ["2026"]. Keep the escape
        // alternatives for encoded strings and let tagFilter reject longer numbers.
        let literal = integer ? "\"\(tag)\"" : "\"\"\"\(tag)\"\"\""
        var alternatives = [literal] + escapes
        if trigram, let slash = scalars.firstIndex(of: "/") {
            // Each slash can be escaped independently. For mixed spellings use
            // the prefix through the first slash, then check the decoded tag.
            let prefix = String(scalars[..<slash])
            let suffix = String(scalars[scalars.index(after: slash)...])
            if suffix.unicodeScalars.contains("/") {
                guard !prefix.isEmpty else { return nil }
                alternatives = ["\"\"\"\(prefix)/\"", "\"\"\"\(prefix)\\/\""] + escapes
            } else {
                alternatives.append("\"\"\"\(prefix)\\/\(suffix)\"\"\"")
            }
        }
        return "{tags} : (" + alternatives.joined(separator: " OR ") + ")"
    }

    /// The same rows, order and scores as the ranked statement in `runFTSSearch`, starting from the tag.
    /// That statement reads every note with the words, best first, until enough of them have the tag; with
    /// a common word and a rare tag that is nearly all of them. The index covers the tags too, so it can
    /// name the rows with both. Only those are scored, and notes are read in rank order until the list is
    /// full. Nil if this way does not apply. Python does the same in `fts_tagged.py`.
    private func runTagFirstSearch(
        on db: OpaquePointer,
        tableName: String,
        matchQuery: String,
        tagMatch: String,
        limit: Int,
        columns: String,
        conditions: [String],
        bindFilters: (OpaquePointer?) -> Void,
        deadline: StatementDeadline?
    ) throws -> (rows: [[String: Any]], endCode: Int32)? {
        func prepare(_ sql: String) throws -> OpaquePointer? {
            var stmt: OpaquePointer?
            let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
            guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
            return stmt
        }

        // An open read holds one snapshot for the three steps, so a write in between cannot mix two states.
        let snapshot = try prepare("SELECT 1 FROM sqlite_master LIMIT 1")
        defer { sqlite3_finalize(snapshot) }
        let snapshotCode = sqlite3_step(snapshot)
        guard snapshotCode == SQLITE_ROW else { return ([], snapshotCode) }

        let matching = try prepare("SELECT rowid FROM \(tableName) WHERE \(tableName) MATCH ? LIMIT ?")
        defer { sqlite3_finalize(matching) }
        bindText("(\(matchQuery)) AND \(tagMatch)", to: matching, index: 1)
        sqlite3_bind_int(matching, 2, Int32(tagFirstRowLimit + 1))
        var rowIDs: [Int64] = []
        var endCode = sqlite3_step(matching)
        while endCode == SQLITE_ROW {
            rowIDs.append(sqlite3_column_int64(matching, 0))
            endCode = sqlite3_step(matching)
        }
        // An index without a tags column refuses the expression.
        if endCode == SQLITE_ERROR || rowIDs.count > tagFirstRowLimit { return nil }
        guard endCode == SQLITE_DONE, !rowIDs.isEmpty else { return ([], endCode) }

        // The caller's own words decide the score. The `+` keeps this one pass over the matches.
        let scoring = try prepare("""
            SELECT rowid, rank FROM \(tableName)
            WHERE \(tableName) MATCH ? AND +rowid IN (SELECT value FROM json_each(?))
        """)
        defer { sqlite3_finalize(scoring) }
        bindText(matchQuery, to: scoring, index: 1)
        bindText("[\(rowIDs.map(String.init).joined(separator: ","))]", to: scoring, index: 2)
        var ranked: [(rank: Double, rowID: Int64)] = []
        endCode = sqlite3_step(scoring)
        while endCode == SQLITE_ROW {
            ranked.append((sqlite3_column_double(scoring, 1), sqlite3_column_int64(scoring, 0)))
            endCode = sqlite3_step(scoring)
        }
        guard endCode == SQLITE_DONE else { return ([], endCode) }
        ranked.sort { $0 < $1 } // Equal scores go to the older row, as in FTS5.

        let reading = try prepare("""
            SELECT \(columns)
            FROM \(tableName) f CROSS JOIN chunks c ON c.id = f.chunk_id
            WHERE f.rowid = ? AND \(conditions.joined(separator: " AND "))
        """)
        defer { sqlite3_finalize(reading) }
        bindFilters(reading)
        var results: [[String: Any]] = []
        for row in ranked where results.count < limit {
            // One note is too little work for SQLite to ask the deadline by itself.
            if deadline?.stops() == true { return (results, SQLITE_INTERRUPT) }
            sqlite3_reset(reading)
            sqlite3_bind_int64(reading, 1, row.rowID)
            endCode = sqlite3_step(reading)
            if endCode == SQLITE_ROW {
                results.append(searchRow(from: reading, score: max(0, -row.rank), sourceClassColumn: 13))
            } else if endCode != SQLITE_DONE {
                return (results, endCode)
            }
        }
        return (results, SQLITE_DONE)
    }

    private static func makeChunkID() -> String {
        "brainbar-\(UUID().uuidString.lowercased().prefix(12))"
    }

    func store(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String? = nil,
        chunkID: String? = nil,
        queueID: String? = nil,
        createdAt: String? = nil,
        conversationID: String? = nil,
        retries: Int = 3,
        busyTimeoutMillis: Int32? = nil,
        verifyContentIntegrity: Bool = false,
        metadata: [String: Any] = [:],
        numbersMasked: Set<SecretScrubber.StoredField> = [],
        pendingSupersedes: String? = nil
    ) throws -> StoredChunk {
        guard !content.utf8.contains(0) else { throw DBError.contentIntegrityCheckFailed("content contains NUL") }
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else {
            if case .storeChanged? = lastOpenError as? DBError { throw DBError.storeChanged }
            throw DBError.notOpen
        }
        // Replay checks the entire batch before looking up even the first queue ID.
        // Treat a moved database like SQLite's READONLY_DBMOVED so the normal durable
        // queue path handles this before deduplication can acknowledge an old row.
        if queueID == nil, currentFileIdentity == nil {
            throw DBError.storeChanged
        }
#if DEBUG
        onStoreTransactionForTesting?()
#endif
        // Scrub before anything is derived from the text: the row, its FTS copies
        // (filled by triggers from this row), preview_text, and content_hash, so
        // dedup keys on the scrubbed text. Every caller goes through here: MCP,
        // pending-queue replay, storeAsync and digest. Replay and digest mask some fields
        // before this point, so they name those and the mask runs once on each.
        let scrubbed = SecretScrubber.scrubForStorage(
            content: content, tags: tags, metadata: metadata, numbersMasked: numbersMasked
        )
        let content = scrubbed.content
        let tags = scrubbed.tags
        let metadata = scrubbed.metadata
        let chunkID = chunkID ?? Self.makeChunkID()
        let createdAt = createdAt ?? Self.timestamp()
        let contentHash = Self.bodySHA256(content)
        let tagsJSON = (try? encodeJSON(tags)) ?? "[]"
        let metadataJSON = try Self.storeMetadataJSON(
            queueID: queueID,
            additionalMetadata: metadata
        )
        let sql = """
            INSERT INTO chunks (id, content, metadata, source_file, project, tags, importance, source, content_type, value_type, char_count, created_at, preview_text, conversation_id, position, content_hash, chunk_origin, ingested_at, seen_count, last_seen_at, content_class, brick_id, source_uri, status)
            VALUES (?, ?, ?, 'brainbar-store', ?, ?, ?, ?, 'user_message', 'high', ?, ?, ?, ?, ?, ?, 'user_explicit', ?, 1, ?, 'knowledge', ?, 'brainbar-store', 'active')
        """
        let previousBusyTimeout = try busyTimeoutMillis.map { _ in try pragma("busy_timeout") }
        if let busyTimeoutMillis {
            try executeOnHandle(db, sql: "PRAGMA busy_timeout = \(max(1, busyTimeoutMillis))")
        }
        defer {
            if let previousBusyTimeout {
                try? executeOnHandle(db, sql: "PRAGMA busy_timeout = \(previousBusyTimeout)")
            }
        }

        return try withImmediateTransaction(retries: retries) {
            guard currentFileIdentity != nil else { throw DBError.storeChanged }
            let firstSave = try !marked && scalarInt("SELECT EXISTS(SELECT 1 FROM chunks)") == 0
            if !marked && !firstSave { try rememberExistingStore() }
            if queueID != nil {
                var delivered: StoredChunk?
                try withStatement("SELECT rowid FROM chunks WHERE id = ? AND content = ?") { stmt in
                    bindText(chunkID, to: stmt, index: 1)
                    bindText(content, to: stmt, index: 2)
                    let rc = sqlite3_step(stmt)
                    if rc == SQLITE_DONE { return }
                    guard rc == SQLITE_ROW else { throw DBError.step(rc) }
                    delivered = StoredChunk(chunkID: chunkID, rowID: sqlite3_column_int64(stmt, 0),
                                            contentIntegrity: nil, outcome: .duplicate)
                }
                if let delivered {
                    try retirePendingTarget(pendingSupersedes, kept: chunkID)
                    guard currentFileIdentity != nil else { throw DBError.storeChanged }
                    return delivered
                }
            }
            // DEFERRED is a durable success receipt, but a client may still retry it.
            // Reuse the exact-content row within this server-owned session so replay plus retry
            // cannot double-store, while distinct legacy queue entries remain distinct.
            if let conversationID {
                if let existing = try storedChunk(
                    contentHash: contentHash,
                    project: project,
                    contentType: "user_message",
                    conversationID: conversationID,
                    on: db
                ) {
                    if let queueID, chunkID != existing.chunkID {
                        // Replay can race a direct retry, or repeat an earlier delivery. Publish the
                        // receipt link in this transaction, before the queue's durability barrier.
                        try linkDeferredReceipt(chunkID, queueID: queueID, to: existing.chunkID)
                    }
                    try retirePendingTarget(pendingSupersedes, kept: existing.chunkID)
                    guard currentFileIdentity != nil else { throw DBError.storeChanged }
                    return existing
                }
            }
            if queueID != nil, try resolvedReceiptID(chunkID) != chunkID {
                throw DBError.exec(SQLITE_CONSTRAINT, "chunk ID already reserved by a deferred receipt")
            }
            let position = try nextPosition(conversationID: conversationID, on: db)
            try runWriteStatement(on: db, sql: sql, retries: retries) { stmt in
                bindText(chunkID, to: stmt, index: 1)
                bindText(content, to: stmt, index: 2)
                bindText(metadataJSON, to: stmt, index: 3)
                if let project {
                    bindText(project, to: stmt, index: 4)
                } else {
                    sqlite3_bind_null(stmt, 4)
                }
                bindText(tagsJSON, to: stmt, index: 5)
                sqlite3_bind_int(stmt, 6, Int32(importance))
                bindText(source, to: stmt, index: 7)
                sqlite3_bind_int(stmt, 8, Int32(content.count))
                bindText(createdAt, to: stmt, index: 9)
                bindText(Self.previewText(summary: "", content: content), to: stmt, index: 10)
                if let conversationID {
                    bindText(conversationID, to: stmt, index: 11)
                } else {
                    sqlite3_bind_null(stmt, 11)
                }
                if let position {
                    sqlite3_bind_int64(stmt, 12, position)
                } else {
                    sqlite3_bind_null(stmt, 12)
                }
                bindText(contentHash, to: stmt, index: 13)
                sqlite3_bind_int64(stmt, 14, Int64(Date().timeIntervalSince1970))
                bindText(createdAt, to: stmt, index: 15)
                // dedupe_hash, simhash and simhash_band_0..3 are deliberately absent from the
                // INSERT above, so SQLite stores them as NULL. BrainBar does not compute them: the
                // Swift port that briefly lived here diverged from Python's simhash64 (hamming
                // distance 25-31 on byte-identical content, against a match threshold of 3), so it
                // wrote columns that looked computed but could never match a Python-written row.
                // A faithful port with exact-hex parity tests against Python is its own lane; until
                // then honest NULL lets a reader tell "not computed" from "computed differently".
                bindText(chunkID, to: stmt, index: 16)
            }
            if failNextStoreAfterInsertForTesting {
                failNextStoreAfterInsertForTesting = false
                throw DBError.exec(SQLITE_IOERR, "simulated post-insert validation failure")
            }
            guard let rowID = try chunkRowID(forChunkID: chunkID) else {
                if verifyContentIntegrity {
                    throw DBError.contentIntegrityCheckFailed("stored chunk could not be read")
                }
                throw DBError.noResult
            }
            let contentIntegrity: StoredContentIntegrity?
            if verifyContentIntegrity {
                guard let stored = try storedChunkDetails(chunkID: chunkID, rowID: rowID) else {
                    throw DBError.contentIntegrityCheckFailed("stored chunk could not be read")
                }
                let expectedUTF8 = Data(content.utf8)
                let integrity = StoredContentIntegrity(
                    expectedCharacters: content.count,
                    storedCharacters: stored.content.count,
                    expectedBytes: expectedUTF8.count,
                    storedBytes: stored.contentUTF8.count
                )
                guard stored.contentUTF8 == expectedUTF8 else {
                    throw DBError.contentIntegrityMismatch(integrity)
                }
                contentIntegrity = integrity
            } else {
                contentIntegrity = nil
            }
            try retirePendingTarget(pendingSupersedes, kept: chunkID)
            guard currentFileIdentity != nil else { throw DBError.storeChanged }
            // Mark a first save before COMMIT. A failed marker must never turn
            // a committed note into an ERROR receipt.
            if firstSave { try rememberStore() }
            guard currentFileIdentity != nil else { throw DBError.storeChanged }
            return StoredChunk(chunkID: chunkID, rowID: rowID, contentIntegrity: contentIntegrity)
        }
    }

    func storeOrQueueWithinBudget(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String? = nil,
        conversationID: String? = nil,
        callerModel: String? = nil,
        busyTimeoutMillis: Int32 = 30_000,
        retries: Int = 3
    ) throws -> StoreWriteOutcome {
        switch try prepareStoreWithinBudget(
            content: content, tags: tags, importance: importance, source: source, project: project,
            conversationID: conversationID, callerModel: callerModel, busyTimeoutMillis: busyTimeoutMillis, retries: retries
        ) {
        case .stored(let stored): return .stored(stored)
        case .append(let reason, let write):
            let queued = try write()
            return .queued(queueID: queued.queueID, queuedAt: queued.queuedAt, chunkID: queued.chunkID, reason: reason)
        }
    }

    typealias QueueReceipt = (queueID: String, queuedAt: String, chunkID: String)
    typealias AppendWork = @Sendable () throws -> QueueReceipt
    enum StoreAttempt {
        case stored(StoredChunk)
        case append(reason: String, write: AppendWork)
    }

    /// The transaction (including rollback and recursive unlock) finishes on the
    /// caller's thread. Only the file write can be handed to a different queue.
    func prepareStoreWithinBudget(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String? = nil,
        conversationID: String? = nil,
        callerModel: String? = nil,
        busyTimeoutMillis: Int32 = 30_000,
        retries: Int = 3
    ) throws -> StoreAttempt {
#if DEBUG
        observeStorePolicyForTesting?(busyTimeoutMillis, retries)
#endif
        let chunkID = Self.makeChunkID()
        let createdAt = Self.timestamp()
        do {
            if failNextStoreWithBusyForTesting {
                failNextStoreWithBusyForTesting = false
                throw DBError.exec(SQLITE_BUSY, "simulated busy store for queue fallback")
            }
            let stored = try store(
                content: content,
                tags: tags,
                importance: importance,
                source: source,
                project: project,
                chunkID: chunkID,
                createdAt: createdAt,
                conversationID: conversationID,
                retries: retries,
                busyTimeoutMillis: busyTimeoutMillis,
                metadata: Self.callerModelMetadata(callerModel)
            )
            return .stored(stored)
        } catch {
            guard shouldQueueStoreError(error) else {
                throw error
            }
            let reason: String
            if case DBError.storeChanged = error {
                reason = "STORE_CHANGED"
            } else {
                reason = "DB_BUSY"
            }
            return .append(reason: reason) { [self] in
                try queuePendingStore(
                    content: content, tags: tags, importance: importance, source: source, project: project,
                    createdAt: createdAt, chunkID: chunkID, conversationID: conversationID,
                    callerModel: callerModel, reason: reason, lockTimeout: Self.appendLockTimeout
                )
            }
        }
    }

    /// Async wrapper for store() — runs DB write off the main thread.
    func storeAsync(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String? = nil,
        createdAt: String? = nil
    ) async throws -> StoredChunk {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async { [self] in
                do {
                    let result = try self.store(
                        content: content,
                        tags: tags,
                        importance: importance,
                        source: source,
                        project: project,
                        createdAt: createdAt
                    )
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    func shouldQueueStoreError(_ error: Error) -> Bool {
        guard let dbError = error as? DBError else { return false }
        switch dbError {
        case .storeChanged: return true
        case .prepare(let rc), .step(let rc):
            return Self.isRetryableQueueErrorCode(rc)
        case .exec(let rc, _):
            return Self.isRetryableQueueErrorCode(rc)
        case .notOpen, .open, .noResult, .invalidPragma, .invalidMetadata, .invalidReplacement,
             .contentIntegrityCheckFailed, .contentIntegrityMismatch:
            return false
        }
    }

    @discardableResult
    func queuePendingStore(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String? = nil,
        createdAt: String? = nil,
        chunkID: String? = nil,
        conversationID: String? = nil,
        callerModel: String? = nil,
        reason: String = "DB_BUSY",
        lockTimeout: DispatchTimeInterval? = nil
    ) throws -> (queueID: String, queuedAt: String, chunkID: String) {
        try Self.queuePendingStore(
            dbPath: path,
            content: content,
            tags: tags,
            importance: importance,
            source: source,
            project: project,
            createdAt: createdAt,
            chunkID: chunkID,
            conversationID: conversationID,
            callerModel: callerModel,
            reason: reason,
            sync: pendingStoreSyncForTesting,
            directorySync: pendingStoreDirectorySyncForTesting,
            lockTimeout: lockTimeout
        )
    }

    func pendingStoreQueuePathForReceipt() -> URL {
        pendingStorePath()
    }

    static func pendingStoreQueuePathForReceipt(dbPath: String) -> URL {
        pendingStorePath(forDBPath: dbPath)
    }

    @discardableResult
    static func queuePendingStore(
        dbPath: String,
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String? = nil,
        createdAt: String? = nil,
        chunkID: String? = nil,
        conversationID: String? = nil,
        callerModel: String? = nil,
        reason: String = "DB_BUSY",
        sync: ((Int32) throws -> Void)? = nil,
        directorySync: ((URL) throws -> Void)? = nil,
        lockTimeout: DispatchTimeInterval? = nil
    ) throws -> (queueID: String, queuedAt: String, chunkID: String) {
        guard !content.utf8.contains(0) else { throw DBError.contentIntegrityCheckFailed("content contains NUL") }

        let path = pendingStorePath(forDBPath: dbPath)
        let queueID = UUID().uuidString.lowercased()
        let queuedAt = Self.timestamp()
        let createdAt = createdAt ?? queuedAt
        let chunkID = chunkID ?? Self.makeChunkID()
        // Scrub before encoding: the queue file must never hold a raw secret, even
        // while the item waits for a busy DB.
        let item = PendingStoreItem(
            content: content,
            tags: tags,
            importance: importance,
            source: source,
            project: project,
            queueID: queueID,
            queuedAt: queuedAt,
            telemetry: DeferredStoreTelemetry.Origin(epoch: Date().timeIntervalSince1970, reason: reason),
            createdAt: createdAt,
            chunkID: chunkID,
            conversationID: conversationID,
            callerModel: callerModel
        ).scrubbed()
        var line = try JSONEncoder().encode(item)
        line.append(0x0A)
        if let existing = try appendPendingStoreLine(
            line, item: item, to: path, sync: sync ?? syncPendingStoreDescriptor,
            directorySync: directorySync, lockTimeout: lockTimeout
        ) {
            return existing
        }
        DeferredStoreTelemetry.record("queued", dbPath: dbPath, queueID: queueID, chunkID: chunkID,
                                     origin: item.telemetry, queuedAt: queuedAt)
        return (queueID: queueID, queuedAt: queuedAt, chunkID: chunkID)
    }

    func flushPendingStores(
        excludingChunkIDs excludedChunkIDs: Set<String> = [],
        busyTimeoutMillis: Int32? = nil,
        retries: Int = 3,
        shouldReplay: () -> Bool = { true }
    ) -> [FlushedPendingStore] {
        let path = pendingStorePath()
        do {
            return try Self.withPendingStoreProcessLock(
                for: path, makesFolder: false, directorySync: pendingStoreDirectorySyncForTesting
            ) {
                guard shouldReplay(), FileManager.default.fileExists(atPath: path.path) else { return [] }
                guard let snapshot = Self.readPendingStoreData(at: path) else {
                    NSLog("[BrainBar] Failed to read pending stores queue at %@", path.path)
                    return []
                }
                let lines = Self.pendingStoreLines(from: snapshot)

                guard !lines.isEmpty, currentFileIdentity != nil else { return [] }

                let decoder = JSONDecoder()
                var flushed: [FlushedPendingStore] = []
                var remaining: [Data] = []
                var mustKeepPlaces = false
                var attemptedStore = false

                for (lineIndex, line) in lines.enumerated() {
                    // Preserve every legacy line position on yield. A resumed pass must
                    // get past the committed prefix before yielding to another append.
                    guard shouldReplay(), !(attemptedStore && Self.appendWaiters.isWaiting) else {
                        return currentFileIdentity == nil ? [] : flushed
                    }
                    let decodedItem: PendingStoreItem
                    do {
                        decodedItem = try decoder.decode(PendingStoreItem.self, from: line)
                        // Keep the original bytes for recovery, even if a truncated row already exists.
                        guard !decodedItem.content.utf8.contains(0) else {
                            remaining.append(line)
                            continue
                        }
                    } catch {
                        remaining.append(line)
                        continue
                    }

                    // The queue ID of a legacy line is derived from its content, so it
                    // is computed from the line as written (a line already partly
                    // replayed must keep its identity). Everything after uses the
                    // scrubbed item, including the rewritten replay line, so a legacy
                    // raw secret leaves the queue file too.
                    let queueID = Self.pendingStoreQueueID(for: decodedItem, lineIndex: lineIndex)
                    let item = decodedItem.scrubbed()
                    let chunkID = item.chunkID ?? Self.makeChunkID()
                    func retainForRetry() {
                        if decodedItem.content != item.content || decodedItem.tags != item.tags
                            || decodedItem.callerModel != item.callerModel {
                            if let clean = Self.pendingStoreReplayLine(for: item, queueID: queueID, chunkID: chunkID) {
                                remaining.append(clean)
                                return
                            }
                        }
                        if remaining.count < lineIndex && Self.normalizedQueueID(decodedItem.queueID) == nil {
                            // Only a generated ASCII ID goes here. Leave Python fields,
                            // escapes and arbitrarily wide JSON numbers byte-for-byte.
                            if decodedItem.queueID == nil, let end = line.lastIndex(of: 0x7D) {
                                var pinned = line
                                pinned.insert(contentsOf: #","queue_id":"\#(queueID)""#.utf8, at: end)
                                remaining.append(pinned)
                                return
                            }
                            mustKeepPlaces = true
                        }
                        remaining.append(line)
                    }
                    if excludedChunkIDs.contains(chunkID) {
                        retainForRetry()
                        continue
                    }
                    do {
                        if try hasStoredQueuedItem(queueID: queueID) {
                            continue
                        }
                        attemptedStore = true
                        let stored = try store(
                            content: item.content,
                            tags: item.tags,
                            importance: item.importance,
                            source: item.source,
                            project: item.project,
                            chunkID: chunkID,
                            queueID: queueID,
                            createdAt: item.createdAt ?? item.queuedAt,
                            conversationID: item.conversationID,
                            retries: retries,
                            busyTimeoutMillis: busyTimeoutMillis,
                            metadata: item.replayMetadata,
                            numbersMasked: item.numbersMasked == true ? [.content, .tags] : [],
                            pendingSupersedes: item.supersedes
                        )
                        if stored.outcome.storedNew {
                            DeferredStoreTelemetry.record("committed", dbPath: self.path, queueID: queueID,
                                                         chunkID: stored.chunkID, origin: item.telemetry, queuedAt: item.queuedAt)
                        }
                        flushed.append(
                            FlushedPendingStore(
                                storedChunk: stored,
                                tags: item.tags
                            )
                        )
                    } catch {
                        DeferredStoreTelemetry.record("replay_failed", dbPath: self.path, queueID: queueID, chunkID: chunkID,
                                                     origin: item.telemetry, queuedAt: item.queuedAt)
                        NSLog("[BrainBar] Failed to flush pending store item: %@", String(describing: error))
                        retainForRetry()
                        // A competing writer blocks the whole pass. Leave the suffix byte-for-byte intact.
                        // A line without a queue ID gets one from its place in the file. Moved up, it
                        // would take a stored neighbour's ID and be dropped, so then nothing moves:
                        // the file stays whole and the next pass skips what is already stored.
                        if let code = (error as? DBError)?.sqliteCode,
                           (code & 0xFF) == SQLITE_BUSY || (code & 0xFF) == SQLITE_LOCKED {
                            let rest = lines[(lineIndex + 1)...]
                            mustKeepPlaces = mustKeepPlaces || remaining.count <= lineIndex
                                && rest.contains(where: Self.pendingStoreLineIsKnownByItsPlace)
                            remaining.append(contentsOf: rest)
                            break
                        }
                    }
                }

                // The queue line is the durable copy of a DEFERRED receipt, synced with
                // F_FULLFSYNC before it was acknowledged. Replay commits run under
                // synchronous=NORMAL, so dropping the line before those WAL frames reach
                // stable storage would trade a durable copy for one a power loss can
                // roll back. No barrier, no drop: the rows stay and replay is idempotent.
                if remaining != lines,
                   mustKeepPlaces || remaining.count == lines.count || replayedCommitsAreDurable() {
                    // The store can change during commit or its durability barrier. Keep the
                    // whole snapshot for idempotent replay and announce no stale commits.
                    guard currentFileIdentity != nil else { return [] }
                    if !mustKeepPlaces {
                        rewritePendingStoreFile(path: path, snapshot: snapshot, remainingLines: remaining)
                    }
                }
                return flushed
            }
        } catch {
            NSLog("[BrainBar] Failed to lock pending stores queue for flush: %@", String(describing: error))
            return []
        }
    }

    func upsertSubscription(agentID: String, tags: [String], incrementGeneration: Bool = false) throws -> SubscriberRecord {
        try ensureAuxiliarySchema()
        let now = Self.timestamp()
        try withImmediateTransaction {
            if let existing = try subscription(agentID: agentID) {
                let nextGeneration = incrementGeneration ? existing.generation + 1 : existing.generation
                try executeUpdate(
                    """
                    UPDATE brainbar_agents
                    SET generation = ?, connection_state = 'connected', last_connected_at = ?, disconnected_at = NULL
                    WHERE agent_id = ?
                    """,
                    binds: { stmt in
                        sqlite3_bind_int(stmt, 1, Int32(nextGeneration))
                        bindText(now, to: stmt, index: 2)
                        bindText(agentID, to: stmt, index: 3)
                    }
                )
            } else {
                try executeUpdate(
                    """
                    INSERT INTO brainbar_agents (
                        agent_id, generation, connection_state, last_connected_at, disconnected_at, last_delivered_seq, last_acked_seq
                    ) VALUES (?, 1, 'connected', ?, NULL, 0, 0)
                    """,
                    binds: { stmt in
                        bindText(agentID, to: stmt, index: 1)
                        bindText(now, to: stmt, index: 2)
                    }
                )
            }

            for tag in Set(tags).sorted() where !tag.isEmpty {
                try executeUpdate(
                    """
                    INSERT OR IGNORE INTO brainbar_subscriptions (agent_id, tag)
                    VALUES (?, ?)
                    """,
                    binds: { stmt in
                        bindText(agentID, to: stmt, index: 1)
                        bindText(tag, to: stmt, index: 2)
                    }
                )
            }
        }

        return try subscription(agentID: agentID) ?? SubscriberRecord(
            agentID: agentID,
            generation: 1,
            connectionState: "connected",
            tags: tags.sorted(),
            lastDeliveredSeq: 0,
            lastAckedSeq: 0,
            lastConnectedAt: now,
            disconnectedAt: nil
        )
    }

    func removeSubscription(agentID: String, tags: [String]?) throws -> SubscriberRecord {
        try ensureAuxiliarySchema()
        try withImmediateTransaction {
            try ensureAgentRow(agentID: agentID)
            if let tags {
                for tag in tags where !tag.isEmpty {
                    try executeUpdate(
                        "DELETE FROM brainbar_subscriptions WHERE agent_id = ? AND tag = ?",
                        binds: { stmt in
                            bindText(agentID, to: stmt, index: 1)
                            bindText(tag, to: stmt, index: 2)
                        }
                    )
                }
            } else {
                try executeUpdate(
                    "DELETE FROM brainbar_subscriptions WHERE agent_id = ?",
                    binds: { stmt in bindText(agentID, to: stmt, index: 1) }
                )
            }
        }

        return try subscription(agentID: agentID) ?? SubscriberRecord(
            agentID: agentID,
            generation: 1,
            connectionState: "disconnected",
            tags: [],
            lastDeliveredSeq: 0,
            lastAckedSeq: 0,
            lastConnectedAt: nil,
            disconnectedAt: nil
        )
    }

    func subscription(agentID: String) throws -> SubscriberRecord? {
        try ensureAuxiliarySchema()
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }

        var stmt: OpaquePointer?
        let sql = """
            SELECT agent_id, generation, connection_state, last_connected_at, disconnected_at,
                   last_delivered_seq, last_acked_seq
            FROM brainbar_agents
            WHERE agent_id = ?
        """
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText(agentID, to: stmt, index: 1)

        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW else {
            // "Not subscribed" means no tag filter and no ack floor, so only a finished read may say it.
            guard stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }
            return nil
        }
        let tags = try subscriptionTags(agentID: agentID)
        return SubscriberRecord(
            agentID: columnText(stmt, 0) ?? agentID,
            generation: Int(sqlite3_column_int(stmt, 1)),
            connectionState: columnText(stmt, 2) ?? "disconnected",
            tags: tags,
            lastDeliveredSeq: sqlite3_column_int64(stmt, 5),
            lastAckedSeq: sqlite3_column_int64(stmt, 6),
            lastConnectedAt: columnText(stmt, 3),
            disconnectedAt: columnText(stmt, 4)
        )
    }

    /// The subscriber and its tags from one SELECT, so from one snapshot. It never creates the
    /// tables, so it works on a read-only connection and never waits for a writer.
    func subscriber(agentID: String) throws -> SubscriberRecord? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, """
            SELECT a.agent_id, a.generation, a.connection_state, a.last_connected_at, a.disconnected_at,
                   a.last_delivered_seq, a.last_acked_seq, s.tag
            FROM brainbar_agents a
            LEFT JOIN brainbar_subscriptions s ON s.agent_id = a.agent_id
            WHERE a.agent_id = ?
            ORDER BY s.tag
        """, -1, &stmt, nil)
        guard rc == SQLITE_OK else {
            // Nobody has subscribed yet on a store without the table. Any other failure is reported:
            // "no subscriber" means no tag filter and no ack floor.
            if rc == SQLITE_ERROR, try !tableExists("brainbar_agents") { return nil }
            throw sqliteFailure(.prepare(rc))
        }
        defer { sqlite3_finalize(stmt) }
        bindText(agentID, to: stmt, index: 1)

        var record: SubscriberRecord?
        var tags: [String] = []
        var stepRC = sqlite3_step(stmt)
        while stepRC == SQLITE_ROW {
            if let tag = columnText(stmt, 7) { tags.append(tag) }
            record = SubscriberRecord(
                agentID: columnText(stmt, 0) ?? agentID,
                generation: Int(sqlite3_column_int(stmt, 1)),
                connectionState: columnText(stmt, 2) ?? "disconnected",
                tags: tags,
                lastDeliveredSeq: sqlite3_column_int64(stmt, 5),
                lastAckedSeq: sqlite3_column_int64(stmt, 6),
                lastConnectedAt: columnText(stmt, 3),
                disconnectedAt: columnText(stmt, 4)
            )
            stepRC = sqlite3_step(stmt)
        }
        guard stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }
        return record
    }

    func markSubscriberDisconnected(agentID: String) throws {
        try ensureAuxiliarySchema()
        try ensureAgentRow(agentID: agentID)
        try executeUpdate(
            """
            UPDATE brainbar_agents
            SET connection_state = 'disconnected', disconnected_at = ?
            WHERE agent_id = ?
            """,
            binds: { stmt in
                bindText(Self.timestamp(), to: stmt, index: 1)
                bindText(agentID, to: stmt, index: 2)
            }
        )
    }

    func markDelivered(agentID: String, seq: Int64) throws {
        try ensureAuxiliarySchema()
        try ensureAgentRow(agentID: agentID)
        try executeUpdate(
            """
            UPDATE brainbar_agents
            SET last_delivered_seq = MAX(last_delivered_seq, ?), connection_state = 'connected', disconnected_at = NULL
            WHERE agent_id = ?
            """,
            binds: { stmt in
                sqlite3_bind_int64(stmt, 1, seq)
                bindText(agentID, to: stmt, index: 2)
            }
        )
    }

    /// Moves only the delivered mark, and only for the subscription generation the search ran for.
    /// It never changes the connection state, so it cannot bring a disconnected subscriber back.
    /// Another writer, in this process or another one, is waited for briefly, once; then this throws
    /// SQLITE_BUSY and the mark stays where it was. An unread search on the request queue gives up
    /// there; the push delivery queue tries again. A rename between the last identity check
    /// and COMMIT is still possible unless restore and delivery share a lock.
    func recordDelivery(agentID: String, generation: Int, seq: Int64) throws {
        let deadline = Date(timeIntervalSinceNow: 0.25)
        guard transactionLock.lock(before: deadline) else { throw DBError.step(SQLITE_BUSY) }
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let previous = try pragma("busy_timeout")
        guard let timeout = Int32(previous) else { throw DBError.noResult }
        // Spend the remaining wait on BEGIN only. Neither UPDATE nor COMMIT gets another wait.
        sqlite3_busy_timeout(db, Int32(min(250, max(0, deadline.timeIntervalSinceNow * 1_000))))
        defer { sqlite3_busy_timeout(db, timeout) }
        try withImmediateTransaction(retries: 0, commitRetries: 0) {
            sqlite3_busy_timeout(db, 0)
            guard currentFileIdentity != nil else { throw DBError.storeChanged }
            try withStatement("""
                UPDATE brainbar_agents
                SET last_delivered_seq = MAX(last_delivered_seq, ?)
                WHERE agent_id = ? AND generation = ?
                """) { stmt in
                sqlite3_bind_int64(stmt, 1, seq)
                bindText(agentID, to: stmt, index: 2)
                sqlite3_bind_int64(stmt, 3, Int64(generation))
                let rc = sqlite3_step(stmt)
                guard rc == SQLITE_DONE else { throw sqliteFailure(.step(rc)) }
            }
            guard currentFileIdentity != nil else { throw DBError.storeChanged }
        }
        Self.postDashboardChangeNotification()
    }

    func acknowledge(agentID: String, seq: Int64) throws {
        try ensureAuxiliarySchema()
        try ensureAgentRow(agentID: agentID)
        try executeUpdate(
            """
            UPDATE brainbar_agents
            SET last_delivered_seq = MAX(last_delivered_seq, ?),
                last_acked_seq = MAX(last_acked_seq, ?),
                connection_state = 'connected',
                disconnected_at = NULL
            WHERE agent_id = ?
            """,
            binds: { stmt in
                sqlite3_bind_int64(stmt, 1, seq)
                sqlite3_bind_int64(stmt, 2, seq)
                bindText(agentID, to: stmt, index: 3)
            }
        )
    }

    func chunkRowID(forChunkID chunkID: String) throws -> Int64? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "SELECT rowid FROM chunks WHERE id = ?", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText(chunkID, to: stmt, index: 1)
        let step = sqlite3_step(stmt)
        guard step == SQLITE_ROW else {
            guard step == SQLITE_DONE else { throw sqliteFailure(.step(step)) }
            return nil
        }
        return sqlite3_column_int64(stmt, 0)
    }

    func storedChunkDetails(chunkID: String, rowID: Int64) throws -> StoredChunkDetails? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "SELECT content, tags, importance FROM chunks WHERE id = ? AND rowid = ?", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText(chunkID, to: stmt, index: 1)
        sqlite3_bind_int64(stmt, 2, rowID)
        let stepRC = sqlite3_step(stmt)
        guard stepRC != SQLITE_DONE else { return nil }
        guard stepRC == SQLITE_ROW else { throw sqliteFailure(.step(stepRC)) }

        let contentUTF8 = columnData(stmt, 0) ?? Data()
        let content = String(decoding: contentUTF8, as: UTF8.self)
        let tagsJSON = columnText(stmt, 1) ?? "[]"
        let tagsData = Data(tagsJSON.utf8)
        let tags = (try? JSONDecoder().decode([String].self, from: tagsData)) ?? []
        let importance = Int(sqlite3_column_int(stmt, 2))
        return StoredChunkDetails(content: content, contentUTF8: contentUTF8, tags: tags, importance: importance)
    }

    func unreadCount(agentID: String, tags: [String]? = nil) throws -> Int {
        try ensureAuxiliarySchema()
        let ackFloor = try subscription(agentID: agentID)?.lastAckedSeq ?? 0
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }

        var conditions = ["c.rowid > ?", try searchableChunkWhereClause(alias: "c")]
        let filterTags = (tags?.isEmpty == false) ? tags! : try subscription(agentID: agentID)?.tags ?? []
        if !filterTags.isEmpty {
            conditions.append(Self.tagFilter(count: filterTags.count))
        }

        let sql = "SELECT COUNT(*) FROM chunks c WHERE \(conditions.joined(separator: " AND "))"
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        var paramIdx: Int32 = 1
        sqlite3_bind_int64(stmt, paramIdx, ackFloor)
        paramIdx += 1
        for tag in filterTags {
            bindText(tag, to: stmt, index: paramIdx)
            paramIdx += 1
        }

        let step = sqlite3_step(stmt)
        guard step == SQLITE_ROW else {
            guard step == SQLITE_DONE else { throw sqliteFailure(.step(step)) }
            throw DBError.noResult
        }
        return Int(sqlite3_column_int(stmt, 0))
    }

    /// Prevent close() from freeing a handle while a borrowed read still uses it.
    func withSQLiteHandle<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        return try body(db)
    }

#if DEBUG
    func expansionForTesting(_ query: String) throws -> (variants: [String], failure: Int32?) {
        try expandedSearchQueries(query, deadline: nil)
    }

    /// Lets private-fixture tests audit SQLite reads on the actual dashboard connection.
    func withSQLiteHandleForTesting<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
        try withSQLiteHandle(body)
    }
#endif

    func dashboardStats(
        activityWindowMinutes: Int = 30,
        bucketCount: Int = 12,
        includeSignalCoverage: Bool = true,
        now: Date? = nil
    ) throws -> DashboardStats {
        try dashboardStats(activityWindowMinutes: activityWindowMinutes, bucketCount: bucketCount,
                           includeSignalCoverage: includeSignalCoverage, at: now, reader: nil)
    }

    private func dashboardStats(
        activityWindowMinutes: Int, bucketCount: Int, includeSignalCoverage: Bool,
        at requestedTime: Date?, reader: MenuStatsReader?
    ) throws -> DashboardStats {
        let replayDebtBreakdown = replayDebtBreakdown()
        let pendingStoreFlushQueue = replayDebtBreakdown.pendingStores.snapshot
        let pendingStoreQueue = replayDebtBreakdown.deduplicatedSnapshot
        let watcherHealth = watcherHealthSnapshot()
        return try withReadTransaction {
            let liveWindowMinutes = 1
            let now = requestedTime ?? Date()
            guard bucketCount > 0 else {
                return DashboardStats(
                    chunkCount: 0,
                    enrichedChunkCount: 0,
                    pendingEnrichmentCount: 0,
                    enrichmentPercent: 0,
                    enrichmentRatePerMinute: 0,
                    databaseSizeBytes: databaseSizeBytes(),
                    recentActivityBuckets: [],
                    recentEnrichmentBuckets: [],
                    recentWriteFiveMinuteCount: 0,
                    recentEnrichmentFiveMinuteCount: 0,
                    activityWindowMinutes: activityWindowMinutes,
                    bucketCount: bucketCount,
                    liveWindowMinutes: liveWindowMinutes,
                    watcherHealth: watcherHealth
                )
            }

            let menu: MenuCounts
            if let reader {
                menu = try reader.counts(in: self, now: now)
            } else {
                // Independent queries for one-off callers and the reference in parity tests.
                menu = try MenuCounts(
                    total: scalarInt("SELECT COUNT(*) FROM chunks"),
                    lastWrite: dashboardLastWriteAt(now: now),
                    activity: recentActivityBuckets(activityWindowMinutes: activityWindowMinutes,
                                                    bucketCount: bucketCount, now: now),
                    agents: recentWriteBuckets(whereClause: Self.agentWriteSourceWhereClause,
                                               activityWindowMinutes: activityWindowMinutes,
                                               bucketCount: bucketCount, now: now),
                    fiveMinutes: recentActivityCount(windowSeconds: 300, now: now),
                    stores: brainStoreWriteCount(now: now)
                )
            }
            let signalCoverage: SignalCoverageSnapshot?
            if includeSignalCoverage {
                let counts = try dashboardSignalCoverageCounts()
                signalCoverage = SignalCoverageSnapshot(
                    eligibleChunkCount: counts.eligibleChunkCount,
                    ftsEligibleChunkCount: counts.ftsEligibleChunkCount,
                    vectorIndexedChunkCount: counts.vectorIndexedChunkCount,
                    ftsIndexedChunkCount: counts.ftsIndexedChunkCount,
                    trigramIndexedChunkCount: counts.trigramIndexedChunkCount
                )
            } else {
                signalCoverage = nil
            }
            let recentWatcherIngest = recentWatcherWriteBuckets(
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                now: now
            )
            let recentWatcherTruth = recentWatcherWriteBuckets(
                activityWindowMinutes: liveWindowMinutes,
                bucketCount: 1,
                now: now
            )

            return DashboardStats(
                chunkCount: menu.total,
                enrichedChunkCount: 0,
                failedEnrichmentCount: 0,
                skippedEnrichmentCount: 0,
                pendingEnrichmentCount: 0,
                enrichmentPercent: 0,
                enrichmentRatePerMinute: 0,
                databaseSizeBytes: databaseSizeBytes(),
                recentActivityBuckets: menu.activity,
                recentAgentWriteBuckets: menu.agents,
                recentWatcherWriteBuckets: recentWatcherIngest.buckets,
                recentEnrichmentBuckets: Array(repeating: 0, count: bucketCount),
                recentWriteFiveMinuteCount: menu.fiveMinutes,
                recentEnrichmentFiveMinuteCount: 0,
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                liveWindowMinutes: liveWindowMinutes,
                lastWriteAt: menu.lastWrite,
                lastEnrichedAt: nil,
                signalEligibleChunkCount: signalCoverage?.eligibleChunkCount ?? 0,
                ftsEligibleChunkCount: signalCoverage?.ftsEligibleChunkCount ?? 0,
                vectorIndexedChunkCount: signalCoverage?.vectorIndexedChunkCount ?? 0,
                ftsIndexedChunkCount: signalCoverage?.ftsIndexedChunkCount ?? 0,
                trigramIndexedChunkCount: signalCoverage?.trigramIndexedChunkCount ?? 0,
                signalCoverageIsAvailable: signalCoverage != nil,
                pendingStoreQueueDepth: pendingStoreQueue.depth,
                pendingStoreFlushQueueDepth: pendingStoreFlushQueue.depth,
                pendingStoreOldestQueuedAt: pendingStoreQueue.oldestQueuedAt,
                watcherHealth: watcherHealth,
                replayDebtBreakdown: replayDebtBreakdown,
                watcherRecentDistinctChunkCount: recentWatcherTruth.total,
                watcherFlowReadability: recentWatcherTruth.readability,
                brainStoreWrites: menu.stores
            )
        }
    }

    /// Single-transaction reference for tests. The running dashboard uses SignalCoverageCounter for both modes.
    func dashboardSignalCoverageSnapshot() throws -> SignalCoverageSnapshot {
        try withReadTransaction {
            let counts = try dashboardSignalCoverageCounts()
            return SignalCoverageSnapshot(
                eligibleChunkCount: counts.eligibleChunkCount,
                ftsEligibleChunkCount: counts.ftsEligibleChunkCount,
                vectorIndexedChunkCount: counts.vectorIndexedChunkCount,
                ftsIndexedChunkCount: counts.ftsIndexedChunkCount,
                trigramIndexedChunkCount: counts.trigramIndexedChunkCount
            )
        }
    }

    /// Windowed re-fetch of the three pipeline series for an ARBITRARY window
    /// (180 min for 3h, 1440 for 24h, …). This is what makes the shared
    /// Live/3h/24h selector show REAL historical data instead of relabeling the
    /// live buckets: the view calls this on timeframe change and feeds the result
    /// into the charts. Reuses the exact same per-source bucketing the live
    /// `dashboardStats` uses, so the wider windows are honest DB reads.
    func pipelineWindowBuckets(
        activityWindowMinutes: Int,
        bucketCount: Int = 12,
        now: Date = Date()
    ) throws -> PipelineWindowBuckets {
        try withReadTransaction {
            guard bucketCount > 0, activityWindowMinutes > 0 else {
                return PipelineWindowBuckets(
                    activityWindowMinutes: activityWindowMinutes,
                    bucketCount: bucketCount,
                    allWriteBuckets: Array(repeating: 0, count: max(bucketCount, 0)),
                    agentWriteBuckets: Array(repeating: 0, count: max(bucketCount, 0)),
                    watcherWriteBuckets: Array(repeating: 0, count: max(bucketCount, 0)),
                    enrichmentBuckets: Array(repeating: 0, count: max(bucketCount, 0)),
                    watcherFlowReadability: .readable
                )
            }

            let allWriteBuckets = try recentActivityBuckets(
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                now: now
            )
            let agentWriteBuckets = try recentWriteBuckets(
                whereClause: Self.agentWriteSourceWhereClause,
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                now: now
            )
            let watcherIngest = recentWatcherWriteBuckets(
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                now: now
            )
            return PipelineWindowBuckets(
                activityWindowMinutes: activityWindowMinutes,
                bucketCount: bucketCount,
                allWriteBuckets: allWriteBuckets,
                agentWriteBuckets: agentWriteBuckets,
                watcherWriteBuckets: watcherIngest.buckets,
                enrichmentBuckets: Array(repeating: 0, count: bucketCount),
                watcherFlowReadability: watcherIngest.readability
            )
        }
    }

    private func watcherHealthSnapshot() -> WatcherHealthFileRead {
        WatcherHealthReader.read(url: WatcherHealthReader.resolvedURL())
    }

    func dataVersion() throws -> Int {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "PRAGMA data_version", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW else { throw DBError.noResult }
        return Int(sqlite3_column_int(stmt, 0))
    }

    func exec(_ sql: String) {
        do {
            try execute(sql)
        } catch {
            NSLog("[BrainBar] SQL error: %@", String(describing: error))
        }
    }

    private func ensureAgentRow(agentID: String) throws {
        if try subscription(agentID: agentID) != nil {
            return
        }
        try executeUpdate(
            """
            INSERT OR IGNORE INTO brainbar_agents (
                agent_id, generation, connection_state, last_connected_at, disconnected_at, last_delivered_seq, last_acked_seq
            ) VALUES (?, 1, 'disconnected', NULL, NULL, 0, 0)
            """,
            binds: { stmt in bindText(agentID, to: stmt, index: 1) }
        )
    }

    private func scalarInt(_ sql: String) throws -> Int {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW else { throw DBError.noResult }
        return Int(sqlite3_column_int(stmt, 0))
    }


    /// Same routing as the knowledge FTS triggers in vector_store.py.
    func knowledgeClassPredicate(alias: String = "c") throws -> String {
        try columnNames(of: "chunks").contains("content_class")
            ? "COALESCE(\(alias).content_class, 'knowledge') NOT IN ('operational', 'test', 'benchmark', 'cold')"
            : "1"
    }

    private func dashboardSignalCoverageCounts() throws -> (
        eligibleChunkCount: Int,
        ftsEligibleChunkCount: Int,
        vectorIndexedChunkCount: Int,
        ftsIndexedChunkCount: Int,
        trigramIndexedChunkCount: Int
    ) {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        let searchableWhereClause = try searchableChunkWhereClause(alias: "c", includeHiddenSources: true)
        let knowledgeWhereClause = searchableWhereClause + " AND " + (try knowledgeClassPredicate())
        return (
            eligibleChunkCount: try scalarInt("SELECT COUNT(*) FROM chunks AS c WHERE \(searchableWhereClause)"),
            ftsEligibleChunkCount: try scalarInt("SELECT COUNT(*) FROM chunks AS c WHERE \(knowledgeWhereClause)"),
            vectorIndexedChunkCount: try joinedCoverageCount(
                tableName: "chunk_vectors_rowids",
                idColumn: "id",
                searchableWhereClause: searchableWhereClause
            ),
            ftsIndexedChunkCount: try joinedCoverageCount(
                tableName: "chunks_fts",
                idColumn: "chunk_id",
                searchableWhereClause: knowledgeWhereClause
            ),
            trigramIndexedChunkCount: try joinedCoverageCount(
                tableName: "chunks_fts_trigram",
                idColumn: "chunk_id",
                searchableWhereClause: knowledgeWhereClause
            )
        )
    }

    private func joinedCoverageCount(tableName: String, idColumn: String, searchableWhereClause: String) throws -> Int {
        let allowedTables = [
            "chunk_vectors_rowids": "id",
            "chunks_fts": "chunk_id",
            "chunks_fts_trigram": "chunk_id",
        ]
        guard allowedTables[tableName] == idColumn else {
            throw DBError.exec(SQLITE_ERROR, "invalid coverage table")
        }
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard try tableExists(tableName) else { return 0 }
        guard try tableColumns(name: tableName, on: db).contains(idColumn) else { return 0 }
        return try scalarInt("""
            SELECT COUNT(DISTINCT signal.\(idColumn))
            FROM \(tableName) AS signal
            INNER JOIN chunks AS c ON c.id = signal.\(idColumn)
            WHERE \(searchableWhereClause)
        """)
    }

    /// `includeHiddenSources` drops the class gate entirely (dashboard coverage counts only).
    /// `includeOptInHiddenSources` is brain_search's unadvertised opt-in: it reveals desktop
    /// and agent-thinking rows, while brain-workers stay hidden.
    func searchableChunkWhereClause(
        alias: String,
        includeHiddenSources: Bool = false,
        includeOptInHiddenSources: Bool = false
    ) throws -> String {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let columns = try tableColumns(name: "chunks", on: db)
        return Self.searchableChunkWhereClause(
            alias: alias, columns: columns, includeHiddenSources: includeHiddenSources,
            includeOptInHiddenSources: includeOptInHiddenSources
        )
    }

    private static func activeLifecycle(alias: String, columns: Set<String>) -> String? {
        let lifecycle = ["superseded_by", "aggregated_into", "archived_at"]
            .filter { columns.contains($0) }.map { "\(alias).\($0) IS NULL" }
        return lifecycle.isEmpty ? nil : lifecycle.joined(separator: " AND ")
    }

    private static func searchableChunkWhereClause(
        alias: String, columns: Set<String>, includeHiddenSources: Bool = false,
        includeOptInHiddenSources: Bool = false, requireContent: Bool = true, visibleReplacement: String? = nil
    ) -> String {
        var clauses: [String] = []
        // A merged fact can use the survivor's lifecycle, never its class or invalidation
        // in place of the original's. The Python card also accepts empty source text.
        if requireContent && columns.contains("content") {
            clauses.append("\(alias).content IS NOT NULL")
            clauses.append("\(alias).content != ''")
        }
        if let active = activeLifecycle(alias: alias, columns: columns) {
            clauses.append(visibleReplacement.map { "((\(active)) OR \($0))" } ?? active)
        }
        // Coverage counts indexed rows, including retired history. Only search needs current rows.
        if !includeHiddenSources && columns.contains("invalid_at") {
            clauses.append("\(alias).invalid_at IS NULL")
        }
        if !includeHiddenSources && columns.contains("source_class") {
            clauses.append(Self.sourceClassClause(alias: alias, includeOptIn: includeOptInHiddenSources))
        }
        return clauses.isEmpty ? "1 = 1" : clauses.joined(separator: " AND ")
    }

    private static func sourceClassClause(alias: String, includeOptIn: Bool) -> String {
        // Same lists as source_visibility.py. Brain-workers stay hidden even with opt-in.
        let hidden = includeOptIn ? alwaysHiddenSourceClasses : optInHiddenSourceClasses + alwaysHiddenSourceClasses
        let values = hidden.map { "'\($0)'" }.joined(separator: ", ")
        return "(\(alias).source_class IS NULL OR \(alias).source_class NOT IN (\(values)))"
    }

    private func dashboardLastWriteAt(now: Date) throws -> Date? {
        try latestIndexedTimestampEpoch(
            column: "created_at", whereClause: nil,
            since: now.addingTimeInterval(-Self.dashboardLatestEventLookbackSeconds)
        )
    }

    private func recentActivityBuckets(activityWindowMinutes: Int, bucketCount: Int, now: Date) throws -> [Int] {
        guard activityWindowMinutes > 0 else { return Array(repeating: 0, count: bucketCount) }

        return try indexedTimestampBuckets(
            column: "created_at",
            whereClause: nil,
            activityWindowMinutes: activityWindowMinutes,
            bucketCount: bucketCount,
            now: now
        )
    }

    private func recentWriteBuckets(
        whereClause: String,
        activityWindowMinutes: Int,
        bucketCount: Int,
        now: Date
    ) throws -> [Int] {
        guard activityWindowMinutes > 0 else { return Array(repeating: 0, count: bucketCount) }

        return try indexedTimestampBuckets(
            column: "created_at",
            whereClause: whereClause,
            activityWindowMinutes: activityWindowMinutes,
            bucketCount: bucketCount,
            now: now
        )
    }

    private func recentWatcherWriteBuckets(
        activityWindowMinutes: Int,
        bucketCount: Int,
        now: Date
    ) -> WatcherIngestSnapshot {
        let empty = Array(repeating: 0, count: max(bucketCount, 0))
        guard activityWindowMinutes > 0, bucketCount > 0 else {
            return WatcherIngestSnapshot(buckets: empty, readability: .readable)
        }

        do {
            guard try tableExists("watcher_liveness_events"), let db else {
                return WatcherIngestSnapshot(
                    buckets: empty,
                    readability: .unreadable("watcher_liveness_events table unavailable")
                )
            }
            let columns = try tableColumns(name: "watcher_liveness_events", on: db)
            guard columns.contains("chunk_id"), columns.contains("ingested_at") else {
                return WatcherIngestSnapshot(
                    buckets: empty,
                    readability: .unreadable("watcher_liveness_events columns unavailable")
                )
            }
            return WatcherIngestSnapshot(
                buckets: try distinctWatcherIngestBuckets(
                    activityWindowMinutes: activityWindowMinutes,
                    bucketCount: bucketCount,
                    now: now
                ),
                readability: .readable
            )
        } catch {
            return WatcherIngestSnapshot(
                buckets: empty,
                readability: .unreadable(String(describing: error))
            )
        }
    }


    private func recentActivityCount(windowSeconds: TimeInterval, now: Date) throws -> Int {
        guard windowSeconds > 0 else { return 0 }
        return try indexedTimestampEpochs(
            column: "created_at",
            whereClause: nil,
            since: now.addingTimeInterval(-windowSeconds)
        ).count
    }



    private func indexedTimestampBuckets(
        column: String,
        whereClause: String?,
        activityWindowMinutes: Int,
        bucketCount: Int,
        now: Date
    ) throws -> [Int] {
        let windowDuration = Double(activityWindowMinutes * 60)
        let bucketWidthSeconds = max(1, windowDuration / Double(bucketCount))
        let windowStart = now.addingTimeInterval(-windowDuration)
        let epochs = try indexedTimestampEpochs(
            column: column,
            whereClause: whereClause,
            since: windowStart
        )
        var buckets = Array(repeating: 0, count: bucketCount)

        for epoch in epochs {
            let eventDate = Date(timeIntervalSince1970: TimeInterval(epoch))
            let offset = eventDate.timeIntervalSince(windowStart)
            if offset < 0 { continue }
            if offset > windowDuration { continue }

            let rawIndex = Int(offset / bucketWidthSeconds)
            let clampedIndex = min(max(rawIndex, 0), bucketCount - 1)
            buckets[clampedIndex] += 1
        }

        return buckets
    }

    private func distinctWatcherIngestBuckets(
        activityWindowMinutes: Int,
        bucketCount: Int,
        now: Date
    ) throws -> [Int] {
        guard bucketCount > 0, activityWindowMinutes > 0 else { return Array(repeating: 0, count: max(bucketCount, 0)) }
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }

        let windowDuration = Double(activityWindowMinutes * 60)
        let bucketWidthSeconds = max(1, windowDuration / Double(bucketCount))
        let windowStart = now.addingTimeInterval(-windowDuration)
        let cutoffEpoch = Int64(windowStart.timeIntervalSince1970)
        let nowEpoch = Int64(now.timeIntervalSince1970)
        var buckets = Array(repeating: 0, count: bucketCount)

        let sql = """
            SELECT MIN(ingested_at) AS first_ingested_at
            FROM watcher_liveness_events
            WHERE ingested_at >= ?
              AND ingested_at <= ?
            GROUP BY chunk_id
            ORDER BY first_ingested_at ASC
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int64(stmt, 1, cutoffEpoch)
        sqlite3_bind_int64(stmt, 2, nowEpoch)

        while sqlite3_step(stmt) == SQLITE_ROW {
            let epoch = sqlite3_column_int64(stmt, 0)
            let offset = Double(epoch - cutoffEpoch)
            if offset < 0 { continue }
            if offset > windowDuration { continue }

            let rawIndex = Int(offset / bucketWidthSeconds)
            let clampedIndex = min(max(rawIndex, 0), bucketCount - 1)
            buckets[clampedIndex] += 1
        }

        return buckets
    }

    private func indexedTimestampEpochs(
        column: String,
        whereClause: String?,
        since cutoffDate: Date
    ) throws -> [Int64] {
        let cutoffEpoch = Int64(cutoffDate.timeIntervalSince1970)
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let epochSQL = Self.normalizedUnixEpochSQL(for: column)
        let indexLowerBound = cutoffDate.addingTimeInterval(-Self.dashboardTimestampIndexLookbackPaddingSeconds)
        let cutoffText = Self.dashboardTimestampIndexCutoffFormatter.string(from: indexLowerBound)
        var predicates = ["\(column) IS NOT NULL", "\(column) >= ?"]
        if let whereClause {
            predicates.append(whereClause)
        }
        let sql = """
            SELECT \(epochSQL) AS event_epoch
            FROM chunks
            WHERE \(predicates.joined(separator: " AND "))
            ORDER BY \(column) ASC
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        bindText(cutoffText, to: stmt, index: 1)

        var values: [Int64] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            guard sqlite3_column_type(stmt, 0) != SQLITE_NULL else { continue }
            let epoch = sqlite3_column_int64(stmt, 0)
            if epoch >= cutoffEpoch { values.append(epoch) }
        }
        return values
    }

    private func latestIndexedTimestampEpoch(
        column: String,
        whereClause: String?,
        since cutoffDate: Date
    ) throws -> Date? {
        let recentEpoch = try latestIndexedEpochSince(
            column: column,
            whereClause: whereClause,
            since: cutoffDate
        )
        if let recentEpoch {
            return Date(timeIntervalSince1970: TimeInterval(recentEpoch))
        }

        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let epochSQL = Self.normalizedUnixEpochSQL(for: column)
        var predicates = ["\(column) IS NOT NULL", "TRIM(\(column)) != ''"]
        if let whereClause {
            predicates.append(whereClause)
        }
        let sql = """
            SELECT MAX(event_epoch)
            FROM (
                SELECT \(epochSQL) AS event_epoch
                FROM chunks
                WHERE \(predicates.joined(separator: " AND "))
            )
            WHERE event_epoch IS NOT NULL
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }

        guard sqlite3_step(stmt) == SQLITE_ROW, sqlite3_column_type(stmt, 0) != SQLITE_NULL else {
            return nil
        }

        return Date(timeIntervalSince1970: TimeInterval(sqlite3_column_int64(stmt, 0)))
    }

    private func latestIndexedEpochSince(
        column: String,
        whereClause: String?,
        since cutoffDate: Date
    ) throws -> Int64? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let epochSQL = Self.normalizedUnixEpochSQL(for: column)
        let indexLowerBound = cutoffDate.addingTimeInterval(-Self.dashboardTimestampIndexLookbackPaddingSeconds)
        let cutoffText = Self.dashboardTimestampIndexCutoffFormatter.string(from: indexLowerBound)
        var predicates = ["\(column) IS NOT NULL", "\(column) >= ?"]
        if let whereClause {
            predicates.append(whereClause)
        }
        let sql = """
            SELECT MAX(\(epochSQL)) AS event_epoch
            FROM chunks
            WHERE \(predicates.joined(separator: " AND "))
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        bindText(cutoffText, to: stmt, index: 1)

        let stepRc = sqlite3_step(stmt)
        guard stepRc == SQLITE_ROW else { throw DBError.step(stepRc) }
        guard sqlite3_column_type(stmt, 0) != SQLITE_NULL else { return nil }

        let epoch = sqlite3_column_int64(stmt, 0)
        let cutoffEpoch = Int64(cutoffDate.timeIntervalSince1970)
        return epoch >= cutoffEpoch ? epoch : nil
    }

    /// `unixepoch(..., 'subsec')` needs SQLite 3.42; macOS 14, BrainBar's floor, ships 3.43.
    private static func normalizedUnixEpochSQL(for column: String, subsecond: Bool = false) -> String {
        let subsec = subsecond ? ", 'subsec'" : ""
        return """
        CASE
            WHEN \(column) IS NULL OR TRIM(\(column)) = '' THEN NULL
            WHEN substr(\(column), -1) = 'Z' THEN unixepoch(\(column)\(subsec))
            WHEN substr(\(column), -6, 1) IN ('+', '-') THEN unixepoch(\(column)\(subsec))
            WHEN instr(\(column), 'T') > 0 THEN unixepoch(\(column), 'utc'\(subsec))
            ELSE unixepoch(\(column)\(subsec))
        END
        """
    }

    private static let dashboardTimestampIndexCutoffFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return formatter
    }()

    private static let dashboardLatestEventLookbackSeconds: TimeInterval = 30 * 24 * 60 * 60
    private static let dashboardTimestampIndexLookbackPaddingSeconds: TimeInterval = 24 * 60 * 60

    private func databaseSizeBytes() -> Int64 {
        let candidates = [path, "\(path)-wal", "\(path)-shm"]
        return candidates.reduce(into: Int64(0)) { total, candidate in
            let attributes = try? FileManager.default.attributesOfItem(atPath: candidate)
            total += (attributes?[.size] as? NSNumber)?.int64Value ?? 0
        }
    }

    private func subscriptionTags(agentID: String) throws -> [String] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let sql = "SELECT tag FROM brainbar_subscriptions WHERE agent_id = ? ORDER BY tag"
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText(agentID, to: stmt, index: 1)

        var tags: [String] = []
        var stepRC = sqlite3_step(stmt)
        while stepRC == SQLITE_ROW {
            if let tag = columnText(stmt, 0) {
                tags.append(tag)
            }
            stepRC = sqlite3_step(stmt)
        }
        guard stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }
        return tags
    }

    private func withImmediateTransaction<T>(
        retries: Int = 3,
        commitRetries: Int = 3,
        shouldCancel: () -> Bool = { false },
        _ body: () throws -> T
    ) throws -> T {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard !explicitTransactionIsOpen else {
            throw DBError.exec(SQLITE_MISUSE, "nested transactions are not supported")
        }
        if shouldCancel() {
            throw CancellationError()
        }
        try execute("BEGIN IMMEDIATE", retries: retries)
        explicitTransactionIsOpen = true
        do {
            let result = try body()
            try execute("COMMIT", retries: commitRetries)
            explicitTransactionIsOpen = false
            return result
        } catch {
            try? execute("ROLLBACK")
            explicitTransactionIsOpen = false
            throw error
        }
    }

    func columnNames(of table: String) throws -> Set<String> {
        try withSQLiteHandle { try tableColumns(name: table, on: $0) }
    }

    func withStatement(_ sql: String, _ body: (OpaquePointer) throws -> Void) throws {
        try withSQLiteHandle { handle in
            var statement: OpaquePointer?
            let code = sqlite3_prepare_v2(handle, sql, -1, &statement, nil)
            guard code == SQLITE_OK, let statement else { throw sqliteFailure(.prepare(code)) }
            defer { sqlite3_finalize(statement) }
            try body(statement)
        }
    }

    /// Every row or an error: a cut-off read would pass for a smaller count.
    func forEachRow(_ sql: String, _ body: (OpaquePointer) -> Void) throws {
        try withStatement(sql) { statement in
            var code = sqlite3_step(statement)
            while code == SQLITE_ROW {
                body(statement)
                code = sqlite3_step(statement)
            }
            guard code == SQLITE_DONE else { throw DBError.step(code) }
        }
    }

    func withReadTransaction<T>(
        shouldCancel: () -> Bool = { false },
        _ body: () throws -> T
    ) throws -> T {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard !explicitTransactionIsOpen else {
            throw DBError.exec(SQLITE_MISUSE, "nested transactions are not supported")
        }
        if shouldCancel() {
            throw CancellationError()
        }
        try execute("BEGIN", retries: 3)
        explicitTransactionIsOpen = true
        do {
            let result = try body()
            try execute("COMMIT", retries: 3)
            explicitTransactionIsOpen = false
            return result
        } catch {
            try? execute("ROLLBACK")
            explicitTransactionIsOpen = false
            throw error
        }
    }

    private func executeUpdate(
        _ sql: String,
        binds: (OpaquePointer) -> Void
    ) throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        try runWriteStatementLocked(on: db, sql: sql, retries: 3, bind: binds)
    }

    private func execute(_ sql: String, retries: Int = 0, retryDelayMillis: UInt32 = 250) throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        try executeUnlocked(sql, retries: retries, retryDelayMillis: retryDelayMillis)
    }

    private func executeUnlocked(_ sql: String, retries: Int = 0, retryDelayMillis: UInt32 = 250) throws {
        guard let db else { throw DBError.notOpen }
        var attempts = 0
        while true {
            var errMsg: UnsafeMutablePointer<CChar>?
            let rc = sqlite3_exec(db, sql, nil, nil, &errMsg)
            if rc == SQLITE_OK {
                sqlite3_free(errMsg)
                if Self.isMutationStatement(sql) {
                    Self.postDashboardChangeNotification()
                }
                return
            }

            let message = errMsg.map { String(cString: $0) } ?? "unknown error"
            sqlite3_free(errMsg)

            if Self.isRetryableStoreErrorCode(rc), attempts < retries {
                attempts += 1
                usleep(retryDelayMillis * 1_000)
                continue
            }

            throw sqliteFailure(.exec(rc, message))
        }
    }

    private func runWriteStatement(
        on handle: OpaquePointer?,
        sql: String,
        retries: Int = 0,
        retryDelayMillis: UInt32 = 250,
        bind: (OpaquePointer) -> Void
    ) throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        try runWriteStatementLocked(
            on: handle,
            sql: sql,
            retries: retries,
            retryDelayMillis: retryDelayMillis,
            bind: bind
        )
    }

    private func runWriteStatementLocked(
        on handle: OpaquePointer?,
        sql: String,
        retries: Int = 0,
        retryDelayMillis: UInt32 = 250,
        bind: (OpaquePointer) -> Void
    ) throws {
        guard let handle else { throw DBError.notOpen }
        var attempts = 0

        while true {
            var stmt: OpaquePointer?
            let prepareRC = sqlite3_prepare_v2(handle, sql, -1, &stmt, nil)
            guard prepareRC == SQLITE_OK, let stmt else {
                if Self.isRetryableStoreErrorCode(prepareRC), attempts < retries {
                    attempts += 1
                    usleep(retryDelayMillis * 1_000)
                    continue
                }
                throw sqliteFailure(.prepare(prepareRC))
            }

            bind(stmt)
            let stepRC = sqlite3_step(stmt)
            sqlite3_finalize(stmt)

            if stepRC == SQLITE_DONE {
                Self.postDashboardChangeNotification()
                return
            }

            if Self.isRetryableStoreErrorCode(stepRC), attempts < retries {
                attempts += 1
                usleep(retryDelayMillis * 1_000)
                continue
            }

            throw sqliteFailure(.step(stepRC))
        }
    }

    private func openConnection(path: String, create: Bool) throws -> OpaquePointer {
        var handle: OpaquePointer?
        let flags = openConfiguration.readOnly
            ? SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX
            : SQLITE_OPEN_READWRITE | (create ? SQLITE_OPEN_CREATE : 0) | SQLITE_OPEN_FULLMUTEX
        let rc = sqlite3_open_v2(path, &handle, flags, nil)
        guard rc == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            throw DBError.open(path, rc)
        }
        NSLog("[BrainBar] Database opened %@", openConfiguration.readOnly ? "READONLY" : "READWRITE")
        return handle
    }

    private func configureConnection(_ handle: OpaquePointer?) throws {
        guard let handle else { throw DBError.notOpen }
        // AIDEV-NOTE: busy_timeout FIRST — 30s because watch agent holds locks during enrichment.
        try executeOnHandle(handle, sql: "PRAGMA busy_timeout = \(openConfiguration.busyTimeoutMillis)")
        if openConfiguration.readOnly {
            try executeOnHandle(handle, sql: "PRAGMA query_only = ON")
            try executeOnHandle(handle, sql: "PRAGMA cache_size = -64000")
            try executeOnHandle(handle, sql: "PRAGMA foreign_keys = ON")
            return
        }
        // AIDEV-NOTE: Skip journal_mode=WAL if already set — the PRAGMA itself needs a write lock
        // which blocks indefinitely when the watch agent is active. WAL is already set by Python.
        let currentMode = queryPragma(handle, name: "journal_mode")
        if currentMode?.lowercased() != "wal" {
            try executeOnHandle(handle, sql: "PRAGMA journal_mode = WAL")
        } else {
            NSLog("[BrainBar] journal_mode already WAL — skipping PRAGMA")
        }
        // Mirror Python's writer_policy.py retained-file limit. Recycle retained allocation at
        // a WAL reset; active writes and pinned readers may still need more bytes.
        try executeOnHandle(handle, sql: "PRAGMA journal_size_limit = 256000000")
        // Keep interactive stores on a 25 ms busy budget near ~4 MB checkpoints, avoiding ~41 MB commit spikes.
        try executeOnHandle(handle, sql: "PRAGMA wal_autocheckpoint = 1000")
        try executeOnHandle(handle, sql: "PRAGMA cache_size = -64000")
        try executeOnHandle(handle, sql: "PRAGMA synchronous = NORMAL")
        try executeOnHandle(handle, sql: "PRAGMA foreign_keys = ON")
    }

    private func queryPragma(_ handle: OpaquePointer, name: String) -> String? {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(handle, "PRAGMA \(name)", -1, &stmt, nil)
        guard rc == SQLITE_OK, let stmt else { return nil }
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        guard let cStr = sqlite3_column_text(stmt, 0) else { return nil }
        return String(cString: cStr)
    }

    private func executeOnHandle(_ handle: OpaquePointer, sql: String) throws {
        var errMsg: UnsafeMutablePointer<CChar>?
        let rc = sqlite3_exec(handle, sql, nil, nil, &errMsg)
        if rc == SQLITE_OK {
            sqlite3_free(errMsg)
            return
        }
        let message = errMsg.map { String(cString: $0) } ?? "unknown error"
        sqlite3_free(errMsg)
        throw sqliteFailure(.exec(rc, message))
    }

    private func encodeJSON(_ array: [String]) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: array)
        return String(data: data, encoding: .utf8) ?? "[]"
    }

    private func columnText(_ stmt: OpaquePointer?, _ col: Int32) -> String? {
        guard let cStr = sqlite3_column_text(stmt, col) else { return nil }
        return String(cString: cStr)
    }

    private func columnData(_ stmt: OpaquePointer?, _ col: Int32) -> Data? {
        guard sqlite3_column_type(stmt, col) != SQLITE_NULL else { return nil }
        let byteCount = Int(sqlite3_column_bytes(stmt, col))
        guard byteCount > 0 else { return Data() }
        guard let bytes = sqlite3_column_blob(stmt, col) else { return nil }
        return Data(bytes: bytes, count: byteCount)
    }

    private func bindText(_ value: String, to stmt: OpaquePointer?, index: Int32) {
        sqlite3_bind_text(stmt, index, value, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self))
    }

    private static func isMutationStatement(_ sql: String) -> Bool {
        let keyword = sql
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: \.isWhitespace)
            .first?
            .lowercased()

        return [
            "insert", "update", "delete", "replace",
            "create", "drop", "alter"
        ].contains(keyword ?? "")
    }

    private static func postDashboardChangeNotification() {
        CFNotificationCenterPostNotification(
            CFNotificationCenterGetDarwinNotifyCenter(),
            CFNotificationName(dashboardDidChangeNotification as CFString),
            nil,
            nil,
            true
        )
    }

    private func sanitizeFTS5Query(_ query: String) -> String {
        let tokens = query.split(separator: " ").compactMap { token -> String? in
            let cleaned = token
                .replacingOccurrences(of: "\"", with: "")
                .replacingOccurrences(of: "*", with: "")
                .trimmingCharacters(in: .whitespaces)
            guard !cleaned.isEmpty else { return nil }
            return "\"\(cleaned)\"*"
        }
        guard !tokens.isEmpty else { return "\"\"" }
        // Prefix search keeps typeahead fast while the reranker narrows the
        // bounded candidate set later in the search pipeline. Keep short
        // queries precise, but avoid over-constraining longer natural-language
        // queries into zero-result intersections.
        return tokens.joined(separator: tokens.count >= 4 ? " OR " : " ")
    }

    private func sanitizeTrigramFTS5Query(_ query: String) -> String {
        let cleaned = query
            .replacingOccurrences(of: "\"", with: "")
            .replacingOccurrences(of: "*", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return "" }
        return "\"\(cleaned)\""
    }

    private func normalizedSourceFilter(_ source: String?) -> String? {
        guard let source = source?.trimmingCharacters(in: .whitespacesAndNewlines), !source.isEmpty else {
            return nil
        }
        return source == "all" ? nil : source
    }

    /// `failure` is the SQLite code of an alias lookup that did not finish; its variants may be missing.
    private func expandedSearchQueries(
        _ query: String,
        deadline: StatementDeadline?
    ) throws -> (variants: [String], failure: Int32?) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ([], nil) }

        var variants: [String] = [trimmed]
        var failure: Int32?
        let tokens = trimmed.split(separator: " ").map(String.init)
        // SQL compares bytes. Swift String equality would merge canonically equivalent keys.
        let keys = tokens.map { token -> Data? in
            let surface = normalizedAliasSurface(token)
            guard surface.count >= 3 else { return nil }
            // bindText uses a NUL-terminated string.
            return Data(surface.utf8.prefix { $0 != 0 })
        }
        var seenKeys = Set<Data>()
        let distinct = keys.compactMap { $0 }.filter { seenKeys.insert($0).inserted }
        var aliases: [Data: [String]] = [:]
        var remaining = distinct[...]
        while !remaining.isEmpty {
            if deadline?.stops() == true { break }
            let batch = try kgAliasReplacements(for: remaining, into: &aliases)
            if let code = batch.failure, case .storeChanged = sqliteFailure(.step(code)) {
                throw DBError.storeChanged
            }
            failure = failure ?? batch.failure
            remaining = remaining.dropFirst(batch.count)
        }

        for (token, key) in zip(tokens, keys) {
            if deadline?.stops() == true { break }
            let replacements = lexicalDefenseReplacements(for: token) + (key.flatMap { aliases[$0] } ?? [])
            for replacement in replacements where replacement != token {
                variants.append(replaceToken(token, with: replacement, in: trimmed))
            }
        }

        var seen = Set<String>()
        return (variants.filter { seen.insert($0.lowercased()).inserted }, failure)
    }

    private func lexicalDefenseReplacements(for token: String) -> [String] {
        let normalized = token
            .trimmingCharacters(in: .punctuationCharacters.union(.whitespacesAndNewlines))
            .lowercased()
        return (Self.lexicalDefenseReplacements[normalized] ?? []) + userLexicalAliases.replacements(for: token)
    }

    private func kgAliasReplacements(
        for keys: ArraySlice<Data>, into replacements: inout [Data: [String]]
    ) throws -> (count: Int, failure: Int32?) {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { return (keys.count, nil) }
        let limit = Int(sqlite3_limit(db, SQLITE_LIMIT_VARIABLE_NUMBER, -1))
        let batch = keys.prefix(max(1, limit))
        let parameters = (1...batch.count).map { "?\($0)" }.joined(separator: ",")
        func surface(_ column: String) -> String {
            "lower(replace(replace(replace(replace(\(column), '-', ''), '_', ''), '.', ''), ' ', ''))"
        }
        // Keep the displayed name first for the original UNION ordering. The second
        // column must be the matched alias even when we return the entity's name.
        let sql = """
            SELECT name, \(surface("name")) FROM kg_entities
            WHERE \(surface("name")) IN (\(parameters))
            UNION
            SELECT alias, \(surface("alias")) FROM kg_entity_aliases
            WHERE \(surface("alias")) IN (\(parameters))
            UNION
            SELECT e.name, \(surface("a.alias"))
            FROM kg_entity_aliases a
            JOIN kg_entities e ON e.id = a.entity_id
            WHERE \(surface("a.alias")) IN (\(parameters))
        """
        var stmt: OpaquePointer?
        let prepareRC = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard prepareRC == SQLITE_OK else {
            guard prepareRC == SQLITE_ERROR else { return (batch.count, prepareRC) }
            // A store without the entity tables has no aliases. Any other failure hides some.
            do {
                let tablesExist = try tableExists("kg_entities") && tableExists("kg_entity_aliases")
                return (batch.count, tablesExist ? prepareRC : nil)
            } catch {
                if case DBError.storeChanged = error { throw error }
                return (batch.count, (error as? DBError)?.sqliteCode ?? prepareRC)
            }
        }
        defer { sqlite3_finalize(stmt) }
        for (offset, key) in batch.enumerated() {
            bindText(String(decoding: key, as: UTF8.self), to: stmt, index: Int32(offset + 1))
        }

        var stepRC = sqlite3_step(stmt)
        while stepRC == SQLITE_ROW {
            if let value = columnText(stmt, 0), !value.isEmpty, let key = columnText(stmt, 1) {
                replacements[Data(key.utf8), default: []].append(value)
            }
            stepRC = sqlite3_step(stmt)
        }
        return (batch.count, stepRC == SQLITE_DONE ? nil : stepRC)
    }

    private func normalizedAliasSurface(_ value: String) -> String {
        value
            .lowercased()
            .replacingOccurrences(of: "-", with: "")
            .replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: ".", with: "")
            .replacingOccurrences(of: " ", with: "")
    }

    private func replaceToken(_ token: String, with replacement: String, in query: String) -> String {
        guard let range = query.range(of: token) else { return query }
        var copy = query
        copy.replaceSubrange(range, with: replacement)
        return copy
    }

    private func appendDeduped(
        _ rows: [[String: Any]],
        to results: inout [[String: Any]],
        seenChunkIDs: inout Set<String>,
        limit: Int
    ) {
        for row in rows {
            guard results.count < limit else { return }
            guard let chunkID = row["chunk_id"] as? String else { continue }
            if seenChunkIDs.insert(chunkID).inserted {
                results.append(row)
            }
        }
    }

    private func exactChunkIDSearchResult(
        query: String,
        limit: Int,
        project: String?,
        source: String?,
        tag: String?,
        importanceMin: Double?,
        created: SearchDateRange?,
        includeHiddenSourceClasses: Bool = false
    ) throws -> [[String: Any]]? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard limit > 0, !query.contains(where: { $0.isWhitespace }), query.contains("-") else {
            return nil
        }

        let targetID = try resolvedReceiptID(query)
        let sourceFilter = normalizedSourceFilter(source)
        var conditions = [
            "c.id = ?",
            try searchableChunkWhereClause(alias: "c", includeOptInHiddenSources: includeHiddenSourceClasses),
        ]
        if project != nil { conditions.append("(c.project = ? OR c.project IS NULL)") }
        if sourceFilter != nil { conditions.append("c.source = ?") }
        if tag != nil { conditions.append(Self.tagFilter(count: 1)) }
        if importanceMin != nil { conditions.append("c.importance >= ?") }
        let dateConditions = created?.conditions(column: "c.created_at") ?? []
        conditions += dateConditions.map(\.sql)

        let sql = """
            SELECT c.rowid, c.id, c.content, c.source_file, c.project, c.content_type, c.importance,
                   c.created_at, c.summary, c.tags, c.conversation_id, c.source, \(try sourceClassSelectExpression(on: db))
            FROM chunks c
            WHERE \(conditions.joined(separator: " AND "))
            LIMIT 1
        """

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        var paramIdx: Int32 = 1
        bindText(targetID, to: stmt, index: paramIdx)
        paramIdx += 1
        if let project {
            bindText(project, to: stmt, index: paramIdx)
            paramIdx += 1
        }
        if let sourceFilter {
            bindText(sourceFilter, to: stmt, index: paramIdx)
            paramIdx += 1
        }
        if let tag {
            bindText(tag, to: stmt, index: paramIdx)
            paramIdx += 1
        }
        if let importanceMin {
            sqlite3_bind_double(stmt, paramIdx, importanceMin)
            paramIdx += 1
        }
        for value in dateConditions.flatMap(\.values) {
            bindText(value, to: stmt, index: paramIdx)
            paramIdx += 1
        }

        let stepRC = sqlite3_step(stmt)
        if stepRC == SQLITE_ROW {
            return [searchRow(from: stmt, score: 1.0, sourceClassColumn: 12)]
        }
        guard stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }

        // A hidden or retired ID is a miss. Ranked search may still find visible references.
        return try searchableChunkExists(id: targetID, includeOptIn: includeHiddenSourceClasses) ? [] : nil
    }

    private func searchableChunkExists(id: String, includeOptIn: Bool) throws -> Bool {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let visibility = try searchableChunkWhereClause(alias: "c", includeOptInHiddenSources: includeOptIn)
        let sql = "SELECT 1 FROM chunks c WHERE c.id = ? AND \(visibility) LIMIT 1"
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText(id, to: stmt, index: 1)
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW || stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }
        return stepRC == SQLITE_ROW
    }

    /// SELECT expression for a row's class; NULL on a DB that predates the column.
    private func sourceClassSelectExpression(on db: OpaquePointer) throws -> String {
        try tableColumns(name: "chunks", on: db).contains("source_class") ? "c.source_class" : "NULL"
    }

    private func searchRow(from stmt: OpaquePointer?, score: Double, sourceClassColumn: Int32) -> [String: Any] {
        let rowID = sqlite3_column_int64(stmt, 0)
        return [
            // Only an opted-in search can return a hidden class; the formatter labels thinking rows.
            "source_class": columnText(stmt, sourceClassColumn) as Any,
            "rowid": Int(rowID),
            "chunk_id": columnText(stmt, 1) as Any,
            "content": columnText(stmt, 2) as Any,
            "source_file": columnText(stmt, 3) as Any,
            "project": columnText(stmt, 4) as Any,
            "content_type": columnText(stmt, 5) as Any,
            "importance": sqlite3_column_double(stmt, 6),
            "created_at": columnText(stmt, 7) as Any,
            "summary": columnText(stmt, 8) as Any,
            "preview_text": Self.previewText(summary: columnText(stmt, 8), content: columnText(stmt, 2)),
            "tags": columnText(stmt, 9) as Any,
            "session_id": columnText(stmt, 10) as Any,
            "source": columnText(stmt, 11) as Any,
            "score": score
        ]
    }

    private func ensureInjectionEventColumns() throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard (try? tableExists("injection_events")) == true else { return }
        let existingColumns = try tableColumns(name: "injection_events", on: db)
        if !existingColumns.contains("mode") {
            try execute("ALTER TABLE injection_events ADD COLUMN mode TEXT NOT NULL DEFAULT 'normal'")
        }
    }

    private func ensureChunkColumns() throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        try execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                name TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL,
                details TEXT
            )
        """)
        let schemaMigrationColumns = try tableColumns(name: "schema_migrations", on: db)
        if !schemaMigrationColumns.contains("details") {
            try execute("ALTER TABLE schema_migrations ADD COLUMN details TEXT")
        }
        let existingColumns = try tableColumns(name: "chunks", on: db)
        let atomicColumns = ["brick_id", "source_uri", "status", "ingested_at", "topic_cluster"]
        let atomicMigrationApplied = try schemaMigrationApplied(name: "atomic_brick_chunks_v1", on: db)
        let needsAtomicBackfill = atomicColumns.contains { !existingColumns.contains($0) } || !atomicMigrationApplied
        if !existingColumns.contains("summary") {
            try execute("ALTER TABLE chunks ADD COLUMN summary TEXT")
        }
        if !existingColumns.contains("tags") {
            try execute("ALTER TABLE chunks ADD COLUMN tags TEXT DEFAULT '[]'")
        }
        if !existingColumns.contains("preview_text") {
            try execute("ALTER TABLE chunks ADD COLUMN preview_text TEXT")
        }
        if !existingColumns.contains("resolved_query") {
            try execute("ALTER TABLE chunks ADD COLUMN resolved_query TEXT")
        }
        if !existingColumns.contains("key_facts") {
            try execute("ALTER TABLE chunks ADD COLUMN key_facts TEXT")
        }
        if !existingColumns.contains("resolved_queries") {
            try execute("ALTER TABLE chunks ADD COLUMN resolved_queries TEXT")
        }
        if !existingColumns.contains("source") {
            try execute("ALTER TABLE chunks ADD COLUMN source TEXT DEFAULT 'claude_code'")
        }
        if !existingColumns.contains("source_file") {
            try execute("ALTER TABLE chunks ADD COLUMN source_file TEXT DEFAULT 'brainbar'")
        }
        if !existingColumns.contains("value_type") {
            try execute("ALTER TABLE chunks ADD COLUMN value_type TEXT")
        }
        if !existingColumns.contains("sender") {
            try execute("ALTER TABLE chunks ADD COLUMN sender TEXT")
        }
        if !existingColumns.contains("created_at") {
            try execute("ALTER TABLE chunks ADD COLUMN created_at TEXT")
            try execute("UPDATE chunks SET created_at = datetime('now') WHERE created_at IS NULL")
        }
        if !existingColumns.contains("enriched_at") {
            try execute("ALTER TABLE chunks ADD COLUMN enriched_at TEXT")
        }
        if !existingColumns.contains("enrich_status") {
            try execute("ALTER TABLE chunks ADD COLUMN enrich_status TEXT")
        }
        try execute("""
            UPDATE chunks
            SET enriched_at = NULL
            WHERE enriched_at IS NOT NULL
              AND TRIM(enriched_at) = ''
        """)
        try execute("""
            UPDATE chunks
            SET enrich_status = 'success'
            WHERE enriched_at IS NOT NULL
              AND TRIM(enriched_at) != ''
              AND enriched_at NOT LIKE 'skipped:%'
              AND enrich_status IS NULL
        """)
        try execute("""
            UPDATE chunks
            SET enrich_status = NULLIF(TRIM(substr(enriched_at, length('skipped:') + 1)), ''),
                enriched_at = NULL
            WHERE enriched_at LIKE 'skipped:%'
        """)
        if !existingColumns.contains("archived") {
            try execute("ALTER TABLE chunks ADD COLUMN archived INTEGER DEFAULT 0")
        }
        if !existingColumns.contains("superseded_by") {
            try execute("ALTER TABLE chunks ADD COLUMN superseded_by TEXT")
        }
        if !existingColumns.contains("archived_at") {
            try execute("ALTER TABLE chunks ADD COLUMN archived_at TEXT")
        }
        if !existingColumns.contains("aggregated_into") {
            try execute("ALTER TABLE chunks ADD COLUMN aggregated_into TEXT")
        }
        if !existingColumns.contains("brick_id") {
            try execute("ALTER TABLE chunks ADD COLUMN brick_id TEXT")
        }
        if !existingColumns.contains("source_uri") {
            try execute("ALTER TABLE chunks ADD COLUMN source_uri TEXT")
        }
        if !existingColumns.contains("status") {
            try execute("ALTER TABLE chunks ADD COLUMN status TEXT DEFAULT 'active'")
        }
        if !existingColumns.contains("ingested_at") {
            try execute("ALTER TABLE chunks ADD COLUMN ingested_at INTEGER")
        }
        if !existingColumns.contains("topic_cluster") {
            try execute("ALTER TABLE chunks ADD COLUMN topic_cluster TEXT")
        }
        if !existingColumns.contains("content_hash") {
            try execute("ALTER TABLE chunks ADD COLUMN content_hash TEXT")
        }
        if !existingColumns.contains("chunk_origin") {
            try execute("ALTER TABLE chunks ADD COLUMN chunk_origin TEXT DEFAULT 'user_explicit'")
        }
        if !existingColumns.contains("seen_count") {
            try execute("ALTER TABLE chunks ADD COLUMN seen_count INTEGER DEFAULT 1")
        }
        if !existingColumns.contains("last_seen_at") {
            try execute("ALTER TABLE chunks ADD COLUMN last_seen_at TEXT")
        }
        if !existingColumns.contains("content_class") {
            try execute("ALTER TABLE chunks ADD COLUMN content_class TEXT DEFAULT 'knowledge'")
        }
        if !existingColumns.contains("dedupe_hash") {
            try execute("ALTER TABLE chunks ADD COLUMN dedupe_hash TEXT")
        }
        if !existingColumns.contains("simhash") {
            try execute("ALTER TABLE chunks ADD COLUMN simhash TEXT")
        }
        if !existingColumns.contains("simhash_band_0") {
            try execute("ALTER TABLE chunks ADD COLUMN simhash_band_0 TEXT")
        }
        if !existingColumns.contains("simhash_band_1") {
            try execute("ALTER TABLE chunks ADD COLUMN simhash_band_1 TEXT")
        }
        if !existingColumns.contains("simhash_band_2") {
            try execute("ALTER TABLE chunks ADD COLUMN simhash_band_2 TEXT")
        }
        if !existingColumns.contains("simhash_band_3") {
            try execute("ALTER TABLE chunks ADD COLUMN simhash_band_3 TEXT")
        }
        if needsAtomicBackfill {
            try execute("UPDATE chunks SET brick_id = id WHERE brick_id IS NULL")
            if existingColumns.contains("source_file") {
                try execute("UPDATE chunks SET source_uri = source_file WHERE source_uri IS NULL AND source_file IS NOT NULL")
            } else {
                try execute("UPDATE chunks SET source_uri = 'brainbar' WHERE source_uri IS NULL")
            }
            try execute("""
                UPDATE chunks
                SET ingested_at = COALESCE(
                    CAST(strftime('%s', created_at) AS INTEGER),
                    CAST(strftime('%s', 'now') AS INTEGER)
                )
                WHERE ingested_at IS NULL
            """)
            try execute("""
                UPDATE chunks
                SET status = CASE
                    WHEN superseded_by IS NOT NULL
                      OR aggregated_into IS NOT NULL
                        THEN 'superseded'
                    ELSE 'active'
                END
                WHERE status IS NULL
                   OR status NOT IN ('active', 'superseded')
                   OR status = 'archived'
                   OR (
                        status = 'active'
                        AND (
                            superseded_by IS NOT NULL
                            OR aggregated_into IS NOT NULL
                        )
                    )
            """)
            try execute("""
                INSERT OR REPLACE INTO schema_migrations(name, applied_at)
                VALUES ('atomic_brick_chunks_v1', datetime('now'))
            """)
        }
    }

    private func ensureKGEntityColumns() throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        try ensureKGEntityTable()
        let existingColumns = try tableColumns(name: "kg_entities", on: db)
        if !existingColumns.contains("description") {
            try execute("ALTER TABLE kg_entities ADD COLUMN description TEXT")
        }
        if !existingColumns.contains("importance") {
            try execute("ALTER TABLE kg_entities ADD COLUMN importance REAL DEFAULT 0.5")
        }
        if !existingColumns.contains("valid_until") {
            try execute("ALTER TABLE kg_entities ADD COLUMN valid_until TEXT")
        }
        if !existingColumns.contains("expired_at") {
            try execute("ALTER TABLE kg_entities ADD COLUMN expired_at TEXT")
        }
    }

    private func ensureKGEntityTable() throws {
        try execute("""
            CREATE TABLE IF NOT EXISTS kg_entities (
                id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                name TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                description TEXT,
                importance REAL DEFAULT 0.5,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE(entity_type, name)
            )
        """)
    }

    private func ensureKGRelationColumns() throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        try ensureKGRelationTable()
        let existingColumns = try tableColumns(name: "kg_relations", on: db)
        if !existingColumns.contains("valid_from") {
            try execute("ALTER TABLE kg_relations ADD COLUMN valid_from TEXT")
        }
        if !existingColumns.contains("valid_until") {
            try execute("ALTER TABLE kg_relations ADD COLUMN valid_until TEXT")
        }
        if !existingColumns.contains("expired_at") {
            try execute("ALTER TABLE kg_relations ADD COLUMN expired_at TEXT")
        }
        try execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_validity ON kg_relations(valid_from, valid_until)")
        try execute("CREATE INDEX IF NOT EXISTS idx_kg_relations_expired ON kg_relations(expired_at)")
    }

    private func ensureKGRelationTable() throws {
        try execute("""
            CREATE TABLE IF NOT EXISTS kg_relations (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                properties TEXT DEFAULT '{}',
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE(source_id, target_id, relation_type)
            )
        """)
    }

    private func ensureKGEntityAliasTable() throws {
        try execute("""
            CREATE TABLE IF NOT EXISTS kg_entity_aliases (
                alias TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                alias_type TEXT DEFAULT 'name',
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                valid_from TEXT,
                valid_to TEXT,
                PRIMARY KEY (alias, entity_id)
            )
        """)
        try execute("""
            CREATE INDEX IF NOT EXISTS idx_kg_alias_lookup
            ON kg_entity_aliases(alias COLLATE NOCASE)
        """)
        try execute("""
            CREATE INDEX IF NOT EXISTS idx_kg_alias_entity
            ON kg_entity_aliases(entity_id)
        """)
    }

    private func ensurePreviewTextTriggers() throws {
        try execute("DROP TRIGGER IF EXISTS chunks_preview_text_insert")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_preview_text_insert
            AFTER INSERT ON chunks
            WHEN new.preview_text IS NULL OR trim(new.preview_text) = ''
            BEGIN
                UPDATE chunks
                SET preview_text = \(Self.previewExpression)
                WHERE rowid = new.rowid;
            END
        """)

        try execute("DROP TRIGGER IF EXISTS chunks_preview_text_update")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_preview_text_update
            AFTER UPDATE OF content, summary ON chunks
            BEGIN
                UPDATE chunks
                SET preview_text = \(Self.previewExpression)
                WHERE rowid = new.rowid;
            END
        """)
    }

    private func rebuildFTSTableIfNeeded() throws {
        // VectorStore's shared update trigger also maintains trigram and operational row IDs.
        // Replacing it on open would break the routed writer before maintenance even starts.
        let routed = try routedFTSTriggerCount()
        if routed == 1 { NSLog("[BrainBar] Search index triggers are incomplete. The next Python writer restores them.") }
        if routed > 0 { return }
        let needsRebuild = try ftsTableNeedsRebuild()
        if needsRebuild {
            try execute("DROP TRIGGER IF EXISTS chunks_fts_insert")
            try execute("DROP TRIGGER IF EXISTS chunks_fts_delete")
            try execute("DROP TRIGGER IF EXISTS chunks_fts_update")
            try execute("DROP TABLE IF EXISTS chunks_fts")
        }

        try execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                \(Self.ftsColumns),
                \(Self.ftsOptions)
            )
        """)
        let ftsCount = try countRows(in: "chunks_fts")
        let chunkCount = try countRows(in: "chunks")
        let needsBackfill = needsRebuild || ftsCount != chunkCount
        if needsBackfill {
            try execute("DELETE FROM chunks_fts")
            try execute("""
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks
            """)
        }

        try execute("DROP TRIGGER IF EXISTS chunks_fts_insert")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                VALUES (new.content, new.summary, new.tags, new.resolved_query, new.key_facts, new.resolved_queries, new.id);
            END
        """)

        try execute("DROP TRIGGER IF EXISTS chunks_fts_delete")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
                DELETE FROM chunks_fts WHERE chunk_id = old.id;
            END
        """)

        try execute("DROP TRIGGER IF EXISTS chunks_fts_update")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_update
            AFTER UPDATE OF content, summary, tags, resolved_query, key_facts, resolved_queries ON chunks BEGIN
                DELETE FROM chunks_fts WHERE chunk_id = old.id;
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                VALUES (new.content, new.summary, new.tags, new.resolved_query, new.key_facts, new.resolved_queries, new.id);
            END
        """)
    }

    private func routedFTSTriggerCount() throws -> Int {
        try scalarInt("""
            SELECT count(*) FROM sqlite_master WHERE type='trigger'
                AND name IN ('chunks_fts_trigram_insert', 'chunks_fts_update')
                AND instr(lower(sql), 'chunk_fts_rowids') > 0
            """)
    }

    private func rebuildTrigramFTSTable() throws {
        try withImmediateTransaction {
            if try trigramFTSTableNeedsRebuild() {
                // These triggers belong to chunks, so replacing the virtual table leaves them intact.
                try execute("DROP TABLE IF EXISTS chunks_fts_trigram")
            }
            try ensureTrigramFTSSchemaAndTriggers()
            try refillTrigrams()
        }
    }

    private func ensureTrigramFTSSchemaAndTriggers() throws {
        try execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_trigram USING fts5(
                \(Self.ftsColumns),
                \(Self.trigramFTSOptions)
            )
        """)

        // Python owns the routed insert/delete pair and a shared update trigger. Installing a
        // second update trigger duplicates entries and invalidates its chunk_fts_rowids mapping.
        if try routedFTSTriggerCount() > 0 { return }
        let eligible = try knowledgeClassPredicate(alias: "new")
        try execute("DROP TRIGGER IF EXISTS chunks_fts_trigram_insert")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_trigram_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT new.content, new.summary, new.tags, new.resolved_query, new.key_facts, new.resolved_queries, new.id
                WHERE \(eligible);
            END
        """)

        try execute("DROP TRIGGER IF EXISTS chunks_fts_trigram_delete")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_trigram_delete AFTER DELETE ON chunks BEGIN
                DELETE FROM chunks_fts_trigram WHERE chunk_id = old.id;
            END
        """)

        try execute("DROP TRIGGER IF EXISTS chunks_fts_trigram_update")
        try execute("""
            CREATE TRIGGER IF NOT EXISTS chunks_fts_trigram_update
            AFTER UPDATE OF content, summary, tags, resolved_query, key_facts, resolved_queries, content_class ON chunks BEGIN
                DELETE FROM chunks_fts_trigram WHERE chunk_id = old.id;
                INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                SELECT new.content, new.summary, new.tags, new.resolved_query, new.key_facts, new.resolved_queries, new.id
                WHERE \(eligible);
            END
        """)
    }

    /// Called under BEGIN IMMEDIATE. Remove stale entries even for newly excluded classes.
    private func refillTrigrams(batch: ClosedRange<Int64>? = nil) throws {
        let bounds = batch.map { "c.rowid BETWEEN \($0.lowerBound) AND \($0.upperBound)" } ?? "1"
        let scope = batch == nil ? "" : " WHERE chunk_id IN (SELECT c.id FROM chunks c WHERE \(bounds))"
        try execute("DELETE FROM chunks_fts_trigram" + scope)
        let routed = try routedFTSTriggerCount() > 0
        var previousMax: Int64 = 0
        if routed {
            try execute("UPDATE chunk_fts_rowids SET trigram_rowid = NULL" + scope)
            // Only rows appended by this batch can be above the remaining maximum.
            try forEachRow("SELECT COALESCE(MAX(rowid), 0) FROM chunks_fts_trigram") {
                previousMax = sqlite3_column_int64($0, 0)
            }
        }
        let eligible = try knowledgeClassPredicate()
        try execute("""
            INSERT INTO chunks_fts_trigram(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
            SELECT content, summary, tags, resolved_query, key_facts, resolved_queries, id FROM chunks c
            WHERE \(bounds) AND \(eligible) ORDER BY c.rowid
        """)
        if routed {
            try execute("""
                INSERT INTO chunk_fts_rowids(chunk_id, trigram_rowid)
                SELECT chunk_id, rowid FROM chunks_fts_trigram WHERE rowid > \(previousMax)
                ON CONFLICT(chunk_id) DO UPDATE SET trigram_rowid = excluded.trigram_rowid
            """)
        }
    }

    func triggerTrigramRebuild(
        batchSize requestedBatchSize: Int = 1_000,
        shouldCancel: () -> Bool = { false },
        progress: (TrigramMaintenanceProgress) -> Void = { _ in }
    ) throws -> TrigramMaintenanceProgress {
        try withImmediateTransaction {
            // An older rebuild may have replaced only the insert trigger. A partial writer
            // cannot keep the repaired index correct on the next write.
            guard try routedFTSTriggerCount() != 1 else {
                throw DBError.exec(SQLITE_ERROR, "Incomplete FTS routing. Restore the VectorStore triggers before rebuilding.")
            }
            try ensureTrigramFTSSchemaAndTriggers()
        }
        let batchSize = Self.normalizedTrigramMaintenanceBatchSize(requestedBatchSize)
        let total = try countRows(in: "chunks")
        let maxChunkRowID = try maxChunkRowID()
        var lastProcessedRowID: Int64 = 0
        var processed = 0
        let startedAt = Date()

        while processed < total {
            if shouldCancel() {
                let cancelled = TrigramMaintenanceProgress(
                    state: .cancelled,
                    processed: processed,
                    total: total,
                    etaSeconds: nil
                )
                progress(cancelled)
                return cancelled
            }

            // Count exactly the rows this transaction sees. Writers can still run between batches.
            let next = try withImmediateTransaction { () -> (upperRowID: Int64, rowCount: Int)? in
                guard let batch = try nextChunkBatch(
                    after: lastProcessedRowID, maxRowID: maxChunkRowID, batchSize: batchSize
                ) else { return nil }
                try refillTrigrams(batch: (lastProcessedRowID + 1)...batch.upperRowID)
                return batch
            }
            guard let batch = next else { break }
            lastProcessedRowID = batch.upperRowID
            processed += batch.rowCount
            let running = TrigramMaintenanceProgress(
                state: .running,
                processed: processed,
                total: total,
                etaSeconds: Self.estimatedSecondsRemaining(
                    startedAt: startedAt,
                    processed: processed,
                    total: total
                )
            )
            progress(running)
        }

        let done = TrigramMaintenanceProgress(
            state: .done,
            processed: processed,
            total: total,
            etaSeconds: 0
        )
        progress(done)
        return done
    }

    private func maxChunkRowID() throws -> Int64 {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "SELECT COALESCE(MAX(rowid), 0) FROM chunks", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW else { throw DBError.step(stepRC) }
        return sqlite3_column_int64(stmt, 0)
    }

    static func normalizedTrigramMaintenanceBatchSize(_ requestedBatchSize: Int) -> Int {
        min(max(1, requestedBatchSize), maximumTrigramMaintenanceBatchSize)
    }

    private func nextChunkBatch(after rowID: Int64, maxRowID: Int64, batchSize: Int) throws -> (upperRowID: Int64, rowCount: Int)? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(
            db,
            """
            SELECT COALESCE(MAX(rowid), 0), COUNT(*)
            FROM (
                SELECT rowid
                FROM chunks
                WHERE rowid > ? AND rowid <= ?
                ORDER BY rowid ASC
                LIMIT ?
            )
            """,
            -1,
            &stmt,
            nil
        )
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int64(stmt, 1, rowID)
        sqlite3_bind_int64(stmt, 2, maxRowID)
        sqlite3_bind_int(stmt, 3, Int32(batchSize))
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW else { throw DBError.step(stepRC) }
        let upperRowID = sqlite3_column_int64(stmt, 0)
        let rowCount = Int(sqlite3_column_int(stmt, 1))
        guard rowCount > 0 else { return nil }
        return (upperRowID, rowCount)
    }

    private static func estimatedSecondsRemaining(startedAt: Date, processed: Int, total: Int) -> Double? {
        guard processed > 0, total > processed else { return nil }
        let elapsed = Date().timeIntervalSince(startedAt)
        let rate = Double(processed) / max(elapsed, 0.001)
        return Double(total - processed) / rate
    }

    private func rebuildTrigramFTSTableIfNeeded() throws {
        let status = try trigramFTSStatus()
        let decision = Self.trigramStartupRepairDecision(
            tableExists: status.tableExists,
            schemaIsValid: status.schemaIsValid,
            chunkCount: status.chunkCount,
            trigramCount: status.trigramCount
        )

        switch decision {
        case .noRepairNeeded:
            try ensureTrigramFTSSchemaAndTriggers()
        case .rebuildSynchronously:
            try rebuildTrigramFTSTable()
        case .skipBackfill:
            try ensureTrigramFTSSchemaAndTriggers()
            NSLog(
                "[BrainBar] Skipping synchronous trigram FTS backfill at startup — chunks=%d trigram=%d. Run explicit maintenance to backfill.",
                status.chunkCount,
                status.trigramCount
            )
        }
    }

    static func trigramStartupRepairDecision(
        tableExists: Bool,
        schemaIsValid: Bool,
        chunkCount: Int,
        trigramCount: Int
    ) -> TrigramStartupRepairDecision {
        if !tableExists || !schemaIsValid {
            return .rebuildSynchronously
        }
        if chunkCount == trigramCount {
            return .noRepairNeeded
        }
        if chunkCount <= synchronousTrigramBackfillChunkLimit {
            return .rebuildSynchronously
        }
        return .skipBackfill
    }

    private func trigramFTSStatus() throws -> (tableExists: Bool, schemaIsValid: Bool, chunkCount: Int, trigramCount: Int) {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard let sql = try sqliteMasterSQL(name: "chunks_fts_trigram", on: db) else {
            let chunkCount = try countRows(in: "chunks")
            return (false, false, chunkCount, 0)
        }
        let normalizedSQL = sql.lowercased()
        let schemaIsValid = normalizedSQL.contains("tokenize='trigram'") &&
            normalizedSQL.contains("summary") &&
            normalizedSQL.contains("resolved_query") &&
            normalizedSQL.contains("key_facts") &&
            normalizedSQL.contains("resolved_queries")

        var chunkCount = try countRows(in: "chunks")
        // Avoid repairing a correctly filtered small index on every open. Never add a full
        // class scan to startup for stores above the synchronous repair threshold.
        if chunkCount <= Self.synchronousTrigramBackfillChunkLimit {
            let eligible = try knowledgeClassPredicate()
            chunkCount = try scalarInt("SELECT count(*) FROM chunks c WHERE \(eligible)")
        }
        let trigramCount = try countRows(in: "chunks_fts_trigram")
        return (true, schemaIsValid, chunkCount, trigramCount)
    }

    private func countRows(in tableName: String) throws -> Int {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let allowedTables = ["chunks", "chunks_fts", "chunks_fts_trigram"]
        guard allowedTables.contains(tableName) else { throw DBError.exec(SQLITE_ERROR, "invalid count table") }

        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "SELECT COUNT(*) FROM \(tableName)", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW else { throw DBError.step(stepRC) }
        return Int(sqlite3_column_int64(stmt, 0))
    }

    private func ftsTableNeedsRebuild() throws -> Bool {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard let sql = try sqliteMasterSQL(name: "chunks_fts", on: db) else { return true }
        let normalizedSQL = sql.lowercased()
        return !normalizedSQL.contains("prefix='2 3 4'") ||
            !normalizedSQL.contains("tokenize='unicode61 remove_diacritics 2'") ||
            !normalizedSQL.contains("summary") ||
            !normalizedSQL.contains("resolved_query") ||
            !normalizedSQL.contains("key_facts") ||
            !normalizedSQL.contains("resolved_queries")
    }

    private func trigramFTSTableNeedsRebuild() throws -> Bool {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard let sql = try sqliteMasterSQL(name: "chunks_fts_trigram", on: db) else { return false }
        let normalizedSQL = sql.lowercased()
        return !normalizedSQL.contains("tokenize='trigram'") ||
            !normalizedSQL.contains("summary") ||
            !normalizedSQL.contains("resolved_query") ||
            !normalizedSQL.contains("key_facts") ||
            !normalizedSQL.contains("resolved_queries")
    }

    private func backfillPreviewText() throws {
        try execute("""
            UPDATE chunks
            SET preview_text = \(Self.previewExpression)
            WHERE preview_text IS NULL OR trim(preview_text) = ''
        """)
    }

    private func ensurePendingStoreQueueIndex() throws {
        try execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_brainbar_queue_id
            ON chunks(json_extract(metadata, '$.brainbar_queue_id'))
            WHERE json_valid(metadata)
              AND json_extract(metadata, '$.brainbar_queue_id') IS NOT NULL
        """)
    }

    private func pendingStorePath() -> URL {
        Self.pendingStorePath(forDBPath: path)
    }

    private static func pendingStorePath(forDBPath dbPath: String) -> URL {
        if let override = ProcessInfo.processInfo.environment["BRAINBAR_PENDING_STORES_PATH"],
           !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: override)
        }
        return URL(fileURLWithPath: dbPath).deletingLastPathComponent().appendingPathComponent("pending-stores.jsonl")
    }

    private static func durableStoreQueuePath() -> URL {
        if let override = ProcessInfo.processInfo.environment[brainLayerQueueDirEnv],
           !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: override)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".brainlayer", isDirectory: true)
            .appendingPathComponent("queue", isDirectory: true)
    }

    private static func fallbackReplayGitsRoot() -> URL {
        if let override = ProcessInfo.processInfo.environment[fallbackReplayGitsRootEnv],
           !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: override)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Gits", isDirectory: true)
    }

    private static func durableStoreQueueComponent() -> ReplayDebtBreakdown.Component {
        let queueDir = durableStoreQueuePath()
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: queueDir.path) else {
            return ReplayDebtBreakdown.Component(
                source: .durableQueue,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .readable
            )
        }
        guard urlIsDirectory(queueDir) else {
            return ReplayDebtBreakdown.Component(
                source: .durableQueue,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .unreadable("durable queue path is not a directory")
            )
        }
        guard let files = try? fileManager.contentsOfDirectory(
            at: queueDir,
            includingPropertiesForKeys: [.contentModificationDateKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return ReplayDebtBreakdown.Component(
                source: .durableQueue,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .unreadable("durable queue directory could not be read")
            )
        }

        var depth = 0
        var oldestQueuedAt: Date?
        var identityKeys = Set<String>()
        var isReadable = true
        for file in files where file.pathExtension == "jsonl" {
            let resourceValues: URLResourceValues
            do {
                resourceValues = try file.resourceValues(
                    forKeys: [.contentModificationDateKey, .isRegularFileKey]
                )
            } catch {
                isReadable = false
                depth += 1
                identityKeys.insert(normalizedPathIdentityKey(file))
                continue
            }
            guard resourceValues.isRegularFile == true else {
                isReadable = false
                depth += 1
                identityKeys.insert(normalizedPathIdentityKey(file))
                if let modified = resourceValues.contentModificationDate {
                    oldestQueuedAt = oldestQueuedAt.map { min($0, modified) } ?? modified
                }
                continue
            }
            guard let data = try? Data(contentsOf: file) else {
                isReadable = false
                depth += 1
                identityKeys.insert(normalizedPathIdentityKey(file))
                if let modified = resourceValues.contentModificationDate {
                    oldestQueuedAt = oldestQueuedAt.map { min($0, modified) } ?? modified
                }
                continue
            }

            var storeLineCount = 0
            for (index, line) in pendingStoreLines(from: data).enumerated() {
                guard let payload = jsonLinePayload(line),
                      jsonPayloadIsStoreQueueItem(payload) else {
                    continue
                }
                storeLineCount += 1
                let key = jsonPayloadChunkIdentityKey(payload)
                    ?? "\(normalizedPathIdentityKey(file))#line:\(index)"
                identityKeys.insert(key)
            }
            guard storeLineCount > 0 else { continue }
            depth += storeLineCount
            if let modified = resourceValues.contentModificationDate {
                oldestQueuedAt = oldestQueuedAt.map { min($0, modified) } ?? modified
            }
        }
        return ReplayDebtBreakdown.Component(
            source: .durableQueue,
            snapshot: PendingStoreQueueSnapshot(
                depth: depth,
                oldestQueuedAt: oldestQueuedAt,
                identityKeys: identityKeys
            ),
            readability: isReadable ? .readable : .unreadable("one or more durable queue files could not be read")
        )
    }

    private static func fallbackReplayQueueComponent() -> ReplayDebtBreakdown.Component {
        let root = fallbackReplayGitsRoot()
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: root.path) else {
            return ReplayDebtBreakdown.Component(
                source: .repositoryFallback,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .readable
            )
        }
        guard urlIsDirectory(root) else {
            return ReplayDebtBreakdown.Component(
                source: .repositoryFallback,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .unreadable("repository fallback root is not a directory")
            )
        }
        guard let repos = try? fileManager.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return ReplayDebtBreakdown.Component(
                source: .repositoryFallback,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .unreadable("repository fallback root could not be read")
            )
        }

        var depth = 0
        var oldestQueuedAt: Date?
        var identityKeys = Set<String>()
        var isReadable = true
        func record(_ date: Date?, _ identityKey: String?) {
            depth += 1
            if let identityKey {
                identityKeys.insert(identityKey)
            }
            guard let date else { return }
            oldestQueuedAt = oldestQueuedAt.map { min($0, date) } ?? date
        }

        for repo in repos where Self.urlIsDirectory(repo) {
            let docsLocal = repo.appendingPathComponent("docs.local", isDirectory: true)
            isReadable = scanFallbackReplayDirectory(
                docsLocal.appendingPathComponent("decisions", isDirectory: true),
                recursive: false,
                originRepoPath: repo,
                countParsedWithoutIntent: false,
                countUnparseableAsDebt: true,
                record: record
            ) && isReadable
            isReadable = scanFallbackReplayDirectory(
                docsLocal.appendingPathComponent("brain-store-fallback", isDirectory: true),
                recursive: true,
                originRepoPath: repo,
                countParsedWithoutIntent: true,
                countUnparseableAsDebt: true,
                record: record
            ) && isReadable
        }

        return ReplayDebtBreakdown.Component(
            source: .repositoryFallback,
            snapshot: PendingStoreQueueSnapshot(
                depth: depth,
                oldestQueuedAt: oldestQueuedAt,
                identityKeys: identityKeys
            ),
            readability: isReadable ? .readable : .unreadable("one or more repository fallback directories could not be read")
        )
    }

    private static func scanFallbackReplayDirectory(
        _ directory: URL,
        recursive: Bool,
        originRepoPath: URL,
        countParsedWithoutIntent: Bool,
        countUnparseableAsDebt: Bool,
        record: (Date?, String?) -> Void
    ) -> Bool {
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: directory.path) else { return true }
        guard urlIsDirectory(directory) else { return false }
        var isReadable = true
        func inspect(_ file: URL) {
            switch pendingFallbackReplayRecord(
                at: file,
                originRepoPath: originRepoPath,
                countParsedWithoutIntent: countParsedWithoutIntent,
                countUnparseableAsDebt: countUnparseableAsDebt
            ) {
            case .ignored:
                break
            case .pending(let queuedAt, let identityKey):
                record(queuedAt, identityKey)
            case .unreadable(let queuedAt, let identityKey):
                isReadable = false
                if countUnparseableAsDebt {
                    record(queuedAt, identityKey)
                }
            }
        }

        if recursive {
            guard let enumerator = fileManager.enumerator(
                at: directory,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles],
                errorHandler: { _, _ in
                    isReadable = false
                    return true
                }
            ) else {
                return false
            }
            for case let file as URL in enumerator where file.pathExtension == "md" {
                inspect(file)
            }
            return isReadable
        }

        guard let files = try? fileManager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }
        for file in files where file.pathExtension == "md" {
            inspect(file)
        }
        return isReadable
    }

    private enum FallbackReplayRecordResult {
        case ignored
        case pending(queuedAt: Date?, identityKey: String?)
        case unreadable(queuedAt: Date?, identityKey: String?)
    }

    private static func pendingFallbackReplayRecord(
        at file: URL,
        originRepoPath: URL,
        countParsedWithoutIntent: Bool,
        countUnparseableAsDebt: Bool
    ) -> FallbackReplayRecordResult {
        guard let data = try? Data(contentsOf: file),
              let text = String(data: data, encoding: .utf8) else {
            return .unreadable(
                queuedAt: inferLegacyFallbackTimestamp(from: file),
                identityKey: normalizedPathIdentityKey(file)
            )
        }
        guard let parsed = fallbackReplayComponents(from: text) else {
            guard countUnparseableAsDebt else { return .ignored }
            guard countParsedWithoutIntent || textLooksLikeFrontmatterAttempt(text) else { return .ignored }
            return .pending(
                queuedAt: inferLegacyFallbackTimestamp(from: file),
                identityKey: normalizedPathIdentityKey(file)
            )
        }
        let frontmatter = parsed.frontmatter
        let hasIntentFlag = isTruthyFrontmatterValue(frontmatter["intended_brain_store"])
        guard (hasIntentFlag || countParsedWithoutIntent),
              isPendingFallbackChunkID(
                frontmatter["chunk_id"],
                file: file,
                originRepoPath: originRepoPath,
                frontmatter: frontmatter,
                body: parsed.body
              ) else {
            return .ignored
        }
        return .pending(
            queuedAt: parsePendingStoreQueuedAt(frontmatter["timestamp"] ?? ""),
            identityKey: fallbackReplayIdentityKey(
                frontmatter: frontmatter,
                file: file,
                originRepoPath: originRepoPath,
                body: parsed.body
            )
        )
    }

    private static func fallbackReplayComponents(from text: String) -> (frontmatter: [String: String], body: String)? {
        let pattern = #"\A---\r?\n(.*?)(?:\r?\n---(?:\r?\n|\z))(.*)\z"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.dotMatchesLineSeparators]) else {
            return nil
        }
        let fullRange = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, range: fullRange),
              match.numberOfRanges == 3,
              let frontmatterRange = Range(match.range(at: 1), in: text),
              let bodyRange = Range(match.range(at: 2), in: text) else {
            return nil
        }
        let frontmatterText = String(text[frontmatterRange])
        var values: [String: String] = [:]
        let lines = frontmatterText.split(separator: "\n", omittingEmptySubsequences: false)
        for line in lines {
            guard let separator = line.firstIndex(of: ":") else { continue }
            let key = String(line[..<separator]).trimmingCharacters(in: .whitespacesAndNewlines)
            if key.isEmpty {
                return nil
            }
            let rawValue = String(line[line.index(after: separator)...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            values[key] = rawValue
        }
        return (values, String(text[bodyRange]))
    }

    private static func isTruthyFrontmatterValue(_ value: String?) -> Bool {
        switch value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "true", "yes", "1":
            return true
        default:
            return false
        }
    }

    private static func isPendingFallbackChunkID(
        _ value: String?,
        file: URL,
        originRepoPath: URL,
        frontmatter: [String: String],
        body: String
    ) -> Bool {
        let normalized = value?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if normalized.isEmpty || normalized == "null" || normalized == "~" {
            return true
        }
        let replayedBodySHA = frontmatter["replayed_body_sha256"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        if !replayedBodySHA.isEmpty {
            return replayedBodySHA != bodySHA256(body)
        }
        if normalized.hasPrefix("fallback-") {
            return normalized != fallbackChunkID(
                file: file,
                originRepoPath: originRepoPath,
                frontmatter: frontmatter,
                body: body
            )
        }
        return false
    }

    private static func bodySHA256(_ body: String) -> String {
        SHA256.hash(data: Data(body.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    private static func fallbackChunkID(
        file: URL,
        originRepoPath: URL,
        frontmatter: [String: String],
        body: String
    ) -> String {
        let project = frontmatter["project"] ?? frontmatter["scope"] ?? originRepoPath.lastPathComponent
        let stable = "{"
            + "\"body\":\(jsonStringLiteral(body)),"
            + "\"path\":\(jsonStringLiteral(relativePath(file, to: originRepoPath))),"
            + "\"project\":\(jsonStringLiteral(project)),"
            + "\"timestamp\":\(fallbackTimestampLiteral(frontmatter["timestamp"]))"
            + "}"
        let digest = SHA256.hash(data: Data(stable.utf8))
        let prefix = digest.prefix(8).map { String(format: "%02x", $0) }.joined()
        return "fallback-\(prefix)"
    }

    private static func fallbackTimestampLiteral(_ value: String?) -> String {
        let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if trimmed.isEmpty {
            return "null"
        }
        return jsonStringLiteral(trimmed)
    }

    private static func relativePath(_ file: URL, to root: URL) -> String {
        let filePath = file.standardizedFileURL.path
        let rootPath = root.standardizedFileURL.path
        let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
        if filePath.hasPrefix(prefix) {
            return String(filePath.dropFirst(prefix.count))
        }
        return file.lastPathComponent
    }

    private static func inferLegacyFallbackTimestamp(from file: URL) -> Date? {
        guard let range = file.path.range(of: #"20\d{2}-\d{2}-\d{2}"#, options: .regularExpression) else {
            return nil
        }
        return parsePendingStoreQueuedAt("\(file.path[range])T00:00:00Z")
    }

    private static func textLooksLikeFrontmatterAttempt(_ text: String) -> Bool {
        text.hasPrefix("---\n") || text.hasPrefix("---\r\n")
    }

    private static func fallbackReplayIdentityKey(
        frontmatter: [String: String],
        file: URL,
        originRepoPath: URL,
        body: String
    ) -> String? {
        for key in ["queued_chunk_id", "chunk_id"] {
            if let identity = normalizedChunkIdentityKey(frontmatter[key]) {
                return identity
            }
        }
        return normalizedChunkIdentityKey(
            fallbackChunkID(
                file: file,
                originRepoPath: originRepoPath,
                frontmatter: frontmatter,
                body: body
            )
        )
    }

    private static func jsonLineChunkIdentityKey(_ line: Data) -> String? {
        guard let payload = jsonLinePayload(line) else {
            return nil
        }
        return jsonPayloadChunkIdentityKey(payload)
    }

    private static func jsonLinePayload(_ line: Data) -> [String: Any]? {
        try? JSONSerialization.jsonObject(with: line) as? [String: Any]
    }

    private static func jsonPayloadChunkIdentityKey(_ payload: [String: Any]) -> String? {
        guard let value = payload["chunk_id"] else {
            return nil
        }
        return normalizedChunkIdentityKey(String(describing: value))
    }

    private static func jsonPayloadIsStoreQueueItem(_ payload: [String: Any]) -> Bool {
        if let kind = payload["kind"] as? String {
            switch kind {
            case "store_memory":
                return true
            case "enrichment_update", "watcher_chunk", "hook_chunk":
                return false
            default:
                return false
            }
        }
        guard let content = payload["content"] as? String,
              !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              let memoryType = payload["memory_type"] as? String,
              !memoryType.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return false
        }
        return true
    }

    private static func normalizedChunkIdentityKey(_ value: String?) -> String? {
        let normalized = value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !normalized.isEmpty,
              normalized.lowercased() != "null",
              normalized != "~" else {
            return nil
        }
        return "chunk:\(normalized)"
    }

    private static func normalizedPathIdentityKey(_ file: URL) -> String {
        "path:\(file.standardizedFileURL.path)"
    }

    private static func jsonStringLiteral(_ value: String) -> String {
        var output = "\""
        for scalar in value.unicodeScalars {
            switch scalar.value {
            case 0x08:
                output += "\\b"
            case 0x09:
                output += "\\t"
            case 0x0A:
                output += "\\n"
            case 0x0C:
                output += "\\f"
            case 0x0D:
                output += "\\r"
            case 0x22:
                output += "\\\""
            case 0x5C:
                output += "\\\\"
            case 0x00..<0x20:
                output += String(format: "\\u%04x", scalar.value)
            case 0x20...0x7E:
                output.unicodeScalars.append(scalar)
            case 0x7F...0xFFFF:
                output += String(format: "\\u%04x", scalar.value)
            default:
                let adjusted = scalar.value - 0x10000
                let high = 0xD800 + (adjusted >> 10)
                let low = 0xDC00 + (adjusted & 0x3FF)
                output += String(format: "\\u%04x\\u%04x", high, low)
            }
        }
        output += "\""
        return output
    }

    private static func urlIsDirectory(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
    }

    private static func urlIsRegularFile(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
    }

    private static func appendPendingStoreLine(
        _ line: Data,
        item: PendingStoreItem,
        to path: URL,
        sync: (Int32) throws -> Void,
        directorySync: ((URL) throws -> Void)?,
        lockTimeout: DispatchTimeInterval?
    ) throws -> (queueID: String, queuedAt: String, chunkID: String)? {
        try Self.withPendingStoreProcessLock(for: path, directorySync: directorySync, timeout: lockTimeout) {
            let fd = open(path.path, O_RDWR | O_CREAT | O_APPEND, 0o600)
            guard fd >= 0 else {
                let message = String(cString: strerror(errno))
                throw DBError.exec(SQLITE_CANTOPEN, "failed to open pending store queue for append: \(message)")
            }
            defer { Darwin.close(fd) }
            try Self.enforcePendingStoreFileMode(fd: fd, path: path)

            // Read the same inode we append to. A failed or short read cannot certify the tail.
            let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
            try handle.seek(toOffset: 0)
            let snapshot = try handle.readToEnd() ?? Data()
            let originalLength = lseek(fd, 0, SEEK_END)
            guard originalLength >= 0, snapshot.count == originalLength else {
                throw DBError.exec(SQLITE_IOERR, "failed to read pending store queue before append")
            }
            let existingLines = Self.pendingStoreLines(from: snapshot)
            // A retry of a deferred store must promise the same eventual row.
            // Keep this lookup under the cross-process queue lock, before the cap.
            if let conversationID = item.conversationID, !conversationID.isEmpty {
                let tagSet = Set(item.tags)
                let contentHash = Self.bodySHA256(item.content)
                let decoder = JSONDecoder()
                for existingLine in existingLines {
                    guard let existing = try? decoder.decode(PendingStoreItem.self, from: existingLine),
                          existing.supersedes == nil,
                          existing.conversationID == conversationID,
                          existing.project == item.project,
                          Self.bodySHA256(existing.content) == contentHash,
                          Set(existing.scrubbed().tags) == tagSet,
                          let queueID = existing.queueID,
                          let queuedAt = existing.queuedAt,
                          let chunkID = existing.chunkID else { continue }
                    try sync(fd)
                    try syncQueueDirectory(path.deletingLastPathComponent(), sync: sync)
                    return (queueID: queueID, queuedAt: queuedAt, chunkID: chunkID)
                }
            }
            let existingLineCount = existingLines.count
            let maxLines = Self.pendingStoreMaxLines()
            guard existingLineCount < maxLines else {
                throw DBError.exec(
                    SQLITE_FULL,
                    "pending store queue is full (\(existingLineCount)/\(maxLines) lines); refusing to append another fallback item"
                )
            }

            do {
                if !snapshot.isEmpty && snapshot.last != 0x0A {
                    try Self.writeAll(Data([0x0A]), to: fd, context: "terminate previous pending store line")
                }
                try Self.writeAll(line, to: fd, context: "append pending store queue line")
                try sync(fd)
                try syncQueueDirectory(path.deletingLastPathComponent(), sync: sync)
            } catch {
                // No failed receipt may leave a new replayable item. Both queue locks
                // remain held until the exact pre-append bytes have been restored.
                while ftruncate(fd, originalLength) != 0 {
                    if errno == EINTR { continue }
                    throw DBError.exec(SQLITE_IOERR, "failed to roll back pending store queue append: \(error)")
                }
                try syncPendingStoreDescriptor(fd)
                try syncQueueDirectory(path.deletingLastPathComponent())
                throw error
            }
            return nil
        }
    }

    private static func readPendingStoreData(at path: URL) -> Data? {
        try? Data(contentsOf: path)
    }

    func pendingStoreQueueSnapshot() -> PendingStoreQueueSnapshot {
        pendingStoreQueueSnapshotIfReadable() ?? PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil)
    }

    private func replayDebtBreakdown() -> ReplayDebtBreakdown {
        let pendingStores: ReplayDebtBreakdown.Component
        if let snapshot = pendingStoreQueueSnapshotIfReadable() {
            pendingStores = ReplayDebtBreakdown.Component(
                source: .pendingStores,
                snapshot: snapshot,
                readability: .readable
            )
        } else {
            pendingStores = ReplayDebtBreakdown.Component(
                source: .pendingStores,
                snapshot: PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil),
                readability: .unreadable("pending stores queue could not be read")
            )
        }
        return ReplayDebtBreakdown(
            pendingStores: pendingStores,
            durableQueue: Self.durableStoreQueueComponent(),
            repositoryFallback: Self.fallbackReplayQueueComponent()
        )
    }

    func pendingStoreQueueSnapshotIfReadable() -> PendingStoreQueueSnapshot? {
        do {
            return try pendingStoreQueueSnapshotStrict()
        } catch {
            NSLog("[BrainBar] Failed to inspect pending stores queue: %@", String(describing: error))
            return nil
        }
    }

    private func pendingStoreQueueSnapshotStrict() throws -> PendingStoreQueueSnapshot {
        let path = pendingStorePath()
        let folder = path.deletingLastPathComponent()
        let database = URL(fileURLWithPath: self.path)
        let besideTheStore = folder.standardizedFileURL == database.deletingLastPathComponent().standardizedFileURL
        // A queue kept elsewhere has no folder before its first note. One that had a folder, or belongs
        // beside the store, is away: its notes are unknown, and the caller has to look again.
        if !besideTheStore, access(folder.path, F_OK) != 0, errno == ENOENT, !Self.queueFoldersSeen.contains(folder) {
            return PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil)
        }
        let opened = besideTheStore ? openedFileIdentity : nil
        return try Self.withPendingStoreProcessLock(
            for: path, makesFolder: false, directorySync: pendingStoreDirectorySyncForTesting
        ) {
            let data = try Self.queueData(at: path, besideStore: opened, named: database.lastPathComponent)
            let lines = Self.pendingStoreLines(from: data)
            guard !lines.isEmpty else {
                return PendingStoreQueueSnapshot(depth: 0, oldestQueuedAt: nil)
            }

            let decoder = JSONDecoder()
            var identityKeys = Set<String>()
            let oldest = lines.compactMap { line -> Date? in
                guard let item = try? decoder.decode(PendingStoreItem.self, from: line) else {
                    return nil
                }
                if let identity = Self.normalizedChunkIdentityKey(item.chunkID) {
                    identityKeys.insert(identity)
                }
                guard let queuedAt = item.queuedAt else { return nil }
                return Self.parsePendingStoreQueuedAt(queuedAt)
            }.min()

            return PendingStoreQueueSnapshot(depth: lines.count, oldestQueuedAt: oldest, identityKeys: identityKeys)
        }
    }

    /// Every look goes through one open folder, so a folder moved away and back between two looks
    /// cannot pass for an empty queue. `store` is the file this connection has open: only a folder that
    /// holds it can say that this store has no waiting notes.
    private static func queueData(at path: URL, besideStore store: FileIdentity?, named name: String) throws -> Data {
        let folder = open(path.deletingLastPathComponent().path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard folder >= 0 else {
            throw DBError.exec(SQLITE_CANTOPEN, "the pending store queue's folder cannot be opened: \(String(cString: strerror(errno)))")
        }
        defer { Darwin.close(folder) }
        let file = openat(folder, path.lastPathComponent, O_RDONLY | O_CLOEXEC)
        if file >= 0 {
            let data = try FileHandle(fileDescriptor: file, closeOnDealloc: true).readToEnd() ?? Data()
            if !data.isEmpty { return data }
        } else if errno != ENOENT {
            throw DBError.exec(SQLITE_IOERR, "the pending store queue cannot be opened: \(String(cString: strerror(errno)))")
        }
        guard let store else { return Data() }
        var info = stat()
        guard fstatat(folder, name, &info, 0) == 0,
              Int64(info.st_dev) == store.device, Int64(info.st_ino) == store.inode else {
            throw DBError.exec(SQLITE_CANTOPEN, "the store is not in the pending store queue's folder")
        }
        return Data()
    }

    private static func pendingStoreLines(from data: Data) -> [Data] {
        var lines: [Data] = []
        var start = data.startIndex

        func appendLine(_ range: Range<Data.Index>) {
            guard !range.isEmpty else { return }
            let line = Data(data[range])
            guard line.count != 1 || line.first != 0x0D else { return }
            lines.append(line)
        }

        for index in data.indices where data[index] == 0x0A {
            appendLine(start..<index)
            start = data.index(after: index)
        }

        if start < data.endIndex {
            appendLine(start..<data.endIndex)
        }

        return lines
    }

    private static func parsePendingStoreQueuedAt(_ rawValue: String) -> Date? {
        let trimmed = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let fractional = ISO8601DateFormatter()
        fractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = fractional.date(from: trimmed) {
            return date
        }
        if let date = ISO8601DateFormatter().date(from: trimmed) {
            return date
        }
        if let epoch = TimeInterval(trimmed) {
            return Date(timeIntervalSince1970: epoch)
        }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return formatter.date(from: trimmed)
    }

    private static func pendingStoreMaxLines() -> Int {
        let rawValue = ProcessInfo.processInfo.environment[pendingStoreMaxLinesEnv]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let rawValue, let parsed = Int(rawValue), parsed > 0 else {
            return defaultPendingStoreMaxLines
        }
        return parsed
    }

    private static func pendingStoreLockPath(for path: URL) -> URL {
        path.deletingLastPathComponent().appendingPathComponent(".\(path.lastPathComponent).lock")
    }

    // A background replay can hold the local lock while waiting on Python's flock.
    // Both readers require pending-stores.jsonl, so an append cannot spill to another file.
    static let appendLockTimeout: DispatchTimeInterval = .seconds(2)

    /// Only an append makes the queue's folder. A reader that made it would put an empty
    /// folder in the way of a store that somebody is moving back.
    private static func withPendingStoreProcessLock<T>(
        for path: URL, makesFolder: Bool = true, directorySync: ((URL) throws -> Void)? = nil,
        timeout: DispatchTimeInterval? = nil, _ body: () throws -> T
    ) throws -> T {
        func waitForRetry(until deadline: DispatchTime) throws {
            guard DispatchTime.now() < deadline else {
                throw DBError.exec(SQLITE_BUSY, "pending store queue lock timed out")
            }
            Thread.sleep(forTimeInterval: 0.002)
        }
        let lockPath = pendingStoreLockPath(for: path)
        let folder = lockPath.deletingLastPathComponent()
        if makesFolder {
            try createDurableQueueDirectory(at: folder, sync: directorySync)
        } else {
            try createDurableQueueDirectory(at: folder, sync: directorySync, create: { missing in
                throw DBError.exec(SQLITE_CANTOPEN, "the pending store queue's folder is missing: \(missing.path)")
            })
        }
        // Start one shared budget for NSLock and flock after the parent barriers.
        let deadline = timeout.map { DispatchTime.now() + $0 }
        if let deadline {
            if !pendingStoreFileLock.try() {
                appendWaiters.enter()
                defer { appendWaiters.leave() }
#if DEBUG
                appendWaitingForTesting?()
#endif
                while !pendingStoreFileLock.try() { try waitForRetry(until: deadline) }
            }
        } else {
            pendingStoreFileLock.lock()
        }
        defer { pendingStoreFileLock.unlock() }

        let fd = open(lockPath.path, O_RDWR | O_CREAT, 0o600)
        guard fd >= 0 else {
            let message = String(cString: strerror(errno))
            throw DBError.exec(SQLITE_CANTOPEN, "failed to open pending store queue lock: \(message)")
        }
        defer { Darwin.close(fd) }
        try enforcePendingStoreFileMode(fd: fd, path: lockPath)

        while flock(fd, deadline == nil ? LOCK_EX : LOCK_EX | LOCK_NB) != 0 {
            let code = errno
            if let deadline, code == EWOULDBLOCK || code == EINTR {
                try waitForRetry(until: deadline)
                continue
            }
            if code == EINTR { continue }
            throw DBError.exec(SQLITE_IOERR, "failed to lock pending store queue: \(String(cString: strerror(code)))")
        }
        defer { flock(fd, LOCK_UN) }

        queueFoldersSeen.insert(folder)
        return try body()
    }

    private static func writeAll(_ data: Data, to fd: Int32, context: String) throws {
        try data.withUnsafeBytes { rawBuffer in
            guard var baseAddress = rawBuffer.baseAddress else { return }
            var remaining = rawBuffer.count

            while remaining > 0 {
                let written = Darwin.write(fd, baseAddress, remaining)
                if written < 0 {
                    if errno == EINTR {
                        continue
                    }
                    let message = String(cString: strerror(errno))
                    throw DBError.exec(SQLITE_IOERR, "failed to \(context): \(message)")
                }
                guard written > 0 else {
                    throw DBError.exec(SQLITE_IOERR, "failed to \(context): write returned 0")
                }

                remaining -= written
                baseAddress = baseAddress.advanced(by: written)
            }
        }
    }

    // F_FULLFSYNC also flushes the device cache on Darwin; fsync alone only
    // reaches the drive and is insufficient for the DEFERRED power-loss promise.
    static func syncPendingStoreDescriptor(_ fd: Int32) throws {
        for operation in [{ fsync(fd) }, { fcntl(fd, F_FULLFSYNC) }] {
            while operation() != 0 {
                if errno == EINTR { continue }
                throw DBError.exec(SQLITE_IOERR, "failed to sync pending store queue: \(String(cString: strerror(errno)))")
            }
        }
    }

    private static func syncQueueDirectory(
        _ directory: URL,
        sync: (Int32) throws -> Void = syncPendingStoreDescriptor
    ) throws {
        let fd = open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard fd >= 0 else {
            throw DBError.exec(SQLITE_IOERR, "failed to open pending store directory for sync: \(String(cString: strerror(errno)))")
        }
        defer { Darwin.close(fd) }
        try sync(fd)
    }

    static func createDurableQueueDirectory(
        at directory: URL, sync: ((URL) throws -> Void)? = nil,
        create: (URL) throws -> Void = {
            try FileManager.default.createDirectory(at: $0, withIntermediateDirectories: false)
        }
    ) throws {
        let directory = directory.standardizedFileURL
        // Only the filesystem root is an implicit durable anchor. Visibility
        // cannot prove a creator (or a previous failed attempt) synced a dirent.
        guard directory.pathComponents.count > 1 else { return }
        let parent = directory.deletingLastPathComponent()
        try createDurableQueueDirectory(at: parent, sync: sync, create: create)
        var isDirectory: ObjCBool = false
        if !FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory) || !isDirectory.boolValue {
            do {
                try create(directory)
            } catch {
                // A peer can create the directory after our existence check.
                // It still owes the same parent barrier below as our own mkdir.
                var createdDirectory: ObjCBool = false
                guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &createdDirectory),
                      createdDirectory.boolValue else { throw error }
            }
        }
        if let sync { try sync(parent) } else { try syncQueueDirectory(parent) }
    }

    private static func writePrivateAtomic(
        _ data: Data, to path: URL,
        sync: (Int32) throws -> Void = syncPendingStoreDescriptor
    ) throws {
        let directory = path.deletingLastPathComponent()
        let temporaryPath = directory.appendingPathComponent(".\(path.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = open(temporaryPath.path, O_WRONLY | O_CREAT | O_EXCL | O_TRUNC, 0o600)
        guard fd >= 0 else {
            throw DBError.exec(SQLITE_CANTOPEN, "failed to create private pending store queue temp file: \(String(cString: strerror(errno)))")
        }
        defer { Darwin.close(fd) }
        defer { try? FileManager.default.removeItem(at: temporaryPath) }
        try enforcePendingStoreFileMode(fd: fd, path: temporaryPath)
        try writeAll(data, to: fd, context: "write pending store queue temp file")
        try sync(fd)
        guard rename(temporaryPath.path, path.path) == 0 else {
            throw DBError.exec(SQLITE_IOERR, "failed to replace pending store queue atomically: \(String(cString: strerror(errno)))")
        }
        try syncQueueDirectory(directory, sync: sync)
    }

    private static func enforcePendingStoreFileMode(fd: Int32? = nil, path: URL) throws {
        if let fd {
            guard fchmod(fd, 0o600) == 0 else {
                let message = String(cString: strerror(errno))
                throw DBError.exec(SQLITE_IOERR, "failed to set pending store queue permissions: \(message)")
            }
            return
        }

        do {
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path.path)
        } catch {
            throw DBError.exec(SQLITE_IOERR, "failed to set pending store queue permissions: \(error)")
        }
    }

    private static func storeMetadataJSON(queueID: String?, additionalMetadata: [String: Any] = [:]) throws -> String {
        var payload = additionalMetadata
        if let queueID = normalizedQueueID(queueID) {
            // Queue provenance is server-owned and cannot be shadowed by caller metadata.
            payload["brainbar_queue_id"] = queueID
        }
        guard JSONSerialization.isValidJSONObject(payload) else { throw DBError.invalidMetadata("metadata must be a JSON object") }
        do {
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
            guard let text = String(data: data, encoding: .utf8) else { throw DBError.invalidMetadata("metadata did not encode as UTF-8") }
            return text
        } catch let error as DBError { throw error }
        catch { throw DBError.invalidMetadata(error.localizedDescription) }
    }

    private static func normalizedQueueID(_ queueID: String?) -> String? {
        guard let queueID = queueID?.trimmingCharacters(in: .whitespacesAndNewlines),
              !queueID.isEmpty else {
            return nil
        }
        return queueID
    }

    private static func pendingStoreQueueID(for item: PendingStoreItem, lineIndex: Int) -> String {
        if let queueID = normalizedQueueID(item.queueID) {
            return queueID
        }
        return deterministicPendingStoreQueueID(
            content: item.content,
            tags: item.tags,
            importance: item.importance,
            source: item.source,
            lineIndex: lineIndex
        )
    }

    /// Whether replay would name this line by its place. A line replay only keeps
    /// (unreadable, or with a NUL character) never gets a queue ID.
    private static func pendingStoreLineIsKnownByItsPlace(_ line: Data) -> Bool {
        guard let item = try? JSONDecoder().decode(PendingStoreItem.self, from: line),
              !item.content.utf8.contains(0) else { return false }
        return normalizedQueueID(item.queueID) == nil
    }

    private static func pendingStoreReplayLine(for item: PendingStoreItem, queueID: String, chunkID: String) -> Data? {
        let replayItem = PendingStoreItem(
            content: item.content,
            tags: item.tags,
            importance: item.importance,
            source: item.source,
            project: item.project,
            queueID: queueID,
            queuedAt: item.queuedAt,
            telemetry: item.telemetry,
            createdAt: item.createdAt ?? item.queuedAt,
            chunkID: chunkID,
            conversationID: item.conversationID,
            secretScrubRedactions: item.secretScrubRedactions,
            secretScrubQuarantineCount: item.secretScrubQuarantineCount,
            callerModel: item.callerModel,
            numbersMasked: item.numbersMasked,
            supersedes: item.supersedes
        )
        return try? JSONEncoder().encode(replayItem)
    }

    private func nextPosition(conversationID: String?, on db: OpaquePointer) throws -> Int64? {
        guard let conversationID else { return nil }
        var stmt: OpaquePointer?
        let sql = "SELECT COALESCE(MAX(position), -1) + 1 FROM chunks WHERE conversation_id = ?"
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        bindText(conversationID, to: stmt, index: 1)
        let step = sqlite3_step(stmt)
        guard step == SQLITE_ROW else {
            guard step == SQLITE_DONE else { throw sqliteFailure(.step(step)) }
            throw DBError.noResult
        }
        return sqlite3_column_int64(stmt, 0)
    }

    private func storedChunk(
        contentHash: String,
        project: String?,
        contentType: String,
        conversationID: String,
        on db: OpaquePointer
    ) throws -> StoredChunk? {
        var stmt: OpaquePointer?
        let sql = """
            SELECT id, rowid
            FROM chunks
            WHERE content_hash = ?
              AND project IS ?
              AND content_type = ?
              AND conversation_id = ?
              AND superseded_by IS NULL
              AND aggregated_into IS NULL
              AND archived_at IS NULL
            ORDER BY created_at ASC, id ASC
            LIMIT 1
        """
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        bindText(contentHash, to: stmt, index: 1)
        if let project {
            bindText(project, to: stmt, index: 2)
        } else {
            sqlite3_bind_null(stmt, 2)
        }
        bindText(contentType, to: stmt, index: 3)
        bindText(conversationID, to: stmt, index: 4)

        let stepRC = sqlite3_step(stmt)
        switch stepRC {
        case SQLITE_ROW:
            guard let chunkID = columnText(stmt, 0) else { throw DBError.noResult }
            return StoredChunk(
                chunkID: chunkID,
                rowID: sqlite3_column_int64(stmt, 1),
                contentIntegrity: nil,
                outcome: .duplicate
            )
        case SQLITE_DONE:
            return nil
        default:
            throw sqliteFailure(.step(stepRC))
        }
    }

    private static func deterministicPendingStoreQueueID(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        lineIndex: Int
    ) -> String {
        var hash: UInt64 = 0xcbf29ce484222325

        func mix(_ byte: UInt8) {
            hash ^= UInt64(byte)
            hash &*= 0x100000001b3
        }

        func mix(_ data: Data) {
            for byte in data {
                mix(byte)
            }
        }

        func mix(length: Int) {
            var value = UInt64(length).littleEndian
            withUnsafeBytes(of: &value) { bytes in
                mix(Data(bytes))
            }
        }

        func mix(_ string: String) {
            let data = Data(string.utf8)
            mix(length: data.count)
            mix(data)
        }

        mix(content)
        mix(length: tags.count)
        for tag in tags {
            mix(tag)
        }
        var encodedImportance = Int64(importance).littleEndian
        withUnsafeBytes(of: &encodedImportance) { bytes in
            mix(Data(bytes))
        }
        mix(source)
        var encodedLineIndex = Int64(lineIndex).littleEndian
        withUnsafeBytes(of: &encodedLineIndex) { bytes in
            mix(Data(bytes))
        }

        return String(format: "brainbar-pending-%016llx", hash)
    }

    private static func isRetryableQueueErrorCode(_ rc: Int32) -> Bool {
        isRetryableStoreErrorCode(rc)
    }

    private static func isRetryableStoreErrorCode(_ rc: Int32) -> Bool {
        let primaryCode = rc & 0xFF
        return primaryCode == SQLITE_BUSY || primaryCode == SQLITE_LOCKED || primaryCode == SQLITE_READONLY
    }

    // Only a repeated queued note needs a link. No writer or schema work on the backup path.
    private func linkDeferredReceipt(_ id: String, queueID: String, to target: String) throws {
        try execute("""
            CREATE TABLE IF NOT EXISTS brainbar_deferred_receipts (
                receipt_id TEXT PRIMARY KEY NOT NULL, queue_id TEXT UNIQUE NOT NULL, chunk_id TEXT NOT NULL
            )
            """)
        try executeUpdate("""
            INSERT INTO brainbar_deferred_receipts(receipt_id, queue_id, chunk_id)
            SELECT ?1, ?2, ?3 WHERE NOT EXISTS (SELECT 1 FROM chunks WHERE id = ?1)
            """) { stmt in
            bindText(id, to: stmt, index: 1)
            bindText(queueID, to: stmt, index: 2)
            bindText(target, to: stmt, index: 3)
        }
        guard sqlite3_changes(db) == 1 else {
            throw DBError.exec(SQLITE_CONSTRAINT, "deferred receipt would shadow an existing chunk")
        }
    }

    // Receipt IDs must never shadow an existing chunk, even one hidden from search.
    private func chunkExists(id: String) throws -> Bool {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        let sql = "SELECT 1 FROM chunks WHERE id = ? LIMIT 1"
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }
        bindText(id, to: stmt, index: 1)
        let stepRC = sqlite3_step(stmt)
        guard stepRC == SQLITE_ROW || stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }
        return stepRC == SQLITE_ROW
    }

    private func resolvedReceiptID(_ id: String) throws -> String {
        if try chunkExists(id: id) { return id }
        guard try tableExists("brainbar_deferred_receipts") else { return id }
        var resolved = id
        try withStatement("SELECT chunk_id FROM brainbar_deferred_receipts WHERE receipt_id = ?") { stmt in
            bindText(id, to: stmt, index: 1)
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_DONE { return }
            guard rc == SQLITE_ROW, let target = columnText(stmt, 0) else { throw sqliteFailure(.step(rc)) }
            resolved = target
        }
        return resolved
    }

    private func hasStoredQueuedItem(queueID: String) throws -> Bool {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        // A failed sync or rewrite leaves a committed repeat in the file. Its queue ID
        // lives in the link, since the original chunk keeps its first delivery's metadata.
        let links = try tableExists("brainbar_deferred_receipts")
            ? "UNION ALL SELECT 1 FROM brainbar_deferred_receipts WHERE queue_id = ?1" : ""
        let sql = """
            SELECT 1
            FROM chunks
            WHERE json_valid(metadata)
              AND json_extract(metadata, '$.brainbar_queue_id') = ?1
            \(links)
            LIMIT 1
        """
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }
        bindText(queueID, to: stmt, index: 1)
        let stepRC = sqlite3_step(stmt)
        switch stepRC {
        case SQLITE_ROW:
            return true
        case SQLITE_DONE:
            return false
        default:
            throw DBError.step(stepRC)
        }
    }

    private func replayedCommitsAreDurable() -> Bool {
        do {
            if let barrier = pendingStoreReplayDurabilityBarrierForTesting {
                try barrier()
            } else {
                try syncCommittedWritesToStableStorage()
            }
            return true
        } catch {
            NSLog("[BrainBar] Keeping pending store queue rows: replayed commits not yet durable: %@",
                  String(describing: error))
            return false
        }
    }

    /// Forces every frame this database has committed onto stable storage, through SQLite's
    /// own open handle: the WAL in WAL mode, the main file otherwise. SQLITE_SYNC_FULL makes
    /// the unix VFS issue F_FULLFSYNC on Darwin, the same device-cache barrier the queue
    /// append uses. Syncing the WAL covers every earlier frame, including rows a previous
    /// replay committed whose queue line is only now being dropped as already stored.
    ///
    /// xSync on the raw sqlite3_file is a direct VFS callback, outside SQLite's connection
    /// mutex, so nothing in SQLite stops close() from freeing that handle mid-call. The barrier
    /// holds transactionLock (the lock close() takes) from the open check through the sync:
    /// a racing close() waits for the sync to finish, and a barrier that loses the race finds
    /// the handle gone and throws notOpen. Lock order matches replay's own store(): callers hold
    /// the pending-store locks first, then this lock, and nothing takes them in reverse.
    func syncCommittedWritesToStableStorage() throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let isWAL = queryPragma(db, name: "journal_mode")?.lowercased() == "wal"
        var file: UnsafeMutablePointer<sqlite3_file>?
        let rc = sqlite3_file_control(
            db, "main", isWAL ? SQLITE_FCNTL_JOURNAL_POINTER : SQLITE_FCNTL_FILE_POINTER, &file
        )
        guard rc == SQLITE_OK else { throw DBError.exec(rc, "durability barrier: no database file handle") }
        guard let file, let methods = file.pointee.pMethods, let xSync = methods.pointee.xSync else {
            throw DBError.exec(SQLITE_IOERR, "durability barrier: \(isWAL ? "WAL" : "database") file is not open")
        }
#if DEBUG
        try commitDurabilityBarrierWillSyncForTesting?()
#endif
        let syncRC = xSync(file, SQLITE_SYNC_FULL)
        guard syncRC == SQLITE_OK else { throw DBError.exec(syncRC, "durability barrier: sync failed") }
    }

    private func rewritePendingStoreFile(path: URL, snapshot: Data, remainingLines: [Data]) {
        do {
            // A writer outside the lock may have appended a positional line.
            // Retry the entire file with the original ordinals on the next pass.
            guard try Data(contentsOf: path) == snapshot else {
                NSLog("[BrainBar] Skipping pending store queue rewrite because the file changed outside the snapshot")
                return
            }
            guard !remainingLines.isEmpty else {
                try? FileManager.default.removeItem(at: path)
                return
            }

            var data = Data()
            for line in remainingLines {
                data.append(line)
                data.append(0x0A)
            }
            if snapshot.last != 0x0A, let last = remainingLines.last, snapshot.suffix(last.count) == last {
                data.removeLast()
            }
            try Self.writePrivateAtomic(data, to: path, sync: pendingStoreSyncForTesting ?? Self.syncPendingStoreDescriptor)
            try Self.enforcePendingStoreFileMode(path: path)
        } catch {
            NSLog("[BrainBar] Failed to rewrite pending stores queue: %@", String(describing: error))
        }
    }

    private func tableColumns(name: String, on db: OpaquePointer) throws -> Set<String> {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "PRAGMA table_info(\(name))", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw sqliteFailure(.prepare(rc)) }
        defer { sqlite3_finalize(stmt) }

        var columns: Set<String> = []
        var stepRC = sqlite3_step(stmt)
        while stepRC == SQLITE_ROW {
            if let columnName = columnText(stmt, 1) {
                columns.insert(columnName)
            }
            stepRC = sqlite3_step(stmt)
        }
        // Callers build filters from this list, so a cut-off list would silently drop one.
        guard stepRC == SQLITE_DONE else { throw sqliteFailure(.step(stepRC)) }
        return columns
    }

    private func schemaMigrationApplied(name: String, on db: OpaquePointer) throws -> Bool {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "SELECT 1 FROM schema_migrations WHERE name = ? LIMIT 1", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }

        bindText(name, to: stmt, index: 1)
        return sqlite3_step(stmt) == SQLITE_ROW
    }

    private func sqliteMasterSQL(name: String, on db: OpaquePointer) throws -> String? {
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "SELECT sql FROM sqlite_master WHERE name = ?", -1, &stmt, nil)
        guard rc == SQLITE_OK else { throw DBError.prepare(rc) }
        defer { sqlite3_finalize(stmt) }

        bindText(name, to: stmt, index: 1)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        return columnText(stmt, 0)
    }

    private static func previewText(summary: String?, content: String?) -> String {
        let preferred = (summary?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false) ? summary! : (content ?? "")
        let flattened = preferred
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\t", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return String(flattened.prefix(220))
    }

    private static func timestamp() -> String {
        ISO8601DateFormatter().string(from: Date())
    }

    // MARK: - brain_tags: list unique tags with counts

    enum TagListError: Error { case timeLimit }

    struct TagList {
        var rows: [[String: Any]]
        var raw = false
        var cut = false
    }

    func listTags(query: String? = nil, limit: Int = 50, timeLimit: TimeInterval = 4) throws -> [[String: Any]] {
        try tagList(query: query, limit: limit, timeLimit: timeLimit).rows
    }

    func tagList(query: String? = nil, limit: Int = 50, timeLimit: TimeInterval = 4,
                 exactBudget: TimeInterval? = nil) throws -> TagList {
        let deadline = StatementDeadline(seconds: timeLimit)
        // A filter usually leaves few notes to check, so it gets longer to count them.
        let budget = exactBudget ?? (query == nil ? 1.5 : 3)
        let exact = budget < timeLimit ? StatementDeadline(seconds: budget) : nil
        guard transactionLock.lock(before: Date(timeIntervalSinceNow: timeLimit)) else { throw TagListError.timeLimit }
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard !deadline.stops() else { throw TagListError.timeLimit }
        guard let previous = Int32(try pragma("busy_timeout")) else { throw DBError.noResult }
        sqlite3_busy_timeout(db, min(previous, 100))
        deadline.install(on: db)
        defer {
            sqlite3_progress_handler(db, 0, nil, nil)
            sqlite3_busy_timeout(db, previous)
        }

        do {
            var list = TagList(rows: [])
            // Keep this cursor open so the schema check, ranking and counts share a read snapshot.
            try withStatement("""
                SELECT count(*) FROM sqlite_master
                WHERE (type='index' AND tbl_name='chunk_tags' AND name='idx_chunk_tags_tag')
                   OR (type='trigger' AND tbl_name='chunks' AND name IN
                        ('chunk_tags_insert','chunk_tags_update','chunk_tags_update_clear','chunk_tags_delete'))
                """) { schema in
                let rc = sqlite3_step(schema)
                guard rc == SQLITE_ROW else { throw DBError.step(rc) }
                let visible = try searchableChunkWhereClause(alias: "c")
                var indexed = false
                if sqlite3_column_int(schema, 0) == 5,
                   try tableColumns(name: "chunk_tags", on: db).isSuperset(of: ["chunk_id", "tag"]) {
                    // A crash during first fill can leave a nonempty but short index until the
                    // next full writer open repairs it. Like tag search, trust it in that window.
                    try forEachRow("SELECT 1 FROM chunk_tags LIMIT 1") { _ in indexed = true }
                }
                list = indexed
                    ? try indexedTags(query: query, limit: limit, visible: visible, deadline: deadline, exact: exact, db: db)
                    : TagList(rows: try jsonTags(query: query, limit: limit, visible: visible, db: db))
            }
            return list
        } catch {
            if deadline.stoppedWork { throw TagListError.timeLimit }
            throw error
        }
    }

    private func indexedTags(
        query: String?, limit: Int, visible: String, deadline: StatementDeadline,
        exact: StatementDeadline?, db: OpaquePointer
    ) throws -> TagList {
        guard limit != 0 else { return TagList(rows: []) }
        let filter = query == nil ? "" : "AND instr(lower(t.tag), lower(?)) > 0"
        let ranked = """
            SELECT t.tag, count(*) AS n FROM chunk_tags t INDEXED BY idx_chunk_tags_tag
            GROUP BY t.tag HAVING trim(t.tag) != '' \(filter)
            ORDER BY n DESC, t.tag
            """
        // The trigger coerces numbers and object values to TEXT too. Verify array
        // membership before counting the unique (chunk_id, tag) pair.
        let membership = """
            FROM chunk_tags t INDEXED BY idx_chunk_tags_tag
            CROSS JOIN chunks c ON c.id=t.chunk_id
            WHERE t.tag=? AND \(visible) AND EXISTS (
                SELECT 1 FROM json_each(CASE WHEN json_valid(c.tags) THEN c.tags END) j
                WHERE typeof(j.key)='integer' AND j.type='text' AND j.value=t.tag)
            """
        typealias Entry = (tag: String, count: Int)
        func precedes(_ a: Entry, _ b: Entry) -> Bool {
            a.count == b.count ? a.tag.utf8.lexicographicallyPrecedes(b.tag.utf8) : a.count > b.count
        }
        var best = [Entry]()
        // Keep confirmed spellings in raw order too. A switch never reruns the ranking
        // or reuses a visible count in a list labelled as raw.
        var prefix = [Entry]()
        var raw = false
        var cut = false
        func collect(_ candidates: OpaquePointer, _ count: OpaquePointer, _ probe: OpaquePointer) throws {
            func step(_ stmt: OpaquePointer) throws -> Int32 {
                sqlite3_reset(stmt)
                let bind = sqlite3_bind_value(stmt, 1, sqlite3_column_value(candidates, 0))
                guard bind == SQLITE_OK else { throw DBError.step(bind) }
                return sqlite3_step(stmt)
            }
            while true {
                if deadline.stops() { throw TagListError.timeLimit }
                let rc = sqlite3_step(candidates)
                if rc == SQLITE_DONE { break }
                guard rc == SQLITE_ROW else { throw DBError.step(rc) }
                guard let tag = columnText(candidates, 0) else { continue }
                let bound = (tag: tag, count: Int(sqlite3_column_int64(candidates, 1)))
                // No later bound can beat the last exact result, even on a tie.
                if !raw, best.count == limit, let last = best.last, !precedes(bound, last) { break }
                if exact?.stops() == true { raw = true }
                if !raw {
                    // Only interrupt the individual count. Ranking and eligibility probes
                    // keep the hard deadline, including when the exact budget is zero.
                    exact?.install(on: db)
                    let result = try step(count)
                    if exact != nil { deadline.install(on: db) }
                    if result == SQLITE_INTERRUPT && exact?.stoppedWork == true {
                        sqlite3_reset(count)
                        raw = true
                    } else {
                        guard result == SQLITE_ROW else { throw DBError.step(result) }
                        let n = Int(sqlite3_column_int64(count, 0))
                        guard n > 0 else { continue }
                        if prefix.count != limit { prefix.append(bound) }
                        let entry = (tag: tag, count: n)
                        let position = best.firstIndex { precedes(entry, $0) } ?? best.endIndex
                        best.insert(entry, at: position)
                        if limit > 0 && best.count > limit { best.removeLast() }
                        continue
                    }
                }
                if prefix.count == limit { break }
                if deadline.stops() { throw TagListError.timeLimit }
                let result = try step(probe)
                if result == SQLITE_DONE { continue }
                guard result == SQLITE_ROW else { throw DBError.step(result) }
                prefix.append(bound)
                if prefix.count == limit { break }
            }
        }
        do {
            try withStatement(ranked) { candidates in
                if let query { bindText(query, to: candidates, index: 1) }
                try withStatement("SELECT count(*) \(membership)") { count in
                    try withStatement("SELECT 1 \(membership) LIMIT 1") { probe in
                        try collect(candidates, count, probe)
                    }
                }
            }
        } catch {
            guard raw, deadline.stoppedWork, !prefix.isEmpty else { throw error }
            cut = true
        }
        let rows: [[String: Any]] = (raw ? prefix : best).filter { !$0.tag.isEmpty }.map {
            ["tag": $0.tag, "count": $0.count]
        }
        return TagList(rows: rows, raw: raw, cut: cut)
    }

    private func jsonTags(query: String?, limit: Int, visible: String, db: OpaquePointer) throws -> [[String: Any]] {
        let filter = query == nil ? "" : "AND instr(lower(t.value), lower(?)) > 0"
        let sql = """
            SELECT t.value AS tag, COUNT(*) AS count
            FROM chunks c, json_each(CASE WHEN json_valid(c.tags) THEN c.tags END) AS t
            WHERE typeof(t.key) = 'integer' AND t.type = 'text' AND TRIM(t.value) != ''
              AND \(visible)
              \(filter)
            GROUP BY t.value
            ORDER BY count DESC, t.value
            LIMIT ?
        """

        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        
        var paramIdx: Int32 = 1
        if let query {
            bindText(query, to: stmt, index: paramIdx)
            paramIdx += 1
        }
        sqlite3_bind_int64(stmt, paramIdx, Int64(limit))

        var results: [[String: Any]] = []
        while true {
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_DONE { break }
            guard rc == SQLITE_ROW else { throw DBError.step(rc) }
            guard let tag = columnText(stmt, 0), !tag.isEmpty else { continue }
            let count = Int(sqlite3_column_int(stmt, 1))
            results.append(["tag": tag as Any, "count": count as Any])
        }
        return results
    }

    // MARK: - brain_update: update chunk importance/tags

    /// Returns the tags as stored, scrubbed and masked, or nil when none were given.
    @discardableResult
    func updateChunk(id: String, importance: Int? = nil, tags: [String]? = nil) throws -> [String]? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard db != nil else { throw DBError.notOpen }
        let id = try resolvedReceiptID(id)
        var rowsChanged = 0
        var storedTags: [String]?

        if let importance, tags == nil {
            let sql = "UPDATE chunks SET importance = ? WHERE id = ?"
            try runWriteStatement(on: db, sql: sql, retries: 3) { stmt in
                sqlite3_bind_int(stmt, 1, Int32(importance))
                bindText(id, to: stmt, index: 2)
            }
            rowsChanged += Int(sqlite3_changes(db))
        }

        if let tags {
            // brain_update writes tags at rest too, so they are scrubbed like
            // store's (#962 review N2), and any findings are unioned into
            // metadata.secret_scrub_redactions in the same statement.
            var providers = Set<String>()
            let scrubbedTags = tags.map { tag -> String in
                let result = SecretScrubber.scrub(tag)
                providers.formUnion(result.providers)
                return result.text
            }
            let maskedTags = PersonalNumberMask.forStorage(tags: scrubbedTags)
            storedTags = maskedTags
            let tagsJSON = try encodeJSON(maskedTags)
            let providersJSON = try encodeJSON(providers.sorted())
            // One statement so a failing tag trigger cannot leave importance committed.
            let paired = importance == nil ? "" : "importance = ?, "
            let sql = providers.isEmpty
                ? "UPDATE chunks SET \(paired)tags = ? WHERE id = ?"
                : """
                    UPDATE chunks SET \(paired)tags = ?, metadata = json_set(
                        COALESCE(metadata, '{}'),
                        '$.secret_scrub_redactions',
                        (SELECT json_group_array(value) FROM (
                            SELECT value FROM json_each(COALESCE(json_extract(metadata, '$.secret_scrub_redactions'), '[]'))
                            UNION
                            SELECT value FROM json_each(?)
                            ORDER BY value
                        ))
                    ) WHERE id = ?
                    """
            try runWriteStatement(on: db, sql: sql, retries: 3) { stmt in
                var index: Int32 = 1
                if let importance {
                    sqlite3_bind_int(stmt, index, Int32(importance))
                    index += 1
                }
                bindText(tagsJSON, to: stmt, index: index)
                if !providers.isEmpty {
                    index += 1
                    bindText(providersJSON, to: stmt, index: index)
                }
                bindText(id, to: stmt, index: index + 1)
            }
            rowsChanged += Int(sqlite3_changes(db))
        }

        if rowsChanged == 0 {
            throw DBError.noResult
        }
        return storedTags
    }

    // MARK: - brain_expand: get chunk + surrounding session context

    func expandChunk(
        id: String,
        before: Int = 3,
        after: Int = 3,
        includeFullTargetContent: Bool = false
    ) throws -> [String: Any] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let id = try resolvedReceiptID(id)
        let boundedBefore = min(max(before, 0), Self.maximumConversationContextPerSide)
        let boundedAfter = min(max(after, 0), Self.maximumConversationContextPerSide)
        let contentLimit = Int32(Self.maximumConversationContentCharacters)
        let chunkColumns = try tableColumns(name: "chunks", on: db)
        let senderSelect = chunkColumns.contains("sender") ? "sender" : "NULL AS sender"
        let sourceFileSelect = chunkColumns.contains("source_file")
            ? "source_file"
            : "'' AS source_file"
        let sourceEndOffsetSelect = chunkColumns.contains("source_end_offset")
            ? "source_end_offset"
            : "NULL AS source_end_offset"
        let targetContentSelect = includeFullTargetContent ? "content" : "substr(content, 1, ?)"
        // Expand shows hidden classes, as it always has for desktop rows; the class rides along
        // so a thinking row is labelled and never read as something the assistant said.
        let sourceClassSelect = chunkColumns.contains("source_class") ? "source_class" : "NULL AS source_class"
        // A t3 chunk names its thread in metadata; this covers ids digested for storage safety.
        let t3ThreadIdSelect = chunkColumns.contains("metadata")
            ? "CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.t3_thread_id') END"
            : "NULL"
        let reasonSelect = chunkColumns.isSuperset(of: ["metadata", "archived_at"])
            ? "CASE WHEN archived_at IS NOT NULL AND json_valid(metadata) THEN json_extract(metadata, '$.archive_reason') END"
            : "NULL"

        // Get the target chunk with its session_id and rowid
        let targetSQL = "SELECT rowid, id, \(targetContentSelect), conversation_id, project, content_type, \(senderSelect), importance, created_at, summary, tags, \(sourceFileSelect), \(sourceEndOffsetSelect), \(sourceClassSelect), \(t3ThreadIdSelect), \(reasonSelect) FROM chunks WHERE id = ?"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, targetSQL, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        var targetBindIndex: Int32 = 1
        if !includeFullTargetContent {
            sqlite3_bind_int(stmt, targetBindIndex, contentLimit)
            targetBindIndex += 1
        }
        bindText(id, to: stmt, index: targetBindIndex)
        guard sqlite3_step(stmt) == SQLITE_ROW else { throw DBError.noResult }

        let targetRowID = sqlite3_column_int64(stmt, 0)
        let sessionId = columnText(stmt, 3) ?? ""
        var target: [String: Any] = [
            "chunk_id": columnText(stmt, 1) as Any,
            "content": columnText(stmt, 2) as Any,
            "session_id": sessionId,
            "project": columnText(stmt, 4) as Any,
            "content_type": columnText(stmt, 5) as Any,
            "sender": columnText(stmt, 6) as Any,
            "importance": sqlite3_column_double(stmt, 7),
            "created_at": columnText(stmt, 8) as Any,
            "summary": columnText(stmt, 9) as Any,
            "tags": columnText(stmt, 10) as Any,
            "source_file": columnText(stmt, 11) as Any,
            "source_end_offset": sqlite3_column_type(stmt, 12) == SQLITE_NULL
                ? NSNull()
                : sqlite3_column_int64(stmt, 12),
            "source_class": columnText(stmt, 13) as Any
        ]
        if let reason = columnText(stmt, 15) { target["archive_reason"] = reason }
        let t3Thread = t3ThreadInfo(conversationId: sessionId, t3ThreadId: columnText(stmt, 14))

        // Get surrounding chunks from same session using two separate queries
        var beforeContext: [[String: Any]] = []
        var afterContext: [[String: Any]] = []

        // Before chunks (reverse order, then flip)
        let beforeSQL = "SELECT id, substr(content, 1, ?), content_type, \(senderSelect), importance, created_at, summary, \(sourceClassSelect) FROM chunks WHERE conversation_id = ? AND rowid < ? ORDER BY rowid DESC LIMIT ?"
        var beforeStmt: OpaquePointer?
        if sqlite3_prepare_v2(db, beforeSQL, -1, &beforeStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(beforeStmt) }
            sqlite3_bind_int(beforeStmt, 1, contentLimit)
            bindText(sessionId, to: beforeStmt, index: 2)
            sqlite3_bind_int64(beforeStmt, 3, targetRowID)
            sqlite3_bind_int(beforeStmt, 4, Int32(boundedBefore))
            var beforeChunks: [[String: Any]] = []
            while sqlite3_step(beforeStmt) == SQLITE_ROW {
                beforeChunks.append([
                    "chunk_id": columnText(beforeStmt, 0) as Any,
                    "content": columnText(beforeStmt, 1) as Any,
                    "content_type": columnText(beforeStmt, 2) as Any,
                    "sender": columnText(beforeStmt, 3) as Any,
                    "importance": sqlite3_column_double(beforeStmt, 4),
                    "created_at": columnText(beforeStmt, 5) as Any,
                    "summary": columnText(beforeStmt, 6) as Any,
                    "source_class": columnText(beforeStmt, 7) as Any
                ])
            }
            beforeContext = beforeChunks.reversed()
        }

        // After chunks
        let afterSQL = "SELECT id, substr(content, 1, ?), content_type, \(senderSelect), importance, created_at, summary, \(sourceClassSelect) FROM chunks WHERE conversation_id = ? AND rowid > ? ORDER BY rowid ASC LIMIT ?"
        var afterStmt: OpaquePointer?
        if sqlite3_prepare_v2(db, afterSQL, -1, &afterStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(afterStmt) }
            sqlite3_bind_int(afterStmt, 1, contentLimit)
            bindText(sessionId, to: afterStmt, index: 2)
            sqlite3_bind_int64(afterStmt, 3, targetRowID)
            sqlite3_bind_int(afterStmt, 4, Int32(boundedAfter))
            while sqlite3_step(afterStmt) == SQLITE_ROW {
                afterContext.append([
                    "chunk_id": columnText(afterStmt, 0) as Any,
                    "content": columnText(afterStmt, 1) as Any,
                    "content_type": columnText(afterStmt, 2) as Any,
                    "sender": columnText(afterStmt, 3) as Any,
                    "importance": sqlite3_column_double(afterStmt, 4),
                    "created_at": columnText(afterStmt, 5) as Any,
                    "summary": columnText(afterStmt, 6) as Any,
                    "source_class": columnText(afterStmt, 7) as Any
                ])
            }
        }

        var expanded: [String: Any] = [
            "target": target,
            "before_context": beforeContext,
            "after_context": afterContext,
            "context": beforeContext + afterContext
        ]
        if let t3Thread {
            expanded["t3_thread"] = t3Thread
        }
        return expanded
    }

    /// The T3 thread a chunk belongs to, from the side tables t3-ingest writes (T3 PR 3.1).
    ///
    /// One guarded lookup: a database the lead has not migrated has no side tables, and
    /// any SQLite error here returns nil rather than failing the expand. A session chunk
    /// matches through `t3_thread_sessions.conversation_id`; a t3 chunk's conversation id
    /// (or its metadata `t3_thread_id`) is the thread id itself. Several matches order as
    /// live before deleted, active session first, then the newest thread.
    func t3ThreadInfo(conversationId: String?, t3ThreadId: String?) -> [String: Any]? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { return nil }
        let conversation = conversationId ?? ""
        if conversation.isEmpty && (t3ThreadId ?? "").isEmpty { return nil }
        guard (try? tableExists("t3_threads")) == true,
              (try? tableExists("t3_thread_sessions")) == true else { return nil }
        let sql = """
            SELECT thread_id, title, project_name, project_id FROM (
                SELECT t.thread_id, t.title, t.project_name, t.project_id, 0 AS tier,
                       (t.deleted_at IS NOT NULL) AS gone, s.is_active AS active, t.created_at AS created
                  FROM t3_thread_sessions AS s JOIN t3_threads AS t ON t.thread_id = s.thread_id
                 WHERE s.conversation_id = ?1
                UNION ALL
                SELECT thread_id, title, project_name, project_id, 1, (deleted_at IS NOT NULL), 0, created_at
                  FROM t3_threads WHERE thread_id = ?1 OR thread_id = ?2
            ) ORDER BY tier, gone, active DESC, created DESC LIMIT 1
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            sqlite3_finalize(stmt)
            return nil
        }
        defer { sqlite3_finalize(stmt) }
        bindText(conversation, to: stmt, index: 1)
        if let t3ThreadId, !t3ThreadId.isEmpty {
            bindText(t3ThreadId, to: stmt, index: 2)
        } else {
            sqlite3_bind_null(stmt, 2)
        }
        guard sqlite3_step(stmt) == SQLITE_ROW, let threadId = columnText(stmt, 0) else { return nil }
        let project = columnText(stmt, 2) ?? columnText(stmt, 3)
        return [
            "id": threadId,
            "title": columnText(stmt, 1) ?? "",
            "project": project.map { $0 as Any } ?? NSNull(),
            "link": "t3://thread/\(threadId)"
        ]
    }

    // MARK: - brain_entity: insert + lookup entities

    func insertEntity(id: String, type: String, name: String, metadata: String = "{}") throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let sql = "INSERT OR REPLACE INTO kg_entities (id, entity_type, name, metadata) VALUES (?, ?, ?, ?)"
        try runWriteStatement(on: db, sql: sql, retries: 3) { stmt in
            bindText(id, to: stmt, index: 1)
            bindText(type, to: stmt, index: 2)
            bindText(name, to: stmt, index: 3)
            bindText(metadata, to: stmt, index: 4)
        }
    }

    func insertRelation(sourceId: String, targetId: String, relationType: String) throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let relId = "\(sourceId)-\(relationType)-\(targetId)"
        let sql = "INSERT OR REPLACE INTO kg_relations (id, source_id, target_id, relation_type) VALUES (?, ?, ?, ?)"
        try runWriteStatement(on: db, sql: sql, retries: 3) { stmt in
            bindText(relId, to: stmt, index: 1)
            bindText(sourceId, to: stmt, index: 2)
            bindText(targetId, to: stmt, index: 3)
            bindText(relationType, to: stmt, index: 4)
        }
    }

    func lookupEntity(query: String, entityType: String? = nil) throws -> [String: Any]? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }

        // Older BrainBar stores lack the merge columns. Apply only lifecycle fields present.
        let columns = try tableColumns(name: "kg_entities", on: db)
        let requestedType = "(?2 IS NULL OR entity_type = ?2)"
        var filters = [requestedType]
        if columns.contains("status") { filters.append("COALESCE(status, 'active') = 'active'") }
        if columns.contains("expired_at") { filters.append("expired_at IS NULL") }
        // As in EntityCache, observation dates do not retire an entity. Aliases have their own window.
        let current = filters.joined(separator: " AND ")
        let selectColumns = "SELECT id, entity_type, name, metadata, description, importance FROM kg_entities"
        let ranked = "ORDER BY importance DESC, name COLLATE BINARY ASC, id ASC LIMIT 1"
        var entityId: String?
        var result: [String: Any]?

        func match(_ sql: String, _ pattern: String) throws {
            guard result == nil else { return }
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
                throw DBError.prepare(sqlite3_errcode(db))
            }
            defer { sqlite3_finalize(stmt) }
            bindText(pattern, to: stmt, index: 1)
            if let entityType { bindText(entityType, to: stmt, index: 2) }
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_ROW {
                entityId = columnText(stmt, 0)
                result = [
                    "entity_id": entityId as Any,
                    "entity_type": columnText(stmt, 1) as Any,
                    "name": columnText(stmt, 2) as Any,
                    "metadata": columnText(stmt, 3) as Any,
                    "description": columnText(stmt, 4) as Any,
                    "importance": sqlite3_column_double(stmt, 5)
                ]
            } else if rc != SQLITE_DONE {
                throw DBError.step(rc)
            }
        }

        // Keep #663's exact spelling and case-variant tie breaks ahead of all redirects.
        try match("\(selectColumns) WHERE name = ?1 AND \(current) LIMIT 1", query)
        try match("\(selectColumns) WHERE name = ?1 COLLATE NOCASE AND \(current) \(ranked)", query)

        let aliases: Set<String> = result == nil ? try tableColumns(name: "kg_entity_aliases", on: db) : []
        let hasAliases = aliases.isSuperset(of: ["alias", "entity_id"])
        let hasParents = hasAliases && columns.isSuperset(of: ["status", "parent_id"])
        func follow(_ seed: String) throws {
            // UNION visits each ID once, even for cyclic merges. parent_id is also hierarchy, which
            // outlives a prune. Only a merge leaves the old name as an alias of the parent.
            let parents = hasParents ? """
                UNION
                SELECT e.parent_id FROM kg_entities e JOIN lineage l ON e.id = l.id
                WHERE e.status = 'archived' AND e.parent_id IS NOT NULL
                  AND (?2 IS NULL OR e.entity_type = ?2)
                  AND EXISTS (SELECT 1 FROM kg_entity_aliases a
                              WHERE a.entity_id = e.parent_id AND a.alias = e.name COLLATE NOCASE)
                """ : ""
            try match("""
                WITH RECURSIVE lineage(id) AS (\(seed) \(parents))
                \(selectColumns) WHERE id IN (SELECT id FROM lineage) AND \(current) \(ranked)
                """, query)
        }
        if result == nil && hasParents {
            try follow("SELECT id FROM kg_entities WHERE name = ?1 COLLATE NOCASE AND status = 'archived'")
        }
        var aliasSeed: String?
        if result == nil && hasAliases {
            var seed = "SELECT entity_id FROM kg_entity_aliases WHERE alias = ?1 COLLATE NOCASE"
            if aliases.contains("valid_from") {
                seed += " AND COALESCE(julianday(valid_from) <= julianday('now'), 1)"
            }
            if aliases.contains("valid_to") {
                seed += " AND COALESCE(julianday(valid_to) >= julianday('now'), 1)"
            }
            aliasSeed = seed
            try follow(seed)
        }
        if result == nil {
            // Keep an archived or expired exact name ahead of unrelated partial matches.
            var retired: [String] = []
            if columns.contains("status") { retired.append("status = 'archived'") }
            if columns.contains("expired_at") { retired.append("expired_at IS NOT NULL") }
            if !retired.isEmpty {
                let archived = "(\(retired.joined(separator: " OR "))) AND \(requestedType)"
                try match("\(selectColumns) WHERE name = ?1 AND \(archived) LIMIT 1", query)
                try match("\(selectColumns) WHERE name = ?1 COLLATE NOCASE AND \(archived) \(ranked)", query)
            }
            if result == nil, let aliasSeed, columns.contains("status") {
                // A current alias can still name a pruned child. Show that card, never its hierarchy.
                try match("""
                    \(selectColumns) WHERE id IN (\(aliasSeed)) AND status = 'archived'
                      AND \(requestedType) \(ranked)
                    """, query)
            }
            result?["archived"] = true
        }
        if result == nil {
            let literal = query.replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "%", with: "\\%")
                .replacingOccurrences(of: "_", with: "\\_")
            try match("\(selectColumns) WHERE name LIKE ?1 ESCAPE '\\' AND \(current) LIMIT 1", "%\(literal)%")
        }

        // Get typed relations for found entity (excludes co_occurs_with noise)
        if let entityId, result != nil {
            let relSQL = try currentFactSQL(on: db)
            var relStmt: OpaquePointer?
            if sqlite3_prepare_v2(db, relSQL, -1, &relStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(relStmt) }
                bindText(entityId, to: relStmt, index: 1)
                sqlite3_bind_int(relStmt, 2, 20)
                var relations: [[String: Any]] = []
                while sqlite3_step(relStmt) == SQLITE_ROW {
                    let targetName = columnText(relStmt, 1) ?? ""
                    let direction = columnText(relStmt, 3) ?? "outgoing"
                    relations.append([
                        "relation_type": columnText(relStmt, 0) as Any,
                        "target_name": targetName as Any,
                        "target_entity_id": columnText(relStmt, 2) as Any,
                        "direction": direction as Any,
                        "valid_until": columnText(relStmt, 4) as Any,
                        "expired_at": columnText(relStmt, 5) as Any
                    ])
                }
                result?["relations"] = relations
            }
        }

        return result
    }

    private static func decodedJSONObject(_ raw: String?) -> [String: Any] {
        guard
            let raw,
            let data = raw.data(using: .utf8),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return [:]
        }
        return object
    }

    // MARK: - KG fact lookup for search augmentation

    struct KGFact {
        let relatedEntity: String
        let relationType: String
        let entityType: String
        let direction: String  // "outgoing" or "incoming"
        let validUntil: Date?
        let expiredAt: Date?
    }

    /// Pure SQL KG fact lookup — no embeddings needed.
    /// Returns typed relations for an entity, excluding co_occurs_with.
    func lookupEntityFacts(entityIDs: [String], limit: Int = 20) throws -> [KGFact] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        guard !entityIDs.isEmpty else { return [] }
        let sql = try currentFactSQL(on: db, multiple: entityIDs.count > 1)

        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        let key = entityIDs.count == 1 ? entityIDs[0] : String(decoding: try JSONEncoder().encode(entityIDs), as: UTF8.self)
        bindText(key, to: stmt, index: 1)
        sqlite3_bind_int(stmt, 2, Int32(limit))

        var facts: [KGFact] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            facts.append(KGFact(
                relatedEntity: columnText(stmt, 1) ?? "",
                relationType: columnText(stmt, 0) ?? "",
                entityType: columnText(stmt, 6) ?? "",
                direction: columnText(stmt, 3) ?? "outgoing",
                validUntil: KGTemporalDate.parse(columnText(stmt, 4)),
                expiredAt: KGTemporalDate.parse(columnText(stmt, 5))
            ))
        }
        return facts
    }

#if DEBUG
    /// Tests must keep this fixture open while borrowing its raw handle.
    var dbHandle: OpaquePointer? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        return db
    }
#endif

    struct EnrichmentStatsSummary: Equatable, Sendable {
        let totalChunks: Int
        let enriched: Int
        let unenrichedEligible: Int
        let skippedTooShort: Int
        let enrichedLast24Hours: Int

        var enrichedPercentText: String {
            guard totalChunks > 0 else { return "0.0%" }
            return String(format: "%.1f%%", (Double(enriched) / Double(totalChunks)) * 100.0)
        }
    }

    // Match the Python card's default checkpoint and audit exclusions on both
    // sides of a merge. Normalize the content once per candidate, not per pattern.
    private static func factSourceClause(
        alias: String, columns: Set<String>, indexedTags: Bool, replacement: String? = nil
    ) -> String {
        var filters = [searchableChunkWhereClause(
            alias: alias, columns: columns, requireContent: false, visibleReplacement: replacement
        )]
        if columns.contains("chunk_origin") {
            filters.append("COALESCE(\(alias).chunk_origin, '') != 'precompact_checkpoint'")
        }
        if indexedTags || columns.contains("tags") {
            let tags = indexedTags ? "chunk_tags" : "json_each(CASE WHEN json_valid(\(alias).tags) THEN \(alias).tags ELSE '[]' END)"
            let match = indexedTags ? "t.chunk_id = \(alias).id AND" : ""
            let tag = indexedTags ? "lower(t.tag)" : "lower(t.value)"
            filters.append("""
                NOT EXISTS (SELECT 1 FROM \(tags) t WHERE \(match)
                    (\(tag) IN ('audit','audit-recursion','audit_recursion','meta-research','r0x')
                     OR \(tag) GLOB 'r0[0-9]'))
                """)
        }
        return filters.joined(separator: " AND ")
    }

    private static func factTextClause(alias: String, columns: Set<String>) -> String {
        var filters: [String] = []
        if columns.contains("content") {
            let text = "lower(coalesce(\(alias).content, ''))"
            let compact = [9, 10, 11, 12, 13, 32].reduce(text) { "replace(\($0), char(\($1)), '')" }
            if columns.contains("chunk_origin") {
                filters.append("""
                    NOT EXISTS (SELECT 1 FROM (
                        SELECT substr(ltrim(\(text), char(9,10,11,12,13,32)), 1, 1024) AS prefix LIMIT 1
                    ) WHERE prefix LIKE '[precompact checkpoint]%' OR prefix LIKE '# precompact checkpoint%'
                        OR prefix LIKE 'session-restore%' OR prefix LIKE '# session-restore%'
                        OR prefix LIKE '%content="[precompact checkpoint]%' OR prefix LIKE '%content=''[precompact checkpoint]%'
                        OR prefix LIKE '%"content": "[precompact checkpoint]%' OR prefix LIKE '%''content'': ''[precompact checkpoint]%')
                    """)
            }
            // Keep the candidate gate and whole-message test aligned with search_repo.py.
            let content = "coalesce(\(alias).content, '')"
            let blanks = "char(9,10,11,12,13,32)"
            filters.append("""
                CASE
                    WHEN instr(\(blanks) || '┌AaMm{`', substr(\(content), 1, 1)) = 0 THEN 1
                    WHEN substr(ltrim(\(content), \(blanks)), 1, 1) = '┌' THEN
                        NOT EXISTS (SELECT 1 FROM (SELECT \(compact) AS box LIMIT 1)
                            WHERE box GLOB '┌─brain_*:*' OR box LIKE '┌─entity:%' OR box LIKE '┌─entitysearch:%')
                    WHEN substr(ltrim(\(content), \(blanks)), 1, 1) IN ('A','a','M','m','{','`') THEN
                        NOT EXISTS (SELECT 1 FROM (
                            SELECT CASE
                                WHEN msg GLOB '```json*```' THEN trim(substr(msg, 8, length(msg)-10), \(blanks))
                                WHEN msg GLOB '```*```' THEN trim(substr(msg, 4, length(msg)-6), \(blanks))
                                ELSE msg END AS body
                            FROM (
                                SELECT CASE WHEN raw LIKE 'assistant:%' THEN ltrim(substr(raw, 11), \(blanks))
                                            ELSE raw END AS msg
                                FROM (SELECT lower(trim(\(content), \(blanks))) AS raw LIMIT 1) LIMIT 1
                            ) LIMIT 1
                        ) WHERE body = 'mcp brainlayer memory: invalid json-rpc message'
                             OR (body LIKE 'mcp brainlayer memory: invalid json-rpc message:%'
                                 AND instr(body, char(10)) = 0 AND instr(body, char(13)) = 0)
                             OR CASE WHEN json_valid(body) THEN json_extract(body, '$.jsonrpc') = '2.0' END)
                    ELSE 1 END
                """)
        }
        return filters.joined(separator: " AND ")
    }

    // Both cards and search use the resolved ID so each direction can seek its index.
    private func currentFactSQL(on db: OpaquePointer, multiple: Bool = false) throws -> String {
        let relations = try tableColumns(name: "kg_relations", on: db)
        let entities = try tableColumns(name: "kg_entities", on: db)
        var filters = ["r.relation_type != 'co_occurs_with'"]
        if relations.contains("expired_at") { filters.append("r.expired_at IS NULL") }
        if relations.contains("valid_from") {
            filters.append("(r.valid_from IS NULL OR julianday(r.valid_from) <= julianday('now'))")
        }
        if relations.contains("valid_until") {
            filters.append("(r.valid_until IS NULL OR julianday(r.valid_until) >= julianday('now'))")
        }
        if entities.contains("expired_at") {
            filters.append("person.expired_at IS NULL AND other.expired_at IS NULL")
        }

        var sourceJoin = ""
        var evidence = ""
        var textChecks = [String]()
        let keys = multiple ? "(SELECT value FROM json_each(?1))" : "(?1)"
        if relations.contains("source_chunk_id") {
            let columns = try tableColumns(name: "chunks", on: db)
            if columns.contains("id") {
                sourceJoin = "LEFT JOIN chunks src ON src.id = r.source_chunk_id"
                let aliases = try tableColumns(name: "chunk_id_alias", on: db)
                let tags = try tableColumns(name: "chunk_tags", on: db)
                let indexedTags = tags.isSuperset(of: ["chunk_id", "tag"])
                // Sort IDs only. Re-read text by primary key as the outer LIMIT consumes candidates.
                func checkText(_ alias: String) {
                    guard columns.contains("content") else { return }
                    evidence += ", \(alias).id AS \(alias)_id"
                    let check = Self.factTextClause(alias: "note", columns: columns)
                    textChecks.append("""
                        (ranked.\(alias)_id IS NULL OR EXISTS (
                            SELECT 1 FROM chunks note WHERE note.id = ranked.\(alias)_id AND \(check)))
                        """)
                }
                checkText("src")
                var replacement: String?
                if aliases.isSuperset(of: ["old_chunk_id", "canonical_chunk_id"]),
                   let active = Self.activeLifecycle(alias: "src", columns: columns) {
                    // An active source ignores any stale alias, including its text.
                    sourceJoin += """
                         LEFT JOIN chunk_id_alias a ON a.old_chunk_id = src.id AND NOT (\(active))
                         LEFT JOIN chunks kept ON kept.id = a.canonical_chunk_id
                        """
                    let kept = Self.factSourceClause(alias: "kept", columns: columns, indexedTags: indexedTags)
                    replacement = "(kept.id IS NOT NULL AND \(kept))"
                    checkText("kept")
                }
                let visible = Self.factSourceClause(alias: "src", columns: columns, indexedTags: indexedTags, replacement: replacement)
                filters.append("(src.id IS NULL OR (\(visible)))")
            }
        }

        let until = relations.contains("valid_until") ? "r.valid_until" : "NULL"
        let expired = relations.contains("expired_at") ? "r.expired_at" : "NULL"
        let confidence = relations.contains("confidence") ? "r.confidence" : "NULL"
        func direction(_ incoming: Bool) -> String {
            let own = incoming ? "target_id" : "source_id"
            let other = incoming ? "source_id" : "target_id"
            return """
                SELECT r.relation_type, other.name, other.id, '\(incoming ? "incoming" : "outgoing")',
                       \(until), \(expired), other.entity_type, \(confidence) AS score\(evidence)
                FROM kg_relations r
                JOIN kg_entities person ON person.id = r.\(own)
                JOIN kg_entities other ON other.id = r.\(other)
                \(sourceJoin)
                WHERE r.\(own) IN \(keys) \(incoming ? "AND r.source_id != r.target_id" : "")
                  AND \(filters.joined(separator: " AND "))
                """
        }
        // OFFSET prevents SQLite flattening the ordered stream or pushing text checks
        // into either arm. No inner cap: skip as many rejected candidates as necessary.
        let predicate = textChecks.isEmpty ? "1" : textChecks.joined(separator: " AND ")
        return """
            SELECT * FROM (
                \(direction(false))
                UNION ALL
                \(direction(true))
                ORDER BY score DESC, 1 LIMIT -1 OFFSET 0
            ) ranked WHERE \(predicate)
            LIMIT ?2
            """
    }

    func linkEntityChunk(entityId: String, chunkId: String, relevance: Double = 1.0) throws {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let sql = "INSERT OR REPLACE INTO kg_entity_chunks (entity_id, chunk_id, relevance) VALUES (?, ?, ?)"
        try runWriteStatement(on: db, sql: sql, retries: 3) { stmt in
            bindText(entityId, to: stmt, index: 1)
            bindText(chunkId, to: stmt, index: 2)
            sqlite3_bind_double(stmt, 3, relevance)
        }
    }

    func getChunk(id: String) throws -> [String: Any]? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let id = try resolvedReceiptID(id)
        let sql = """
            SELECT id, content, content_type, source, summary, created_at, archived_at, superseded_by, tags, source_file
            FROM chunks
            WHERE id = ?
            LIMIT 1
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        bindText(id, to: stmt, index: 1)
        let rc = sqlite3_step(stmt)
        if rc == SQLITE_DONE { return nil }
        guard rc == SQLITE_ROW else { throw DBError.step(rc) }
        return [
            "id": columnText(stmt, 0) as Any,
            "content": columnText(stmt, 1) as Any,
            "content_type": columnText(stmt, 2) as Any,
            "source": columnText(stmt, 3) as Any,
            "summary": columnText(stmt, 4) as Any,
            "created_at": columnText(stmt, 5) as Any,
            "archived_at": columnText(stmt, 6) as Any,
            "superseded_by": columnText(stmt, 7) as Any,
            "tags": columnText(stmt, 8) as Any,
            "source_file": columnText(stmt, 9) as Any,
        ]
    }

    func archiveChunk(id: String, reason: String? = nil) throws -> Bool {
        try archiveChunkWithReceipt(id: id, reason: reason) != nil
    }

    func archiveChunkWithReceipt(id: String, reason: String?) throws -> [String: String]? {
        guard reason?.utf8.contains(0) != true else { throw DBError.invalidMetadata("archive reason contains NUL") }
        let cleaned = reason.map { SecretScrubber.scrubForStorage(content: $0, tags: [], metadata: [:]).content }
        return try withImmediateTransaction {
            guard let resolved = try getChunk(id: id)?["id"] as? String else { return nil }
            if let cleaned {
                // json_set on a non-object silently does nothing. Refuse instead of losing the reason.
                try executeUpdate("""
                    UPDATE chunks SET archived_at = ?,
                        metadata = json_set(COALESCE(metadata, '{}'), '$.archive_reason', ?)
                    WHERE id = ? AND json_type(CASE WHEN json_valid(COALESCE(metadata, '{}'))
                        THEN COALESCE(metadata, '{}') END) = 'object'
                    """) { stmt in
                    bindText(Self.timestamp(), to: stmt, index: 1)
                    bindText(cleaned, to: stmt, index: 2)
                    bindText(resolved, to: stmt, index: 3)
                }
                guard sqlite3_changes(db) == 1 else { throw DBError.invalidMetadata("cannot add archive reason") }
            } else {
                try executeUpdate("UPDATE chunks SET archived_at = ? WHERE id = ?") { stmt in
                    bindText(Self.timestamp(), to: stmt, index: 1)
                    bindText(resolved, to: stmt, index: 2)
                }
                guard sqlite3_changes(db) == 1 else { throw DBError.noResult }
            }
            var receipt = ["action": "archived", "chunk_id": id]
            receipt["reason"] = cleaned
            return receipt
        }
    }

    static func requiresSupersedeConfirmation(chunk: [String: Any]) -> Bool {
        let personalTypes = Set(["journal", "note", "bookmark"])
        let personalKeywords = ["health", "family", "relationship", "finance", "personal", "therapy", "medical"]
        let contentType = (chunk["content_type"] as? String ?? "").lowercased()
        if personalTypes.contains(contentType) {
            return true
        }
        let content = (chunk["content"] as? String ?? "").lowercased()
        return personalKeywords.contains(where: { content.contains($0) })
    }

    // Called under the same BEGIN IMMEDIATE as the insert or receipt link.
    private func retirePendingTarget(_ target: String?, kept: String) throws {
        guard let target, !target.isEmpty, let old = try getChunk(id: target),
              let id = old["id"] as? String, id != kept,
              old["archived_at"] as? String == nil, old["superseded_by"] as? String == nil else { return }
        if Self.requiresSupersedeConfirmation(chunk: old) {
            NSLog("[BrainBar] Personal note retained old_id=%@ new_id=%@", id, kept)
            return
        }
        do {
            guard try supersedeInTransaction(oldChunkID: id, newChunkID: kept) else { throw DBError.noResult }
        } catch DBError.invalidReplacement(let reason) {
            // Refused before any write. The queued note must still land, so keep both notes.
            NSLog("[BrainBar] Queued replacement skipped old_id=%@ new_id=%@: %@", id, kept, reason)
        }
    }

    func supersedeChunk(oldChunkID: String, newChunkID: String) throws -> Bool {
        try withImmediateTransaction {
            try supersedeInTransaction(oldChunkID: oldChunkID, newChunkID: newChunkID)
        }
    }

    // Pending stores already own the writer transaction. Validate under the same lock as the write.
    private func supersedeInTransaction(oldChunkID: String, newChunkID: String) throws -> Bool {
        guard let old = try getChunk(id: oldChunkID), let oldChunkID = old["id"] as? String,
              let replacement = try getChunk(id: newChunkID), let newChunkID = replacement["id"] as? String,
              oldChunkID != newChunkID else {
            return false
        }
        guard let content = replacement["content"] as? String, !content.allSatisfy(\.isWhitespace) else {
            throw DBError.invalidReplacement("Replacement has no text")
        }
        if let successor = old["superseded_by"] as? String {
            if successor == newChunkID { return true }
            throw DBError.invalidReplacement("Old note \(oldChunkID) was already superseded by \(successor)")
        }
        let invalid = try columnNames(of: "chunks").contains("invalid_at") ? "invalid_at IS NOT NULL" : "0"
        // UNION terminates even if the store already contains a cycle.
        try withStatement("""
            WITH RECURSIVE chain(id) AS (
                SELECT superseded_by FROM chunks WHERE id = ?1
                UNION
                SELECT c.superseded_by FROM chunks c JOIN chain ON c.id = chain.id
            )
            SELECT (SELECT CASE
                WHEN archived_at IS NOT NULL OR status = 'archived' THEN 'is archived'
                WHEN aggregated_into IS NOT NULL THEN 'was folded into ' || aggregated_into
                WHEN status = 'superseded' THEN 'was superseded'
                WHEN \(invalid) THEN 'is invalid'
                WHEN COALESCE(status, 'active') <> 'active' THEN 'is inactive'
            END FROM chunks WHERE id = ?2), CASE
                WHEN EXISTS (SELECT 1 FROM chain WHERE id = ?2) THEN 'would create a cycle'
                WHEN archived_at IS NOT NULL OR status = 'archived' THEN 'is archived'
                WHEN aggregated_into IS NOT NULL THEN 'is aggregated'
                WHEN superseded_by IS NOT NULL OR status = 'superseded' THEN 'is superseded'
                WHEN \(invalid) OR COALESCE(status, 'active') <> 'active' THEN 'is inactive'
            END FROM chunks WHERE id = ?1
            """) { stmt in
            bindText(newChunkID, to: stmt, index: 1)
            bindText(oldChunkID, to: stmt, index: 2)
            let rc = sqlite3_step(stmt)
            guard rc == SQLITE_ROW else { throw DBError.step(rc) }
            if let reason = columnText(stmt, 0) {
                throw DBError.invalidReplacement("Old note \(oldChunkID) \(reason)")
            }
            if let reason = columnText(stmt, 1) { throw DBError.invalidReplacement("Replacement \(reason)") }
        }
        try executeUpdate(
            "UPDATE chunks SET superseded_by = ?, status = 'superseded' WHERE id = ?"
        ) { stmt in
            bindText(newChunkID, to: stmt, index: 1)
            bindText(oldChunkID, to: stmt, index: 2)
        }
        return true
    }

    func getPersonContext(name: String, context: String?, numMemories: Int) throws -> [String: Any]? {
        guard let entity = try lookupEntity(query: name, entityType: "person") else {
            return nil
        }
        guard let entityID = entity["entity_id"] as? String else {
            return nil
        }

        let profile = Self.decodedJSONObject(entity["metadata"] as? String)
        let relations = ((entity["relations"] as? [[String: Any]]) ?? []).map { relation in
            [
                "relation_type": relation["relation_type"] as Any,
                "target": (relation["target_name"] as? String) ?? "",
                "direction": relation["direction"] as Any,
            ]
        }
        let memories = try fetchEntityMemories(entityID: entityID, context: context, limit: numMemories)

        var card: [String: Any] = [
            "entity_id": entityID,
            "name": entity["name"] as Any,
            "entity_type": entity["entity_type"] as Any,
            "profile": profile,
            "hard_constraints": profile["hard_constraints"] as? [String: Any] ?? [:],
            "preferences": profile["preferences"] as? [String: Any] ?? [:],
            "contact_info": profile["contact_info"] as? [String: Any] ?? [:],
            "relations": relations,
            "memories": memories,
            "memory_count": memories.count,
        ]
        card["archived"] = entity["archived"]
        return card
    }

    private func fetchEntityMemories(entityID: String, context: String?, limit: Int) throws -> [[String: Any]] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let visible = try searchableChunkWhereClause(alias: "c")
        let hasContext = context?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false
        // A literal match is a ranking preference, applied before the requested limit.
        let preference = hasContext ? """
            (instr(lower(c.content), lower(?)) > 0 OR
             instr(lower(COALESCE(c.summary, '')), lower(?)) > 0) DESC,
            """ : ""
        let sql = """
            SELECT c.content, c.content_type, c.created_at, c.summary, ec.relevance
            FROM kg_entity_chunks ec
            JOIN chunks c ON c.id = ec.chunk_id
            WHERE ec.entity_id = ?
              AND \(visible)
            ORDER BY \(preference) ec.relevance DESC, c.created_at DESC
            LIMIT ?
        """

        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        bindText(entityID, to: stmt, index: 1)
        var bindIndex: Int32 = 2
        if let context, hasContext {
            bindText(context, to: stmt, index: bindIndex)
            bindIndex += 1
            bindText(context, to: stmt, index: bindIndex)
            bindIndex += 1
        }
        sqlite3_bind_int(stmt, bindIndex, Int32(max(0, min(limit, 50))))

        var memories: [[String: Any]] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            memories.append([
                "content": String((columnText(stmt, 0) ?? "").prefix(500)),
                "type": columnText(stmt, 1) ?? "unknown",
                "date": String((columnText(stmt, 2) ?? "").prefix(10)),
                "summary": columnText(stmt, 3) as Any,
                "relevance": sqlite3_column_double(stmt, 4),
            ])
        }
        return memories
    }

    func enrichmentStats() throws -> EnrichmentStatsSummary {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let enrichedAtEpochSQL = Self.normalizedUnixEpochSQL(for: "enriched_at")
        let terminalCoveragePredicate = "enrich_status IS NOT NULL"

        func queryInt(_ sql: String) throws -> Int {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
                throw DBError.prepare(sqlite3_errcode(db))
            }
            defer { sqlite3_finalize(stmt) }
            guard sqlite3_step(stmt) == SQLITE_ROW else { return 0 }
            return Int(sqlite3_column_int64(stmt, 0))
        }

        return EnrichmentStatsSummary(
            totalChunks: try queryInt("SELECT COUNT(*) FROM chunks"),
            enriched: try queryInt("SELECT COUNT(*) FROM chunks WHERE \(terminalCoveragePredicate)"),
            unenrichedEligible: try queryInt("SELECT COUNT(*) FROM chunks WHERE enriched_at IS NULL AND enrich_status IS NULL AND char_count >= 50"),
            skippedTooShort: try queryInt("SELECT COUNT(*) FROM chunks WHERE enrich_status IS NULL AND enriched_at IS NULL AND char_count < 50"),
            enrichedLast24Hours: try queryInt("""
                SELECT COUNT(*)
                FROM (
                    SELECT \(enrichedAtEpochSQL) AS enriched_epoch, enrich_status
                    FROM chunks
                )
                WHERE enrich_status = 'success'
                  AND enriched_epoch IS NOT NULL
                  AND enriched_epoch >= unixepoch('now', '-24 hours')
            """)
        )
    }

    // MARK: - brain_recall

    func recallSession(sessionId: String, limit: Int = 20) throws -> [[String: Any]] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        // Session recall shows hidden classes, as it always has for desktop rows; a thinking
        // row is labelled by the formatter (SearchResult.isThinking).
        let sourceClassSelect = try tableColumns(name: "chunks", on: db).contains("source_class")
            ? "source_class"
            : "NULL AS source_class"
        let sql = """
            SELECT id, content, project, content_type, importance, created_at, summary, tags, \(sourceClassSelect)
            FROM chunks WHERE conversation_id = ? ORDER BY rowid DESC LIMIT ?
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        bindText(sessionId, to: stmt, index: 1)
        sqlite3_bind_int(stmt, 2, Int32(limit))

        var results: [[String: Any]] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            results.append([
                "chunk_id": columnText(stmt, 0) as Any,
                "content": columnText(stmt, 1) as Any,
                "project": columnText(stmt, 2) as Any,
                "content_type": columnText(stmt, 3) as Any,
                "importance": sqlite3_column_double(stmt, 4),
                "created_at": columnText(stmt, 5) as Any,
                "summary": columnText(stmt, 6) as Any,
                "tags": columnText(stmt, 7) as Any,
                "source_class": columnText(stmt, 8) as Any,
                "score": 1.0  // session recall has no relevance scoring
            ])
        }
        return results
    }

    func recallStats(summaryOnly: Bool = false) throws -> [String: Any] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }

        func queryInt(_ sql: String) throws -> Int {
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
                throw DBError.prepare(sqlite3_errcode(db))
            }
            defer { sqlite3_finalize(stmt) }
            guard sqlite3_step(stmt) == SQLITE_ROW else { return 0 }
            return Int(sqlite3_column_int64(stmt, 0))
        }

        let totalChunks = try queryInt("SELECT COUNT(*) FROM chunks")
        let namedProjects = "FROM chunks WHERE project IS NOT NULL AND project != ''"
        let totalProjects = try queryInt("SELECT COUNT(DISTINCT project) \(namedProjects)")
        let projects = try queryStrings("SELECT DISTINCT project \(namedProjects) ORDER BY project ASC LIMIT 12")
        let contentTypes = try queryStrings("SELECT DISTINCT content_type FROM chunks WHERE content_type IS NOT NULL AND content_type != '' ORDER BY content_type ASC")
        if summaryOnly {
            return ["total_chunks": totalChunks, "total_projects": totalProjects, "projects": projects, "content_types": contentTypes]
        }
        let totalEntities = try queryInt("SELECT COUNT(*) FROM kg_entities")
        let totalRelations = try queryInt("SELECT COUNT(*) FROM kg_relations")
        // Pending enrichment is represented by NULL; any persisted status is terminal coverage.
        let enrichedChunks = try queryInt("SELECT COUNT(*) FROM chunks WHERE enrich_status IS NOT NULL")

        return [
            "total_chunks": totalChunks,
            "total_entities": totalEntities,
            "total_relations": totalRelations,
            "enriched_chunks": enrichedChunks,
            "total_projects": totalProjects,
            "enrichment_pct": totalChunks > 0 ? Double(enrichedChunks) / Double(totalChunks) * 100.0 : 0.0,
            "projects": projects,
            "content_types": contentTypes
        ]
    }

    private func queryStrings(_ sql: String) throws -> [String] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }

        var values: [String] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let value = columnText(stmt, 0), !value.isEmpty {
                values.append(value)
            }
        }
        return values
    }

    // MARK: - Injection events

    @discardableResult
    func recordInjectionEvent(sessionID: String, query: String, chunkIDs: [String], tokenCount: Int, timestamp: String? = nil) -> InjectionEvent {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else {
            return InjectionEvent(id: 0, sessionID: sessionID, timestamp: "", query: query, chunkIDs: chunkIDs, tokenCount: tokenCount)
        }
        let chunkJSON = (try? JSONSerialization.data(withJSONObject: chunkIDs)).flatMap { String(data: $0, encoding: .utf8) } ?? "[]"
        let ts = timestamp ?? Self.sqliteDateFormatter.string(from: Date())
        let sql = "INSERT INTO injection_events (session_id, timestamp, query, chunk_ids, token_count) VALUES (?, ?, ?, ?, ?)"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            return InjectionEvent(id: 0, sessionID: sessionID, timestamp: ts, query: query, chunkIDs: chunkIDs, tokenCount: tokenCount)
        }
        defer { sqlite3_finalize(stmt) }
        bindText(sessionID, to: stmt, index: 1)
        bindText(ts, to: stmt, index: 2)
        bindText(query, to: stmt, index: 3)
        bindText(chunkJSON, to: stmt, index: 4)
        sqlite3_bind_int(stmt, 5, Int32(tokenCount))
        let stepRC = sqlite3_step(stmt)
        let rowID = sqlite3_last_insert_rowid(db)
        if stepRC == SQLITE_DONE {
            Self.postDashboardChangeNotification()
        }
        return InjectionEvent(id: rowID, sessionID: sessionID, timestamp: ts, query: query, chunkIDs: chunkIDs, tokenCount: tokenCount)
    }

    // MARK: - Injection event listing

    func listInjectionEvents(sessionID: String? = nil, limit: Int = 20) throws -> [InjectionEvent] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let columns = try tableColumns(name: "injection_events", on: db)
        let modeSelect = columns.contains("mode") ? "mode" : "'normal'"
        let sessionNameSelect = columns.contains("session_name") ? "session_name" : "''"
        let agentNameSelect = columns.contains("agent_name") ? "agent_name" : "''"
        let projectNameSelect: String
        if columns.contains("project_name"), columns.contains("project") {
            projectNameSelect = "COALESCE(NULLIF(project_name, ''), project)"
        } else if columns.contains("project_name") {
            projectNameSelect = "project_name"
        } else if columns.contains("project") {
            projectNameSelect = "project"
        } else {
            projectNameSelect = "''"
        }
        let selectionReasonSelect = columns.contains("selection_reason") ? "selection_reason" : "''"
        var sql = """
        SELECT id, session_id, timestamp, query, chunk_ids, token_count,
               \(modeSelect) AS mode,
               \(sessionNameSelect) AS session_name,
               \(agentNameSelect) AS agent_name,
               \(projectNameSelect) AS project_name,
               \(selectionReasonSelect) AS selection_reason
        FROM injection_events
        """
        var conditions: [String] = []
        if sessionID != nil { conditions.append("session_id = ?") }
        conditions.append(Self.liveInjectionEventSQLPredicate(eventTable: "injection_events"))
        sql += " WHERE \(conditions.joined(separator: " AND "))"
        sql += " ORDER BY timestamp DESC LIMIT ?"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        var idx: Int32 = 1
        if let sessionID {
            bindText(sessionID, to: stmt, index: idx)
            idx += 1
        }
        sqlite3_bind_int(stmt, idx, Int32(limit))

        var events: [InjectionEvent] = []
        var liveIdentities: [String: InjectionRecipientIdentity]?
        var projectBySession: [String: String] = [:]
        while sqlite3_step(stmt) == SQLITE_ROW {
            let row: [String: Any] = [
                "id": Int64(sqlite3_column_int64(stmt, 0)),
                "session_id": columnText(stmt, 1) as Any,
                "timestamp": columnText(stmt, 2) as Any,
                "query": columnText(stmt, 3) as Any,
                "chunk_ids": columnText(stmt, 4) as Any,
                "token_count": Int(sqlite3_column_int(stmt, 5)),
                "mode": columnText(stmt, 6) as Any,
                "session_name": columnText(stmt, 7) as Any,
                "agent_name": columnText(stmt, 8) as Any,
                "project_name": columnText(stmt, 9) as Any,
                "selection_reason": columnText(stmt, 10) as Any
            ]
            if let event = try? InjectionEvent(row: row) {
                var details = (try? injectionChunkDetails(ids: event.chunkIDs)) ?? []
                if details.contains(where: {
                    $0.storingAgent.isEmpty && !$0.claudeConversationID.isEmpty
                }) {
                    if liveIdentities == nil {
                        liveIdentities = injectionRecipientIdentities()
                    }
                    details = details.map { chunk in
                        guard chunk.storingAgent.isEmpty,
                              let sourceAgent = liveIdentities?[chunk.claudeConversationID]?.agentName,
                              !sourceAgent.isEmpty else {
                            return chunk
                        }
                        return chunk.withStoringAgent(sourceAgent)
                    }
                }
                let resumableID = Self.resumableClaudeConversationID(event: event, chunks: details)
                guard let scopedEvent = injectionFeedScopedEvent(event, chunks: details) else {
                    continue
                }
                let liveIdentity: InjectionRecipientIdentity?
                let hasPersistedIdentity = [
                    scopedEvent.sessionName,
                    scopedEvent.agentName,
                    scopedEvent.projectName
                ].allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
                if hasPersistedIdentity {
                    liveIdentity = nil
                } else {
                    if liveIdentities == nil {
                        liveIdentities = injectionRecipientIdentities()
                    }
                    liveIdentity = liveIdentities?[scopedEvent.sessionID]
                }
                var projectName = firstNonEmpty(scopedEvent.projectName, liveIdentity?.projectName)
                if projectName.isEmpty {
                    if let cached = projectBySession[scopedEvent.sessionID] {
                        projectName = cached
                    } else {
                        projectName = (try? injectionRecipientProjectName(sessionID: scopedEvent.sessionID)) ?? ""
                        projectBySession[scopedEvent.sessionID] = projectName
                    }
                }
                events.append(
                    InjectionEvent(
                        id: scopedEvent.id,
                        sessionID: scopedEvent.sessionID,
                        timestamp: scopedEvent.timestamp,
                        query: scopedEvent.query,
                        chunkIDs: scopedEvent.chunkIDs,
                        tokenCount: scopedEvent.tokenCount,
                        mode: scopedEvent.mode,
                        sessionName: firstNonEmpty(scopedEvent.sessionName, liveIdentity?.sessionName),
                        agentName: firstNonEmpty(scopedEvent.agentName, liveIdentity?.agentName),
                        projectName: projectName,
                        selectionReason: scopedEvent.selectionReason,
                        chunks: scopedEvent.chunks,
                        claudeConversationID: resumableID
                    )
                )
            }
        }
        return events
    }

    private func injectionRecipientProjectName(sessionID: String) throws -> String {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let sql = """
        SELECT project
        FROM chunks
        WHERE conversation_id = ? AND project IS NOT NULL AND project != ''
        ORDER BY created_at DESC
        LIMIT 1
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }
        bindText(sessionID, to: stmt, index: 1)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return "" }
        return columnText(stmt, 0) ?? ""
    }

    private func injectionRecipientIdentities(now: Date = Date()) -> [String: InjectionRecipientIdentity] {
        if now.timeIntervalSince(injectionRecipientIdentityCacheLoadedAt) < 5 {
            return injectionRecipientIdentityCache
        }
        let identities = InjectionRecipientIdentity.resolveAll()
        injectionRecipientIdentityCache = identities
        injectionRecipientIdentityCacheLoadedAt = now
        return identities
    }

    private func firstNonEmpty(_ values: String?...) -> String {
        values.lazy
            .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
            .first { !$0.isEmpty } ?? ""
    }

    private static func resumableClaudeConversationID(event: InjectionEvent, chunks: [InjectionChunk]) -> String {
        if isUUID(event.claudeConversationID) {
            return event.claudeConversationID
        }
        for chunk in chunks where isUUID(chunk.claudeConversationID) {
            return chunk.claudeConversationID
        }
        for chunk in chunks {
            if let id = extractClaudeConversationID(fromSourceFile: chunk.sourceFile) {
                return id
            }
        }
        return ""
    }

    private static func extractClaudeConversationID(fromSourceFile sourceFile: String) -> String? {
        let parts = sourceFile.split(separator: "/").map(String.init)
        if let last = parts.last {
            let stem = URL(fileURLWithPath: last).deletingPathExtension().lastPathComponent
            if isUUID(stem) {
                return stem
            }
        }
        return parts.reversed().first(where: isUUID)
    }

    private static func isUUID(_ value: String) -> Bool {
        UUID(uuidString: value) != nil
    }

    private static func liveInjectionEventSQLPredicate(eventTable: String) -> String {
        let chunkIDRows = "json_each(\(eventTable).chunk_ids)"
        return """
            (
                NOT EXISTS (
                    SELECT 1
                    FROM \(chunkIDRows) AS chunk_id
                    WHERE TRIM(CAST(chunk_id.value AS TEXT)) != ''
                )
                OR EXISTS (
                    SELECT 1
                    FROM \(chunkIDRows) AS chunk_id
                    JOIN chunks AS feed_chunk
                        ON feed_chunk.id = CAST(chunk_id.value AS TEXT)
                    WHERE TRIM(CAST(chunk_id.value AS TEXT)) != ''
                      AND (
                        COALESCE(LOWER(TRIM(feed_chunk.source)), '') != 'youtube'
                        AND COALESCE(LOWER(TRIM(feed_chunk.source_file)), '') NOT LIKE 'youtube:%'
                        AND COALESCE(LOWER(TRIM(feed_chunk.content_type)), '') NOT IN ('transcript', 'podcast', 'seed')
                        AND NOT EXISTS (
                            SELECT 1
                            FROM json_each(
                                CASE
                                    WHEN json_valid(feed_chunk.tags) THEN feed_chunk.tags
                                    ELSE '[]'
                                END
                            ) AS feed_tag
                            WHERE LOWER(TRIM(CAST(feed_tag.value AS TEXT))) IN (
                                'manual_seed',
                                'seed',
                                'imported',
                                'podcast',
                                'youtube'
                            )
                        )
                      )
                )
                OR NOT EXISTS (
                    SELECT 1
                    FROM \(chunkIDRows) AS chunk_id
                    JOIN chunks AS feed_chunk
                        ON feed_chunk.id = CAST(chunk_id.value AS TEXT)
                    WHERE TRIM(CAST(chunk_id.value AS TEXT)) != ''
                )
            )
        """
    }

    private func injectionFeedScopedEvent(_ event: InjectionEvent, chunks: [InjectionChunk]) -> InjectionEvent? {
        guard !chunks.isEmpty else {
            return event
        }

        // Mixed events are kept, but only the live hook chunks remain visible
        // in the feed; imported seed chunks stay out of counts, previews, and
        // expansion targets.
        let liveChunks = chunks.filter(Self.isLiveInjectionFeedChunk)
        guard !liveChunks.isEmpty else {
            return nil
        }

        let knownChunkIDs = Set(chunks.map(\.id))
        let liveChunkIDs = event.chunkIDs.filter { chunkID in
            liveChunks.contains { $0.id == chunkID } || !knownChunkIDs.contains(chunkID)
        }
        let scopedChunkIDs = liveChunkIDs.isEmpty ? liveChunks.map(\.id) : liveChunkIDs
        return InjectionEvent(
            id: event.id,
            sessionID: event.sessionID,
            timestamp: event.timestamp,
            query: event.query,
            chunkIDs: scopedChunkIDs,
            tokenCount: event.tokenCount,
            mode: event.mode,
            sessionName: event.sessionName,
            agentName: event.agentName,
            projectName: event.projectName,
            selectionReason: event.selectionReason,
            chunks: liveChunks,
            claudeConversationID: event.claudeConversationID
        )
    }

    private static func isLiveInjectionFeedChunk(_ chunk: InjectionChunk) -> Bool {
        let source = chunk.source.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let sourceFile = chunk.sourceFile.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let contentType = chunk.contentType.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let tags = chunk.tags.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }

        if source == "youtube" || sourceFile.hasPrefix("youtube:") {
            return false
        }
        if contentType == "transcript" || contentType == "podcast" || contentType == "seed" {
            return false
        }
        if tags.contains(where: { tag in
            tag == "manual_seed" ||
                tag == "seed" ||
                tag == "imported" ||
                tag == "podcast" ||
                tag == "youtube"
        }) {
            return false
        }
        return true
    }

    private func injectionChunkDetails(ids: [String]) throws -> [InjectionChunk] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }
        let orderedIDs = ids.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        guard !orderedIDs.isEmpty else { return [] }

        let placeholders = Array(repeating: "?", count: orderedIDs.count).joined(separator: ",")
        let sql = """
            SELECT id, content, summary, source, source_file, tags, content_type,
                   CASE
                       WHEN json_valid(metadata) THEN COALESCE(json_extract(metadata, '$.claude_conversation_id'), '')
                       ELSE ''
                   END AS claude_conversation_id,
                   CASE
                       WHEN json_valid(metadata) THEN COALESCE(
                           json_extract(metadata, '$.attributionAgent'),
                           json_extract(metadata, '$.attribution_agent'),
                           json_extract(metadata, '$.agent_name'),
                           ''
                       )
                       ELSE ''
                   END AS storing_agent
            FROM chunks
            WHERE id IN (\(placeholders))
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(stmt) }

        for (offset, id) in orderedIDs.enumerated() {
            bindText(id, to: stmt, index: Int32(offset + 1))
        }

        var detailsByID: [String: InjectionChunk] = [:]
        while sqlite3_step(stmt) == SQLITE_ROW {
            let row: [String: Any] = [
                "id": columnText(stmt, 0) as Any,
                "content": columnText(stmt, 1) as Any,
                "summary": columnText(stmt, 2) as Any,
                "source": columnText(stmt, 3) as Any,
                "source_file": columnText(stmt, 4) as Any,
                "tags": columnText(stmt, 5) as Any,
                "content_type": columnText(stmt, 6) as Any,
                "claude_conversation_id": columnText(stmt, 7) as Any,
                "storing_agent": columnText(stmt, 8) as Any,
            ]
            let detail = InjectionChunk(row: row)
            detailsByID[detail.id] = detail
        }
        return orderedIDs.compactMap { detailsByID[$0] }
    }

    // MARK: - brain_digest: rule-based entity extraction

    private struct DigestEntityMention {
        let surface: String
        let range: NSRange
        let extractor: String
        var normalizedName: String { surface.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ").lowercased() }

        func candidatePayload(chunkID: String, storedContentOffsetUTF16: Int) -> [String: Any] {
            return [
                "surface": surface,
                "normalized_name": normalizedName,
                // NSRegularExpression ranges are UTF-16 code-unit offsets. Keep
                // the unit in each key because Python consumers use code points.
                "start_utf16": range.location + storedContentOffsetUTF16,
                "length_utf16": range.length,
                "span_basis": "stored_chunk_content",
                "extractor": extractor,
                "extractor_version": "brainbar-digest-regex-v2",
                "source": "digest",
                "source_chunk_id": chunkID,
                "status": "pending_review",
            ]
        }
    }

    private struct DigestEntityResolution { let id: String; let canonicalName: String }

    /// Resolve one unambiguous active canonical entity; regex mentions cannot create KG rows.
    private func entityIDForDigestEntity(name: String) throws -> DigestEntityResolution? {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard let db else { throw DBError.notOpen }

        let entityColumns = try tableColumns(name: "kg_entities", on: db)
        let activeClause = entityColumns.contains("status")
            ? "AND COALESCE(e.status, 'active') = 'active'"
            : ""
        let legacyDigestClause = entityColumns.contains("user_verified")
            ? "AND NOT (e.id LIKE 'digest-entity-%' AND e.entity_type = 'concept' AND COALESCE(e.user_verified, 0) = 0)"
            : "AND NOT (e.id LIKE 'digest-entity-%' AND e.entity_type = 'concept')"
        let normalizedName = name.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        let existingSQL = """
            SELECT DISTINCT e.id, e.name
            FROM kg_entities e
            WHERE lower(trim(e.name)) = lower(trim(?))
              \(activeClause)
              \(legacyDigestClause)
            UNION
            SELECT DISTINCT e.id, e.name
            FROM kg_entity_aliases a
            JOIN kg_entities e ON e.id = a.entity_id
            WHERE lower(trim(a.alias)) = lower(trim(?))
              \(activeClause)
              \(legacyDigestClause)
              AND (a.valid_from IS NULL OR julianday(a.valid_from) <= julianday('now'))
              AND (a.valid_to IS NULL OR julianday(a.valid_to) >= julianday('now'))
            ORDER BY 1
        """
        var existingStmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, existingSQL, -1, &existingStmt, nil) == SQLITE_OK else {
            throw DBError.prepare(sqlite3_errcode(db))
        }
        defer { sqlite3_finalize(existingStmt) }
        bindText(normalizedName, to: existingStmt, index: 1)
        bindText(normalizedName, to: existingStmt, index: 2)

        var matches: [DigestEntityResolution] = []
        var stepRC = sqlite3_step(existingStmt)
        while stepRC == SQLITE_ROW {
            if let id = columnText(existingStmt, 0), let canonicalName = columnText(existingStmt, 1) {
                matches.append(DigestEntityResolution(id: id, canonicalName: canonicalName))
                if matches.count > 1 { return nil }
            }
            stepRC = sqlite3_step(existingStmt)
        }
        guard stepRC == SQLITE_DONE else { throw DBError.step(stepRC) }
        return matches.first
    }

    private static func digestEntityMentions(in content: String) throws -> [DigestEntityMention] {
        let nsContent = content as NSString
        var mentions: [DigestEntityMention] = []
        var seenNames = Set<String>()

        let patterns = [
            ("capitalized_multiword", "\\b([A-Z][a-z]+(?:\\s+[A-Z][a-z]+){1,2})\\b"),
            ("pascal_case", "\\b([A-Z][a-z]+[A-Z][a-zA-Z]+)\\b"),
        ]
        for (extractor, pattern) in patterns {
            let regex = try NSRegularExpression(pattern: pattern)
            for match in regex.matches(in: content, range: NSRange(location: 0, length: nsContent.length)) {
                let surface = nsContent.substring(with: match.range)
                let skipPrefixes = ["The", "This", "That", "These", "Those", "Here", "There", "When", "What", "Which", "Where", "How"]
                guard !skipPrefixes.contains(where: { surface.hasPrefix($0 + " ") }) else { continue }
                let mention = DigestEntityMention(surface: surface, range: match.range, extractor: extractor)
                guard seenNames.insert(mention.normalizedName).inserted else { continue }
                mentions.append(mention)
            }
        }

        return mentions.sorted {
            if $0.range.location != $1.range.location { return $0.range.location < $1.range.location }
            if $0.range.length != $1.range.length { return $0.range.length > $1.range.length }
            return $0.surface < $1.surface
        }
    }

    func digest(content: String, project: String? = nil, title: String? = nil) throws -> [String: Any] {
        transactionLock.lock()
        defer { transactionLock.unlock() }
        guard db != nil else { throw DBError.notOpen }
        // Scrub first (#962 review N1): entity mentions, URLs and code refs are
        // all taken from the text that will be stored, so each candidate's
        // start_utf16 really indexes the stored chunk. store() re-scrubs
        // (idempotent) and would find nothing left to record, so the findings
        // ride into its metadata from here.
        let contentScrub = SecretScrubber.scrub(content)
        let titleScrub = title.map { SecretScrubber.scrub($0) }
        // Masked as the one text store() receives, so a label ending the title still counts.
        let (title, content) = PersonalNumberMask.forStorage(title: titleScrub?.text, content: contentScrub.text)
        let digestScrubMetadata = SecretScrubber.mergeScrubMetadata(
            [:],
            providers: Set(contentScrub.providers + (titleScrub?.providers ?? [])),
            quarantineCount: contentScrub.quarantineCount + (titleScrub?.quarantineCount ?? 0)
        )

        // Rule-based entity extraction
        let mentions = try Self.digestEntityMentions(in: content)
        var entities: [String] = []
        var entityCandidates: [[String: Any]] = []
        var urls: [String] = []
        var codeIds: [String] = []
        let nsContent = content as NSString

        // Extract URLs
        let urlPattern = try NSRegularExpression(pattern: "https?://[^\\s,)]+")
        let urlMatches = urlPattern.matches(in: content, range: NSRange(location: 0, length: nsContent.length))
        for match in urlMatches {
            urls.append(nsContent.substring(with: match.range))
        }

        // Extract code identifiers (snake_case, dotted paths)
        let codePattern = try NSRegularExpression(pattern: "\\b([a-z][a-z_]+\\.[a-z_]+)\\b")
        let codeMatches = codePattern.matches(in: content, range: NSRange(location: 0, length: nsContent.length))
        for match in codeMatches {
            codeIds.append(nsContent.substring(with: match.range))
        }

        // Deduplicate non-entity extraction products.
        urls = Array(Set(urls))
        codeIds = Array(Set(codeIds))
        let titledContent: String = {
            if let title, !title.isEmpty { return "\(title)\n\n\(content)" }
            return content
        }()
        let storedContentOffsetUTF16 = (titledContent as NSString).length - nsContent.length
        let digestChunkID = Self.makeChunkID()

        do {
            var resolutionsByID: [String: DigestEntityResolution] = [:]
            var orderedEntityIDs: [String] = []
            for mention in mentions {
                if let resolution = try entityIDForDigestEntity(name: mention.surface) {
                    if resolutionsByID[resolution.id] == nil {
                        resolutionsByID[resolution.id] = resolution
                        orderedEntityIDs.append(resolution.id)
                    }
                } else {
                    entityCandidates.append(mention.candidatePayload(chunkID: digestChunkID, storedContentOffsetUTF16: storedContentOffsetUTF16))
                }
            }
            entities = orderedEntityIDs.compactMap { resolutionsByID[$0]?.canonicalName }
            let digestSummary = "Digest: \(entities.count) entities, \(entityCandidates.count) entity candidates, \(urls.count) URLs, \(codeIds.count) code refs"
            var candidateMetadata = digestScrubMetadata
            if !entityCandidates.isEmpty {
                candidateMetadata["digest_entity_candidates"] = entityCandidates
            }
            let stored = try store(
                content: titledContent,
                tags: ["digest"] + entities.prefix(5).map { $0 },
                importance: 5,
                source: "digest",
                project: project,
                chunkID: digestChunkID,
                verifyContentIntegrity: true,
                metadata: candidateMetadata,
                // Not the tags: stored entity names came in after the text was masked.
                numbersMasked: [.content, .metadata]
            )
            guard let integrity = stored.contentIntegrity else {
                throw DBError.contentIntegrityCheckFailed("verification receipt was not produced")
            }

            // Persist extracted entities to the knowledge graph so they are
            // immediately resolvable via brain_entity (lookupEntity), and link
            // each to the digested chunk so brain_entity surfaces its memories.
            var entitiesPersisted = 0
            for entityID in orderedEntityIDs {
                do {
                    try linkEntityChunk(entityId: entityID, chunkId: stored.chunkID, relevance: 1.0)
                    entitiesPersisted += 1
                } catch {
                    // Best-effort: a single failed entity write must not fail the digest.
                }
            }

            return [
                "mode": "digest",
                "entities": entities,
                "entity_candidates": entityCandidates,
                "entities_created": entitiesPersisted,
                "urls": urls,
                "code_identifiers": codeIds,
                "chunks_created": 1,
                "relations_created": 0,
                "chunk_id": stored.chunkID,
                "content_integrity": "verified",
                "expected_characters": integrity.expectedCharacters,
                "stored_characters": integrity.storedCharacters,
                "expected_bytes": integrity.expectedBytes,
                "stored_bytes": integrity.storedBytes,
                "summary": digestSummary
            ]
        } catch {
            return [
                "mode": "digest",
                "entities": entities,
                "entity_candidates": entityCandidates,
                "entities_created": 0,
                "urls": urls,
                "code_identifiers": codeIds,
                "chunks_created": 0,
                "relations_created": 0,
                "error": "Storage failed: \(error.localizedDescription)",
                "summary": "Digest: \(entities.count) entities, \(entityCandidates.count) entity candidates, \(urls.count) URLs, \(codeIds.count) code refs (storage failed)"
            ]
        }
    }

    private static let sqliteDateFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return formatter
    }()

    enum DBError: LocalizedError {
        case notOpen
        case storeChanged
        case open(String, Int32)
        case prepare(Int32)
        case step(Int32)
        case exec(Int32, String)
        case noResult
        case invalidPragma(String)
        case invalidMetadata(String)
        case invalidReplacement(String)
        case contentIntegrityCheckFailed(String)
        case contentIntegrityMismatch(StoredContentIntegrity)

        /// The SQLite result code of a failed statement.
        var sqliteCode: Int32? {
            switch self {
            case .prepare(let code), .step(let code), .exec(let code, _): return code
            default: return nil
            }
        }

        var errorDescription: String? {
            switch self {
            case .storeChanged: return BrainDatabase.storeChangedMessage
            case .notOpen: return "Database not open"
            case .open(let path, let rc): return "SQLite open failed at \(path): \(rc)"
            case .prepare(let rc): return "SQLite prepare failed: \(rc)"
            case .step(let rc): return "SQLite step failed: \(rc)"
            case .exec(let rc, let message): return "SQLite exec failed: \(rc) (\(message))"
            case .noResult: return "No result"
            case .invalidPragma(let name): return "PRAGMA '\(name)' not in allowlist"
            case .invalidMetadata(let reason): return "Invalid chunk metadata: \(reason)"
            case .invalidReplacement(let reason): return reason
            case .contentIntegrityCheckFailed(let reason):
                return "Stored content integrity check failed: \(reason)"
            case .contentIntegrityMismatch(let integrity):
                return "Stored content integrity mismatch (characters \(integrity.storedCharacters)/\(integrity.expectedCharacters), bytes \(integrity.storedBytes)/\(integrity.expectedBytes))"
            }
        }
    }

    deinit {
        close()
    }
}

extension BrainDatabase {
    /// Only the menu owns this connection. data_version cannot see commits made on the
    /// same handle, and values from different handles are never comparable.
    final class MenuStatsReader: @unchecked Sendable {
        private let lock = NSLock()
        private let path: String
        private let configuration: OpenConfiguration
        private let minutes: Int
        private let buckets: Int
        private var connection: BrainDatabase?
        private var snapshot: MenuSnapshot?
        private var previousTime: Date?

        init(path: String, openConfiguration: OpenConfiguration, activityWindowMinutes: Int, bucketCount: Int) {
            self.path = path
            configuration = OpenConfiguration(busyTimeoutMillis: openConfiguration.busyTimeoutMillis,
                                              readOnly: true, runMigrations: false)
            minutes = activityWindowMinutes
            buckets = bucketCount
        }

        func refresh(now: Date? = nil) throws -> DashboardStats {
            lock.lock()
            defer { lock.unlock() }
            do {
                guard let observed = FileIdentity(path: path) else { throw DBError.notOpen }
                if connection?.openedFileIdentity != observed {
                    snapshot = nil
                    connection = BrainDatabase(path: path, openConfiguration: configuration)
                }
                guard let connection else { throw DBError.notOpen }
                guard connection.isOpen else { throw connection.lastOpenError ?? DBError.notOpen }
                // An open may have retried onto a replacement since the cache check.
                guard let identity = connection.currentFileIdentity else { throw DBError.storeChanged }
                let result = try connection.dashboardStats(activityWindowMinutes: minutes, bucketCount: buckets,
                                                           includeSignalCoverage: false, at: now, reader: self)
                guard FileIdentity(path: path) == identity else { throw DBError.storeChanged }
                return result
            } catch {
                snapshot = nil
                connection = nil
                throw error
            }
        }

        // Called inside dashboardStats' read transaction. Sample the version before
        // reading notes so a later commit can never validate an earlier snapshot.
        fileprivate func counts(in database: BrainDatabase, now: Date) throws -> MenuCounts {
            let version = try database.dataVersion()
            let current: MenuSnapshot
            if let snapshot, snapshot.version == version, let previousTime, now >= previousTime,
               now.timeIntervalSince(snapshot.readAt) < 60 {
                current = snapshot
            } else {
                current = try database.readMenuSnapshot(now: now, minutes: minutes, version: version)
                snapshot = current
            }
            previousTime = now
            return current.counts(now: now, minutes: minutes, buckets: buckets)
        }

#if DEBUG
        func withHandleForTesting<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
            lock.lock()
            defer { lock.unlock() }
            guard let connection else { throw DBError.notOpen }
            return try connection.withSQLiteHandle(body)
        }
#endif
    }

    fileprivate struct MenuCounts {
        let total: Int
        let lastWrite: Date?
        let activity: [Int]
        let agents: [Int]
        let fiveMinutes: Int
        let stores: BrainStoreWriteCount
    }

    private struct MenuSnapshot {
        let version: Int
        let readAt: Date
        let total: Int
        let lastWrite: Date?
        let events: [(epoch: Int64, agent: Bool)]
        let stores: [Double]?

        func counts(now: Date, minutes: Int, buckets: Int) -> MenuCounts {
            let duration = Double(minutes * 60)
            let start = now.addingTimeInterval(-duration)
            let width = max(1, duration / Double(buckets))
            let cutoff = Int64(now.addingTimeInterval(-300).timeIntervalSince1970)
            var activity = Array(repeating: 0, count: buckets)
            var agents = activity
            var fiveMinutes = 0
            for event in events {
                // The five-minute counter intentionally includes future writes.
                if event.epoch >= cutoff { fiveMinutes += 1 }
                let offset = Date(timeIntervalSince1970: Double(event.epoch)).timeIntervalSince(start)
                guard duration > 0, offset >= 0, offset <= duration else { continue }
                let index = min(Int(offset / width), buckets - 1)
                activity[index] += 1
                if event.agent { agents[index] += 1 }
            }
            let from = now.addingTimeInterval(-86_400).timeIntervalSince1970
            let through = now.timeIntervalSince1970
            let writes = stores.map { times in
                times.reduce(0) { $0 + ($1 >= from && $1 <= through ? 1 : 0) }
            }
            return MenuCounts(total: total, lastWrite: lastWrite, activity: activity, agents: agents,
                              fiveMinutes: fiveMinutes,
                              stores: writes.map(BrainStoreWriteCount.measured) ?? .unknown("chunks.metadata column missing"))
        }
    }

    private func readMenuSnapshot(now: Date, minutes: Int, version: Int) throws -> MenuSnapshot {
        let total = try scalarInt("SELECT COUNT(*) FROM chunks")
        let day = Double(Self.brainStoreWriteWindowHours * 3_600)
        let since = now.addingTimeInterval(-max(day, Double(minutes * 60)))
        let lower = since.addingTimeInterval(-Self.dashboardTimestampIndexLookbackPaddingSeconds)
        let epoch = Self.normalizedUnixEpochSQL(for: "created_at", subsecond: true)
        var times = [Int64: Double]()
        var latest: Double?
        try withStatement("SELECT rowid, \(epoch) FROM chunks WHERE created_at IS NOT NULL AND created_at >= ?") { stmt in
            bindText(Self.dashboardTimestampIndexCutoffFormatter.string(from: lower), to: stmt, index: 1)
            var rc = sqlite3_step(stmt)
            while rc == SQLITE_ROW {
                if sqlite3_column_type(stmt, 1) != SQLITE_NULL {
                    let time = sqlite3_column_double(stmt, 1)
                    latest = max(latest ?? time, time)
                    if time >= since.timeIntervalSince1970 { times[sqlite3_column_int64(stmt, 0)] = time }
                }
                rc = sqlite3_step(stmt)
            }
            guard rc == SQLITE_DONE else { throw DBError.step(rc) }
        }
        // An older timestamp outside the padded scan cannot beat one in the last day.
        // For quiet stores keep both the 30-day lookup and its all-history fallback.
        let lastWrite: Date?
        if let latest, latest >= now.timeIntervalSince1970 - day {
            lastWrite = Date(timeIntervalSince1970: floor(latest))
        } else {
            lastWrite = try dashboardLastWriteAt(now: now)
        }

        let hasMetadata = try columnNames(of: "chunks").contains("metadata")
        var stores: [Double]? = hasMetadata ? [] : nil
        var agents = Set<Int64>()
        if let low = times.keys.min(), let high = times.keys.max() {
            try readMenuSources(low: low, high: high, times: times, agents: &agents, stores: &stores)
        }
        let cutoff = Int64(now.addingTimeInterval(-Double(max(300, minutes * 60))).timeIntervalSince1970)
        var events: [(Int64, Bool)] = []
        for (id, time) in times {
            let seconds = Int64(floor(time))
            if seconds >= cutoff { events.append((seconds, agents.contains(id))) }
        }
        return MenuSnapshot(version: version, readAt: now, total: total, lastWrite: lastWrite,
                            events: events, stores: stores)
    }

    private func readMenuSources(low: Int64, high: Int64, times: [Int64: Double],
                                 agents: inout Set<Int64>, stores: inout [Double]?) throws {
        // Step between distinct spellings in the source index. Apply the existing
        // normalization to those names, then seek by exact spelling and rowid.
        let indexed = try scalarInt("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_chunks_source'")
        let sql = indexed == 1 ? """
            WITH RECURSIVE names(source) AS (
                SELECT MIN(source) FROM chunks WHERE source IS NOT NULL
                UNION ALL
                SELECT (SELECT MIN(source) FROM chunks WHERE source > names.source)
                FROM names WHERE source IS NOT NULL
            )
            SELECT rowid, LOWER(TRIM(source)) = 'mcp' FROM chunks INDEXED BY idx_chunks_source
            WHERE source IN (SELECT source FROM names WHERE \(Self.agentWriteSourceWhereClause))
              AND rowid BETWEEN ? AND ?
            """ : """
            SELECT rowid, LOWER(TRIM(source)) = 'mcp' FROM chunks
            WHERE \(Self.agentWriteSourceWhereClause) AND rowid BETWEEN ? AND ?
            """
        var candidates = [Int64]()
        try withStatement(sql) { stmt in
            sqlite3_bind_int64(stmt, 1, low)
            sqlite3_bind_int64(stmt, 2, high)
            var rc = sqlite3_step(stmt)
            while rc == SQLITE_ROW {
                let id = sqlite3_column_int64(stmt, 0)
                if times[id] != nil {
                    agents.insert(id)
                    if sqlite3_column_int(stmt, 1) != 0 { candidates.append(id) }
                }
                rc = sqlite3_step(stmt)
            }
            guard rc == SQLITE_DONE else { throw DBError.step(rc) }
        }
        guard stores != nil, !candidates.isEmpty else { return }
        // Only MCP candidates need a table lookup for the benchmark marker.
        try withStatement("SELECT \(Self.brainStoreWriteWhereClause) FROM chunks WHERE rowid = ?") { stmt in
            for id in candidates {
                sqlite3_bind_int64(stmt, 1, id)
                let rc = sqlite3_step(stmt)
                guard rc == SQLITE_ROW else { throw DBError.step(rc) }
                if sqlite3_column_int(stmt, 0) != 0, let time = times[id] { stores?.append(time) }
                sqlite3_reset(stmt)
            }
        }
    }
}
