import BrainBarLifecycle
import Combine
import CoreFoundation
import Darwin
import Foundation

protocol WatcherProcessProbing: Sendable {
    func sample() -> WatcherProcessProbeResult
}

struct StaticWatcherProcessProbe: WatcherProcessProbing {
    let result: WatcherProcessProbeResult

    func sample() -> WatcherProcessProbeResult { result }
}

private final class LaunchctlOutputBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()

    deinit {}

    func replace(with data: Data) {
        lock.lock()
        self.data = data
        lock.unlock()
    }

    func text(appending statusMessage: String? = nil) -> String {
        lock.lock()
        let captured = String(data: data, encoding: .utf8) ?? ""
        lock.unlock()
        guard let statusMessage, !statusMessage.isEmpty else { return captured }
        return captured.isEmpty ? statusMessage : "\(captured)\n\(statusMessage)"
    }
}

struct LaunchctlWatcherProcessProbe: WatcherProcessProbing {
    struct CommandResult: Sendable, Equatable {
        let terminationStatus: Int32
        let output: String
        var updateBlock: BrainBarKegLaunch.Blocked?
    }

    typealias CommandRunner = @Sendable ([String]) -> CommandResult

    private let label: String
    private let commandRunner: CommandRunner
    private let uidProvider: @Sendable () -> uid_t
    private let ownership: @Sendable () -> BrainBarJobOwnership

    init(
        label: String = "com.brainlayer.watch",
        commandRunner: @escaping CommandRunner = { LaunchctlWatcherProcessProbe.run($0, timeout: $0.first == BrainBarSupervisorRuntime.cli ? 5 : 1) },
        uidProvider: @escaping @Sendable () -> uid_t = getuid,
        ownership: @escaping @Sendable () -> BrainBarJobOwnership = { .read() }
    ) {
        self.ownership = ownership
        self.label = label
        self.commandRunner = commandRunner
        self.uidProvider = uidProvider
    }

    func sample() -> WatcherProcessProbeResult {
        switch ownership() {
        case let .unknown(reason): return .ownerUnknown(reason)
        case .supervisor:
            let component = label == "com.brainlayer.hotlane-brainbar" ? "hotlane"
                : label.replacingOccurrences(of: "com.brainlayer.", with: "")
            let result = commandRunner([BrainBarSupervisorRuntime.cli, "jobs", "component", component, "status"])
            if let blocked = result.updateBlock { return .ownerUnknown(blocked.localizedDescription) }
            guard result.terminationStatus == 0, let runtime = try? BrainBarSupervisorRuntime.decode(result.output)
            else { return .ownerUnknown("Supervisor \(component) status is unavailable") }
            if runtime.paused || !runtime.configured { return .absent }
            if let pid = runtime.pid { return .running(pid: pid) }
            return .absent
        case .legacy: break
        }
        let target = "gui/\(uidProvider())/\(label)"
        let result = commandRunner(["/bin/launchctl", "print", target])
        if result.terminationStatus == 0 {
            if let pid = Self.parsePID(result.output) {
                return .running(pid: pid)
            }
            return .absent
        }

        let output = result.output.trimmingCharacters(in: .whitespacesAndNewlines)
        if result.terminationStatus == 113 || output.localizedCaseInsensitiveContains("could not find service") {
            return .absent
        }
        return .failure(output.isEmpty ? "launchctl exited \(result.terminationStatus)" : output)
    }

    private static func parsePID(_ output: String) -> pid_t? {
        for line in output.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.lowercased().hasPrefix("pid") else { continue }
            let tokens = trimmed.components(separatedBy: CharacterSet.decimalDigits.inverted)
                .filter { !$0.isEmpty }
            for token in tokens {
                guard let value = Int32(token), value > 0 else { continue }
                return pid_t(value)
            }
        }
        return nil
    }

    static func run(
        _ command: [String], timeout: TimeInterval = 1.0, updateRoot: String = BrainBarKegLaunch.root,
        supervisorCLI: String = BrainBarSupervisorRuntime.cli, supervisorSocket: SupervisorStatusSocket = .live
    ) -> CommandResult {
        guard let executable = command.first else {
            return CommandResult(terminationStatus: 1, output: "missing launchctl executable")
        }
        // An update in progress is reported by the launch below.
        if executable == supervisorCLI, (try? BrainBarKegLaunch.whileIdle(root: updateRoot) {}) != nil {
            if let answer = supervisorSocket.answer(to: Array(command.dropFirst())) {
                return CommandResult(terminationStatus: 0, output: answer)
            }
            if Task.isCancelled { return CommandResult(terminationStatus: 124, output: "launchctl probe cancelled") }
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = Array(command.dropFirst())
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        do {
            let launch = { try process.run() }
            if executable == supervisorCLI {
                try BrainBarKegLaunch.whileIdle(root: updateRoot, launch)
            } else {
                try launch()
            }
        } catch let blocked as BrainBarKegLaunch.Blocked {
            return CommandResult(terminationStatus: 75, output: "", updateBlock: blocked)
        } catch {
            return CommandResult(terminationStatus: 1, output: String(describing: error))
        }
        try? pipe.fileHandleForWriting.close()

        let outputBuffer = LaunchctlOutputBuffer()
        let outputDrain = DispatchGroup()
        outputDrain.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            outputBuffer.replace(with: pipe.fileHandleForReading.readDataToEndOfFile())
            outputDrain.leave()
        }

        let deadline = Date().addingTimeInterval(max(0.01, timeout))
        while process.isRunning, Date() < deadline, !Task.isCancelled {
            Thread.sleep(forTimeInterval: 0.01)
        }

        if process.isRunning {
            process.terminate()
            let terminationDeadline = Date().addingTimeInterval(0.1)
            while process.isRunning, Date() < terminationDeadline {
                Thread.sleep(forTimeInterval: 0.01)
            }
            if process.isRunning {
                Darwin.kill(process.processIdentifier, SIGKILL)
            }
            process.waitUntilExit()
            outputDrain.wait()
            return CommandResult(
                terminationStatus: 124,
                output: outputBuffer.text(
                    appending: Task.isCancelled ? "launchctl probe cancelled" : "launchctl timed out"
                )
            )
        }

        process.waitUntilExit()
        outputDrain.wait()
        return CommandResult(
            terminationStatus: process.terminationStatus,
            output: outputBuffer.text()
        )
    }
}

@MainActor
final class StatsCollector: ObservableObject {
    typealias DashboardStatsProvider = @Sendable () throws -> DashboardStats
    /// `includeTextCounts`: also count the two text indexes, which reads every note.
    typealias SignalCoverageProvider = @Sendable (_ includeTextCounts: Bool) throws -> BrainDatabase.SignalCoverageSnapshot
    typealias WindowedBucketsProvider = @Sendable (
        _ windowMinutes: Int,
        _ bucketCount: Int
    ) throws -> BrainDatabase.PipelineWindowBuckets

    static let defaultActivityWindowMinutes = 60
    static let defaultBucketCount = 12
    static let snapshotFreshnessThreshold: TimeInterval = 60
    static let defaultSignalCoverageStartDelay: TimeInterval = 2
    static let defaultSignalCoverageRefreshInterval: TimeInterval = 300

    @Published private(set) var stats: DashboardStats
    @Published private(set) var daemon: DaemonHealthSnapshot?
    /// Why `daemon` is nil: a confirmed outage or an unmeasured state (#972, #976).
    @Published private(set) var daemonUnavailability: DaemonUnavailability?
    /// Last brain-bus frame from the daemon over its socket; drives "Last seen".
    @Published private(set) var lastDaemonAnswerAt: Date?
    @Published private(set) var agentActivity: AgentActivitySnapshot
    #if BRAINBAR_UI
    private(set) var t3AgentSnapshot: T3AgentSnapshot?
    var t3AgentSource: (any T3AgentSource)?
    private var lastT3AgentSampleAt: ContinuousClock.Instant?
    #endif
    @Published private(set) var state: PipelineState
    @Published private(set) var isRefreshing = false
    @Published private(set) var isManualRefreshInProgress = false
    @Published private(set) var hasPendingStatsRefresh = false
    @Published private(set) var lastDataFetchedAt: Date?
    @Published private(set) var lastFetchError: String?
    @Published private(set) var snapshotFreshnessState: SnapshotFreshnessState
    @Published private(set) var heartbeat: DashboardHeartbeat
    @Published private(set) var isSignalCoverageRefreshing = false
    @Published private(set) var lastSignalCoverageError: String?
    @Published private(set) var lastSignalCoverageMeasuredAt: Date?
    @Published private(set) var lastTextCoverageMeasuredAt: Date?
    private var textCoverageStore: BrainDatabase.FileIdentity?

    private struct BacklogMeasurement: Codable {
        let count: Int
        let checkedAt: Date
    }

    private var savedBacklog: BacklogMeasurement?
    private var backlogStateURL: URL {
        URL(fileURLWithPath: dbPath).deletingLastPathComponent().appendingPathComponent("vector-backlog-state.json")
    }

    var vectorCheckForPresentation: BrainBarVectorCheck {
        let current = vectorCheck
        guard current.count == nil, let savedBacklog else { return current }
        return .init(count: savedBacklog.count, checkedAt: savedBacklog.checkedAt, error: current.error ?? "previous measurement")
    }

    var vectorCheck: BrainBarVectorCheck {
        .init(count: stats.signalCoverageIsAvailable ? stats.vectorBacklogCount : nil,
              checkedAt: lastSignalCoverageMeasuredAt, error: lastSignalCoverageError)
    }
    /// REAL windowed buckets for the shared Live/3h/24h selector. `nil` means
    /// "no wider window selected yet" — the views fall back to the live `stats`
    /// buckets (the resting 1h view). When the selector picks 3h/24h, the view
    /// requests a windowed fetch; this publishes the actual DB data for that
    /// window so the charts re-render with genuine history, not a relabel.
    @Published private(set) var windowedBuckets: BrainDatabase.PipelineWindowBuckets?
    @Published private(set) var windowedBucketsWindowMinutes: Int?
    @Published private(set) var windowedBucketsError: String?
    @Published private(set) var isWindowedBucketsLoading = false
    private var windowedBucketsTask: Task<Void, Never>?
    private var windowedBucketsGeneration = 0
    private var selectedWindowMinutes: Int?

    private let dbPath: String
    var databasePathForObservability: String { dbPath }
    private let databaseOpenConfiguration: BrainDatabase.OpenConfiguration
    private let daemonMonitor: DaemonHealthMonitor
    private let watcherProcessProbe: any WatcherProcessProbing
    private let dashboardStatsProvider: DashboardStatsProvider
    private let signalCoverageProvider: @Sendable (Bool) throws -> SignalCoverageCounter.Measurement
    private let signalCoverageStartDelay: TimeInterval
    private let signalCoverageRefreshInterval: TimeInterval
    private let windowedBucketsProvider: WindowedBucketsProvider
    private let agentActivityMonitor: AgentActivityMonitor
    private let agentActivitySampleInterval: TimeInterval
    private let statsRefreshCoalesceInterval: TimeInterval
    private let liveStatsRefreshDelay: TimeInterval
    private let autoRefreshInterval: TimeInterval
    private let freshnessTickerInterval: TimeInterval
    private let nowProvider: () -> Date
    private let brainBusEvents: BrainBusEventSource?
    private let observeDatabaseChanges: Bool
    private var brainBusTask: Task<Void, Never>?
    private var autoRefreshTask: Task<Void, Never>?
    private var freshnessTicker: Task<Void, Never>?
    private var pendingStatsRefreshTask: Task<Void, Never>?
    private var pendingStatsRefreshFireAt: Date?
    private var pendingStatsRefreshBypassesCoalescing = false
    private var dashboardRefreshTask: Task<Void, Never>?
    private var dashboardRefreshGeneration = 0
    private var signalCoverageTask: Task<Void, Never>?
    private var signalCoverageGeneration = 0
    private var lastSignalCoverageAttemptedAt: Date?
    private var lastSignalCoverageIncludedText = false
    private var showsTextCoverage = false
    /// Whether the menu may need the exact-words count (F07); set by the app, asked before every count.
    var menuNeedsTextCoverage: @MainActor () -> Bool = { false }
    private var needsTextCoverage: Bool { showsTextCoverage || menuNeedsTextCoverage() }
    private var watcherProcessRefreshTask: Task<Void, Never>?
    private var watcherProcessRefreshGeneration = 0
    private var daemonSampleTask: Task<Void, Never>?
    private var daemonSampleGeneration = 0
    private var daemonSamplePending = false
    private var isRunning = false
    private var isStopped = false
    private var lastAgentActivitySampleAt: Date?
    private var agentActivityTask: Task<Void, Never>?
    private var agentActivityGeneration = 0
    private var lastNonForcedStatsRefreshAt: Date?
    private var pendingStoreQueueDepthSamples: [(date: Date, depth: Int)] = []
    private var lastHeartbeatLogKey: String?
    private var lastHeartbeatLogAt: Date?

    init(
        dbPath: String,
        daemonMonitor: DaemonHealthMonitor,
        agentActivityMonitor: AgentActivityMonitor,
        watcherProcessProbe: any WatcherProcessProbing = StaticWatcherProcessProbe(
            result: .failure("watcher process probe not configured")
        ),
        agentActivitySampleInterval: TimeInterval = 5,
        statsRefreshCoalesceInterval: TimeInterval = 5,
        liveStatsRefreshDelay: TimeInterval = 0.2,
        autoRefreshInterval: TimeInterval = 30,
        freshnessTickerInterval: TimeInterval = 1,
        nowProvider: @escaping () -> Date = Date.init,
        brainBusEvents: BrainBusEventSource? = nil,
        observeDatabaseChanges: Bool = true,
        dashboardStatsProvider: DashboardStatsProvider? = nil,
        signalCoverageProvider: SignalCoverageProvider? = nil,
        signalCoverageStartDelay: TimeInterval = 2,
        signalCoverageRefreshInterval: TimeInterval = 300,
        windowedBucketsProvider: WindowedBucketsProvider? = nil,
        databaseOpenConfiguration: BrainDatabase.OpenConfiguration = BrainDatabase.OpenConfiguration()
    ) {
        self.dbPath = dbPath
        let stateURL = URL(fileURLWithPath: dbPath).deletingLastPathComponent().appendingPathComponent("vector-backlog-state.json")
        if let data = try? Data(contentsOf: stateURL),
           let measurement = try? JSONDecoder().decode(BacklogMeasurement.self, from: data), measurement.count >= Int.zero {
            self.savedBacklog = measurement
        }
        self.observeDatabaseChanges = observeDatabaseChanges
        self.databaseOpenConfiguration = databaseOpenConfiguration
        self.daemonMonitor = daemonMonitor
        self.watcherProcessProbe = watcherProcessProbe
        let defaultActivityWindowMinutes = Self.defaultActivityWindowMinutes
        let defaultBucketCount = Self.defaultBucketCount
        let menuReader = BrainDatabase.MenuStatsReader(
            path: dbPath, openConfiguration: databaseOpenConfiguration,
            activityWindowMinutes: defaultActivityWindowMinutes, bucketCount: defaultBucketCount
        )
        self.dashboardStatsProvider = dashboardStatsProvider ?? { try menuReader.refresh() }
        let coverageCounter = SignalCoverageCounter(path: dbPath, openConfiguration: databaseOpenConfiguration)
        self.signalCoverageProvider = { includeTextCounts in
            if let signalCoverageProvider {
                let store = BrainDatabase.FileIdentity(path: dbPath)
                return .init(counts: try signalCoverageProvider(includeTextCounts), store: store)
            }
            return try coverageCounter.measurement(includeTextCounts: includeTextCounts)
        }
        self.signalCoverageStartDelay = max(0, signalCoverageStartDelay)
        self.signalCoverageRefreshInterval = max(1, signalCoverageRefreshInterval)
        self.windowedBucketsProvider = windowedBucketsProvider ?? { windowMinutes, bucketCount in
            let backgroundDatabase = BrainDatabase(path: dbPath, openConfiguration: databaseOpenConfiguration)
            defer { backgroundDatabase.close() }
            backgroundDatabase.reopenIfNeeded()
            return try backgroundDatabase.pipelineWindowBuckets(
                activityWindowMinutes: windowMinutes,
                bucketCount: bucketCount
            )
        }
        self.agentActivityMonitor = agentActivityMonitor
        self.agentActivitySampleInterval = agentActivitySampleInterval
        self.statsRefreshCoalesceInterval = statsRefreshCoalesceInterval
        self.liveStatsRefreshDelay = liveStatsRefreshDelay
        self.autoRefreshInterval = autoRefreshInterval
        self.freshnessTickerInterval = freshnessTickerInterval
        self.nowProvider = nowProvider
        self.brainBusEvents = brainBusEvents
        self.stats = DashboardStats(
            chunkCount: 0,
            enrichedChunkCount: 0,
            pendingEnrichmentCount: 0,
            enrichmentPercent: 0,
            enrichmentRatePerMinute: 0,
            databaseSizeBytes: 0,
            recentActivityBuckets: Array(repeating: 0, count: Self.defaultBucketCount),
            recentEnrichmentBuckets: Array(repeating: 0, count: Self.defaultBucketCount),
            activityWindowMinutes: Self.defaultActivityWindowMinutes,
            bucketCount: Self.defaultBucketCount,
            signalEligibleChunkCount: 0,
            signalCoverageIsAvailable: false
        )
        self.agentActivity = .unavailable("not sampled yet")
        self.state = .degraded
        self.lastFetchError = nil
        self.snapshotFreshnessState = .loading
        self.heartbeat = .empty
    }

    var isHeartbeatAheadOfStats: Bool {
        guard hasPendingStatsRefresh, let heartbeatUpdatedAt = heartbeat.updatedAt else { return false }
        guard let lastDataFetchedAt else { return true }
        return heartbeatUpdatedAt > lastDataFetchedAt
    }

    func start() {
        guard !isRunning else { return }
        resetRefreshTimingState()
        isStopped = false
        isRunning = true
        if observeDatabaseChanges { installDarwinObserver() }
        requestRefresh(force: true)
        startAutoRefreshLoop()
        startFreshnessTicker()
        if let brainBusEvents {
            let eventStream = brainBusEvents.events()
            brainBusTask = Task { [weak self] in
                for await event in eventStream {
                    guard !Task.isCancelled else { break }
                    await MainActor.run {
                        self?.handleBrainBusEvent(event)
                    }
                }
            }
        }
    }

    func stop() {
        brainBusTask?.cancel()
        brainBusTask = nil
        autoRefreshTask?.cancel()
        autoRefreshTask = nil
        freshnessTicker?.cancel()
        freshnessTicker = nil
        dashboardRefreshTask?.cancel()
        dashboardRefreshTask = nil
        cancelSignalCoverage()
        watcherProcessRefreshTask?.cancel()
        watcherProcessRefreshTask = nil
        watcherProcessRefreshGeneration += 1
        daemonSampleTask?.cancel()
        daemonSampleTask = nil
        daemonSampleGeneration += 1
        daemonSamplePending = false
        agentActivityTask?.cancel()
        agentActivityTask = nil
        agentActivityGeneration += 1
        windowedBucketsTask?.cancel()
        windowedBucketsTask = nil
        windowedBucketsGeneration += 1
        isWindowedBucketsLoading = false
        pendingStatsRefreshTask?.cancel()
        pendingStatsRefreshTask = nil
        pendingStatsRefreshFireAt = nil
        pendingStatsRefreshBypassesCoalescing = false
        hasPendingStatsRefresh = pendingStatsRefreshTask != nil
        isRefreshing = false
        isManualRefreshInProgress = false
        if isRunning && observeDatabaseChanges {
            removeDarwinObserver()
        }
        isRunning = false
        isStopped = true
        resetRefreshTimingState()
    }

    func refresh(force: Bool = false) {
        requestRefresh(force: force, trigger: .auto)
    }

    func manualRefresh() {
        NSLog("[BrainBar] manual refresh requested at %@", ISO8601DateFormatter().string(from: nowProvider()))
        pendingStatsRefreshTask?.cancel()
        pendingStatsRefreshTask = nil
        pendingStatsRefreshFireAt = nil
        pendingStatsRefreshBypassesCoalescing = false
        hasPendingStatsRefresh = false
        requestRefresh(force: true, trigger: .manual)
    }

    /// Fetch REAL windowed buckets for the shared Live/3h/24h selector.
    ///
    /// The `.live` (1h) lens reads straight off the resting `stats` buckets, so
    /// it clears any wider-window fetch and returns immediately. The 3h/24h
    /// lenses trigger a genuine off-main DB re-fetch over the requested window
    /// (180 / 1440 minutes) and publish `windowedBuckets` so the charts re-render
    /// with actual history — fixing the prior bug where wider lenses only
    /// relabeled the live buckets.
    /// The new design's waveforms: any window and bucket count, read off the main thread. It publishes nothing, so the
    /// classic charts' `windowedBuckets` never change because the new design asked.
    nonisolated func fetchBuckets(windowMinutes: Int, bucketCount: Int,
                                  provider: @escaping WindowedBucketsProvider) async -> BrainDatabase.PipelineWindowBuckets? {
        await Task.detached(priority: .utility) { try? provider(windowMinutes, bucketCount) }.value
    }

    /// The provider the classic charts use, for `fetchBuckets`.
    var bucketsProvider: WindowedBucketsProvider { windowedBucketsProvider }

    func selectTimeframe(windowMinutes: Int, isLive: Bool) {
        windowedBucketsTask?.cancel()
        windowedBucketsTask = nil
        windowedBucketsGeneration += 1
        let generation = windowedBucketsGeneration

        if isLive {
            selectedWindowMinutes = nil
            windowedBuckets = nil
            windowedBucketsWindowMinutes = nil
            windowedBucketsError = nil
            isWindowedBucketsLoading = false
            return
        }

        let bucketCount = Self.defaultBucketCount
        let provider = windowedBucketsProvider
        selectedWindowMinutes = windowMinutes
        windowedBucketsError = nil
        isWindowedBucketsLoading = true

        windowedBucketsTask = Task.detached(priority: .userInitiated) { [weak self] in
            let result: Result<BrainDatabase.PipelineWindowBuckets, Error> = Result {
                try provider(windowMinutes, bucketCount)
            }

            await self?.finishWindowedBucketsFetch(
                result: result,
                windowMinutes: windowMinutes,
                generation: generation
            )
        }
    }

    func requestRefresh(
        force: Bool = false,
        trigger: DashboardRefreshTrigger = .auto,
        bypassCoalescing: Bool = false
    ) {
        requestDaemonSample()
        let snapshotTime = nowProvider()
        refreshAgentActivity(force: force, now: snapshotTime)

        if !force, !bypassCoalescing, let coalescedDelay = coalescedStatsRefreshDelay(now: snapshotTime) {
            state = PipelineState.derive(daemon: daemon, stats: stats)
            requestWatcherProcessRefresh()
            schedulePendingStatsRefresh(after: coalescedDelay)
            return
        }

        if dashboardRefreshTask != nil, trigger != .manual {
            state = PipelineState.derive(daemon: daemon, stats: stats)
            requestWatcherProcessRefresh()
            if !force {
                schedulePendingStatsRefresh(after: statsRefreshCoalesceInterval)
            }
            return
        }

        pendingStatsRefreshTask?.cancel()
        pendingStatsRefreshTask = nil
        pendingStatsRefreshFireAt = nil
        pendingStatsRefreshBypassesCoalescing = false
        hasPendingStatsRefresh = false
        dashboardRefreshTask?.cancel()
        dashboardRefreshGeneration += 1
        watcherProcessRefreshTask?.cancel()
        watcherProcessRefreshTask = nil
        watcherProcessRefreshGeneration += 1
        let watcherProcessGeneration = watcherProcessRefreshGeneration
        let generation = dashboardRefreshGeneration
        let dashboardStatsProvider = self.dashboardStatsProvider
        let startStats = stats
        let watcherProcessProbe = self.watcherProcessProbe
        let startUnix = snapshotTime.timeIntervalSince1970
        isRefreshing = true
        updateSnapshotFreshness()
        if trigger == .manual {
            isManualRefreshInProgress = true
        }
        state = PipelineState.derive(daemon: daemon, stats: stats)
        logDashboardRefresh(
            timestamp: snapshotTime,
            startUnix: startUnix,
            endUnix: nil,
            rows: startStats.chunkCount,
            writes5m: startStats.recentWriteFiveMinuteCount,
            trigger: trigger
        )

        dashboardRefreshTask = Task.detached(priority: .utility) { [weak self] in
            let nextWatcherProcess = watcherProcessProbe.sample()
            let result: Result<DashboardStats, Error> = Result {
                try dashboardStatsProvider()
            }

            await self?.finishRequestedRefreshIfCurrent(
                result: result,
                watcherProcess: nextWatcherProcess,
                snapshotTime: snapshotTime,
                startUnix: startUnix,
                force: force,
                trigger: trigger,
                generation: generation,
                watcherProcessGeneration: watcherProcessGeneration
            )
        }
    }

    /// The classic window's Details and the stalled-search menu can request text coverage.
    func setShowsTextCoverage(_ shown: Bool) {
        guard showsTextCoverage != shown else { return }
        showsTextCoverage = shown
        if !needsTextCoverage, signalCoverageTask != nil, lastSignalCoverageIncludedText {
            cancelSignalCoverage()
            lastSignalCoverageIncludedText = false
        }
        if shown, !isStopped, lastDataFetchedAt != nil { requestSignalCoverageRefresh(force: false) }
    }

    private func cancelSignalCoverage() {
        signalCoverageTask?.cancel()
        signalCoverageTask = nil
        signalCoverageGeneration += 1
        isSignalCoverageRefreshing = false
    }

    private func clearTextCoverage() {
        lastTextCoverageMeasuredAt = nil
        textCoverageStore = nil
        guard stats.textCoverageIsAvailable else { return }
        stats = stats.withSignalCoverage(.init(eligibleChunkCount: stats.signalEligibleChunkCount,
                                               vectorIndexedChunkCount: stats.vectorIndexedChunkCount))
    }

    private func invalidateStaleTextCoverage() {
        guard let countedAt = lastTextCoverageMeasuredAt else { return }
        if textCoverageStore != BrainDatabase.FileIdentity(path: dbPath) {
            clearTextCoverage()
            lastSignalCoverageAttemptedAt = nil
        } else if abs(nowProvider().timeIntervalSince(countedAt)) > 3_600 {
            // The menu shows no time and Details no day, so an old count would pass for a current one.
            clearTextCoverage()
        }
    }

    private func requestSignalCoverageRefresh(force: Bool) {
        invalidateStaleTextCoverage()
        guard signalCoverageTask == nil else { return }
        let now = nowProvider()
        let includeTextCounts = needsTextCoverage
        // The text counts read every note. They jump the interval only right after a round without them, so there are
        // never more of them than rounds, however long or often something shows them.
        if !force, !includeTextCounts || lastSignalCoverageIncludedText, let lastSignalCoverageAttemptedAt,
           now.timeIntervalSince(lastSignalCoverageAttemptedAt) < signalCoverageRefreshInterval {
            return
        }

        lastSignalCoverageIncludedText = includeTextCounts
        signalCoverageGeneration += 1
        let generation = signalCoverageGeneration
        let provider = signalCoverageProvider
        let startDelay = signalCoverageStartDelay
        isSignalCoverageRefreshing = true
        signalCoverageTask = Task.detached(priority: .utility) { [weak self] in
            if startDelay > 0 {
                do {
                    try await Task.sleep(for: .seconds(startDelay))
                } catch {
                    return
                }
            }
            guard !Task.isCancelled else { return }
            let result: Result<SignalCoverageCounter.Measurement, Error> = Result {
                try provider(includeTextCounts)
            }
            await self?.finishSignalCoverageRefresh(result, generation: generation)
        }
    }

    private func finishSignalCoverageRefresh(
        _ result: Result<SignalCoverageCounter.Measurement, Error>,
        generation: Int
    ) {
        guard !isStopped, generation == signalCoverageGeneration else { return }
        signalCoverageTask = nil
        isSignalCoverageRefreshing = false
        invalidateStaleTextCoverage()
        lastSignalCoverageAttemptedAt = nowProvider()
        // A replacement can land after the last read, before the main actor publishes it.
        let currentStore = BrainDatabase.FileIdentity(path: dbPath)
        switch result.flatMap({ measurement -> Result<BrainDatabase.SignalCoverageSnapshot, Error> in
            guard measurement.store == currentStore else { return .failure(SignalCoverageCounter.Failure.storeReplaced) }
            return .success(measurement.counts)
        }) {
        case .success(let coverage):
            if coverage.hasTextCounts {
                textCoverageStore = currentStore
                lastTextCoverageMeasuredAt = lastSignalCoverageAttemptedAt
                stats = stats.withSignalCoverage(coverage)
            } else if lastTextCoverageMeasuredAt != nil, stats.textCoverageIsAvailable {
                // Vector-only rounds must neither erase nor redate the last text measurement.
                stats = stats.withSignalCoverage(.init(
                    eligibleChunkCount: coverage.eligibleChunkCount, ftsEligibleChunkCount: stats.ftsEligibleChunkCount,
                    vectorIndexedChunkCount: coverage.vectorIndexedChunkCount, ftsIndexedChunkCount: stats.ftsIndexedChunkCount,
                    trigramIndexedChunkCount: stats.trigramIndexedChunkCount))
            } else {
                stats = stats.withSignalCoverage(coverage)
            }
            lastSignalCoverageMeasuredAt = lastSignalCoverageAttemptedAt
            if let checkedAt = lastSignalCoverageMeasuredAt {
                let measurement = BacklogMeasurement(count: stats.vectorBacklogCount, checkedAt: checkedAt)
                savedBacklog = measurement
                do {
                    let data = try JSONEncoder().encode(measurement)
                    try data.write(to: backlogStateURL, options: .atomic)
                } catch {
                    NSLog("Could not save vector backlog measurement: %@", String(describing: error))
                }
            }
            state = PipelineState.derive(daemon: daemon, stats: stats)
            lastSignalCoverageError = nil
        case .failure(let error):
            clearTextCoverage()
            lastSignalCoverageError = String(describing: error)
        }
        // Asked for while this count ran without them: count them now, not at the next interval.
        if needsTextCoverage, !lastSignalCoverageIncludedText { requestSignalCoverageRefresh(force: false) }
    }

    private func finishWindowedBucketsFetch(
        result: Result<BrainDatabase.PipelineWindowBuckets, Error>,
        windowMinutes: Int,
        generation: Int
    ) {
        guard !isStopped, generation == windowedBucketsGeneration else { return }
        windowedBucketsTask = nil
        isWindowedBucketsLoading = false
        switch result {
        case .success(let buckets):
            windowedBuckets = buckets
            windowedBucketsWindowMinutes = windowMinutes
            windowedBucketsError = nil
        case .failure:
            let windowLabel = DashboardMetricFormatter.windowLabel(minutes: windowMinutes)
            if windowedBuckets != nil, windowedBucketsWindowMinutes == windowMinutes {
                windowedBucketsError = "Could not refresh \(windowLabel); showing previous \(windowLabel)."
            } else {
                windowedBucketsError = "Could not load \(windowLabel); showing Last 1h."
            }
        }
    }

    /// Samples the daemon off the main actor: on a cache miss (every daemon restart)
    /// the monitor scans the process table, which must never block a frame (#972).
    /// Requests that arrive while a sample is in flight coalesce into one follow-up.
    private func requestDaemonSample() {
        guard daemonSampleTask == nil else {
            daemonSamplePending = true
            return
        }
        let monitor = daemonMonitor
        let generation = daemonSampleGeneration
        daemonSampleTask = Task.detached(priority: .utility) { [weak self] in
            let reading = monitor.read()
            await self?.finishDaemonSample(reading, generation: generation)
        }
    }

    private func finishDaemonSample(_ reading: DaemonHealthReading, generation: Int) {
        guard generation == daemonSampleGeneration else { return }
        daemonSampleTask = nil
        guard !isStopped else { return }
        daemon = reading.snapshot?.withLastSeenAt(lastDaemonAnswerAt)
        daemonUnavailability = reading.unavailability
        state = PipelineState.derive(daemon: daemon, stats: stats)
        if daemonSamplePending {
            daemonSamplePending = false
            requestDaemonSample()
        }
    }

    private func requestWatcherProcessRefresh() {
        watcherProcessRefreshTask?.cancel()
        watcherProcessRefreshGeneration += 1
        let generation = watcherProcessRefreshGeneration
        let probe = watcherProcessProbe
        watcherProcessRefreshTask = Task.detached(priority: .utility) { [weak self] in
            let result = probe.sample()
            await self?.finishWatcherProcessRefresh(result, generation: generation)
        }
    }

    private func finishWatcherProcessRefresh(_ result: WatcherProcessProbeResult, generation: Int) {
        guard !isStopped, generation == watcherProcessRefreshGeneration else { return }
        watcherProcessRefreshTask = nil
        stats = stats.withWatcherProcessProbeResult(result)
        state = PipelineState.derive(daemon: daemon, stats: stats)
    }

    private func finishRequestedRefreshIfCurrent(
        result: Result<DashboardStats, Error>,
        watcherProcess: WatcherProcessProbeResult,
        snapshotTime: Date,
        startUnix: TimeInterval,
        force: Bool,
        trigger: DashboardRefreshTrigger,
        generation: Int,
        watcherProcessGeneration: Int
    ) {
        guard !isStopped, generation == dashboardRefreshGeneration else { return }
        finishRequestedRefresh(
            result: result,
            watcherProcess: watcherProcess,
            snapshotTime: snapshotTime,
            startUnix: startUnix,
            force: force,
            trigger: trigger,
            watcherProcessGeneration: watcherProcessGeneration
        )
    }

    func refresh(trigger: DashboardRefreshTrigger, force: Bool = false) {
        requestRefresh(force: force, trigger: trigger)
    }

    private func finishRequestedRefresh(
        result: Result<DashboardStats, Error>,
        watcherProcess: WatcherProcessProbeResult,
        snapshotTime: Date,
        startUnix: TimeInterval,
        force: Bool,
        trigger: DashboardRefreshTrigger,
        watcherProcessGeneration: Int
    ) {
        switch result {
        case .success(let nextStats):
            let hotStats: DashboardStats
            if let cachedCoverage = stats.signalCoverageSnapshot {
                hotStats = nextStats.withSignalCoverage(cachedCoverage)
            } else {
                hotStats = nextStats
            }
            let queueFlushRate = recordPendingStoreQueueDepth(hotStats.pendingStoreFlushQueueDepth, now: snapshotTime)
            stats = applyingWatcherProcessResultIfCurrent(
                to: hotStats.withPendingStoreFlushRate(queueFlushRate),
                candidate: watcherProcess,
                generation: watcherProcessGeneration
            )
            state = PipelineState.derive(daemon: daemon, stats: stats)
            lastDataFetchedAt = nowProvider()
            lastFetchError = nil
            if let selectedWindowMinutes {
                selectTimeframe(windowMinutes: selectedWindowMinutes, isLive: false)
            }
            if !force {
                lastNonForcedStatsRefreshAt = snapshotTime
            }
            requestSignalCoverageRefresh(force: force)
        case .failure(let error):
            invalidateStaleTextCoverage()
            stats = applyingWatcherProcessResultIfCurrent(
                to: stats,
                candidate: watcherProcess,
                generation: watcherProcessGeneration
            )
            lastFetchError = String(describing: error)
            state = PipelineState.derive(daemon: daemon, stats: stats)
        }

        isRefreshing = false
        updateSnapshotFreshness()
        hasPendingStatsRefresh = pendingStatsRefreshTask != nil
        if trigger == .manual {
            isManualRefreshInProgress = false
        }
        dashboardRefreshTask = nil
        logDashboardRefresh(
            timestamp: snapshotTime,
            startUnix: startUnix,
            endUnix: nowProvider().timeIntervalSince1970,
            rows: stats.chunkCount,
            writes5m: stats.recentWriteFiveMinuteCount,
            trigger: trigger
        )
    }

    private func applyingWatcherProcessResultIfCurrent(
        to nextStats: DashboardStats,
        candidate: WatcherProcessProbeResult,
        generation: Int
    ) -> DashboardStats {
        guard generation == watcherProcessRefreshGeneration else {
            // A later standalone watcher request superseded the sample embedded
            // in this full refresh. Preserve the newest published process truth
            // while that later request completes instead of regressing it.
            guard let newestPublished = stats.watcherProcessProbeResult else { return nextStats }
            return nextStats.withWatcherProcessProbeResult(newestPublished)
        }
        return nextStats.withWatcherProcessProbeResult(candidate)
    }

    private func recordPendingStoreQueueDepth(_ depth: Int, now: Date) -> Double {
        pendingStoreQueueDepthSamples.append((date: now, depth: depth))
        let windowStart = now.addingTimeInterval(-60)
        pendingStoreQueueDepthSamples.removeAll { $0.date < windowStart }

        guard pendingStoreQueueDepthSamples.count > 1 else { return 0 }

        let drained = zip(pendingStoreQueueDepthSamples, pendingStoreQueueDepthSamples.dropFirst())
            .reduce(0) { total, pair in
                let decrease = max(0, pair.0.depth - pair.1.depth)
                return total + decrease
            }
        return Double(drained)
    }

    private func coalescedStatsRefreshDelay(now: Date) -> TimeInterval? {
        guard let lastNonForcedStatsRefreshAt else { return nil }
        let elapsed = now.timeIntervalSince(lastNonForcedStatsRefreshAt)
        guard elapsed < statsRefreshCoalesceInterval else { return nil }
        return statsRefreshCoalesceInterval - elapsed
    }

    private func schedulePendingStatsRefresh(after delay: TimeInterval, bypassCoalescing: Bool = false) {
        let fireAt = Date().addingTimeInterval(delay)
        hasPendingStatsRefresh = true
        if pendingStatsRefreshTask != nil {
            let shouldReplacePendingRefresh =
                (bypassCoalescing && !pendingStatsRefreshBypassesCoalescing) ||
                pendingStatsRefreshFireAt.map { fireAt < $0 } ?? false
            guard shouldReplacePendingRefresh else { return }
            pendingStatsRefreshTask?.cancel()
            pendingStatsRefreshTask = nil
        }

        pendingStatsRefreshFireAt = fireAt
        pendingStatsRefreshBypassesCoalescing = bypassCoalescing
        pendingStatsRefreshTask = Task { [weak self] in
            do {
                try await Task.sleep(for: .seconds(delay))
            } catch {
                return
            }

            guard !Task.isCancelled else { return }

            await MainActor.run {
                guard let self, !self.isStopped else { return }
                self.pendingStatsRefreshTask = nil
                self.pendingStatsRefreshFireAt = nil
                let shouldBypassCoalescing = self.pendingStatsRefreshBypassesCoalescing
                self.pendingStatsRefreshBypassesCoalescing = false
                self.hasPendingStatsRefresh = false
                self.requestRefresh(force: false, trigger: .auto, bypassCoalescing: shouldBypassCoalescing)
            }
        }
    }

    private func scheduleLiveStatsRefresh() {
        schedulePendingStatsRefresh(
            after: min(statsRefreshCoalesceInterval, liveStatsRefreshDelay),
            bypassCoalescing: true
        )
    }

    private func startAutoRefreshLoop() {
        autoRefreshTask?.cancel()
        let interval = autoRefreshInterval
        autoRefreshTask = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    try await Task.sleep(for: .seconds(interval))
                } catch {
                    break
                }

                guard !Task.isCancelled else { break }
                await MainActor.run {
                    guard let self, !self.isStopped else { return }
                    self.pendingStatsRefreshTask?.cancel()
                    self.pendingStatsRefreshTask = nil
                    self.pendingStatsRefreshFireAt = nil
                    self.pendingStatsRefreshBypassesCoalescing = false
                    self.hasPendingStatsRefresh = false
                    self.requestRefresh(force: false, trigger: .auto)
                }
            }
        }
    }

    private func startFreshnessTicker() {
        freshnessTicker?.cancel()
        let interval = freshnessTickerInterval
        freshnessTicker = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    try await Task.sleep(for: .seconds(interval))
                } catch {
                    break
                }
                guard !Task.isCancelled, let self, !self.isStopped else { break }
                self.updateSnapshotFreshness()
            }
        }
    }

    private func updateSnapshotFreshness() {
        snapshotFreshnessState = SnapshotFreshnessState.derive(
            lastSuccessAt: lastDataFetchedAt,
            isRefreshing: isRefreshing,
            lastFetchError: lastFetchError,
            now: nowProvider(),
            snapshotFreshnessThreshold: Self.snapshotFreshnessThreshold
        )
    }

    /// Samples agent activity off the main actor: a sample runs `ps`, then `proc_pidpath`
    /// for each candidate PID (#987). A request while a sample is in flight is dropped;
    /// that sample is already fresh.
    private func refreshAgentActivity(force: Bool, now: Date) {
        if !force, let lastAgentActivitySampleAt, now.timeIntervalSince(lastAgentActivitySampleAt) < agentActivitySampleInterval {
            return
        }
        guard agentActivityTask == nil else { return }
        lastAgentActivitySampleAt = now
        let monitor = agentActivityMonitor
        let generation = agentActivityGeneration
        #if BRAINBAR_UI
        let instant = ContinuousClock.now
        let source: (any T3AgentSource)?
        if let t3AgentSource,
           lastT3AgentSampleAt.map({ $0.duration(to: instant) >= .seconds(agentActivitySampleInterval) }) ?? true {
            lastT3AgentSampleAt = instant
            source = t3AgentSource
        } else {
            source = nil
        }
        #endif
        agentActivityTask = Task.detached(priority: .utility) { [weak self] in
            #if BRAINBAR_UI
            async let t3 = source?.snapshot()
            let activity = monitor.sample()
            let snapshot = await t3
            await self?.finishAppAgentActivitySample(activity, t3: snapshot, generation: generation)
            #else
            let activity = monitor.sample()
            await self?.finishAgentActivitySample(activity, generation: generation)
            #endif
        }
    }

    #if BRAINBAR_UI
    private func finishAppAgentActivitySample(_ activity: AgentActivitySnapshot, t3: T3AgentSnapshot?, generation: Int) {
        if generation == agentActivityGeneration, !isStopped, let t3 {
            t3AgentSnapshot = t3
        }
        finishAgentActivitySample(activity, generation: generation)
    }
    #endif

    private func finishAgentActivitySample(_ activity: AgentActivitySnapshot, generation: Int) {
        guard generation == agentActivityGeneration else { return }
        agentActivityTask = nil
        guard !isStopped else { return }
        agentActivity = activity
    }

    private func resetRefreshTimingState() {
        lastAgentActivitySampleAt = nil
        lastNonForcedStatsRefreshAt = nil
    }

    private func handleDatabaseMutationNotification() {
        recordHeartbeat(
            event: nil,
            trigger: "darwin_db_notification",
            timestamp: Date()
        )
        schedulePendingStatsRefresh(after: max(statsRefreshCoalesceInterval, 1.0))
    }

    private func handleBrainBusEvent(_ event: BrainBusEvent) {
        recordHeartbeat(
            event: event,
            trigger: "brain_bus",
            timestamp: event.generatedAt
        )
        // Any brain-bus frame is an answer from the daemon over its socket.
        lastDaemonAnswerAt = max(lastDaemonAnswerAt ?? event.generatedAt, event.generatedAt)
        daemon = daemon?.withLastSeenAt(lastDaemonAnswerAt)

        switch event.type {
        case .healthTick:
            requestDaemonSample()
            refreshAgentActivity(force: false, now: Date())
            state = PipelineState.derive(daemon: daemon, stats: stats)
            requestWatcherProcessRefresh()
        case .enrichStatus:
            break // Historical producer events do not trigger UI polling.
        case .queueDepth, .lastChunkID, .dbBusy:
            scheduleLiveStatsRefresh()
        }
    }

    private func recordHeartbeat(
        event: BrainBusEvent?,
        trigger: String,
        timestamp: Date
    ) {
        heartbeat = heartbeat.recording(event: event, at: timestamp)
        let eventType = event?.type.rawValue ?? "database_changed"
        let logKey = "\(trigger):\(eventType)"
        if lastHeartbeatLogKey == logKey,
           let lastHeartbeatLogAt,
           timestamp.timeIntervalSince(lastHeartbeatLogAt) < 0.5 {
            return
        }
        lastHeartbeatLogKey = logKey
        lastHeartbeatLogAt = timestamp
        NSLog(
            "[BrainBar] heartbeat: %@ trigger=%@ type=%@ sequence=%d",
            ISO8601DateFormatter().string(from: timestamp),
            trigger,
            eventType,
            event?.sequence ?? 0
        )
    }

    private func logDashboardRefresh(
        timestamp: Date,
        startUnix: TimeInterval,
        endUnix: TimeInterval?,
        rows: Int,
        writes5m: Int,
        trigger: DashboardRefreshTrigger
    ) {
        let endText = endUnix.map { String(format: "%.3f", $0) } ?? "ongoing"
        NSLog(
            "[BrainBar] dashboard refresh: %@ start=%.3f end=%@ rows=%d writes_5m=%d trigger=%@",
            ISO8601DateFormatter().string(from: timestamp),
            startUnix,
            endText,
            rows,
            writes5m,
            trigger.rawValue
        )
    }

    private func installDarwinObserver() {
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterAddObserver(
            center,
            Unmanaged.passUnretained(self).toOpaque(),
            { _, observer, _, _, _ in
                guard let observer else { return }
                let collector = Unmanaged<StatsCollector>.fromOpaque(observer).takeUnretainedValue()
                Task { @MainActor in
                    collector.handleDatabaseMutationNotification()
                }
            },
            BrainDatabase.dashboardDidChangeNotification as CFString,
            nil,
            .deliverImmediately
        )
    }

    private func removeDarwinObserver() {
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        CFNotificationCenterRemoveObserver(
            center,
            Unmanaged.passUnretained(self).toOpaque(),
            CFNotificationName(BrainDatabase.dashboardDidChangeNotification as CFString),
            nil
        )
    }

#if DEBUG
    /// Builds a `StatsCollector` pre-loaded with fixed snapshot state and NO live
    /// wiring — `start()` is never called, so no database is opened, no Darwin
    /// observer is installed, and no refresh timers run. Used by the deterministic
    /// dashboard render seam (`BrainBarDashboardPreview` + the snapshot tests) so
    /// any agent can render the real dashboard to a PNG without live collectors.
    static func fixture(
        stats: DashboardStats,
        daemon: DaemonHealthSnapshot?,
        agentActivity: AgentActivitySnapshot,
        state: PipelineState,
        lastDataFetchedAt: Date?,
        daemonUnavailability: DaemonUnavailability? = nil,
        lastDaemonAnswerAt: Date? = nil,
        heartbeat: DashboardHeartbeat = .empty,
        lastFetchError: String? = nil,
        snapshotFreshnessState: SnapshotFreshnessState = .live(ageSeconds: 0),
        collector isolatedCollector: StatsCollector? = nil
    ) -> StatsCollector {
        // Legacy non-refreshing previews use the fallback. DRIVE supplies a collector
        // whose refresh providers are also synthetic, because its root requests refresh.
        let collector = isolatedCollector ?? StatsCollector(
            dbPath: "/nonexistent/brainbar-fixture.db",
            daemonMonitor: DaemonHealthMonitor(targetPID: 0),
            agentActivityMonitor: AgentActivityMonitor(snapshotProvider: { nil }, executablePathResolver: { _ in nil })
        )
        collector.stats = stats
        collector.daemon = daemon
        collector.daemonUnavailability = daemonUnavailability
        collector.lastDaemonAnswerAt = lastDaemonAnswerAt ?? daemon?.lastSeenAt
        collector.agentActivity = agentActivity
        collector.state = state
        collector.heartbeat = heartbeat
        collector.lastDataFetchedAt = lastDataFetchedAt
        collector.lastSignalCoverageMeasuredAt = stats.signalCoverageIsAvailable ? lastDataFetchedAt : nil
        collector.lastTextCoverageMeasuredAt = stats.textCoverageIsAvailable ? lastDataFetchedAt : nil
        collector.lastFetchError = lastFetchError
        collector.snapshotFreshnessState = snapshotFreshnessState
        return collector
    }

    /// DEBUG fixture tests drain owned work before releasing their private dependencies.
    func waitForFixtureRefresh() async {
        await dashboardRefreshTask?.value
        await signalCoverageTask?.value
        await windowedBucketsTask?.value
        await watcherProcessRefreshTask?.value
        await daemonSampleTask?.value
        await agentActivityTask?.value
    }
#endif
}

enum DashboardRefreshTrigger: String {
    case auto
    case manual
    case tabSwitch = "tab_switch"
}
