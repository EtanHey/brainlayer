import AppKit
import Combine
import SwiftUI

struct BrainBarWindowRootView: View {
    static let defaultTab: BrainBarTab = .dashboard

    @ObservedObject var runtime: BrainBarRuntime
    private let workspace: any BrainBarWorkspaceActing
    private let managesWindowFrame: Bool
    @ObservedObject private var panelState: BrainBarDashboardPanelState

    @StateObject private var windowObserver: BrainBarWindowObserver
#if DEBUG
    fileprivate var fixtureDashboard: AnyView?
#endif
#if BRAINBAR_UI
    private var settingsViewFactory: (String, Int, BrainBarSettingsNavigation) -> AnyView
#endif

    init(workspace: any BrainBarWorkspaceActing, runtime: BrainBarRuntime, managesWindowFrame: Bool = true,
         panelState: BrainBarDashboardPanelState = BrainBarDashboardPanelState()) {
        self.workspace = workspace
#if BRAINBAR_UI
        settingsViewFactory = { path, revision, navigation in
            if let model = runtime.jobsModel {
                return AnyView(BrainBarSettingsView(viewModel: model, navigation: navigation,
                    showsSidebar: false, activationRevision: revision))
            }
            return AnyView(BrainBarSettingsView(workspace: workspace, databasePath: path,
                activationRevision: revision, navigation: navigation, showsSidebar: false))
        }
#endif
        self.runtime = runtime
        self.managesWindowFrame = managesWindowFrame
        self.panelState = panelState
        _windowObserver = StateObject(
            wrappedValue: BrainBarWindowObserver(coordinator: runtime.windowCoordinator)
        )
    }

#if BRAINBAR_UI
    init(workspace: any BrainBarWorkspaceActing, runtime: BrainBarRuntime, managesWindowFrame: Bool,
         panelState: BrainBarDashboardPanelState,
         settingsViewFactory: @escaping (String, Int, BrainBarSettingsNavigation) -> AnyView) {
        self.init(workspace: workspace, runtime: runtime, managesWindowFrame: managesWindowFrame, panelState: panelState)
        self.settingsViewFactory = settingsViewFactory
    }
#endif

    var body: some View {
        VStack(spacing: 0) {
            BrainBarWindowHeader(
                collector: runtime.collector,
                hotkeyStatus: runtime.hotkeyStatus.statusLine,
                databasePath: runtime.databasePath,
                showsRefresh: panelState.selectedTab == .dashboard
            )
            .background(GeometryReader { proxy in
                Color.clear.preference(key: BrainBarHeaderHeightKey.self, value: proxy.size.height)
            })

            HStack(spacing: 0) {
#if BRAINBAR_UI
                // #963: one window, one sidebar. Dashboard is its first item, replacing the old
                // Dashboard/Settings tabs.
                BrainBarWindowSidebar(panelState: panelState)
                Rectangle().fill(Color.brainBarBorderSoft).frame(width: 1)
#endif
                ZStack {
                    dashboardContent
                        .brainBarTabVisibility(panelState.selectedTab == .dashboard)

#if BRAINBAR_UI
                    if panelState.selectedTab == .settings {
                        settingsContent
                            .brainBarTabVisibility(panelState.selectedTab == .settings)
                    }
#endif
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(
            minWidth: 760,
            idealWidth: 900,
            maxWidth: .infinity
        )
        .opacity(managesWindowFrame ? (windowObserver.isContentReady ? 1 : 0) : 1)
        .background(BrainBarAppBackground())
        .environment(\.colorScheme, .dark)
        .environment(\.brainBarDriveAuth, runtime.driveAuth)
        .environment(\.brainBarMaintenanceRetry, runtime.maintenanceRetry)
        .background(windowAttachment)
        .onPreferenceChange(BrainBarHeaderHeightKey.self) { panelState.headerHeight = $0 }
        .onAppear {
            activate(tab: panelState.selectedTab, refreshDashboard: true)
        }
        .onChange(of: panelState.selectedTab) { oldTab, newTab in
            activate(tab: newTab, refreshDashboard: oldTab != .settings)
        }
    }

    @ViewBuilder
    private var windowAttachment: some View {
        if managesWindowFrame {
            WindowAttachmentView { window in
                windowObserver.attach(window: window)
            }
        }
    }

    @ViewBuilder
    private var dashboardContent: some View {
#if DEBUG
        if let fixtureDashboard { fixtureDashboard }
        else { runtimeDashboardContent }
#else
        runtimeDashboardContent
#endif
    }

    @ViewBuilder
    private var runtimeDashboardContent: some View {
        if let collector = runtime.collector {
#if BRAINBAR_UI
            if let jobsModel = runtime.jobsModel {
                BrainBarJobsDashboardContent(collector: collector, model: jobsModel, workspace: workspace,
                    hotkeyStatus: runtime.hotkeyStatus.statusLine, dbPath: runtime.databasePath, panelState: panelState)
            } else {
                dashboard(collector)
            }
#else
            dashboard(collector)
#endif
        } else {
            BrainBarLoadingView(title: "BrainBar", subtitle: "Opening database and warming the dashboard...")
        }
    }

    private func dashboard(_ collector: StatsCollector) -> some View {
        BrainBarDashboardContent(collector: collector, workspace: workspace,
            hotkeyStatus: runtime.hotkeyStatus.statusLine, dbPath: runtime.databasePath, panelState: panelState)
    }

#if BRAINBAR_UI
    private var settingsContent: some View {
        settingsViewFactory(runtime.databasePath ?? BrainBarServer.defaultDBPath(),
                            panelState.settingsActivationRevision, panelState.settingsNavigation)
    }
#endif

    private func activate(tab: BrainBarTab, refreshDashboard: Bool) {
        switch tab {
        case .dashboard:
            if refreshDashboard {
                runtime.collector?.requestRefresh(force: true, trigger: .tabSwitch)
            }
        case .settings: break
        }
    }
}

private struct BrainBarHeaderHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) { value = max(value, nextValue()) }
}

enum BrainBarQueueDirectionTone: Equatable {
    case neutral
    case active
    case warning
    case error
}

struct BrainBarQueueDirectionPresentation: Equatable {
    let label: String
    let symbol: String
    let tone: BrainBarQueueDirectionTone

    static func derive(_ status: DashboardQueueStatus) -> Self {
        return switch status {
        case .empty, .stable:
            Self(label: "Queue \(status.label)", symbol: "arrow.left.and.right", tone: .neutral)
        case .draining:
            Self(label: "Queue \(status.label)", symbol: "arrow.down.right", tone: .active)
        case .growing, .backlogged:
            Self(label: "Queue \(status.label)", symbol: "arrow.up.right", tone: .warning)
        case .unavailable:
            Self(label: "Queue \(status.label)", symbol: "exclamationmark.triangle", tone: .error)
        }
    }
}

private struct BrainBarDashboardContent: View {
    @ObservedObject var collector: StatsCollector
    let workspace: any BrainBarWorkspaceActing
    var receiptStore: BrainBarOperationReceipts = .shared
    @StateObject private var standalonePanelState = BrainBarDashboardPanelState()
    let hotkeyStatus: String
    var dbPath: String? = nil
    var observabilityResult: ObservabilityReadResult? = nil
    var observabilityCadence: ObservabilityCadence? = nil
    var referenceNow: Date? = nil
    var backupReferenceNow: Date? = nil
    var calendar: Calendar = .current
    var locale: Locale = .current
    var panelState: BrainBarDashboardPanelState? = nil
    var jobAttentionReasons: [String] = []
    var jobsChecking: Bool = false
    /// S5: the shared status snapshot's verdict; nil only for the standalone fallback dashboard.
    var statusVerdict: BrainBarStatusVerdict? = nil
    /// The producer verdict behind `statusVerdict`: its check states rank the attention list
    /// (red, amber, unknown) the same way the menu ranks it.
    var healthVerdict: BrainBarHealthVerdict? = nil
    var vectorScan: BrainBarVectorScan? = nil
    var maintenanceNeedsAttention = false

    var body: some View {
        if collector.snapshotFreshnessState.isLoading {
            BrainBarLoadingView(title: "BrainBar", subtitle: "Connecting to daemon and loading dashboard data...")
        } else {
            dashboard
        }
    }

    fileprivate var dashboard: BrainBarDashboardView {
        var view = BrainBarDashboardView(
            collector: collector, workspace: workspace, receiptStore: receiptStore,
            hotkeyStatus: hotkeyStatus, dbPath: dbPath, observabilityResult: observabilityResult,
            referenceNow: referenceNow, backupReferenceNow: backupReferenceNow, calendar: calendar, locale: locale,
            jobAttentionReasons: jobAttentionReasons, jobsChecking: jobsChecking,
            statusVerdict: statusVerdict, healthVerdict: healthVerdict, vectorScan: vectorScan,
            maintenanceNeedsAttention: maintenanceNeedsAttention,
            panelState: panelState ?? standalonePanelState
        )
        view.observabilityCadenceOverride = observabilityCadence
        return view
    }
}

#if BRAINBAR_UI
/// Dashboard and Jobs observe the same model and consume the same group verdicts.
private struct BrainBarJobsDashboardContent: View {
    @ObservedObject var collector: StatsCollector
    @ObservedObject var model: BrainBarSettingsViewModel
    let workspace: any BrainBarWorkspaceActing
    let hotkeyStatus: String
    let dbPath: String?
    let panelState: BrainBarDashboardPanelState

    var body: some View {
        dashboard
            .onChange(of: collector.isManualRefreshInProgress) { _, refreshing in
                if refreshing {
                    model.refreshLaunchdStatus()
                    model.refreshObservabilityStatus()
                }
            }
    }

    fileprivate var dashboard: BrainBarDashboardContent {
        // S5: the headline and attention list are the model's ONE published snapshot, the same one
        // the menu-bar icon renders. Its sampling loop is owned by the app, not this view.
        BrainBarDashboardContent(collector: collector, workspace: workspace,
            hotkeyStatus: hotkeyStatus, dbPath: dbPath, observabilityResult: model.dashboardObservabilityResult,
            observabilityCadence: model.observabilityCadence, backupReferenceNow: model.observabilityNow, panelState: panelState,
            jobAttentionReasons: model.dashboardJobAttentionReasons, jobsChecking: model.dashboardJobsChecking,
            statusVerdict: model.publishedStatus.verdict, healthVerdict: model.publishedStatus.healthVerdict,
            vectorScan: model.healthBadge?.vectorScan,
            maintenanceNeedsAttention: model.publishedStatus.issues.contains { $0.component == .maintenance })
    }
}
#endif

enum BrainBarHeroBackupTruth: Sendable, Equatable {
    case measured(ObservabilityBackupStatus)
    case stale(ObservabilityBackupStatus, ageText: String)
    case unavailable(String)
    case checking(String)

    var statusNotice: String? {
        switch self {
        case .measured: nil
        case let .stale(_, ageText): "Backup status is \(ageText); waiting for a fresh observability check."
        case let .unavailable(reason), let .checking(reason): reason
        }
    }

    static func derive(
        from result: ObservabilityReadResult,
        now: Date,
        cadence: ObservabilityCadence
    ) -> Self {
        switch result {
        case let .readable(document):
            let snapshot = ObservabilityPresentation.snapshot(
                document: document,
                now: now,
                cadence: cadence
            )
            guard document.backups.state == "measured" else {
                let detail = snapshot.cards.first(where: { $0.title == "Backups" })?.detail
                let reason = document.backups.reason.isEmpty
                    ? "unmeasurable"
                    : "unmeasurable — \(document.backups.reason)"
                return .unavailable(detail ?? reason)
            }
            let status = ObservabilityPresentation.backupStatus(for: document.backups, now: now)
            if document.generatedAt > now { return .stale(status, ageText: "from the future") }
            return snapshot.isStale ? .stale(status, ageText: snapshot.ageText) : .measured(status)
        case let .unreadable(reason):
            return reason == "Loading observability data." ? .checking(reason) : .unavailable(reason)
        }
    }
}

enum BrainBarHeroHealthTone: Sendable, Equatable {
    case green
    case amber
    case red
}

struct BrainBarHeroPresentation: Sendable, Equatable {
    let healthTitle = "Health"
    let backupsTitle = "Backups"
    let indexedTitle = "Indexed"
    let healthVerdict: String
    let healthReason: String
    let healthTone: BrainBarHeroHealthTone
    let backupFailureReason: String?
    let dbBackup: ObservabilityStatusLine
    let transcriptBackup: ObservabilityStatusLine
    let indexedInWindow: String
    let totalIndexed: String

    static func derive(
        flow: DashboardFlowSummary,
        stats: DashboardStats,
        backupTruth: BrainBarHeroBackupTruth,
        locale: Locale = .current,
        statusVerdict: BrainBarStatusVerdict? = nil
    ) -> Self {
        let dbBackup: ObservabilityStatusLine
        let transcriptBackup: ObservabilityStatusLine
        let backupFailure: String?
        let staleBackupNotice: String?
        let checkingReason: String?
        switch backupTruth {
        case let .measured(status):
            dbBackup = status.snapshot
            transcriptBackup = status.upload
            backupFailure = status.attentionLine?.text
            staleBackupNotice = nil
            checkingReason = nil
        case let .stale(status, _):
            dbBackup = status.snapshot
            transcriptBackup = status.upload
            backupFailure = status.attentionLine?.text
            staleBackupNotice = backupTruth.statusNotice
            checkingReason = nil
        case let .unavailable(reason):
            dbBackup = .init(text: reason, tone: .neutral)
            transcriptBackup = .init(text: reason, tone: .neutral)
            backupFailure = reason
            staleBackupNotice = nil
            checkingReason = nil
        case let .checking(reason):
            dbBackup = .init(text: "Checking DB snapshot status", tone: .neutral)
            transcriptBackup = .init(text: "Checking transcript backup status", tone: .neutral)
            backupFailure = nil
            staleBackupNotice = nil
            checkingReason = reason
        }

        // Watcher health comes from the one WatcherHealthStatus (#966): the same title and
        // reason line the watcher lane, Settings footer and Ingest group show.
        let watcherReason = flow.watcherStatusReason ?? flow.watcherStatus.title
        var health: (String, String, BrainBarHeroHealthTone)
        if let statusVerdict, let first = statusVerdict.attention.first {
            // S5: the Health tile names the shared snapshot's first dot issue.
            health = ("Needs attention", first, .red)
        } else if let statusVerdict, let first = statusVerdict.notices.first {
            health = ("Check health", first, .amber)
        } else if let statusVerdict, statusVerdict.isChecking {
            health = ("Checking health", "Reading BrainLayer status…", .amber)
        } else if statusVerdict != nil, flow.watcherStatus.needsAttention || flow.ingress.status == .unavailable
                    || backupFailure != nil || checkingReason != nil || staleBackupNotice != nil {
            // The shared snapshot found nothing to say about these; flow is the only local fact left.
            health = ("Healthy", "Watcher is running; DB and transcript backups are verified.", .green)
        } else if flow.watcherStatus.needsAttention {
            health = ("Needs attention", watcherReason, .red)
        } else if flow.ingress.status == .unavailable {
            health = ("Needs attention", "Ingest health is unavailable.", .red)
        } else if let backupFailure {
            health = ("Needs attention", backupFailure, .red)
        } else if let checkingReason {
            health = ("Checking health", checkingReason, .amber)
        } else if let staleBackupNotice {
            health = (
                "Check health",
                staleBackupNotice,
                .amber
            )
        } else if case .unknown = flow.watcherStatus {
            health = ("Check health", watcherReason, .amber)
        } else {
            switch flow.watcherFlowState {
            case .flowing:
                health = ("Healthy", "Watcher is flowing; DB and transcript backups are verified.", .green)
            case .runningNoRecentFlow:
                health = ("Healthy", "Watcher is running with no recent work; DB and transcript backups are verified.", .green)
            case .runningFlowUnverified, .offline, .unknown:
                // The heartbeat says the watcher is healthy, but chunk-flow evidence is unreadable.
                health = ("Check health", "Watcher is running, but flow could not be verified.", .amber)
            }
        }

        let window = flow.windowLabel.lowercased()
        return Self(
            healthVerdict: health.0,
            healthReason: health.1,
            healthTone: health.2,
            backupFailureReason: statusVerdict == nil ? backupFailure : nil,
            dbBackup: dbBackup,
            transcriptBackup: transcriptBackup,
            indexedInWindow: "\(DashboardMetricFormatter.integerString(stats.recentWriteCount, locale: locale)) chunk rows indexed in \(window)",
            totalIndexed: "\(DashboardMetricFormatter.integerString(stats.chunkCount, locale: locale)) chunk rows total"
        )
    }
}

enum BrainBarOnePageComposition {
    static let visibleSectionIDs = ["status", "backups", "memory", "ingest", "details"]
    static let primaryTileCount = 2
    static let primaryTilesHaveEqualHeight = false
    static let detailsExpandedByDefault = false
}

/// The production Ingest lane layout, shared with render regression tests.
@ViewBuilder
func brainBarIngestLaneStack<First: View, Second: View, Third: View>(
    compact: Bool, @ViewBuilder allCommits: () -> First,
    @ViewBuilder agentStores: () -> Second, @ViewBuilder jsonlWatcher: () -> Third
) -> some View {
    if compact {
        VStack(spacing: 14) {
            allCommits()
            agentStores()
            jsonlWatcher()
        }
    } else {
        HStack(alignment: .top, spacing: 16) {
            allCommits()
            agentStores()
            jsonlWatcher()
        }
    }
}

enum BrainBarIngestBandLayout {
    static let plotHeight: CGFloat = 96

    static func chartSizes(containerWidth: CGFloat) -> [NSSize] {
        let compact = containerWidth < 920
        let outerPadding: CGFloat = compact ? 16 : 24
        let bandPadding: CGFloat = 32
        let available = max(containerWidth - (outerPadding * 2) - bandPadding, 1)
        let chartWidth = compact ? available : max((available - 32) / 3, 240)
        return Array(repeating: NSSize(width: chartWidth, height: plotHeight), count: 3)
    }
}

enum BrainBarOnePageStatusTone: Sendable, Equatable {
    case green
    case amber
    case neutral
}

struct BrainBarOnePageStatus: Sendable, Equatable {
    let headline: String
    let reason: String?
    let tone: BrainBarOnePageStatusTone
}

struct BrainBarOnePagePresentation: Sendable, Equatable {
    let status: BrainBarOnePageStatus
    var attentionItems: [String]
    var backupLines: [ObservabilityStatusLine]
    let totalIndexedChunks: Int?
    let indexedToday: Int?
    let indexedTodayUnavailableText: String?
    /// Agent `brain_store` writes in the last 24 h (#965), or nil when unknown.
    let agentWritesCount: Int?
    /// The one-line definition under a measured count, or "… unknown — reason".
    let agentWritesText: String

    /// The line under the tile's number (#965): what exactly is counted.
    static let agentWritesDefinition = "brain_store calls by agents, last 24 h"
    /// The same definition in full, for the tooltip.
    static let agentWritesDefinitionDetail =
        "New chunks agents stored with the brain_store tool (chunks.source = 'mcp'), rolling 24 h by created_at. "
        + "Excludes watcher-ingested transcripts, hooks, digest and replays."

    func agentWritesDetailText(locale: Locale) -> String {
        guard let agentWritesCount else {
            return agentWritesText.components(separatedBy: " unknown — ").last.map { "unknown — \($0)" } ?? agentWritesText
        }
        return DashboardMetricFormatter.integerString(agentWritesCount, locale: locale)
    }

    static func derive(
        snapshotFreshness: SnapshotFreshnessState,
        hero: BrainBarHeroPresentation,
        observability: ObservabilityReadResult,
        stats: DashboardStats,
        agentActivity: AgentActivitySnapshot,
        now: Date,
        jobAttentionReasons: [String] = [],
        jobsChecking: Bool = false,
        calendar: Calendar = .current,
        locale: Locale = .current,
        observabilityCadence: ObservabilityCadence = ObservabilityReader.installedHealthCheckCadence,
        backupNow: Date? = nil,
        statusVerdict: BrainBarStatusVerdict? = nil
    ) -> Self {
        if let statusVerdict {
            return derive(statusVerdict: statusVerdict, snapshotFreshness: snapshotFreshness, observability: observability,
                          stats: stats, agentActivity: agentActivity, now: now, calendar: calendar, locale: locale,
                          observabilityCadence: observabilityCadence, backupNow: backupNow)
        }
        let snapshotIsLive: Bool = if case .live = snapshotFreshness { true } else { false }
        let otherLiveHeroAttention = snapshotIsLive
            && hero.healthTone != .green
            && hero.healthReason != hero.backupFailureReason
        var attentionItems: [String] = []
        if let backupFailureReason = hero.backupFailureReason {
            attentionItems.append(backupFailureReason)
        }
        switch snapshotFreshness {
        case let .stale(ageSeconds):
            attentionItems.append("Dashboard data is \(ageText(ageSeconds)) old.")
        case .error:
            attentionItems.append("Dashboard data could not refresh.")
        case .loading, .live:
            break
        }
        if otherLiveHeroAttention {
            attentionItems.append(hero.healthReason)
        }
        if !agentActivity.isMeasured {
            attentionItems.append("Agent activity could not be measured.")
        }
        attentionItems.append(contentsOf: jobAttentionReasons.filter { !attentionItems.contains($0) })
        let attentionHeadline = attentionItems.count == 1
            ? "1 thing needs you"
            : "\(attentionItems.count) things need you"

        let status: BrainBarOnePageStatus
        if let backupFailureReason = hero.backupFailureReason {
            status = .init(
                headline: attentionHeadline,
                reason: backupFailureReason,
                tone: .amber
            )
        } else if let jobReason = jobAttentionReasons.first {
            status = .init(headline: attentionHeadline, reason: jobReason, tone: .amber)
        } else if jobsChecking, attentionItems.isEmpty {
            status = .init(headline: "Checking…", reason: nil, tone: .neutral)
        } else if case .unreadable("Loading observability data.") = observability {
            status = .init(headline: "Checking…", reason: nil, tone: .neutral)
        } else {
            switch snapshotFreshness {
            case .loading:
                status = .init(headline: "Checking…", reason: nil, tone: .neutral)
            case let .stale(ageSeconds):
                status = .init(
                    headline: attentionHeadline,
                    reason: "Dashboard data is \(ageText(ageSeconds)) old.",
                    tone: .amber
                )
            case .error:
                status = .init(
                    headline: attentionHeadline,
                    reason: "Dashboard data could not refresh.",
                    tone: .amber
                )
            case .live:
                if hero.healthTone != .green {
                    status = .init(
                        headline: attentionHeadline,
                        reason: hero.healthReason,
                        tone: .amber
                    )
                } else if !agentActivity.isMeasured {
                    status = .init(
                        headline: attentionHeadline,
                        reason: "Agent activity could not be measured.",
                        tone: .amber
                    )
                } else {
                    status = .init(headline: "All good", reason: nil, tone: .green)
                }
            }
        }

        return assemble(status: status, attentionItems: attentionItems, observability: observability, stats: stats,
                        agentActivity: agentActivity, now: now, calendar: calendar, locale: locale,
                        observabilityCadence: observabilityCadence, backupNow: backupNow)
    }

    /// S5: the Dashboard headline and "things need you" are the shared snapshot's verdict. Local
    /// dashboard-data facts (a stale or failed refresh, unmeasured agent activity) are neutral text.
    private static func derive(
        statusVerdict: BrainBarStatusVerdict,
        snapshotFreshness: SnapshotFreshnessState,
        observability: ObservabilityReadResult,
        stats: DashboardStats,
        agentActivity: AgentActivitySnapshot,
        now: Date,
        calendar: Calendar,
        locale: Locale,
        observabilityCadence: ObservabilityCadence,
        backupNow: Date?
    ) -> Self {
        // B5: the shared headline is never rewritten here; dashboard-data freshness and agent
        // measurement stay in their own sections of the page.
        var presentation = assemble(status: statusVerdict.dashboardStatus, attentionItems: statusVerdict.attention, observability: observability, stats: stats,
                        agentActivity: agentActivity, now: now, calendar: calendar, locale: locale,
                        observabilityCadence: observabilityCadence, backupNow: backupNow)
        if statusVerdict.dotOverride != nil {
            presentation.attentionItems = statusVerdict.currentRows
        }
        presentation.backupLines = backupRunLines(presentation.backupLines, verdict: statusVerdict)
        return presentation
    }

    static func backupRunLines(_ lines: [ObservabilityStatusLine], verdict: BrainBarStatusVerdict) -> [ObservabilityStatusLine] {
        // Receipt order is database, optional database-upload detail, then transcripts.
        lines.enumerated().map { index, line in
            let target: BrainBarBackupRunFailure.Target = index == lines.count - 1 ? .transcripts : .database
            guard let failure = verdict.backupRunFailures.first(where: { $0.target == target }) else { return line }
            return .init(text: line.text + " · last run failed — " + failure.text,
                tone: line.tone == .red ? .red : .amber)
        }
    }

    private static func assemble(
        status: BrainBarOnePageStatus,
        attentionItems: [String],
        observability: ObservabilityReadResult,
        stats: DashboardStats,
        agentActivity: AgentActivitySnapshot,
        now: Date,
        calendar: Calendar,
        locale: Locale,
        observabilityCadence: ObservabilityCadence,
        backupNow: Date?
    ) -> Self {
        let backupLines: [ObservabilityStatusLine]
        let totalIndexedChunks: Int?
        let indexedToday: Int?
        let indexedTodayUnavailableText: String?
        if case let .readable(document) = observability, document.backups.state == "measured" {
            backupLines = ObservabilityPresentation.backupReceiptLines(
                for: document.backups, locale: locale, now: backupNow ?? now, calendar: calendar)
        } else {
            backupLines = [
                .init(text: "Database · Drive · status unavailable", tone: .red),
                .init(text: "Transcripts · Drive · status unavailable", tone: .red),
            ]
        }

        if case let .readable(document) = observability, document.stores.state == "measured" {
            totalIndexedChunks = document.stores.totalChunks ?? stats.chunkCount
            let midnight = calendar.startOfDay(for: now)
            let trust = generatedAtTrust(
                document,
                now: now,
                cadence: observabilityCadence,
                sameDayBoundary: midnight,
                calendar: calendar,
                locale: locale
            )
            let staleSameDay: Bool = if case let .untrustworthy(reason) = trust {
                reason.hasPrefix("observability as of ") && document.generatedAt >= midnight
            } else { false }
            if case let .untrustworthy(reason) = trust, !staleSameDay {
                indexedToday = nil
                indexedTodayUnavailableText = reason.hasPrefix("observability as of ")
                    ? "not measured yet today" : "Indexed today unavailable: \(reason)"
            } else if let buckets = document.stores.inWindow?.byHour {
                let todayCount = buckets
                    .filter { $0.hour >= midnight && $0.hour <= now }
                    .reduce(Int?.some(0)) { total, bucket in
                        guard let total else { return nil }
                        let (sum, overflow) = total.addingReportingOverflow(bucket.count)
                        return overflow ? nil : sum
                    }
                if let todayCount {
                    indexedToday = todayCount
                    indexedTodayUnavailableText = staleSameDay
                        ? "as of \(staleMoment(document.generatedAt, now: now, calendar: calendar, locale: locale)) (stale)" : nil
                } else {
                    indexedToday = nil
                    indexedTodayUnavailableText = "Indexed today unavailable: hourly observability count overflow"
                }
            } else {
                indexedToday = nil
                indexedTodayUnavailableText = "Indexed today unavailable: hourly observability missing"
            }
        } else {
            totalIndexedChunks = stats.chunkCount
            indexedToday = nil
            if case let .readable(document) = observability {
                let reason = document.stores.reason.trimmingCharacters(in: .whitespacesAndNewlines)
                if reason == "no sample" {
                    indexedTodayUnavailableText = "not measured yet today"
                } else if reason.isEmpty {
                    indexedTodayUnavailableText = "Indexed today unavailable: stores measurement unavailable"
                } else {
                    indexedTodayUnavailableText = "Indexed today could not be read: \(reason)"
                }
            } else if case let .unreadable(reason) = observability {
                indexedTodayUnavailableText = "Indexed today unavailable: \(reason)"
            } else {
                indexedTodayUnavailableText = "Indexed today unavailable: observability unmeasurable"
            }
        }

        // Live from BrainBar's own DB (#965), never from the periodic observability document,
        // so it cannot go stale and a failed query says why instead of showing 0.
        let agentWritesCount: Int?
        let agentWritesText: String
        switch stats.brainStoreWrites {
        case let .measured(count):
            agentWritesCount = count
            agentWritesText = Self.agentWritesDefinition
        case let .unknown(reason):
            agentWritesCount = nil
            agentWritesText = "brain_store writes (24 h) unknown — \(reason)"
        }

        return Self(
            status: status,
            attentionItems: status.tone == .amber ? attentionItems : [],
            backupLines: backupLines,
            totalIndexedChunks: totalIndexedChunks,
            indexedToday: indexedToday,
            indexedTodayUnavailableText: indexedTodayUnavailableText,
            agentWritesCount: agentWritesCount,
            agentWritesText: agentWritesText
        )
    }

    private enum GeneratedAtTrust: Equatable {
        case trustworthy
        case untrustworthy(String)
    }

    private static func generatedAtTrust(
        _ document: ObservabilityDocument,
        now: Date,
        cadence: ObservabilityCadence,
        sameDayBoundary: Date?,
        calendar: Calendar,
        locale: Locale
    ) -> GeneratedAtTrust {
        let generatedAt = document.generatedAt
        if generatedAt <= Date(timeIntervalSince1970: 0) {
            return .untrustworthy("observability generated_at is zero or epoch sentinel")
        }
        if generatedAt > now {
            return .untrustworthy("observability generated_at is in the future")
        }
        if BrainBarSleepHistory.shared.elapsed(since: generatedAt, now: now) > cadence.interval * 2 {
            return .untrustworthy("observability as of \(shortTime(generatedAt, calendar: calendar, locale: locale))")
        }
        if let sameDayBoundary, generatedAt < sameDayBoundary {
            return .untrustworthy("observability as of \(shortTime(generatedAt, calendar: calendar, locale: locale))")
        }
        return .trustworthy
    }

    private static func shortTime(_ date: Date, calendar: Calendar, locale: Locale) -> String {
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.locale = locale
        formatter.timeZone = calendar.timeZone
        formatter.dateFormat = "HH:mm"
        return formatter.string(from: date)
    }

    private static func staleMoment(_ date: Date, now: Date, calendar: Calendar, locale: Locale) -> String {
        if calendar.isDate(date, inSameDayAs: now) {
            return shortTime(date, calendar: calendar, locale: locale)
        }
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.locale = locale
        formatter.timeZone = calendar.timeZone
        formatter.dateFormat = "yyyy-MM-dd HH:mm"
        return formatter.string(from: date)
    }

    private static func ageText(_ seconds: Int) -> String {
        if seconds < 60 { return "\(seconds) s" }
        if seconds < 3_600 { return "\(seconds / 60) min" }
        return "\(seconds / 3_600) h"
    }
}

private extension View {
    @ViewBuilder
    func brainBarTabVisibility(_ isVisible: Bool) -> some View {
        opacity(isVisible ? 1 : 0)
            .allowsHitTesting(isVisible)
            .accessibilityHidden(!isVisible)
    }
}

private struct BrainBarWindowHeader: View {
    let collector: StatsCollector?
    let hotkeyStatus: String
    let databasePath: String?
    let showsRefresh: Bool

    var body: some View {
        VStack(spacing: 10) {
            HStack(alignment: .center, spacing: 12) {
                brand
                Spacer(minLength: 12)
                if showsRefresh { refreshControls }
                BrainBarAppControlMenu(databasePath: databasePath)
            }

        }
        .padding(.horizontal, 20)
        .padding(.top, 14)
        .padding(.bottom, 12)
        .background(BrainBarDesignTokens.Glass.primaryMaterial)
        .background(WindowDragHandle())
    }

    private var brand: some View {
        Label("BrainBar", systemImage: "brain")
            .font(.system(size: 18, weight: .semibold))
            .labelStyle(.titleAndIcon)
            .lineLimit(1)
            .accessibilityIdentifier("brainbar.shell.brand")
    }

    @ViewBuilder
    private var refreshControls: some View {
        if let collector {
            BrainBarHeaderRefreshControls(collector: collector)
        }
    }

}

#if BRAINBAR_UI
/// The window's navigation (#963): Dashboard, then the settings pages. Every
/// `brainbar://dashboard|settings/<section>` route selects one of these rows.
private struct BrainBarWindowSidebar: View {
    @ObservedObject var panelState: BrainBarDashboardPanelState
    @ObservedObject private var navigation: BrainBarSettingsNavigation

    static let width: CGFloat = 176

    init(panelState: BrainBarDashboardPanelState) {
        self.panelState = panelState
        navigation = panelState.settingsNavigation
    }

    var body: some View {
        let selection = panelState.sidebarSelection
        VStack(alignment: .leading, spacing: 5) {
            row(.dashboard, selection: selection)
            Text("Settings")
                .font(.system(size: 10, weight: .semibold))
                .tracking(0.6)
                .textCase(.uppercase)
                .foregroundStyle(Color.brainBarTextMuted)
                .padding(.horizontal, 11)
                .padding(.top, 14)
                .padding(.bottom, 2)
            ForEach(BrainBarSidebarItem.allCases.filter { $0 != .dashboard }) { item in
                row(item, selection: selection)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .frame(width: Self.width)
        .frame(maxHeight: .infinity, alignment: .top)
        .background(Color.brainBarGlassSecondary)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("brainbar.shell.destination")
    }

    private func row(_ item: BrainBarSidebarItem, selection: BrainBarSidebarItem) -> some View {
        Button {
            panelState.select(item)
        } label: {
            Label(item.title, systemImage: item.symbol)
                .font(.system(size: 13, weight: selection == item ? .semibold : .medium))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 11)
                .padding(.vertical, 8)
                .foregroundStyle(selection == item ? Color.brainBarTextPrimary : Color.brainBarTextSecondary)
                .background(selection == item ? Color.brainBarAccent.opacity(0.22) : .clear)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selection == item ? .isSelected : [])
        .accessibilityIdentifier("brainbar.sidebar.\(item.rawValue)")
    }
}
#endif

private struct BrainBarHeaderRefreshControls: View {
    @ObservedObject private var collector: StatsCollector

    init(collector: StatsCollector) {
        self.collector = collector
    }

    var body: some View {
        Button {
            collector.manualRefresh()
        } label: {
            Label("Refresh now", systemImage: "arrow.clockwise")
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .keyboardShortcut("r", modifiers: .command)
        .disabled(collector.isManualRefreshInProgress)
        .help("Refresh dashboard now")

        if collector.isManualRefreshInProgress {
            ProgressView()
                .controlSize(.small)
                .frame(width: 16, height: 16)
        }
    }
}

private struct BrainBarAppControlMenu: View {
    let databasePath: String?
    @State private var showRestartConfirmation = false
    @State private var showQuitConfirmation = false

    var body: some View {
        Menu {
            Button("Settings...") {
                BrainBarSettingsActions.openSettingsWindow(databasePath: databasePath)
            }
            Divider()
            Button("Restart BrainBar") {
                showRestartConfirmation = true
            }
            Button("Quit BrainBar") {
                showQuitConfirmation = true
            }
        } label: {
            Image(systemName: "power")
                .frame(width: 18, height: 18)
        }
        .menuStyle(.borderlessButton)
        .controlSize(.small)
        .help("Restart or quit BrainBar")
        .accessibilityIdentifier("brainbar.shell.power")
        .confirmationDialog(
            "Restart BrainBar?",
            isPresented: $showRestartConfirmation,
            titleVisibility: .visible
        ) {
            Button("Restart BrainBar", role: .destructive) {
                BrainBarProcessControl.restart()
            }
        } message: {
            Text("The menu bar app will close and relaunch.")
        }
        .confirmationDialog(
            "Quit BrainBar?",
            isPresented: $showQuitConfirmation,
            titleVisibility: .visible
        ) {
            Button("Quit BrainBar", role: .destructive) {
                BrainBarProcessControl.quit()
            }
        } message: {
            Text("Quick capture and dashboard access will be unavailable until BrainBar is opened again.")
        }
    }
}

private struct BrainBarDashboardView: View {
    @ObservedObject var collector: StatsCollector
    let workspace: any BrainBarWorkspaceActing
    let receiptStore: BrainBarOperationReceipts
    let hotkeyStatus: String
    var dbPath: String? = nil
    var observabilityResult: ObservabilityReadResult? = nil
    var observabilityCadenceOverride: ObservabilityCadence? = nil
    var referenceNow: Date? = nil
    var backupReferenceNow: Date? = nil
    var calendar: Calendar = .current
    var locale: Locale = .current
    var jobAttentionReasons: [String] = []
    var jobsChecking: Bool = false
    var statusVerdict: BrainBarStatusVerdict? = nil
    var healthVerdict: BrainBarHealthVerdict? = nil
    var vectorScan: BrainBarVectorScan? = nil
    var maintenanceNeedsAttention = false
    @ObservedObject var panelState: BrainBarDashboardPanelState

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.brainBarDriveAuth) private var driveAuth
    @Environment(\.brainBarMaintenanceRetry) private var maintenanceRetry
    @State private var previousAllCommitBuckets: [Int] = []
    @State private var previousWriteBuckets: [Int] = []
    @State private var previousWatcherBuckets: [Int] = []
    @State private var allCommitPulseRevision = 0
    @State private var writePulseRevision = 0
    @State private var watcherPulseRevision = 0
    @State private var selectedTimeframe: PipelineTimeframe = .live
    @State private var vectorSignalDetailExpanded = false
    @State private var vectorSignalRootFrame: CGRect = .zero
    @State private var liveObservabilityResult: ObservabilityReadResult = .unreadable("Loading observability data.")
    private var observabilityCadence: ObservabilityCadence {
        observabilityCadenceOverride ?? ObservabilityReader.installedHealthCheckCadence
    }
    @State private var vectorDetailHeight: CGFloat = 0
    @State private var ingestHelpPresented = false
    @State private var lastSearchReceipt: BrainBarOperationReceipt?
    @State private var lastIngestReceipt: BrainBarOperationReceipt?
    @State private var receiptDisplayNow = Date()

    private var pipelineStats: BrainDatabase.DashboardStats {
        guard selectedTimeframe != .live,
              let buckets = collector.windowedBuckets,
              collector.windowedBucketsWindowMinutes == selectedTimeframe.windowMinutes else {
            return collector.stats
        }
        return collector.stats.withWindowedPipelineBuckets(buckets)
    }

    private var displayedTimeframe: PipelineTimeframe {
        PipelineTimeframe.truthfulDisplay(
            selected: selectedTimeframe,
            loadedWindowMinutes: collector.windowedBucketsWindowMinutes
        )
    }

    private var pipelineFlowSummary: DashboardFlowSummary {
        DashboardFlowSummary.derive(daemon: collector.daemon, stats: pipelineStats, now: currentNow)
    }

    private var flowSummary: DashboardFlowSummary {
        DashboardFlowSummary.derive(daemon: collector.daemon, stats: collector.stats, now: currentNow)
    }

    private var signalCoverageError: String? {
        collector.lastSignalCoverageError
            ?? (collector.stats.signalCoverageIsAvailable ? nil : collector.lastFetchError)
    }

    private var vectorSignal: BrainBarSignalCoverage {
        BrainBarSignalCoverage(
            name: "Vector",
            indexedCount: collector.stats.vectorIndexedChunkCount,
            totalCount: collector.stats.signalEligibleChunkCount,
            backlogCount: collector.stats.vectorBacklogCount,
            coveragePercent: collector.stats.vectorCoveragePercent,
            isAvailable: collector.vectorCheck.isFresh(now: currentNow),
            isRefreshing: collector.isSignalCoverageRefreshing,
            lastError: signalCoverageError,
            locale: locale,
            accentColor: .brainBarSignalVector,
            showsDetail: true,
            vectorNetDrainRatePerHour: collector.stats.vectorNetDrainRatePerHour,
            vectorBacklogETAHours: collector.stats.vectorBacklogETAHours,
            vectorSummary: collector.vectorCheckForPresentation.summary(now: currentNow),
            vectorSample: vectorScan?.detail, vectorError: collector.lastSignalCoverageError
        )
    }

    /// The job alert (#1031) the attention list shows: its shown text, the job's raw reason (the
    /// key lookup needs it unsanitized) and the document it came from.
    private var jobAlert: (text: String, reason: String, document: ObservabilityDocument)? {
        guard case let .readable(document) = effectiveObservabilityResult,
              let reason = BrainBarJobAlerts.rawReason(document) else { return nil }
        let status = ObservabilityPresentation.backupStatus(for: document.backups, locale: locale, now: currentBackupNow)
        guard status.errorIsJobAlert, let error = status.error, error.tone == .red else { return nil }
        return (error.text, reason, document)
    }

#if BRAINBAR_UI
    private func showJobAlertLog(_ alert: (text: String, reason: String, document: ObservabilityDocument)) {
        BrainBarJobAlerts.showLog(
            for: alert.document, paths: .live(databasePath: alert.document.dbPath),
            workspace: workspace, panelState: panelState
        )
    }
#endif

    private var effectiveObservabilityResult: ObservabilityReadResult {
        if let observabilityResult { return observabilityResult }
        guard dbPath != nil else { return .unreadable("Database path unavailable.") }
        return liveObservabilityResult
    }

    private var heroPresentation: BrainBarHeroPresentation {
        let backupTruth = BrainBarHeroBackupTruth.derive(
            from: effectiveObservabilityResult,
            now: currentBackupNow,
            cadence: observabilityCadence
        )
        return BrainBarHeroPresentation.derive(
            flow: flowSummary,
            stats: collector.stats,
            backupTruth: backupTruth,
            locale: locale,
            statusVerdict: statusVerdict
        )
    }

    private var currentNow: Date { referenceNow ?? Date() }
    private var currentBackupNow: Date { backupReferenceNow ?? currentNow }

    fileprivate var onePagePresentation: BrainBarOnePagePresentation {
        BrainBarOnePagePresentation.derive(
            snapshotFreshness: collector.snapshotFreshnessState,
            hero: heroPresentation,
            observability: effectiveObservabilityResult,
            stats: collector.stats,
            agentActivity: collector.agentActivity,
            now: currentNow,
            jobAttentionReasons: jobAttentionReasons, jobsChecking: jobsChecking,
            calendar: calendar,
            locale: locale,
            observabilityCadence: observabilityCadence, backupNow: currentBackupNow,
            statusVerdict: statusVerdict
        )
    }

    var body: some View {
        GeometryReader { proxy in
            let layout = BrainBarDashboardLayout(containerSize: proxy.size)

            ZStack(alignment: .topLeading) {
                ScrollView(.vertical, showsIndicators: false) {
                    VStack(alignment: .leading, spacing: layout.sectionSpacing) {
                        statusStrip
                        if let driveAuth {
                            BrainBarDriveAuthBanner(model: driveAuth)
                        }
                        summaryTiles(layout: layout)
                        ingestBand(layout: layout)
                        diagnostics(layout: layout)
                    }
                    .padding(layout.outerPadding)
                    .frame(maxWidth: layout.maxContentWidth, alignment: .topLeading)
                    .frame(maxWidth: .infinity, alignment: .top)
                    .focusSection()
                    .background(GeometryReader { proxy in
                        Color.clear.preference(key: BrainBarDashboardHeightKey.self, value: proxy.size.height)
                    })
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                .accessibilityIdentifier("brainbar.dashboard.scroll")
            }
            .coordinateSpace(name: BrainBarVectorSignalCoordinateSpace.root)
            .onPreferenceChange(BrainBarVectorSignalRootFrameKey.self) { frame in
                MainActor.assumeIsolated {
                    vectorSignalRootFrame = frame
                }
            }
            .overlay(alignment: .topLeading) {
                // Gate on the PARENT too: nothing resets signalCoverageExpanded or
                // vectorSignalDetailExpanded when Details collapses, so without this the
                // backlog popover floats over a closed section.
                if panelState.detailsExpanded, panelState.signalCoverageExpanded, vectorSignalDetailExpanded,
                   vectorSignalRootFrame != .zero {
                    BrainBarVectorSignalDetail(signal: vectorSignal, compact: layout.compactCards)
                        .frame(width: vectorDetailWidth(layout: layout), alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .background(
                            GeometryReader { geo in
                                Color.clear.preference(
                                    key: BrainBarVectorDetailHeightKey.self,
                                    value: geo.size.height
                                )
                            }
                        )
                        .offset(
                            x: vectorDetailXOffset(layout: layout),
                            y: vectorDetailYOffset(layout: layout, containerHeight: proxy.size.height)
                        )
                        .shadow(color: .brainBarBlack.opacity(0.55), radius: 22, y: 12)
                        .shadow(color: .brainBarBlack.opacity(0.30), radius: 6, y: 2)
                        .transition(vectorDetailTransition)
                        .zIndex(vectorSignalDetailExpanded ? 30 : 0)
                }
            }
            .onPreferenceChange(BrainBarVectorDetailHeightKey.self) { height in
                MainActor.assumeIsolated {
                    if height > 0 {
                        vectorDetailHeight = height
                    }
                }
            }
        }
        .onPreferenceChange(BrainBarDashboardHeightKey.self) { height in
            panelState.dashboardHeight = height
        }
#if DEBUG
        .onPreferenceChange(BrainBarSummaryTileHeightKey.self) { heights in
            panelState.renderedSummaryTileHeights = heights
        }
        .onPreferenceChange(BrainBarCardSizeKey.self) { sizes in
            panelState.renderedCardSizes = sizes
        }
#endif
        .onAppear {
            receiptStore.reload()
            receiptDisplayNow = referenceNow ?? Date()
            lastSearchReceipt = receiptStore.search
            lastIngestReceipt = receiptStore.ingest
            previousAllCommitBuckets = collector.stats.recentActivityBuckets
            previousWriteBuckets = collector.stats.recentAgentWriteBuckets
            previousWatcherBuckets = collector.stats.recentWatcherWriteBuckets
        }
        .onChange(of: referenceNow) { _, now in
            receiptDisplayNow = now ?? Date()
        }
        .onReceive(NotificationCenter.default.publisher(for: BrainBarOperationReceipts.changed)
            .receive(on: DispatchQueue.main)) { _ in
            lastSearchReceipt = receiptStore.search
            lastIngestReceipt = receiptStore.ingest
        }
        .onReceive(Timer.publish(every: 1, on: .main, in: .common).autoconnect()) { _ in
            receiptStore.reload()
            if lastSearchReceipt != receiptStore.search { lastSearchReceipt = receiptStore.search }
            if lastIngestReceipt != receiptStore.ingest { lastIngestReceipt = receiptStore.ingest }
            if referenceNow == nil {
                let now = Date()
                if Int(now.timeIntervalSince1970 / 60) != Int(receiptDisplayNow.timeIntervalSince1970 / 60) {
                    receiptDisplayNow = now
                }
            }
        }
        .onChange(of: collector.stats.recentActivityBuckets) { _, newBuckets in
            if BrainBarPipelinePulseGate.shouldPulse(
                previous: previousAllCommitBuckets,
                current: newBuckets,
                timeframe: selectedTimeframe
            ) {
                allCommitPulseRevision += 1
            }
            previousAllCommitBuckets = newBuckets
        }
        .onChange(of: collector.stats.recentAgentWriteBuckets) { _, newBuckets in
            if BrainBarPipelinePulseGate.shouldPulse(
                previous: previousWriteBuckets,
                current: newBuckets,
                timeframe: selectedTimeframe
            ) {
                writePulseRevision += 1
            }
            previousWriteBuckets = newBuckets
        }
        .onChange(of: collector.stats.recentWatcherWriteBuckets) { _, newBuckets in
            if BrainBarPipelinePulseGate.shouldPulse(
                previous: previousWatcherBuckets,
                current: newBuckets,
                timeframe: selectedTimeframe
            ) {
                watcherPulseRevision += 1
            }
            previousWatcherBuckets = newBuckets
        }
        .onChange(of: selectedTimeframe) { _, timeframe in
            collector.selectTimeframe(
                windowMinutes: timeframe.windowMinutes,
                isLive: timeframe == .live
            )
        }
        .task(id: "\(maintenanceNeedsAttention)-\(Int(receiptDisplayNow.timeIntervalSince1970 / 60))") {
            if maintenanceNeedsAttention { await maintenanceRetry?.refresh() }
        }
        .task(id: dbPath) {
            guard observabilityResult == nil, let dbPath else { return }
            let url = ObservabilityReader.url(dbPath: dbPath)
            for await next in ObservabilityLiveView.Reader.watch(url: url) {
                liveObservabilityResult = next
            }
        }
    }

    private var statusStrip: some View {
        let status = onePagePresentation.status
        let attentionItems = onePagePresentation.attentionItems
        let statusColor: Color = switch status.tone {
        case .green: Color(nsColor: BrainBarDesignTokens.Colors.statusOK)
        case .amber: Color(nsColor: BrainBarDesignTokens.Colors.statusAttention)
        case .neutral: Color(nsColor: BrainBarDesignTokens.Colors.statusUnknown)
        }
        return VStack(alignment: .leading, spacing: 8) {
          HStack(alignment: .top, spacing: 9) {
            if attentionItems.isEmpty {
                BrainBarStatusDot(color: statusColor, size: 9)
                    .font(.system(size: 13, weight: .semibold))
                Text(status.headline)
                    .font(.system(size: 13, weight: .semibold))
                if let reason = status.reason {
                    Text("· \(reason)")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Color.brainBarTextSecondary)
                        .lineLimit(1)
                }
            } else {
                BrainBarDisclosureRow(
                    isExpanded: $panelState.attentionExpanded,
                    accessibilityIdentifier: "brainbar.dashboard.attention-disclosure",
                    accessibilityLabel: status.headline,
                    onAnimationCompleted: panelState.disclosureAnimationDidComplete
                ) {
                    compactAttentionList(attentionItems)
                    .padding(.top, 7)
                    .padding(.leading, 20)
                } label: {
                    HStack(spacing: 9) {
                        Circle()
                            .fill(statusColor)
                            .frame(width: 9, height: 9)
                        Text(status.headline)
                            .font(.system(size: 13, weight: .semibold))
                        Spacer(minLength: 0)
                    }
                }
            }
            Spacer(minLength: 8)

          }
            // Outside the attention disclosure: one failed night is only a notice (no attention
            // list), and a retry action must not hide behind a collapsed row.
            if let maintenanceRetry, maintenanceNeedsAttention {
                BrainBarMaintenanceRetryRow(model: maintenanceRetry)
                    .padding(.leading, 18)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            BrainBarGlassPanel(
                cornerRadius: 12,
                tint: statusColor
            )
        )
        .accessibilityIdentifier("brainbar.dashboard.status")
    }


    /// Rows past the cap scroll inside this height instead of growing the window.
    static let attentionListMaxHeight: CGFloat = 168

    /// The shared compact list (2026-11-08): three rows ranked as the menu ranks them, then
    /// "+N more" in place.
    private func compactAttentionList(_ items: [String]) -> some View {
        let compact = BrainBarCompactNotices(rows: BrainBarCompactNotices.dashboardRows(
            items, verdict: statusVerdict, health: healthVerdict))
        let showsAll = panelState.attentionShowsAll && !compact.overflow.isEmpty
        return VStack(alignment: .leading, spacing: 7) {
            if showsAll {
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 7) {
                        ForEach(Array(compact.entries.enumerated()), id: \.offset) { _, row in
                            attentionLine(row.text)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: Self.attentionListMaxHeight)
                .accessibilityIdentifier("brainbar.dashboard.attention-all")
            } else {
                ForEach(Array(compact.visible.enumerated()), id: \.offset) { _, row in
                    attentionLine(row.text)
                }
            }
            if let more = compact.overflowTitle {
                Button(showsAll ? "Show less" : more) { panelState.attentionShowsAll.toggle() }
                    .buttonStyle(.link)
                    .font(.system(size: 12, weight: .medium))
                    .accessibilityIdentifier("brainbar.dashboard.attention-more")
            }
        }
    }

    private func attentionLine(_ item: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            BrainBarStatusDot(color: Color(nsColor: BrainBarDesignTokens.Colors.statusUnknown), size: 5)
                .font(.system(size: 12, weight: .medium))
            Text(item)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Color.brainBarTextSecondary)
                .lineLimit(1)
                .truncationMode(.tail)
                .help(item)
#if BRAINBAR_UI
            if let alert = jobAlert, alert.text == item {
                Button("Show log") { showJobAlertLog(alert) }
                    .controlSize(.small)
                    .help("Opens the failed job's log. If it has no log yet, shows the logs folder.")
                if let message = panelState.jobAlertLogMessage(forReason: alert.reason) {
                    Text(message)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Color.brainBarTextMuted)
                        .accessibilityIdentifier("brainbar.dashboard.job-alert.log-message")
                }
            }
#endif
        }
    }

    private func summaryTiles(layout: BrainBarDashboardLayout) -> some View {
        Group {
            if layout.compactCards {
                VStack(spacing: layout.gridSpacing) {
                    backupTile
                    todayTile
                }
            } else {
                HStack(alignment: .top, spacing: layout.gridSpacing) {
                    backupTile
                    todayTile
                }
            }
        }
    }

    private var backupTile: some View {
        summaryTile(title: "Backups", identifier: "backups") {
            ObservabilityStatusRows(lines: onePageBackupLines, textColor: .brainBarTextPrimary)
                .font(.system(size: 13, weight: .regular))
        }
    }

    private var todayTile: some View {
        let counts = onePagePresentation
        return summaryTile(title: "Today", identifier: "memory") {
            VStack(alignment: .leading, spacing: 5) {
                Group {
                    if let indexedToday = counts.indexedToday {
                        HStack(alignment: .firstTextBaseline, spacing: 7) {
                            Text(DashboardMetricFormatter.integerString(indexedToday, locale: locale))
                                .font(.system(size: 28, weight: .semibold, design: .rounded))
                                .monospacedDigit()
                            Text("indexed today")
                                .font(.system(size: 13))
                            if let staleText = counts.indexedTodayUnavailableText {
                                Text("· \(staleText)")
                                    .font(.system(size: 11))
                                    .foregroundStyle(Color.brainBarTextSecondary)
                            }
                        }
                    } else {
                        BrainBarTodayEmptyState(text: todayUnavailableSummary(counts.indexedTodayUnavailableText),
                            isUnmeasured: counts.indexedTodayUnavailableText == "not measured yet today")
                    }
                }
                .frame(height: 52, alignment: .topLeading)
                // Gated on agentWritesCount alone: a missing indexedToday must not hide a
                // MEASURED brain_store count. One unknown never erases a known.
                Group {
                    if let writes = counts.agentWritesCount {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(alignment: .firstTextBaseline, spacing: 7) {
                                Text(DashboardMetricFormatter.integerString(writes, locale: locale))
                                    .font(.system(size: 20, weight: .semibold, design: .rounded))
                                    .monospacedDigit()
                                Text("brain_store writes (24 h)")
                                    .font(.system(size: 13))
                                    .foregroundStyle(Color.brainBarTextPrimary)
                            }
                            Text(counts.agentWritesText)
                                .font(.system(size: 11))
                                .foregroundStyle(Color.brainBarTextSecondary)
                                .lineLimit(1)
                        }
                        .help(BrainBarOnePagePresentation.agentWritesDefinitionDetail)
                        .accessibilityElement(children: .combine)
                    } else {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(Color(nsColor: BrainBarDesignTokens.Colors.statusUnknown))
                                .frame(width: 6, height: 6)
                            Text(counts.agentWritesText)
                                .font(.system(size: 11))
                                .foregroundStyle(Color.brainBarTextSecondary)
                                .lineLimit(2)
                        }
                        .help(BrainBarOnePagePresentation.agentWritesDefinitionDetail)
                    }
                }
                .frame(height: 42, alignment: .topLeading)
            }
            if let total = counts.totalIndexedChunks {
                Text("\(DashboardMetricFormatter.integerString(total, locale: locale)) total")
                    .font(.system(size: 11))
                    .monospacedDigit()
                    .foregroundStyle(Color.brainBarTextSecondary)
            }
        }
    }

    private func todayUnavailableSummary(_ text: String?) -> String {
        guard let text else { return "Unavailable" }
        return text.replacingOccurrences(of: "Indexed today unavailable: ", with: "")
    }

    private func ingestBand(layout: BrainBarDashboardLayout) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text("Ingest").font(.system(size: 13, weight: .semibold))
                        operationReceiptRow(
                            label: "Last search", value: lastSearchReceipt?.value(now: receiptDisplayNow) ?? "unavailable",
                            help: "Most recent brain_search handled by BrainBar."
                        )
                    }
                    operationReceiptRow(
                        label: "Last store", value: lastIngestReceipt?.value(now: receiptDisplayNow) ?? "unavailable",
                        help: "Most recent brain_store handled by BrainBar; excludes watcher ingestion and deferred replay."
                    )
                }
                Spacer(minLength: 8)
                BrainBarSharedTimeframeSelector(
                selection: Binding(
                    get: { displayedTimeframe },
                    set: {
                        if selectedTimeframe == $0 {
                            collector.selectTimeframe(
                                windowMinutes: $0.windowMinutes,
                                isLive: $0 == .live
                            )
                        } else {
                            selectedTimeframe = $0
                        }
                    }
                ),
                isLoading: collector.isWindowedBucketsLoading,
                loadError: collector.windowedBucketsError
            )
                BrainBarKeyboardFocusButton {
                    ingestHelpPresented.toggle()
                } label: {
                    Image(systemName: "questionmark.circle")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 24, height: 24)
                }
                .help("How ingest charts are measured")
                .popover(isPresented: $ingestHelpPresented) {
                    Text("Each chart has its own scale. Source-time charts count chunk rows. Watcher counts unique chunk IDs by ingest time. The final bucket is partial.")
                        .font(.system(size: 11))
                        .padding(12)
                        .frame(width: 260)
                }
            }

            brainBarIngestLaneStack(compact: layout.compactCards,
                allCommits: { ingestSeriesChart(.allCommits) },
                agentStores: { ingestSeriesChart(.agentStores) },
                jsonlWatcher: { ingestSeriesChart(.jsonlWatcher) })
        }
        .padding(16)
        .background(BrainBarDashboardCardStyle(emphasized: true))
        .brainBarCardShapeProbe("ingest")
        .accessibilityIdentifier("brainbar.dashboard.tile.ingest")
    }

    private func operationReceiptRow(label: String, value: String, help: String) -> some View {
        HStack(spacing: 6) {
            Text(label).lineLimit(1)
            Text(value).monospacedDigit().lineLimit(1)
        }
        .font(.system(size: 12))
        .foregroundStyle(Color.brainBarTextSecondary)
        .brainBarCardShapeProbe("receipt.\(label)")
        .accessibilityElement(children: .combine)
        .help(help)
#if DEBUG
        .onAppear { panelState.renderedReceiptValues[label] = value }
        .onChange(of: value) { _, value in panelState.renderedReceiptValues[label] = value }
#endif
    }

    private func ingestSeriesChart(_ series: PipelineSeries) -> some View {
        let lane = pipelineFlowSummary.lane(for: series)
        let isUnavailable = lane.evidenceStatus == .unavailable
        let isEmpty = !isUnavailable && lane.values.allSatisfy { $0 == 0 }
        let disclosure = BrainBarDashboardChartDisclosure(
            series: series,
            lane: lane,
            timeframe: displayedTimeframe
        )
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(ingestSeriesTitle(series))
                    .font(.system(size: 11))
                    .foregroundStyle(Color.brainBarTextSecondary)
                Spacer(minLength: 4)
                Text(isUnavailable ? "—" : DashboardMetricFormatter.integerString(lane.values.reduce(0, +), locale: locale))
                    .font(.system(size: 13, weight: .semibold))
                    .monospacedDigit()
            }
            BrainBarHeroSparkline(
                label: lane.sparklineLabel,
                values: isUnavailable ? Array(repeating: 0, count: lane.values.count) : lane.values,
                secondaryValues: [],
                primarySeriesLabel: nil,
                secondarySeriesLabel: nil,
                tertiaryValues: [],
                tertiarySeriesLabel: nil,
                latestBucketName: lane.latestBucketName,
                accentColor: lane.accentColor,
                secondaryAccentColor: nil,
                tertiaryAccentColor: nil,
                activityWindowMinutes: lane.activityWindowMinutes,
                fetchedAt: collector.lastDataFetchedAt ?? currentNow,
                pulseRevision: ingestPulseRevision(for: series),
                referenceValue: nil,
                metricDisclosure: disclosure.tooltipDisclosure,
                accessibilitySummary: disclosure.accessibilitySummary,
                lastBucketIsPartial: true,
                showsRestingAxes: true,
                plotsSeries: !isUnavailable && !isEmpty
            )
            .frame(height: BrainBarIngestBandLayout.plotHeight)
            .overlay {
                if isUnavailable || isEmpty {
                    HStack(spacing: 5) {
                        if isUnavailable {
                            if lane.status != .running {
                                Circle().fill(lane.status.stateTheme.theme.swiftUIColor).frame(width: 5, height: 5)
                            }
                            Text(lane.evidencePlaceholder ?? "Evidence unavailable")
                        } else {
                            Text(disclosure.emptyMessage)
                        }
                    }
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Color.brainBarTextSecondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Color.brainBarBlack.opacity(0.65), in: RoundedRectangle(cornerRadius: 6))
                        .allowsHitTesting(false)
                }
            }
            if let help = disclosure.visibleHelp {
                Text(help)
                    .font(.system(size: 10))
                    .foregroundStyle(Color.brainBarTextSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .brainBarCardShapeProbe("ingest.\(series.rawValue)")
        .accessibilityIdentifier(disclosure.accessibilityIdentifier)
        .accessibilityLabel(disclosure.accessibilitySummary)
    }

    private func ingestPulseRevision(for series: PipelineSeries) -> Int {
        switch series {
        case .allCommits: allCommitPulseRevision
        case .agentStores: writePulseRevision
        case .jsonlWatcher: watcherPulseRevision
        }
    }

    private func ingestSeriesTitle(_ series: PipelineSeries) -> String {
        switch series {
        case .allCommits: "All chunks · chunk rows"
        case .agentStores: "Saved memories · chunk rows"
        case .jsonlWatcher: "Watcher · unique chunk IDs"
        }
    }

    private func summaryTile<Content: View>(
        title: String,
        identifier: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            content()
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .fixedSize(horizontal: false, vertical: true)
        .padding(16)
        .background(BrainBarDashboardCardStyle(emphasized: true))
        .brainBarCardShapeProbe("summary.\(identifier)")
#if DEBUG
        .background(
            GeometryReader { proxy in
                Color.clear.preference(
                    key: BrainBarSummaryTileHeightKey.self,
                    value: [identifier: proxy.size.height]
                )
            }
        )
#endif
        .accessibilityIdentifier("brainbar.dashboard.tile.\(identifier)")
    }

    private var onePageBackupLines: [ObservabilityStatusLine] {
        onePagePresentation.backupLines
    }

    private func signalCoveragePanel(layout: BrainBarDashboardLayout) -> some View {
        BrainBarSignalCoveragePanel(
            stats: collector.stats,
            compact: layout.compactCards,
            isRefreshing: collector.isSignalCoverageRefreshing,
            lastError: signalCoverageError,
            textMeasuredAt: collector.lastTextCoverageMeasuredAt,
            locale: locale, vectorCheck: collector.vectorCheck, presentationCheck: collector.vectorCheckForPresentation, now: currentNow,
            isExpanded: $panelState.signalCoverageExpanded,
            isVectorDetailExpanded: $vectorSignalDetailExpanded,
            onAnimationCompleted: panelState.disclosureAnimationDidComplete
        )
    }

    private func vectorDetailXOffset(layout: BrainBarDashboardLayout) -> CGFloat {
        max(layout.outerPadding, vectorSignalRootFrame.minX)
    }

    private func vectorDetailYOffset(layout: BrainBarDashboardLayout, containerHeight: CGFloat) -> CGFloat {
        BrainBarVectorDetailLayout.yOffset(
            anchorMaxY: vectorSignalRootFrame.maxY,
            gap: layout.compactCards ? 8 : 10,
            detailHeight: vectorDetailHeight,
            containerHeight: containerHeight,
            padding: layout.outerPadding
        )
    }

    private func vectorDetailWidth(layout: BrainBarDashboardLayout) -> CGFloat {
        max(layout.compactCards ? 150 : 170, vectorSignalRootFrame.width)
    }

    private var vectorDetailTransition: AnyTransition {
        // NOTE: deliberately NOT using RevealClip here. RevealClip masks the popover
        // to height*progress; the height-measurement re-render (BrainBarVectorDetailHeightKey)
        // interrupts the insertion animation, leaving progress < 1 → the popover renders
        // CLIPPED to a partial height with empty space below it (Etan live-QA 2026-06-20).
        // A plain opacity (+ subtle slide on removal) can never clip the content height.
        if reduceMotion {
            .opacity
        } else {
            .asymmetric(
                insertion: .opacity,
                removal: .opacity.combined(with: .offset(y: -6))
            )
        }
    }

    @ViewBuilder
    private func diagnostics(layout: BrainBarDashboardLayout) -> some View {
        let activityRows = [
            ("Indexed in window", flowSummary.allCommits.volumeText),
            ("Agent writes (24 h)", onePagePresentation.agentWritesDetailText(locale: locale)),
            ("DB size", ByteCountFormatter.string(
                fromByteCount: collector.stats.databaseSizeBytes,
                countStyle: .file
            )),
        ]
        let runtimeRows = [
            ("Daemon", daemonSummary),
            ("Agents", collector.agentActivity.runtimeRowText),
            ("State", collector.state.label),
            ("Hotkey", hotkeyStatus.replacingOccurrences(of: "Hotkey ", with: "")),
            ("Last seen", daemonLastSeenSummary),
        ]

        VStack(alignment: .leading, spacing: 12) {
            BrainBarDisclosureRow(
                isExpanded: $panelState.detailsExpanded,
                accessibilityIdentifier: "brainbar.dashboard.runtime-disclosure",
                accessibilityLabel: "Details",
                retainsContentWhenCollapsed: true,
                onAnimationCompleted: panelState.disclosureAnimationDidComplete
            ) {
                VStack(alignment: .leading, spacing: 14) {
                    signalCoveragePanel(layout: layout)
                        .onChange(of: panelState.detailsExpanded, initial: true) { _, shown in
                            collector.setShowsTextCoverage(shown)
                        }
                        .onDisappear { collector.setShowsTextCoverage(false) }
                    if layout.diagnosticColumns == 2 {
                        HStack(alignment: .top, spacing: 24) {
                            BrainBarDefinitionList(title: "Activity", rows: activityRows)
                            BrainBarDefinitionList(
                                title: "Runtime",
                                rows: runtimeRows,
                                footnote: AgentActivitySnapshot.countingDefinition
                            )
                        }
                    } else {
                        VStack(spacing: 16) {
                            BrainBarDefinitionList(title: "Activity", rows: activityRows)
                            BrainBarDefinitionList(
                                title: "Runtime",
                                rows: runtimeRows,
                                footnote: AgentActivitySnapshot.countingDefinition
                            )
                        }
                    }
                }
                .padding(.top, 8)
            } label: {
                Text("Details")
                    .font(.system(size: 14, weight: .semibold))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(
            BrainBarGlassPanel(cornerRadius: layout.panelCornerRadius, tint: .brainBarAccentViolet)
        )
    }

    private var daemonSummary: String {
        DaemonRuntimeRows.daemonText(collector: collector)
    }

    private var daemonLastSeenSummary: String {
        DaemonRuntimeRows.lastSeenText(lastAnswerAt: collector.lastDaemonAnswerAt, now: currentNow)
    }
}

struct BrainBarTodayEmptyState: View {
    let text: String
    let isUnmeasured: Bool

    var body: some View {
        Text(text).font(.system(size: 13))
            .foregroundStyle(isUnmeasured ? Color.brainBarTextSecondary
                : Color(nsColor: BrainBarDesignTokens.Colors.statusAttention))
            .lineLimit(1)
    }
}

struct BrainBarDefinitionList: View {
    let title: String
    let rows: [(String, String)]
    var footnote: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
                .padding(.bottom, 5)
            ForEach(Array(rows.enumerated()), id: \.offset) { index, row in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(row.0)
                        .font(.system(size: 11))
                        .foregroundStyle(Color.brainBarTextSecondary)
                    Spacer(minLength: 8)
                    Text(row.1)
                        .font(.system(size: 13, weight: .semibold))
                        .monospacedDigit()
                        .foregroundStyle(DaemonRuntimeRows.isAttention(row.1)
                            ? Color(nsColor: BrainBarDesignTokens.Colors.statusAttention)
                            : Color.brainBarTextPrimary)
                        .multilineTextAlignment(.trailing)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(minHeight: 24)
                if index < rows.count - 1 {
                    Rectangle().fill(Color.brainBarBorderSoft).frame(height: 0.5)
                }
            }
            if let footnote {
                Text(footnote)
                    .font(.system(size: 10))
                    .foregroundStyle(Color.brainBarTextSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 6)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .brainBarCardShapeProbe(title.lowercased())
    }
}

private struct BrainBarKeyboardFocusButton<Label: View>: View {
    let action: () -> Void
    @ViewBuilder let label: () -> Label
    @FocusState private var isFocused: Bool
    @State private var interaction = BrainBarDisclosureInteractionState()

    var body: some View {
        Button {
            _ = interaction.activate(isExpanded: false, source: .current())
            action()
        } label: {
            label().contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .focused($isFocused)
        .overlay {
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .stroke(Color.accentColor, lineWidth: 2)
                .opacity(interaction.showsKeyboardFocusRing && isFocused ? 1 : 0)
        }
        .onChange(of: isFocused) { _, focused in
            interaction.registerFocusChange(isFocused: focused, source: .current())
        }
    }
}

enum BrainBarDisclosureActivationSource: Equatable {
    case pointer
    case keyboard

    @MainActor
    static func current(event: NSEvent? = NSApp.currentEvent) -> Self {
        switch event?.type {
        case .leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp,
             .otherMouseDown, .otherMouseUp:
            return .pointer
        default:
            // Keyboard focus changes and accessibility actions do not always
            // retain a key event, so the non-pointer fallback must stay visible.
            return .keyboard
        }
    }
}

struct BrainBarDisclosureInteractionState {
    private(set) var showsKeyboardFocusRing = false

    mutating func activate(
        isExpanded: Bool,
        source: BrainBarDisclosureActivationSource
    ) -> Bool {
        showsKeyboardFocusRing = source == .keyboard
        return !isExpanded
    }

    mutating func registerFocusChange(
        isFocused: Bool,
        source: BrainBarDisclosureActivationSource
    ) {
        showsKeyboardFocusRing = isFocused && source == .keyboard
    }
}

private struct BrainBarDisclosureRow<Label: View, Content: View>: View {
    @Binding var isExpanded: Bool
    let accessibilityIdentifier: String
    let accessibilityLabel: String
    let chevronPlacement: BrainBarDisclosureChevronPlacement
    let focusStateOverride: Bool?
    let retainsContentWhenCollapsed: Bool
    let onAnimationCompleted: () -> Void
    @ViewBuilder let content: () -> Content
    @ViewBuilder let label: () -> Label

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @FocusState private var isFocused: Bool
    @State private var interaction: BrainBarDisclosureInteractionState
    @State private var expansionProgress: CGFloat
    @State private var isAnimatingExpansion = false

    init(
        isExpanded: Binding<Bool>,
        accessibilityIdentifier: String,
        accessibilityLabel: String,
        chevronPlacement: BrainBarDisclosureChevronPlacement = .leading,
        focusStateOverride: Bool? = nil,
        initialInteraction: BrainBarDisclosureInteractionState = .init(),
        retainsContentWhenCollapsed: Bool = false,
        onAnimationCompleted: @escaping () -> Void = {},
        @ViewBuilder content: @escaping () -> Content,
        @ViewBuilder label: @escaping () -> Label
    ) {
        _isExpanded = isExpanded
        self.accessibilityIdentifier = accessibilityIdentifier
        self.accessibilityLabel = accessibilityLabel
        self.chevronPlacement = chevronPlacement
        self.focusStateOverride = focusStateOverride
        self.retainsContentWhenCollapsed = retainsContentWhenCollapsed
        self.onAnimationCompleted = onAnimationCompleted
        _interaction = State(initialValue: initialInteraction)
        _expansionProgress = State(initialValue: isExpanded.wrappedValue ? 1 : 0)
        self.content = content
        self.label = label
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                let nextExpansion = interaction.activate(
                    isExpanded: isExpanded,
                    source: .current()
                )
                beginExpansionTransition(to: nextExpansion)
            } label: {
                HStack(spacing: 8) {
                    if chevronPlacement == .leading { disclosureChevron }
                    label()
                    if chevronPlacement == .trailing { disclosureChevron }
                }
                .padding(.vertical, 4)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .focusEffectDisabled()
            .focused($isFocused)
            .overlay {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .stroke(Color.accentColor, lineWidth: 2)
                    .opacity(focusRingIsVisible ? 1 : 0)
            }
            .onChange(of: isFocused) { _, focused in
                interaction.registerFocusChange(isFocused: focused, source: .current())
            }
            .accessibilityLabel(accessibilityLabel)
            .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
            .accessibilityHint(isExpanded ? "Collapse" : "Expand")
            .accessibilityIdentifier(accessibilityIdentifier)

            if retainsContentWhenCollapsed {
                BrainBarDisclosureContentLayout(
                    progress: isAnimatingExpansion ? expansionProgress : (isExpanded ? 1 : 0)
                ) {
                    content()
                }
                .clipShape(Rectangle().inset(by: (isExpanded && !isAnimatingExpansion) ? -24 : 0))
                .allowsHitTesting(isExpanded)
                .accessibilityHidden(!isExpanded)
                .disabled(!isExpanded)
            } else if isExpanded, !isAnimatingExpansion {
                content()
            } else if isAnimatingExpansion {
                BrainBarDisclosureContentLayout(progress: expansionProgress) {
                    content()
                }
                .clipped()
                .allowsHitTesting(isExpanded)
                .accessibilityHidden(!isExpanded)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .onChange(of: isExpanded) { _, expanded in
            guard !isAnimatingExpansion else { return }
            expansionProgress = expanded ? 1 : 0
        }
    }

    private var focusRingIsVisible: Bool {
        interaction.showsKeyboardFocusRing && (focusStateOverride ?? isFocused)
    }

    private var disclosureChevron: some View {
        Image(systemName: "chevron.right")
            .font(.system(size: 9, weight: .bold))
            .frame(width: 12, height: 12)
            .rotationEffect(.degrees(isExpanded ? 90 : 0))
    }

    private func beginExpansionTransition(to expanded: Bool) {
        guard !isAnimatingExpansion else { return }

        let direction: BrainBarDisclosureAnimation.Direction = expanded ? .open : .close
        let animation = BrainBarDisclosureAnimation.animation(for: direction, reduceMotion: reduceMotion)
        let targetProgress: CGFloat = expanded ? 1 : 0

        guard animation != nil else {
            isExpanded = expanded
            expansionProgress = targetProgress
            onAnimationCompleted()
            return
        }

        isAnimatingExpansion = true
        expansionProgress = expanded ? 0 : 1
        DispatchQueue.main.async {
            withAnimation(animation, completionCriteria: .logicallyComplete) {
                isExpanded = expanded
                expansionProgress = targetProgress
            } completion: {
                isAnimatingExpansion = false
                onAnimationCompleted()
            }
        }
    }
}

enum BrainBarDisclosureChevronPlacement {
    case leading
    case trailing
}

private struct BrainBarDisclosureContentLayout: Layout {
    var progress: CGFloat
    nonisolated var animatableData: CGFloat {
        get { progress }
        set { progress = newValue }
    }

    func sizeThatFits(
        proposal: ProposedViewSize,
        subviews: Subviews,
        cache: inout ()
    ) -> CGSize {
        guard let subview = subviews.first else { return .zero }
        let expandedSize = subview.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil))
        return CGSize(
            width: proposal.width ?? expandedSize.width,
            height: BrainBarDisclosureAnimation.containerHeight(
                progress: progress,
                collapsedContainerHeight: 0,
                expandedContainerHeight: expandedSize.height
            )
        )
    }

    func placeSubviews(
        in bounds: CGRect,
        proposal: ProposedViewSize,
        subviews: Subviews,
        cache: inout ()
    ) {
        guard let subview = subviews.first else { return }
        let expandedSize = subview.sizeThatFits(ProposedViewSize(width: bounds.width, height: nil))
        subview.place(
            at: bounds.origin,
            anchor: .topLeading,
            proposal: ProposedViewSize(width: bounds.width, height: expandedSize.height)
        )
    }
}

enum BrainBarDisclosureRowPreview {
    @MainActor
    static func make(focusSource: BrainBarDisclosureActivationSource) -> some View {
        var interaction = BrainBarDisclosureInteractionState()
        interaction.registerFocusChange(isFocused: true, source: focusSource)
        return BrainBarDisclosureRow(
            isExpanded: .constant(false),
            accessibilityIdentifier: "brainbar.preview.disclosure",
            accessibilityLabel: "Details",
            focusStateOverride: true,
            initialInteraction: interaction
        ) {
            EmptyView()
        } label: {
            Text("Details")
                .font(.system(size: 14, weight: .semibold))
        }
        .padding(12)
        .frame(width: 320, height: 64)
        .background(Color(red: 0.08, green: 0.10, blue: 0.15))
        .environment(\.colorScheme, .dark)
    }
}

private struct BrainBarDashboardHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) { value = max(value, nextValue()) }
}

#if DEBUG
private struct BrainBarSummaryTileHeightKey: PreferenceKey {
    static let defaultValue: [String: CGFloat] = [:]

    static func reduce(value: inout [String: CGFloat], nextValue: () -> [String: CGFloat]) {
        value.merge(nextValue(), uniquingKeysWith: max)
    }
}

private struct BrainBarCardSizeKey: PreferenceKey {
    static let defaultValue: [String: CGSize] = [:]

    static func reduce(value: inout [String: CGSize], nextValue: () -> [String: CGSize]) {
        value.merge(nextValue(), uniquingKeysWith: { _, latest in latest })
    }
}
#endif

private extension View {
    @ViewBuilder
    func brainBarCardShapeProbe(_ identifier: String) -> some View {
#if DEBUG
        background(GeometryReader { proxy in
            Color.clear.preference(key: BrainBarCardSizeKey.self, value: [identifier: proxy.size])
        })
#else
        self
#endif
    }
}

private struct BrainBarSnapshotFreshnessBanner: View {
    let state: SnapshotFreshnessState
    let lastGoodFetchedAt: Date?
    let heartbeatText: String?
    let isHeartbeatAheadOfStats: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    stateLabel
                    Text(dataAgeText)
                    Text(lastGoodText)
                    Spacer(minLength: 8)
                    heartbeatLabel
                }

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 10) {
                        stateLabel
                        Text(dataAgeText)
                        Spacer(minLength: 0)
                    }
                    Text(lastGoodText)
                    heartbeatLabel
                }
            }

            if let errorMessage {
                Text("Current error: \(errorMessage)")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(stateColor)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .font(.system(size: 11, weight: .semibold))
        .monospacedDigit()
        .foregroundStyle(Color.brainBarTextSecondary)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(
            RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                .fill(stateColor.opacity(isAttentionState ? 0.14 : 0.07))
        )
        .overlay(
            RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                .stroke(stateColor.opacity(isAttentionState ? 0.48 : 0.22), lineWidth: 1)
        )
        .accessibilityElement(children: .combine)
        .accessibilityLabel(accessibilitySummary)
        .accessibilityIdentifier("brainbar.dashboard.freshness")
        .help(accessibilitySummary)
    }

    private var stateLabel: some View {
        Label(state.label, systemImage: stateSymbol)
            .font(.system(size: 11, weight: .bold))
            .foregroundStyle(stateColor)
    }

    @ViewBuilder
    private var heartbeatLabel: some View {
        if let heartbeatText {
            Text("Collector heartbeat: \(heartbeatText)\(isHeartbeatAheadOfStats ? " · refreshing" : "")")
                .foregroundStyle(Color.brainBarTextSecondary.opacity(0.78))
                .lineLimit(1)
        }
    }

    private var dataAgeText: String {
        guard let ageSeconds = state.ageSeconds else { return "Data age: not yet available" }
        return "Data age: \(ageLabel(ageSeconds))"
    }

    private var lastGoodText: String {
        guard let lastGoodFetchedAt else { return "Last good: none yet" }
        return "Last good: \(DashboardMetricFormatter.absoluteTimeString(lastGoodFetchedAt))"
    }

    private var errorMessage: String? {
        guard case .error(let message, _) = state else { return nil }
        return message
    }

    private var isAttentionState: Bool {
        switch state {
        case .stale, .error:
            return true
        case .loading, .live:
            return false
        }
    }

    private var stateColor: Color {
        switch state {
        case .loading:
            return BrainBarStateTheme.loading.theme.swiftUIColor
        case .live:
            return BrainBarStateTheme.active.theme.swiftUIColor
        case .stale:
            return BrainBarStateTheme.degraded.theme.swiftUIColor
        case .error:
            return BrainBarStateTheme.error.theme.swiftUIColor
        }
    }

    private var stateSymbol: String {
        switch state {
        case .loading: return "arrow.clockwise"
        case .live: return "checkmark.circle.fill"
        case .stale: return "clock.badge.exclamationmark"
        case .error: return "exclamationmark.triangle.fill"
        }
    }

    private var accessibilitySummary: String {
        var parts = [state.label, dataAgeText, lastGoodText]
        if let errorMessage {
            parts.append("Current error: \(errorMessage)")
        }
        if let heartbeatText {
            parts.append("Collector heartbeat: \(heartbeatText)")
        }
        return parts.joined(separator: ". ")
    }

    private func ageLabel(_ seconds: Int) -> String {
        if seconds < 60 { return "\(seconds)s" }
        let minutes = seconds / 60
        let remainder = seconds % 60
        return remainder == 0 ? "\(minutes)m" : "\(minutes)m \(remainder)s"
    }
}

private struct RevealClip: ViewModifier, Animatable {
    var progress: CGFloat          // 0 = collapsed, 1 = full height
    nonisolated var animatableData: CGFloat { get { progress } set { progress = newValue } }
    func body(content: Content) -> some View {
        content
            .frame(maxWidth: .infinity, alignment: .top)
            .mask(alignment: .top) {
                GeometryReader { geo in
                    Color.black.frame(height: geo.size.height * max(0, min(progress, 1)), alignment: .top)
                }
            }
    }
}

private enum BrainBarVectorSignalCoordinateSpace {
    static let root = "BrainBarRoot"
}

private struct BrainBarVectorSignalRootFrameKey: PreferenceKey {
    static let defaultValue: CGRect = .zero

    static func reduce(value: inout CGRect, nextValue: () -> CGRect) {
        let next = nextValue()
        if next != .zero {
            value = next
        }
    }
}

private struct BrainBarVectorDetailHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        let next = nextValue()
        if next > 0 {
            value = next
        }
    }
}

/// Positioning math for the Vector "see under the hood" popover. Kept as a pure,
/// testable function so the clamp logic can't silently regress to clipping.
enum BrainBarVectorDetailLayout {
    /// Y offset for the popover within the dashboard container. Prefers sitting just
    /// below the anchor (`anchorMaxY + gap`), but clamps upward so the full popover
    /// height stays within `containerHeight - padding` — it pops OVER the content
    /// above rather than overflowing and clipping at the bottom edge. Falls back to
    /// the preferred offset until the popover height has been measured.
    static func yOffset(
        anchorMaxY: CGFloat,
        gap: CGFloat,
        detailHeight: CGFloat,
        containerHeight: CGFloat,
        padding: CGFloat
    ) -> CGFloat {
        let preferred = anchorMaxY + gap
        guard detailHeight > 0, containerHeight > 0 else { return preferred }
        let highestTop = max(padding, containerHeight - padding - detailHeight)
        return min(preferred, highestTop)
    }
}

private struct BrainBarSignalCoveragePanel: View {
    let stats: BrainDatabase.DashboardStats
    let compact: Bool
    let isRefreshing: Bool
    let lastError: String?
    var textMeasuredAt: Date? = nil
    let locale: Locale
    var vectorCheck: BrainBarVectorCheck? = nil
    var presentationCheck: BrainBarVectorCheck? = nil
    var now: Date = Date()
    @Binding var isExpanded: Bool
    @Binding var isVectorDetailExpanded: Bool
    var onAnimationCompleted: () -> Void = {}
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var signals: [BrainBarSignalCoverage] {
        [
            BrainBarSignalCoverage(
                name: "Vector",
                indexedCount: stats.vectorIndexedChunkCount,
                totalCount: stats.signalEligibleChunkCount,
                backlogCount: stats.vectorBacklogCount,
                coveragePercent: stats.vectorCoveragePercent,
                isAvailable: vectorCheck?.isFresh(now: now) ?? stats.signalCoverageIsAvailable,
                isRefreshing: isRefreshing,
                lastError: lastError,
                locale: locale,
                accentColor: .brainBarSignalVector,
                showsDetail: true,
                vectorNetDrainRatePerHour: stats.vectorNetDrainRatePerHour,
                vectorBacklogETAHours: stats.vectorBacklogETAHours,
                vectorSummary: (presentationCheck ?? vectorCheck)?.summary(now: now)
            ),
            BrainBarSignalCoverage(
                name: "FTS5",
                indexedCount: stats.ftsIndexedChunkCount,
                totalCount: stats.ftsEligibleChunkCount,
                backlogCount: stats.ftsBacklogCount,
                coveragePercent: stats.ftsCoveragePercent,
                isAvailable: stats.textCoverageIsAvailable,
                isRefreshing: isRefreshing,
                lastError: lastError,
                locale: locale,
                accentColor: .brainBarSignalFTS5,
                showsDetail: false,
                vectorNetDrainRatePerHour: nil,
                vectorBacklogETAHours: nil
            ),
            BrainBarSignalCoverage(
                name: "Trigram",
                indexedCount: stats.trigramIndexedChunkCount,
                totalCount: stats.ftsEligibleChunkCount,
                backlogCount: stats.trigramBacklogCount,
                coveragePercent: stats.trigramCoveragePercent,
                isAvailable: stats.textCoverageIsAvailable,
                isRefreshing: isRefreshing,
                lastError: lastError,
                locale: locale,
                accentColor: .brainBarSignalTrigram,
                showsDetail: false,
                vectorNetDrainRatePerHour: nil,
                vectorBacklogETAHours: nil
            ),
        ]
    }

    /// The button's own label replaces what it contains, so the time has to be said here too.
    private var spokenTitle: String {
        guard let textMeasuredAt, stats.textCoverageIsAvailable else { return "Signal coverage" }
        return "Signal coverage, text counted \(textMeasuredAt.formatted(date: .omitted, time: .shortened))"
    }

    private func setVectorDetail(_ open: Bool) {
        withAnimation(reduceMotion ? nil : .easeInOut(duration: 0.25)) {
            isVectorDetailExpanded = open
        }
    }

    var body: some View {
        BrainBarDisclosureRow(
            isExpanded: $isExpanded,
            accessibilityIdentifier: "brainbar.dashboard.signal-coverage-disclosure",
            accessibilityLabel: spokenTitle,
            chevronPlacement: .trailing,
            retainsContentWhenCollapsed: true,
            onAnimationCompleted: onAnimationCompleted
        ) {
            signalBars
                .frame(maxWidth: .infinity, alignment: .top)
                .padding(.top, compact ? 10 : 12)
        } label: {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Signal coverage")
                        .font(.system(size: 13, weight: .semibold))
                    if let textMeasuredAt, stats.textCoverageIsAvailable {
                        Text("Text counted \(textMeasuredAt, style: .time)")
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(Color.brainBarTextSecondary)
                    }
                }
                if !isExpanded {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: compact ? 10 : 14) {
                            ForEach(signals) { signal in signalChip(for: signal) }
                        }
                        Text(signals.map { "\($0.name) \($0.percentText)" }.joined(separator: " · "))
                            .font(.system(size: 11))
                            .foregroundStyle(Color.brainBarTextSecondary)
                    }
                }
                Spacer(minLength: 8)
                Text(isExpanded ? "Hide" : "Under the hood")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Color.brainBarTextSecondary)
                    .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .onExitCommand {
            if isVectorDetailExpanded { setVectorDetail(false) }
        }
        .onChange(of: isExpanded) { _, expanded in
            if !expanded { setVectorDetail(false) }
        }
    }

    private func signalChip(for signal: BrainBarSignalCoverage) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(Color(nsColor: BrainBarDesignTokens.Colors.signalCoverageStatus(
                    indexedCount: signal.indexedCount,
                    eligibleCount: signal.totalCount,
                    isAvailable: signal.isAvailable,
                    lastError: signal.isRefreshing ? nil : signal.lastError
                )))
                .frame(width: 7, height: 7)
            Text(signal.name)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(Color.brainBarTextSecondary)
            Text(signal.percentText)
                .font(.system(size: 12, weight: .bold))
                .monospacedDigit()
                .foregroundStyle(Color.brainBarTextPrimary)
        }
        .fixedSize(horizontal: true, vertical: false)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(signal.presentation.accessibilityLabel(for: signal.name))
        .help(signal.presentation.accessibilityLabel(for: signal.name))
    }

    @ViewBuilder
    private var signalBars: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Indexed / eligible chunks")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(Color.brainBarTextSecondary)
            HStack(alignment: .top, spacing: compact ? 8 : 10) {
                ForEach(signals) { signal in
                    signalColumn(for: signal)
                }
            }
            if !isRefreshing, let lastError {
                Text(lastError)
                    .font(.system(size: 11))
                    .foregroundStyle(Color(nsColor: BrainBarDesignTokens.Colors.statusAttention))
                    .fixedSize(horizontal: false, vertical: true)
                    .brainBarCardShapeProbe("coverage.reason")
            }
        }
    }

    @ViewBuilder
    private func signalColumn(for signal: BrainBarSignalCoverage) -> some View {
        VStack(alignment: .leading, spacing: compact ? 8 : 10) {
            if signal.showsDetail {
                BrainBarKeyboardFocusButton {
                    setVectorDetail(!isVectorDetailExpanded)
                } label: {
                    BrainBarSignalCoverageRow(
                        signal: signal,
                        compact: compact,
                        isSelected: isVectorDetailExpanded
                    )
                    .frame(maxWidth: .infinity)
                }
                .help("Show Vector backlog details")
            } else {
                BrainBarSignalCoverageRow(signal: signal, compact: compact, isSelected: false)
            }
        }
        .frame(minWidth: compact ? 150 : 170, maxWidth: .infinity, alignment: .topLeading)
        .brainBarCardShapeProbe("coverage.\(signal.id)")
        .background {
            if signal.showsDetail {
                GeometryReader { proxy in
                    Color.clear
                        .preference(
                            key: BrainBarVectorSignalRootFrameKey.self,
                            value: proxy.frame(in: .named(BrainBarVectorSignalCoordinateSpace.root))
                        )
                }
            }
        }
    }
}

struct BrainBarCoveragePresentation {
    let indexedCount: Int
    let eligibleCount: Int
    let isAvailable: Bool
    var isRefreshing = false
    var lastError: String? = nil
    var locale: Locale = .current

    private var isLoading: Bool { !isAvailable && (isRefreshing || lastError == nil) }

    var isMeasurable: Bool {
        isAvailable && eligibleCount > 0 && indexedCount >= 0 && indexedCount <= eligibleCount
    }

    var missingCount: Int? {
        isMeasurable ? eligibleCount - indexedCount : nil
    }

    var missingText: String? { missingCount.map(formatted) }

    var percentText: String {
        guard isAvailable else { return isLoading ? "Computing…" : "Unavailable" }
        guard eligibleCount > 0 else { return indexedCount == 0 ? "No eligible" : "Unavailable" }
        guard isMeasurable else { return "Unavailable" }
        if indexedCount == eligibleCount { return "100%" }
        if indexedCount > 0 && Double(indexedCount) / Double(eligibleCount) < 0.01 { return "<1%" }
        // An incomplete fraction must never round up to a complete-looking 100%.
        return "\(min(99, Int((Double(indexedCount) / Double(eligibleCount) * 100).rounded())))%"
    }

    var countText: String {
        guard isAvailable else {
            if isLoading { return "Counting eligible chunks…" }
            return lastError.map { "Counts unavailable: \($0)" } ?? "Counts unavailable"
        }
        guard eligibleCount > 0 || indexedCount != 0 else { return "0 eligible chunks" }
        guard isMeasurable else { return "Counts disagree" }
        return "\(formatted(indexedCount)) / \(formatted(eligibleCount))"
    }

    var cellCountText: String { !isAvailable && !isLoading && lastError != nil ? "Counts unavailable" : countText }

    var fillPercent: Double {
        guard isMeasurable else { return 0 }
        return Double(indexedCount) / Double(eligibleCount) * 100
    }

    func accessibilityLabel(for name: String) -> String {
        guard isMeasurable, let missingCount else {
            if isLoading { return "\(name): Computing; counting eligible chunks" }
            switch countText {
            case "0 eligible chunks": return "\(name): No eligible chunks"
            case "Counts disagree":
                return "\(name): Coverage counts disagree: \(formatted(indexedCount)) indexed, \(formatted(eligibleCount)) eligible"
            default: return "\(name): \(countText)"
            }
        }
        return "\(name): \(percentText); \(formatted(indexedCount)) of \(formatted(eligibleCount)) eligible chunks indexed; \(formatted(missingCount)) not indexed"
    }

    private func formatted(_ value: Int) -> String {
        value.formatted(.number.locale(locale))
    }
}

private struct BrainBarSignalCoverage: Identifiable {
    let name: String
    let indexedCount: Int
    let totalCount: Int
    let backlogCount: Int
    let coveragePercent: Double
    let isAvailable: Bool
    let isRefreshing: Bool
    let lastError: String?
    let locale: Locale
    let accentColor: Color
    let showsDetail: Bool
    let vectorNetDrainRatePerHour: Double?
    let vectorBacklogETAHours: Double?
    var vectorSummary: String? = nil
    var vectorSample: String? = nil
    var vectorError: String? = nil

    var id: String { name }

    var presentation: BrainBarCoveragePresentation {
        BrainBarCoveragePresentation(
            indexedCount: indexedCount, eligibleCount: totalCount, isAvailable: isAvailable,
            isRefreshing: isRefreshing, lastError: lastError, locale: locale
        )
    }

    var percentText: String {
        presentation.percentText
    }

    var clampedCoveragePercent: Double {
        presentation.fillPercent
    }

    var backlogText: String {
        presentation.missingText ?? "unavailable"
    }
}

private struct BrainBarSignalCoverageRow: View {
    let signal: BrainBarSignalCoverage
    let compact: Bool
    let isSelected: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 7 : 8) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(signal.name)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Color.brainBarTextPrimary)
                Spacer(minLength: 8)
                HStack(spacing: 5) {
                    Circle()
                        .fill(Color(nsColor: BrainBarDesignTokens.Colors.signalCoverageStatus(
                            indexedCount: signal.indexedCount,
                            eligibleCount: signal.totalCount,
                            isAvailable: signal.isAvailable,
                            lastError: signal.isRefreshing ? nil : signal.lastError
                        )))
                        .frame(width: 6, height: 6)
                    Text(signal.percentText)
                        .font(.system(size: compact ? 18 : 20, weight: .bold, design: .rounded))
                        .foregroundStyle(Color.brainBarTextPrimary)
                        .monospacedDigit()
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                }
            }

            if signal.presentation.isMeasurable {
                BrainBarCoverageBar(
                    signalID: signal.id,
                    percent: signal.clampedCoveragePercent,
                    accentColor: signal.accentColor
                )
                    .frame(height: 6)
            } else {
                Capsule()
                    .fill(signal.accentColor.opacity(0.16))
                    .frame(height: 6)
            }

            Text(signal.presentation.cellCountText)
                .font(.system(size: compact ? 10 : 11))
                .foregroundStyle(Color.brainBarTextSecondary)
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text(signal.vectorSummary ?? (signal.presentation.missingCount.map { $0 > 0 ? "\(signal.presentation.missingText ?? "") not indexed" : " " } ?? " "))
                .font(.system(size: 10))
                .foregroundStyle(Color.brainBarTextSecondary)
                .monospacedDigit()
                .lineLimit(signal.vectorSummary == nil ? 1 : 2)
                .frame(height: signal.vectorSummary == nil ? 12 : 26)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .frame(height: (compact ? 106 : 114) + (signal.vectorSummary == nil ? 0 : 14))
        .background(BrainBarDashboardCardStyle(emphasized: isSelected, cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(signal.accentColor.opacity(isSelected ? 0.70 : 0.2), lineWidth: isSelected ? 1.5 : 1)
        }
        .shadow(color: isSelected ? signal.accentColor.opacity(0.18) : .clear, radius: 12, y: 2)
        .scaleEffect(isSelected ? 0.98 : 1)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(signal.vectorSummary ?? signal.presentation.accessibilityLabel(for: signal.name))
        .help(signal.showsDetail ? "Show Vector backlog details" : signal.presentation.accessibilityLabel(for: signal.name))
#if DEBUG
        .onAppear {
            BrainBarCoverageLifecycleProbe.recordLabel(signal.id, signal.percentText)
        }
        .onChange(of: signal.percentText) { _, label in
            BrainBarCoverageLifecycleProbe.recordLabel(signal.id, label)
        }
#endif
    }
}

private struct BrainBarCoverageBar: View {
    let signalID: String
    let percent: Double
    let accentColor: Color

    var body: some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(accentColor.opacity(0.16))
                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [accentColor, accentColor.opacity(0.70)],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    )
                    .frame(width: proxy.size.width * min(max(percent, 0), 100) / 100)
            }
        }
        .onAppear {
#if DEBUG
            // Retained disclosure content should present each bar only once.
            BrainBarCoverageLifecycleProbe.recordFillStart(signalID)
#endif
        }
    }
}

#if DEBUG
@MainActor
enum BrainBarCoverageLifecycleProbe {
    static var fillStarted: ((String) -> Void)?
    static var labelPresented: ((String, String) -> Void)?

    static func recordFillStart(_ signalID: String) {
        fillStarted?(signalID)
    }

    static func recordLabel(_ signalID: String, _ label: String) {
        labelPresented?(signalID, label)
    }

    static func reset() {
        fillStarted = nil
        labelPresented = nil
    }
}
#endif

private struct BrainBarVectorSignalDetail: View {
    let signal: BrainBarSignalCoverage
    let compact: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let summary = signal.vectorSummary { Text(summary).font(.system(size: 12, weight: .semibold)) }
            if let sample = signal.vectorSample { Text(sample).font(.system(size: 12)).fixedSize(horizontal: false, vertical: true) }
            if let error = signal.vectorError { Text(error).font(.system(size: 11)).fixedSize(horizontal: false, vertical: true) }
            if compact {
                VStack(alignment: .leading, spacing: 12) {
                    metrics
                    trend
                }
            } else {
                HStack(alignment: .center, spacing: 18) {
                    metrics
                    Spacer(minLength: 8)
                    trend
                }
            }
        }
        .padding(.vertical, compact ? 12 : 14)
        .padding(.horizontal, compact ? 12 : 16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            ZStack {
                RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                    .fill(Color.brainBarBackgroundRaised)
                RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                    .fill(signal.accentColor.opacity(0.10))
                RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                    .stroke(
                        LinearGradient(colors: [Color.brainBarWhite.opacity(0.08), .clear],
                                       startPoint: .top, endPoint: .bottom),
                        lineWidth: 1
                    )
            }
            .overlay(
                RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                    .stroke(signal.accentColor.opacity(0.45), lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous))
        )
    }

    private var metrics: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: compact ? 14 : 22) {
                BrainBarSignalDetailMetric(label: "drain", value: drainText, tint: signal.accentColor)
                BrainBarSignalDetailMetric(label: "ETA", value: etaText, tint: signal.accentColor)
                BrainBarSignalDetailMetric(label: "backlog", value: signal.backlogText, tint: Color.brainBarTextPrimary)
            }

            VStack(alignment: .leading, spacing: 10) {
                BrainBarSignalDetailMetric(label: "drain", value: drainText, tint: signal.accentColor)
                BrainBarSignalDetailMetric(label: "ETA", value: etaText, tint: signal.accentColor)
                BrainBarSignalDetailMetric(label: "backlog", value: signal.backlogText, tint: Color.brainBarTextPrimary)
            }
        }
    }

    private var trend: some View {
        let statusColor = isFalling
            ? Color(nsColor: BrainBarDesignTokens.Colors.statusOK)
            : Color(nsColor: BrainBarDesignTokens.Colors.statusUnknown)
        return Label(isFalling ? "falling" : "Not measured", systemImage: isFalling ? "arrow.down.right" : "questionmark.circle")
            .font(.system(size: 11, weight: .bold))
            .foregroundStyle(Color.brainBarTextPrimary)
            .padding(.vertical, 5)
            .padding(.horizontal, 8)
            .background(Capsule().fill(statusColor.opacity(0.12)))
            .overlay(Capsule().stroke(statusColor.opacity(0.32), lineWidth: 1))
            .help("Vector backlog trend")
    }

    private var isFalling: Bool {
        (signal.vectorNetDrainRatePerHour ?? 0) > 0
    }

    private var drainText: String {
        guard let rate = signal.vectorNetDrainRatePerHour, rate > 0 else { return "Not measured" }
        return "~\(formatted(Int(rate.rounded())))/hr"
    }

    private var etaText: String {
        guard let hours = signal.vectorBacklogETAHours, hours.isFinite, hours > 0 else { return "Not measured" }
        if hours < 1 {
            return "~\(max(1, Int((hours * 60).rounded())))m"
        }
        if hours < 10 {
            let rounded = (hours * 10).rounded() / 10
            return rounded == rounded.rounded() ? "~\(Int(rounded))h" : String(format: "~%.1fh", rounded)
        }
        return "~\(Int(hours.rounded()))h"
    }

    private func formatted(_ value: Int) -> String {
        NumberFormatter.localizedString(from: NSNumber(value: value), number: .decimal)
    }
}

#if DEBUG
@MainActor
enum BrainBarVectorDetailPreview {
    static func make(check: BrainBarVectorCheck, scan: BrainBarVectorScan, now: Date) -> AnyView {
        let indexedCount = 100 - (check.count ?? 0)
        return AnyView(BrainBarVectorSignalDetail(signal: .init(name: "Vector", indexedCount: indexedCount, totalCount: 100,
            backlogCount: check.count ?? 0, coveragePercent: Double(indexedCount), isAvailable: check.isFresh(now: now),
            isRefreshing: false, lastError: check.error, locale: Locale(identifier: "en_US"),
            accentColor: .brainBarSignalVector, showsDetail: true, vectorNetDrainRatePerHour: nil,
            vectorBacklogETAHours: nil, vectorSummary: check.summary(now: now), vectorSample: scan.detail,
            vectorError: check.error), compact: false))
    }
}
#endif

private struct BrainBarSignalDetailMetric: View {
    let label: String
    let value: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(value)
                .font(.system(size: 16, weight: .bold, design: .rounded))
                .foregroundStyle(tint)
                .monospacedDigit()
                .lineLimit(1)

            Text(label)
                .font(.system(size: 10, weight: .semibold))
                .tracking(0.60)
                .foregroundStyle(Color.brainBarTextSecondary.opacity(0.50))
                .textCase(.uppercase)
        }
    }
}

private struct BrainBarFlowLaneCard: View {
    let lane: DashboardFlowLane
    let pulseRevision: Int
    let compact: Bool
    let chartHeight: CGFloat
    let fetchedAt: Date
    let emphasize: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 10 : 12) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(lane.name.uppercased())
                        .font(.system(size: 10, weight: .semibold))
                        .tracking(0.80)
                        .foregroundStyle(Color.brainBarTextSecondary.opacity(0.60))
                    Text(lane.rateText)
                        .font(.system(size: compact ? 22 : 26, weight: .bold))
                        .monospacedDigit()
                        .foregroundStyle(Color.brainBarTextPrimary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.78)
                }
                Spacer(minLength: 12)
                BrainBarFlowStatusPill(
                    text: lane.status.label,
                    accentColor: Color.brainBar(nsColor: lane.accentColor)
                )
            }

            BrainBarHeroSparkline(
                label: lane.sparklineLabel,
                values: lane.values,
                secondaryValues: lane.secondaryValues,
                primarySeriesLabel: lane.primarySeriesLabel,
                secondarySeriesLabel: lane.secondarySeriesLabel,
                tertiaryValues: lane.tertiaryValues,
                tertiarySeriesLabel: lane.tertiarySeriesLabel,
                latestBucketName: lane.latestBucketName,
                accentColor: lane.accentColor,
                secondaryAccentColor: lane.secondaryAccentColor,
                tertiaryAccentColor: lane.tertiaryAccentColor,
                activityWindowMinutes: lane.activityWindowMinutes,
                fetchedAt: fetchedAt,
                pulseRevision: pulseRevision,
                referenceValue: nil,
                metricDisclosure: nil,
                accessibilitySummary: nil
            )
            .frame(height: chartHeight)

            if let primarySeriesLabel = lane.primarySeriesLabel,
               let secondarySeriesLabel = lane.secondarySeriesLabel,
               let secondaryAccentColor = lane.secondaryAccentColor {
                BrainBarSeriesLegend(
                    primaryLabel: primarySeriesLabel,
                    primaryColor: lane.accentColor,
                    primaryIsActive: lane.values.reduce(0, +) > 0,
                    secondaryLabel: secondarySeriesLabel,
                    secondaryColor: secondaryAccentColor,
                    secondaryIsActive: lane.secondaryValues.reduce(0, +) > 0,
                    tertiaryLabel: lane.tertiarySeriesLabel,
                    tertiaryColor: lane.tertiaryAccentColor,
                    tertiaryIsActive: lane.tertiaryValues.reduce(0, +) > 0
                )
            }

            Text("\(lane.volumeText) · \(lane.lastEventText)")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(Color.brainBarTextSecondary.opacity(0.70))
                .lineLimit(1)
                .truncationMode(.tail)

            Text(lane.statusText)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(compact ? 16 : 18)
        .background(BrainBarDashboardCardStyle(emphasized: emphasize))
    }


}

/// The ONE shared window for every pipeline graph: Live(1h) / 3h / 24h.
/// `.live` is the resting 1h window the graphs always have; `.threeHour` and
/// `.day` trigger a REAL windowed re-fetch from `BrainDatabase` (180 / 1440
/// minutes) so the charts show genuine historical data, not a relabel. Selecting
/// a window switches ALL graphs at once — there is no per-card timeframe control.
enum PipelineTimeframe: String, CaseIterable, Identifiable {
    case live
    case threeHour
    case day

    var id: String { rawValue }

    /// The chip label shown in the shared selector.
    var label: String {
        switch self {
        case .live: return "Live"
        case .threeHour: return "3h"
        case .day: return "24h"
        }
    }

    /// Sublabel for the live chip so "Live" still surfaces the 1h window.
    var subLabel: String? {
        switch self {
        case .live: return "1h"
        case .threeHour, .day: return nil
        }
    }

    var windowMinutes: Int {
        switch self {
        // Live is the resting 1h window (matches StatsCollector.defaultActivityWindowMinutes
        // and the hero's "in last 1h"); the chip previously mislabeled it 30m.
        case .live: return 60
        case .threeHour: return 180
        case .day: return 1_440
        }
    }

    static func truthfulDisplay(
        selected: PipelineTimeframe,
        loadedWindowMinutes: Int?
    ) -> PipelineTimeframe {
        guard selected != .live,
              loadedWindowMinutes == selected.windowMinutes else {
            return .live
        }
        return selected
    }
}

enum BrainBarPipelinePulseGate {
    static func shouldPulse(
        previous: [Int],
        current: [Int],
        timeframe: PipelineTimeframe
    ) -> Bool {
        guard timeframe == .live else { return false }
        return BrainBarLivePulse.shouldPulse(previous: previous, current: current)
    }
}

/// The single shared Live/3h/24h selector that drives every pipeline graph.
/// Replaces the removed per-card 1h/3h/24h picker. A small spinner appears
/// while a wider window is being fetched from the DB.
struct BrainBarSharedTimeframeSelector: View {
    @Binding var selection: PipelineTimeframe
    var isLoading: Bool = false
    var loadError: String?

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            HStack(spacing: 6) {
                if isLoading {
                    ProgressView()
                        .controlSize(.small)
                        .scaleEffect(0.7)
                        .frame(width: 14, height: 14)
                }
                ForEach(PipelineTimeframe.allCases) { frame in
                    BrainBarTimeframeButton(frame: frame, isSelected: selection == frame) {
                        selection = frame
                    }
                }
            }
            if let loadError {
                Text(loadError)
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(BrainBarStateTheme.degraded.theme.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("brainbar.dashboard.timeframe.error")
            }
        }
        .accessibilityIdentifier("brainbar.dashboard.timeframe")
        .accessibilityLabel("Dashboard chart window")
    }
}

private struct BrainBarTimeframeButton: View {
    let frame: PipelineTimeframe
    let isSelected: Bool
    let action: () -> Void
    @FocusState private var isFocused: Bool
    @State private var interaction = BrainBarDisclosureInteractionState()

    var body: some View {
        Button {
            _ = interaction.activate(isExpanded: isSelected, source: .current())
            action()
        } label: {
            HStack(spacing: 4) {
                Text(frame.label)
                    .font(.system(size: 11, weight: .semibold))
                if let sub = frame.subLabel {
                    Text(sub)
                        .font(.system(size: 9, weight: .medium))
                        .foregroundStyle(.secondary)
                }
            }
            .monospacedDigit()
            .padding(.horizontal, 11)
            .padding(.vertical, 5)
            .foregroundStyle(isSelected ? Color.brainBarAccent : Color.brainBarTextSecondary.opacity(0.85))
            .background(Capsule().fill(isSelected ? Color.brainBarAccent.opacity(0.16) : .clear))
            .overlay(
                Capsule().stroke(
                    isSelected ? Color.brainBarAccent.opacity(0.32) : Color.brainBarBorderSoft,
                    lineWidth: 1
                )
            )
        }
        .buttonStyle(.plain)
        .focusEffectDisabled()
        .focused($isFocused)
        .overlay {
            Capsule().stroke(Color.accentColor, lineWidth: 2)
                .opacity(interaction.showsKeyboardFocusRing && isFocused ? 1 : 0)
        }
        .onChange(of: isFocused) { _, focused in
            interaction.registerFocusChange(isFocused: focused, source: .current())
        }
        .help("Show \(frame.label) window")
        .accessibilityIdentifier("brainbar.dashboard.timeframe.\(frame.rawValue)")
    }
}

/// A single-series truth card for chunk rows, saved memories,
/// watcher-ingested chunks.
///
/// Unlike `BrainBarFlowLaneCard` (kept for legacy `ingress`/diagnostics callers),
/// this card plots exactly ONE series so `SparklineChartPresentation.maxValue`
/// auto-fits to that series alone — fixing the scale disconnect for free. It
/// preserves the Aldante aesthetic by reusing `BrainBarHeroSparkline` (gradient
/// density fill + point-anchored hover) and the number-first hero header.
///
/// REDESIGN: there is no longer any expand/collapse/peek state. Every graph is
/// ALWAYS visible at its resting height; clicking a graph does nothing to its
/// layout. The window is driven externally by the ONE shared timeframe selector
/// (`timeframe`), which feeds REAL windowed data into `lane` so the chart shows
/// genuine history for the selected window.
private struct BrainBarPipelineSeriesCard: View {
    let series: PipelineSeries
    let lane: DashboardFlowLane
    let pulseRevision: Int
    let compact: Bool
    let chartHeight: CGFloat
    let fetchedAt: Date
    let timeframe: PipelineTimeframe

    private var seriesPresentation: BrainBarIngestSeriesPresentation {
        BrainBarIngestSeriesPresentation(lane: lane)
    }

    private var isUnavailable: Bool { !seriesPresentation.showsSparkline }

    private var presentation: SparklineChartPresentation {
        let disclosure = chartDisclosure
        return SparklineChartPresentation(
            label: lane.sparklineLabel,
            values: lane.values,
            activityWindowMinutes: lane.activityWindowMinutes,
            latestBucketName: lane.latestBucketName,
            fetchedAt: fetchedAt,
            metricDisclosure: disclosure.tooltipDisclosure,
            accessibilitySummary: disclosure.accessibilitySummary
        )
    }

    /// "scale · peak N" so two similar-height waveforms are not misread as equal
    /// volume — the magnitude gap stays honest even at auto-fit y-scales.
    private var scaleCaptionText: String {
        return "scale · peak \(presentation.axisMax)"
    }

    /// The window currently selected by the shared control, e.g. "Last 1h" /
    /// "Last 3h" / "Last 24h" — kept in the caption so the chart always names the
    /// window it is plotting.
    private var timeframeWindowText: String {
        DashboardMetricFormatter.windowLabel(minutes: timeframe.windowMinutes)
    }

    private var accent: Color { Color.brainBar(nsColor: lane.accentColor) }

    private var chartDisclosure: BrainBarDashboardChartDisclosure {
        BrainBarDashboardChartDisclosure(series: series, lane: lane, timeframe: timeframe)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 8 : 10) {
            header

            if isUnavailable {
                HStack(spacing: 5) {
                    if lane.status != .running {
                        Circle().fill(lane.status.stateTheme.theme.swiftUIColor).frame(width: 5, height: 5)
                    }
                    Text(lane.hasWatcherEvidence ? seriesPresentation.metricText : "Evidence unavailable")
                }
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(Color.brainBarTextSecondary)
                .frame(maxWidth: .infinity, minHeight: chartHeight)
                .help(chartDisclosure.tooltipDisclosure)
                .accessibilityLabel(chartDisclosure.accessibilitySummary)
            } else {
                ZStack(alignment: .bottomTrailing) {
                    BrainBarHeroSparkline(
                        label: lane.sparklineLabel,
                        values: lane.values,
                        secondaryValues: [],
                        primarySeriesLabel: nil,
                        secondarySeriesLabel: nil,
                        tertiaryValues: [],
                        tertiarySeriesLabel: nil,
                        latestBucketName: lane.latestBucketName,
                        accentColor: lane.accentColor,
                        secondaryAccentColor: nil,
                        tertiaryAccentColor: nil,
                        activityWindowMinutes: lane.activityWindowMinutes,
                        fetchedAt: fetchedAt,
                        pulseRevision: pulseRevision,
                        referenceValue: nil,
                        metricDisclosure: chartDisclosure.tooltipDisclosure,
                        accessibilitySummary: chartDisclosure.accessibilitySummary
                    )
                    .frame(height: chartHeight)

                    Text(scaleCaptionText)
                        .font(.system(size: 10, weight: .semibold))
                        .monospacedDigit()
                        .foregroundStyle(Color.brainBarTextSecondary.opacity(0.62))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(
                            Capsule().fill(Color.brainBarGlassSecondary.opacity(0.85))
                        )
                        .padding(6)
                        .allowsHitTesting(false)
                }
            }

            // ONE caption line: volume for the selected window, plus the window
            // label so the shared selector visibly relabels every card.
            HStack(spacing: 8) {
                if let volumeText = seriesPresentation.volumeText {
                    Text(volumeText)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Color.brainBarTextSecondary.opacity(0.70))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Text("·")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Color.brainBarTextSecondary.opacity(0.45))
                    if let latestBucketCaptionText = seriesPresentation.latestBucketCaptionText {
                        Text(latestBucketCaptionText)
                            .font(.system(size: 11, weight: .semibold))
                            .monospacedDigit()
                            .foregroundStyle(accent.opacity(0.88))
                            .lineLimit(1)
                        Text("·")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(Color.brainBarTextSecondary.opacity(0.45))
                    }
                }
                Text("window: \(timeframeWindowText)")
                    .font(.system(size: 11, weight: .semibold))
                    .monospacedDigit()
                    .foregroundStyle(accent.opacity(0.85))
                    .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(compact ? 12 : 14)
        .background(BrainBarDashboardCardStyle(emphasized: true))
        .accessibilityIdentifier(chartDisclosure.accessibilityIdentifier)
    }

    private var header: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 3) {
                Text(lane.name.uppercased())
                    .font(.system(size: 10, weight: .semibold))
                    .tracking(0.80)
                    .foregroundStyle(Color.brainBarTextSecondary.opacity(0.60))
                Text(seriesPresentation.rateText)
                    .font(.system(size: compact ? 22 : 26, weight: .bold))
                    .monospacedDigit()
                    .foregroundStyle(Color.brainBarTextPrimary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.78)
                Text(chartDisclosure.subtitle)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(Color.brainBarTextSecondary.opacity(0.76))
                    .fixedSize(horizontal: false, vertical: true)
                if let detail = chartDisclosure.visibleDetail {
                    Text(detail)
                        .font(.system(size: 9.5, weight: .medium))
                        .foregroundStyle(Color.brainBarTextSecondary.opacity(0.64))
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 12)
            BrainBarFlowStatusPill(
                text: chartDisclosure.statusLabel,
                accentColor: lane.status.stateTheme.theme.swiftUIColor
            )
        }
    }


}

struct BrainBarIngestSeriesPresentation: Equatable {
    let metricText: String
    let showsSparkline: Bool
    let rateText: String
    let volumeText: String?
    let latestBucketCaptionText: String?

    init(lane: DashboardFlowLane, locale: Locale = .current) {
        guard lane.evidenceStatus != .unavailable else {
            metricText = lane.hasWatcherEvidence ? (lane.evidencePlaceholder ?? "Unavailable") : "Unavailable"
            showsSparkline = false
            rateText = "—"
            volumeText = nil
            latestBucketCaptionText = nil
            return
        }

        metricText = "\(DashboardMetricFormatter.integerString(lane.values.reduce(0, +), locale: locale)) · peak \(DashboardMetricFormatter.axisTickString(lane.values.max() ?? 0, locale: locale))"
        showsSparkline = true
        rateText = lane.rateText
        volumeText = lane.volumeText
        let latest = lane.values.last ?? 0
        latestBucketCaptionText = latest > 0 ? "latest: \(DashboardMetricFormatter.axisTickString(latest, locale: locale))" : nil
    }
}

struct BrainBarDashboardChartDisclosure: Equatable {
    let subtitle: String
    let visibleDetail: String?
    let accessibilityIdentifier: String
    let statusLabel: String
    let accessibilitySummary: String
    let tooltipDisclosure: String
    let emptyMessage: String
    let visibleHelp: String?

    init(series: PipelineSeries, lane: DashboardFlowLane, timeframe: PipelineTimeframe) {
        let totalCount = lane.values.reduce(0, +)
        let windowLabel = DashboardMetricFormatter.windowLabel(minutes: timeframe.windowMinutes)
        let clockLabel: String
        let unitLabel: String
        visibleHelp = series == .agentStores ? "Memories saved by agents and hooks. Excludes transcript indexing; does not measure agent activity." : nil
        emptyMessage = series == .agentStores
            ? "No saved memories in the last \(DashboardMetricFormatter.shortWindowLabel(minutes: timeframe.windowMinutes))"
            : "0 in window"

        switch series {
        case .allCommits:
            subtitle = "Source time · chunk rows"
            visibleDetail = nil
            accessibilityIdentifier = "brainbar.dashboard.chart.chunk-rows"
            statusLabel = lane.status.label
            clockLabel = "source time"
            unitLabel = "chunk rows"
        case .agentStores:
            subtitle = "Source time · saved memory rows"
            visibleDetail = "Sources: MCP, manual, digest, precompact-hook, brain_store, pending, fallback, fallback-replay."
            accessibilityIdentifier = "brainbar.dashboard.chart.agent-origin-chunks"
            statusLabel = lane.status.label
            clockLabel = "source time"
            unitLabel = "saved memory rows"
        case .jsonlWatcher:
            subtitle = "Ingest time · unique chunk IDs first seen in window · not additive with source-time charts"
            visibleDetail = "Live state uses a 60s process-and-flow truth window; this chart uses the selected context window."
            accessibilityIdentifier = "brainbar.dashboard.chart.watcher-ingested-chunks"
            statusLabel = lane.statusText
            clockLabel = "ingest time"
            unitLabel = "unique chunk IDs first seen in this window"

        }

        if let placeholder = lane.evidencePlaceholder {
            let detail = lane.hasWatcherEvidence && lane.status != .running
                ? "\(placeholder) · \(lane.lastEventText)" : placeholder
            accessibilitySummary = "\(lane.name). \(detail). Window: \(windowLabel). Unit: \(unitLabel). Clock: \(clockLabel)." + (visibleHelp.map { " " + $0 } ?? "")
            tooltipDisclosure = detail
        } else {
            accessibilitySummary = "\(lane.name). Window: \(windowLabel). Count: \(DashboardMetricFormatter.integerString(totalCount)). Unit: \(unitLabel). Clock: \(clockLabel)." + (visibleHelp.map { " " + $0 } ?? "")
            tooltipDisclosure = "Window: \(windowLabel) · Count: hovered value below · Unit: \(unitLabel) · Clock: \(clockLabel)"
        }
    }
}

#if DEBUG
/// Debug-only seam: render the (private) full dashboard view for deterministic
/// visual QA. Never compiled into a release build. Pair with a fixture collector
/// (`BrainBarDashboardFixture.makeCollector()`) and `accessibilityReduceMotion`
/// so the render is byte-stable. `width` (set on the host frame by the caller)
/// selects the layout breakpoint: compact < 920 ≤ default < 1040 ≤ wide.
@MainActor
enum BrainBarDashboardPreview {
#if BRAINBAR_UI
    /// Observe the presentation consumed by statusStrip through the same child views as the app.
    /// Fixture collectors/models keep this path independent of live readers and snapshot rendering.
    static func jobsPresentation(
        collector: StatsCollector,
        model: BrainBarSettingsViewModel,
        workspace: any BrainBarWorkspaceActing,
        now: Date
    ) -> BrainBarOnePagePresentation {
        var content = BrainBarJobsDashboardContent(collector: collector, model: model, workspace: workspace,
            hotkeyStatus: "Fixture", dbPath: nil, panelState: BrainBarDashboardPanelState()).dashboard
        content.referenceNow = now
        return content.dashboard.onePagePresentation
    }
#endif

    static var goldenCalendar: Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0)!
        calendar.locale = goldenLocale
        return calendar
    }

    static let goldenLocale = Locale(identifier: "en_US")

    static func make(
        collector: StatsCollector,
        workspace: any BrainBarWorkspaceActing = BrainBarRecordingWorkspace(),
        receiptStore: BrainBarOperationReceipts = BrainBarOperationReceipts(),
        hotkeyStatus: String = "Hotkey ⌃⌥Space ready",
        observabilityResult: ObservabilityReadResult? = nil,
        now: Date? = nil,
        backupNow: Date? = nil,
        calendar: Calendar = goldenCalendar,
        locale: Locale = goldenLocale,
        panelState: BrainBarDashboardPanelState? = nil,
        disablesAnimations: Bool = true,
        jobAttentionReasons: [String] = [],
        observabilityCadence: ObservabilityCadence? = nil,
        colorScheme: ColorScheme = .dark,
        /// The shared snapshot's verdict, as the app passes it; nil renders the standalone fallback.
        statusVerdict: BrainBarStatusVerdict? = nil,
        healthVerdict: BrainBarHealthVerdict? = nil,
        maintenanceNeedsAttention: Bool = false
    ) -> AnyView {
        let dashboard =
            ZStack {
                BrainBarAppBackground()
                BrainBarDashboardContent(
                    collector: collector,
                    workspace: workspace,
                    receiptStore: receiptStore,
                    hotkeyStatus: hotkeyStatus,
                    observabilityResult: observabilityResult,
                    observabilityCadence: observabilityCadence,
                    referenceNow: now, backupReferenceNow: backupNow,
                    calendar: calendar,
                    locale: locale,
                    panelState: panelState,
                    jobAttentionReasons: jobAttentionReasons,
                    statusVerdict: statusVerdict,
                    healthVerdict: healthVerdict,
                    maintenanceNeedsAttention: maintenanceNeedsAttention
                )
            }
            .environment(\.colorScheme, colorScheme)
        if disablesAnimations {
            // Suppress SwiftUI animations so every value lands at its final state
            // immediately — no mid-animation capture. (The read-only
            // `accessibilityReduceMotion` env key can't be injected directly.)
            return AnyView(dashboard.transaction { $0.disablesAnimations = true })
        }
        return AnyView(dashboard)
    }
}

#if BRAINBAR_UI
@MainActor
enum BrainBarUnifiedWindowPreview {
    static func make(
        collector: StatsCollector,
        settingsViewModel: BrainBarSettingsViewModel,
        panelState: BrainBarDashboardPanelState,
        section: BrainBarSettingsSection = .jobs,
        driveAuth: ((BrainBarDriveAuthModel) -> Void)? = nil,
        fixtureDashboard: AnyView? = nil,
        databasePath: String = "/tmp/brainbar-render-fixture.db"
    ) -> AnyView {
        let runtime = BrainBarRuntime()
        runtime.install(
            collector: collector,
            database: nil,
            databasePath: databasePath
        )
        driveAuth?(runtime.driveAuth)
        panelState.select(BrainBarSidebarItem(section: section))
        let navigation = panelState.settingsNavigation
        var root = BrainBarWindowRootView(workspace: BrainBarRecordingWorkspace(), runtime: runtime,
                managesWindowFrame: false,
                panelState: panelState,
                settingsViewFactory: { _, _, _ in
                    AnyView(BrainBarSettingsView(viewModel: settingsViewModel, navigation: navigation, showsSidebar: false))
                }
            )
        root.fixtureDashboard = fixtureDashboard
        return AnyView(
            root
            .environment(\.colorScheme, .dark)
            .transaction { $0.disablesAnimations = true }
        )
    }
}
#endif

/// Debug-only seam: render the (private) number-first flow lane card for visual QA.
/// Never compiled into a release build.
@MainActor
enum BrainBarFlowLaneCardPreview {
    static func make(
        lane: DashboardFlowLane,
        compact: Bool = false,
        chartHeight: CGFloat = 170,
        fetchedAt: Date = Date()
    ) -> AnyView {
        AnyView(
            BrainBarFlowLaneCard(
                lane: lane,
                pulseRevision: 0,
                compact: compact,
                chartHeight: chartHeight,
                fetchedAt: fetchedAt,
                emphasize: true
            )
        )
    }
}

/// Debug-only seam: render the (private) PIPELINE + SIGNAL-COVERAGE composition
/// (writes card -> signal coverage panel -> queue rail ->
/// agent presence) exactly as `BrainBarDashboardView.pipelinePanel` lays it out,
/// but driven by an injected mock `DashboardStats` instead of a live
/// `StatsCollector`. This is the slice currently being redesigned; visual QA
/// snapshots render this seam so the layout is faithful to production without
/// needing a real DB. Never compiled into a release build.
@MainActor
enum BrainBarPipelinePanelPreview {
    static func make(
        stats: BrainDatabase.DashboardStats,
        containerSize: CGSize = CGSize(width: 980, height: 780),
        fetchedAt: Date = Date(),
        watcherText: String = "12 files",
        signalCoverageExpanded: Bool = true,
        replayDebtExpanded: Bool = false,
        selectedTimeframe: PipelineTimeframe = .live
    ) -> AnyView {
        AnyView(
            BrainBarPipelinePanelPreviewView(
                stats: stats,
                containerSize: containerSize,
                fetchedAt: fetchedAt,
                watcherText: watcherText,
                signalCoverageExpanded: signalCoverageExpanded,
                replayDebtExpanded: replayDebtExpanded,
                selectedTimeframe: selectedTimeframe
            )
            .environment(\.colorScheme, .dark)
            .transaction { $0.disablesAnimations = true }
        )
    }
}

/// Wrapper that owns the @State bindings the real signal-coverage panel needs
/// (`isExpanded` / `isVectorDetailExpanded`) so the production views can be
/// rendered as-is. Mirrors `BrainBarDashboardView.pipelinePanel(layout:)` — now
/// with the ONE shared timeframe selector in the Ingest header and ALL graphs
/// always visible at resting height (no expand/collapse).
private struct BrainBarPipelinePanelPreviewView: View {
    let stats: BrainDatabase.DashboardStats
    let containerSize: CGSize
    let fetchedAt: Date
    let watcherText: String
    let replayDebtExpanded: Bool
    @State private var signalCoverageExpanded: Bool
    @State private var vectorSignalDetailExpanded = false
    @State private var selectedTimeframe: PipelineTimeframe

    init(
        stats: BrainDatabase.DashboardStats,
        containerSize: CGSize,
        fetchedAt: Date,
        watcherText: String,
        signalCoverageExpanded: Bool,
        replayDebtExpanded: Bool,
        selectedTimeframe: PipelineTimeframe
    ) {
        self.stats = stats
        self.containerSize = containerSize
        self.fetchedAt = fetchedAt
        self.watcherText = watcherText
        self.replayDebtExpanded = replayDebtExpanded
        _signalCoverageExpanded = State(initialValue: signalCoverageExpanded)
        _selectedTimeframe = State(initialValue: selectedTimeframe)
    }

    private var flowSummary: DashboardFlowSummary {
        DashboardFlowSummary.derive(daemon: nil, stats: stats, now: fetchedAt)
    }

    var body: some View {
        let layout = BrainBarDashboardLayout(containerSize: containerSize)
        let restingHeight = layout.sparklineHeight

        VStack(alignment: .leading, spacing: layout.sectionSpacing) {
            // Band 1 + Band 2 — the INGEST panel, with the ONE shared selector.
            VStack(alignment: .leading, spacing: layout.gridSpacing) {
                HStack(alignment: .center, spacing: 12) {
                    BrainBarSectionLabel(
                        "Ingest",
                        caption: "Three independently scaled ingest series. Source-time charts count chunk rows; the watcher chart counts unique chunk IDs by ingest time."
                    )
                    Spacer(minLength: 8)
                    BrainBarSharedTimeframeSelector(selection: $selectedTimeframe)
                }

                ViewThatFits(in: .horizontal) {
                    VStack(alignment: .leading, spacing: 12) {
                        seriesCard(.allCommits, layout: layout, restingHeight: restingHeight)
                        seriesCard(.agentStores, layout: layout, restingHeight: restingHeight)
                        seriesCard(.jsonlWatcher, layout: layout, restingHeight: restingHeight)
                    }
                    VStack(alignment: .leading, spacing: 12) {
                        seriesCard(.allCommits, layout: layout, restingHeight: restingHeight)
                        seriesCard(.agentStores, layout: layout, restingHeight: restingHeight)
                        seriesCard(.jsonlWatcher, layout: layout, restingHeight: restingHeight)
                    }
                }

                BrainBarSignalCoveragePanel(
                    stats: stats,
                    compact: layout.compactCards,
                    isRefreshing: false,
                    lastError: nil,
                    locale: .current,
                    isExpanded: $signalCoverageExpanded,
                    isVectorDetailExpanded: $vectorSignalDetailExpanded
                )
            }
            .padding(layout.cardPadding)
            .background(
                BrainBarGlassPanel(cornerRadius: layout.panelCornerRadius, tint: .brainBarAccent)
            )
        }
    }

    private func seriesCard(
        _ series: PipelineSeries,
        layout: BrainBarDashboardLayout,
        restingHeight: CGFloat
    ) -> some View {
        BrainBarPipelineSeriesCard(
            series: series,
            lane: flowSummary.lane(for: series),
            pulseRevision: 0,
            compact: layout.compactCards,
            chartHeight: restingHeight,
            fetchedAt: fetchedAt,
            timeframe: selectedTimeframe
        )
    }
}
#endif

#if DEBUG
@MainActor
enum BrainBarPendingStoreQueuePreview {
    static func make(stats: DashboardStats, expanded: Bool = true) -> AnyView {
        AnyView(BrainBarQueueRail(
            summary: DashboardFlowSummary.derive(daemon: nil, stats: stats).queue,
            replayDebtBreakdown: stats.replayDebtBreakdown, censusText: "Synthetic census",
            coverageText: "Synthetic coverage", watcherText: "Synthetic watcher",
            compact: false, replayDebtExpanded: expanded
        ).padding(24).background(Color.brainBarBackgroundBase).environment(\.colorScheme, .dark))
    }
}
#endif

private struct BrainBarQueueRail: View {
    let summary: DashboardQueueSummary
    let replayDebtBreakdown: BrainDatabase.ReplayDebtBreakdown
    let censusText: String
    let coverageText: String
    let watcherText: String
    let compact: Bool
    @State private var replayDebtExpanded: Bool

    init(
        summary: DashboardQueueSummary,
        replayDebtBreakdown: BrainDatabase.ReplayDebtBreakdown,
        censusText: String,
        coverageText: String,
        watcherText: String,
        compact: Bool,
        replayDebtExpanded: Bool = false
    ) {
        self.summary = summary
        self.replayDebtBreakdown = replayDebtBreakdown
        self.censusText = censusText
        self.coverageText = coverageText
        self.watcherText = watcherText
        self.compact = compact
        _replayDebtExpanded = State(initialValue: replayDebtExpanded)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 6 : 8) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 12) {
                    queueHeader
                    Spacer(minLength: 8)
                    queueMetrics
                }

                VStack(alignment: .leading, spacing: compact ? 6 : 8) {
                    queueHeader
                    queueMetrics
                }
            }

            if replayDebtBreakdown.deduplicatedTotal > 0 || replayDebtBreakdown.isPartial {
                replayDebtDisclosure
            } else {
                Text(summary.detail)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(compact ? 10 : 12)
        .background(BrainBarDashboardCardStyle())
    }

    private var replayDebtDisclosure: some View {
        BrainBarDisclosureRow(
            isExpanded: $replayDebtExpanded,
            accessibilityIdentifier: "brainbar.dashboard.replay-debt-disclosure",
            accessibilityLabel: "Replay debt"
        ) {
            VStack(alignment: .leading, spacing: 7) {
                replayDebtRow("Pending stores", component: replayDebtBreakdown.pendingStores)
                replayDebtRow("Queue entries", component: replayDebtBreakdown.durableQueue)
                replayDebtRow("Fallback entries", component: replayDebtBreakdown.repositoryFallback)
                replayDebtValueRow("Deduplicated total", value: DashboardMetricFormatter.integerString(replayDebtBreakdown.deduplicatedTotal))
                replayDebtValueRow("Unreadable inputs", value: unreadableInputsText)
                replayDebtValueRow("Census time", value: censusText)
                Text("Path identities are de-duplicated before the aggregate is calculated.")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(Color.brainBarTextSecondary.opacity(0.72))
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, 7)
        } label: {
            HStack(spacing: 8) {
                Text("Replay debt")
                    .font(.system(size: 11, weight: .bold))
                Text(DashboardMetricFormatter.integerString(replayDebtBreakdown.deduplicatedTotal))
                    .font(.system(size: 11, weight: .bold, design: .rounded))
                    .monospacedDigit()
                if replayDebtBreakdown.isPartial {
                    Text("PARTIAL")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(BrainBarStateTheme.degraded.theme.swiftUIColor)
                }
                Spacer(minLength: 0)
                Text("Pending stores · queue entries · fallback entries")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
    }

    private func replayDebtRow(
        _ label: String,
        component: BrainDatabase.ReplayDebtBreakdown.Component
    ) -> some View {
        let readability: String
        switch component.readability {
        case .readable:
            readability = "readable"
        case .unreadable(let reason):
            readability = "unreadable · \(reason)"
        }
        return replayDebtValueRow(
            label,
            value: "\(DashboardMetricFormatter.integerString(component.snapshot.depth)) · \(readability)"
        )
    }

    private func replayDebtValueRow(_ label: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(Color.brainBarTextSecondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(Color.brainBarTextPrimary)
                .multilineTextAlignment(.trailing)
        }
    }

    private var unreadableInputsText: String {
        guard replayDebtBreakdown.isPartial else { return "None" }
        return replayDebtBreakdown.unreadableSources.map { source in
            switch source {
            case .pendingStores: return "pending stores"
            case .durableQueue: return "queue entries"
            case .repositoryFallback: return "fallback entries"
            }
        }.joined(separator: ", ")
    }

    private var queueHeader: some View {
        HStack(alignment: .center, spacing: 10) {
            Label("Queue", systemImage: directionSymbolName)
                .font(.system(size: compact ? 12 : 13, weight: .semibold))
                .foregroundStyle(queueColor)

            BrainBarFlowStatusPill(
                text: summary.status.label,
                accentColor: queueColor
            )
        }
    }

    private var queueMetrics: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 14) {
                BrainBarLaneMetric(label: "Coverage", value: coverageText)
                BrainBarLaneMetric(label: "Last watcher heartbeat", value: watcherText)
            }

            VStack(alignment: .leading, spacing: 8) {
                BrainBarLaneMetric(label: "Coverage", value: coverageText)
                BrainBarLaneMetric(label: "Last watcher heartbeat", value: watcherText)
            }
        }
    }

    private var queueColor: Color {
        switch summary.status {
        case .empty, .stable:
            return BrainBarStateTheme.loading.theme.swiftUIColor
        case .draining:
            return BrainBarStateTheme.active.theme.swiftUIColor
        case .growing, .backlogged:
            return BrainBarStateTheme.degraded.theme.swiftUIColor
        case .unavailable:
            return BrainBarStateTheme.error.theme.swiftUIColor
        }
    }

    private var directionSymbolName: String {
        switch summary.status {
        case .empty, .stable:
            return "arrow.left.and.right"
        case .draining:
            return "arrow.down.right"
        case .growing, .backlogged:
            return "arrow.up.right"
        case .unavailable:
            return "exclamationmark.triangle"
        }
    }

    private var directionText: String {
        switch summary.status {
        case .empty:
            return "Empty"
        case .stable:
            return "Balanced"
        case .growing:
            return "Growing"
        case .draining:
            return "Draining"
        case .backlogged:
            return "Stalled"
        case .unavailable:
            return "Offline"
        }
    }
}

private struct BrainBarSeriesLegend: View {
    let primaryLabel: String
    let primaryColor: NSColor
    let primaryIsActive: Bool
    let secondaryLabel: String
    let secondaryColor: NSColor
    let secondaryIsActive: Bool
    let tertiaryLabel: String?
    let tertiaryColor: NSColor?
    let tertiaryIsActive: Bool

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 16) {
                legendItems
                Spacer(minLength: 0)
            }
            VStack(alignment: .leading, spacing: 6) {
                legendItems
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(accessibilityLabel)
    }

    @ViewBuilder
    private var legendItems: some View {
        legendItem(label: primaryLabel, color: primaryColor, isActive: primaryIsActive)
        legendItem(label: secondaryLabel, color: secondaryColor, isActive: secondaryIsActive)
        if let tertiaryLabel, let tertiaryColor {
            legendItem(label: tertiaryLabel, color: tertiaryColor, isActive: tertiaryIsActive)
        }
    }

    private var accessibilityLabel: String {
        var labels = [primaryLabel, secondaryLabel]
        if let tertiaryLabel {
            labels.append(tertiaryLabel)
        }
        return "\(labels.joined(separator: ", ")) write series"
    }

    private func legendItem(label: String, color: NSColor, isActive: Bool) -> some View {
        HStack(spacing: 6) {
            RoundedRectangle(cornerRadius: 3, style: .continuous)
                .fill(Color.brainBar(nsColor: color).opacity(isActive ? 1 : 0.35))
                .frame(width: 10, height: 10)
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(Color.brainBarTextSecondary.opacity(isActive ? 0.70 : 0.35))
                .lineLimit(1)
        }
        .fixedSize(horizontal: true, vertical: false)
    }
}

struct BrainBarDashboardLayout {
    let chartColumns: Int
    let overviewMetricColumns: Int
    let diagnosticColumns: Int
    let diagnosticItemColumns: Int
    let compactCards: Bool
    let outerPadding: CGFloat
    let sectionSpacing: CGFloat
    let gridSpacing: CGFloat
    let cardPadding: CGFloat
    let overviewTitleFontSize: CGFloat
    let overviewSubtitleFontSize: CGFloat
    let overviewStatsWidth: CGFloat
    let metricCardMinHeight: CGFloat
    let metricValueFontSize: CGFloat
    let sparklineHeight: CGFloat
    let panelCornerRadius: CGFloat
    let maxContentWidth: CGFloat

    init(containerSize: CGSize) {
        let compactWidth = containerSize.width < 920

        chartColumns = containerSize.width >= 1_040 ? 2 : 1
        overviewMetricColumns = containerSize.width >= 900 ? 4 : 2
        diagnosticColumns = containerSize.width >= 880 ? 2 : 1
        diagnosticItemColumns = containerSize.width >= 760 ? 2 : 1

        compactCards = compactWidth
        outerPadding = compactCards ? 16 : 24
        sectionSpacing = compactCards ? 14 : 20
        gridSpacing = compactCards ? 12 : 16
        cardPadding = compactCards ? 16 : 22
        overviewTitleFontSize = compactCards ? BrainBarDesignTokens.TypeScale.title : BrainBarDesignTokens.TypeScale.display
        overviewSubtitleFontSize = BrainBarDesignTokens.TypeScale.body
        overviewStatsWidth = compactCards ? 330 : 430
        metricCardMinHeight = compactCards ? 72 : 88
        metricValueFontSize = compactCards ? 32 : 40
        sparklineHeight = compactCards ? 112 : 140
        panelCornerRadius = BrainBarDesignTokens.Radius.xl
        maxContentWidth = 1_280
    }
}

private struct BrainBarMetricCard: View {
    let title: String
    let value: String
    let valueFontSize: CGFloat
    let minHeight: CGFloat
    let cardPadding: CGFloat

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)

            Text(value)
                .font(.system(
                    size: BrainBarDesignTokens.TypeScale.textSize(valueFontSize),
                    weight: .semibold,
                    design: .rounded
                ))
                .lineLimit(1)
                .minimumScaleFactor(BrainBarDesignTokens.TypeScale.minimumScaleFactor(
                    for: BrainBarDesignTokens.TypeScale.textSize(valueFontSize)
                ))
        }
        .frame(maxWidth: .infinity, minHeight: minHeight, alignment: .leading)
        .padding(cardPadding)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color.brainBarGlassSecondary)
        )
    }
}

private struct BrainBarLaneMetric: View {
    let label: String
    let value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value)
                .font(.system(size: 16, weight: .bold, design: .rounded))
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .monospacedDigit()
            Text(label)
                .font(.system(size: 10, weight: .semibold))
                .tracking(0.60)
                .foregroundStyle(Color.brainBarTextSecondary.opacity(0.50))
                .textCase(.uppercase)
        }
    }
}

private struct BrainBarDiagnosticCard: View {
    let title: String
    let rows: [(String, String)]
    let columns: Int

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title)
                .font(.system(size: 14, weight: .semibold))

            LazyVGrid(
                columns: Array(
                    // Cap tile width so diagnostics don't sprawl across a wide
                    // window — pairs of label/value stay compact and scannable
                    // (Part B: "diagnostics too wide").
                    repeating: GridItem(.flexible(minimum: 150, maximum: 260), spacing: 10, alignment: .leading),
                    count: columns
                ),
                alignment: .leading,
                spacing: 10
            ) {
                ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                    BrainBarDiagnosticTile(label: row.0, value: row.1)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(BrainBarDashboardCardStyle())
    }
}

private struct BrainBarHeroSection<Content: View>: View {
    let title: String
    @ViewBuilder let content: Content

    init(title: String, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.system(size: BrainBarDesignTokens.TypeScale.label, weight: .bold))
                .tracking(0.7)
                .foregroundStyle(Color.brainBarTextSecondary)
                .textCase(.uppercase)
            content
        }
        .frame(maxWidth: .infinity, minHeight: 104, alignment: .topLeading)
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                .fill(Color.brainBarGlassSecondary)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("brainbar.dashboard.hero.\(title.lowercased())")
    }
}

private struct BrainBarDiagnosticTile: View {
    let label: String
    let value: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 12, weight: .semibold))
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: BrainBarDesignTokens.Radius.md, style: .continuous)
                .fill(Color.brainBarGlassSecondary)
        )
    }
}

private struct BrainBarDashboardCardStyle: View {
    var emphasized = false
    var cornerRadius: CGFloat = 18

    var body: some View {
        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
            .fill(
                LinearGradient(
                    colors: emphasized
                        ? [
                            .brainBarGlassPrimary,
                            .brainBarGlassSecondary,
                        ]
                        : [
                            .brainBarGlassSecondary,
                            .brainBarGlassTertiary,
                        ],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(Color.brainBarBorderSoft, lineWidth: 1)
            )
            .overlay(alignment: .top) {
                Capsule(style: .continuous)
                    .fill(Color.brainBarWhite.opacity(0.06))
                    .frame(height: 1)
                    .padding(.horizontal, max(10, cornerRadius * 0.70))
            }
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .shadow(color: Color.brainBarBlack.opacity(0.30), radius: 8, y: 2)
    }
}

struct BrainBarFlowStatusPill: View {
    let text: String
    let accentColor: Color
    static let fontSize: CGFloat = 11
    static let minimumScaleFactor = BrainBarDesignTokens.TypeScale.minimumScaleFactor(for: fontSize)

    var body: some View {
        Text(text)
            .font(.system(size: Self.fontSize, weight: .semibold))
            .lineLimit(1)
            .truncationMode(.tail)
            .minimumScaleFactor(Self.minimumScaleFactor)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .fixedSize(horizontal: true, vertical: false)
            .background(accentColor.opacity(0.16), in: Capsule())
            .overlay(
                Capsule()
                    .stroke(accentColor.opacity(0.28), lineWidth: 1)
            )
    }
}

private struct BrainBarHeroSparkline: View {
    let label: String
    let values: [Int]
    let secondaryValues: [Int]
    let primarySeriesLabel: String?
    let secondarySeriesLabel: String?
    let tertiaryValues: [Int]
    let tertiarySeriesLabel: String?
    let latestBucketName: String
    let accentColor: NSColor
    let secondaryAccentColor: NSColor?
    let tertiaryAccentColor: NSColor?
    let activityWindowMinutes: Int
    let fetchedAt: Date
    let pulseRevision: Int
    let referenceValue: Int?
    let metricDisclosure: String?
    let accessibilitySummary: String?
    var lastBucketIsPartial = false
    var showsRestingAxes = false
    var plotsSeries = true

    var body: some View {
        GeometryReader { proxy in
            let renderSize = NSSize(
                width: max(proxy.size.width.rounded(.up), 1),
                height: max(proxy.size.height.rounded(.up), 1)
            )

            SparklineChart(
                presentation: SparklineChartPresentation(
                    label: label,
                    values: values,
                    secondaryValues: secondaryValues,
                    tertiaryValues: tertiaryValues,
                    primarySeriesLabel: primarySeriesLabel,
                    secondarySeriesLabel: secondarySeriesLabel,
                    tertiarySeriesLabel: tertiarySeriesLabel,
                    activityWindowMinutes: activityWindowMinutes,
                    latestBucketName: latestBucketName,
                    fetchedAt: fetchedAt,
                    metricDisclosure: metricDisclosure,
                    accessibilitySummary: accessibilitySummary,
                    lastBucketIsPartial: lastBucketIsPartial,
                    showsRestingAxes: showsRestingAxes,
                    plotsSeries: plotsSeries
                ),
                accentColor: accentColor,
                secondaryAccentColor: secondaryAccentColor,
                tertiaryAccentColor: tertiaryAccentColor,
                compact: SparklineRenderer.isCompact(size: renderSize),
                referenceValue: referenceValue
            )
            .id(pulseRevision)
            .frame(width: proxy.size.width, height: proxy.size.height)
        }
    }
}

struct BrainBarLoadingView: View {
    let title: String
    let subtitle: String

    var body: some View {
        VStack(spacing: 12) {
            ProgressView()
                .controlSize(.large)
            Text(title)
                .font(.system(size: 20, weight: .semibold))
            Text(subtitle)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(32)
    }
}

private struct BrainBarAppBackground: View {
    var body: some View {
        ZStack {
            LinearGradient(
                colors: [.brainBarBackgroundBase, .brainBarBackgroundAbyss],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            RadialGradient(
                colors: [.brainBarAccent.opacity(0.16), .clear],
                center: UnitPoint(x: 0.16, y: -0.10),
                startRadius: 0,
                endRadius: 760
            )
            RadialGradient(
                colors: [.brainBarAccentViolet.opacity(0.12), .clear],
                center: UnitPoint(x: 0.94, y: 0.06),
                startRadius: 0,
                endRadius: 680
            )
            RadialGradient(
                colors: [BrainBarStateTheme.active.theme.swiftUIColor.opacity(0.07), .clear],
                center: UnitPoint(x: 0.60, y: 1.16),
                startRadius: 0,
                endRadius: 720
            )
        }
        .ignoresSafeArea()
    }
}

private struct BrainBarGlassPanel: View {
    let cornerRadius: CGFloat
    var tint: Color = .brainBarAccent
    var emphasized = false

    var body: some View {
        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
            .fill(BrainBarDesignTokens.Glass.primaryMaterial)
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [
                                .brainBarGlassPrimary,
                                tint.opacity(emphasized ? 0.18 : 0.08),
                                .brainBarGlassSecondary,
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(Color.brainBarBorderSoft, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .shadow(color: .brainBarBlack.opacity(emphasized ? 0.32 : 0.24), radius: emphasized ? 36 : 24, y: emphasized ? 18 : 12)
    }
}

private struct BrainBarSectionLabel: View {
    let title: String
    let caption: String?

    init(_ title: String, caption: String? = nil) {
        self.title = title
        self.caption = caption
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 14) {
                Text(title.uppercased())
                    .font(.system(size: BrainBarDesignTokens.TypeScale.label, weight: .bold))
                    .tracking(1.6)
                    .foregroundStyle(Color.brainBarTextMuted)
                Rectangle()
                    .fill(
                        LinearGradient(
                            colors: [Color.brainBarBorderSoft, .clear],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    )
                    .frame(height: 1)
            }
            if let caption {
                Text(caption)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(Color.brainBarTextSecondary.opacity(0.70))
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

private struct WindowDragHandle: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        DragHandleView(frame: .zero)
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}

private final class DragHandleView: NSView {
    override var mouseDownCanMoveWindow: Bool {
        true
    }

    override func mouseDown(with event: NSEvent) {
        window?.performDrag(with: event)
    }
}

private struct WindowAttachmentView: NSViewRepresentable {
    let onResolve: (NSWindow) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = NSView(frame: .zero)
        DispatchQueue.main.async {
            if let window = view.window {
                onResolve(window)
            }
        }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        DispatchQueue.main.async {
            if let window = nsView.window {
                onResolve(window)
            }
        }
    }
}

@MainActor
private final class BrainBarWindowObserver: ObservableObject {
    @Published private(set) var isContentReady = false
    @Published private(set) var isWindowVisible = true

    private let coordinator: BrainBarWindowCoordinator
    private var observers: [NSObjectProtocol] = []
    private var preparedWindowNumber: Int?

    init(coordinator: BrainBarWindowCoordinator) {
        self.coordinator = coordinator
    }

    func attach(window: NSWindow) {
        let needsPreparation = preparedWindowNumber != window.windowNumber
        if needsPreparation {
            preparedWindowNumber = window.windowNumber
            isContentReady = false
            window.alphaValue = 0
        }

        removeObservers()
        configure(window: window)
        coordinator.attach(window: window)
        isWindowVisible = Self.isWindowActuallyVisible(window)

        if needsPreparation {
            DispatchQueue.main.async { [weak self, weak window] in
                self?.isContentReady = true
                window?.alphaValue = 1
            }
        } else if !isContentReady {
            isContentReady = true
            window.alphaValue = 1
        }

        let center = NotificationCenter.default
        observers = [
            center.addObserver(
                forName: NSWindow.didMoveNotification,
                object: window,
                queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.coordinator.captureCurrentFrame()
                }
            },
            center.addObserver(
                forName: NSWindow.didEndLiveResizeNotification,
                object: window,
                queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.coordinator.captureCurrentFrame()
                }
            },
            center.addObserver(
                forName: NSWindow.didChangeOcclusionStateNotification,
                object: window,
                queue: .main
            ) { [weak self, weak window] _ in
                Task { @MainActor [weak self, weak window] in
                    self?.isWindowVisible = Self.isWindowActuallyVisible(window)
                }
            },
            center.addObserver(
                forName: NSWindow.willCloseNotification,
                object: window,
                queue: .main
            ) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.isWindowVisible = false
                }
            },
        ]
    }

    private static func isWindowActuallyVisible(_ window: NSWindow?) -> Bool {
        guard let window else { return false }
        return window.isVisible && window.occlusionState.contains(.visible)
    }

    private func configure(window: NSWindow) {
        window.title = "BrainBar"
        window.minSize = NSSize(width: 760, height: 560)
        window.maxSize = NSSize(width: 1_600, height: 1_200)
        window.isMovable = false
        window.isMovableByWindowBackground = false
        window.styleMask.insert(.resizable)
        if let resolvedFrame = BrainBarWindowPlacement.resolvedFrame(
            persistedFrame: BrainBarWindowFrameStore().persistedFrame()
        ) {
            window.setFrame(resolvedFrame, display: true)
        }
    }

    private func removeObservers() {
        observers.forEach(NotificationCenter.default.removeObserver)
        observers.removeAll()
    }
}
