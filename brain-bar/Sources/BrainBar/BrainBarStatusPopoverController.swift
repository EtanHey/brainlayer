import AppKit
import Combine
import SwiftUI

/// Tests supply an in-memory host: AppKit only supports the system NSStatusBar,
/// not separately allocated bars. Keep that native lifecycle behind this seam.
@MainActor
protocol BrainBarStatusItem: AnyObject {
    var length: CGFloat { get }
    var menu: NSMenu? { get set }
    var button: NSButton? { get }
}

@MainActor
protocol BrainBarStatusItemHosting: AnyObject {
    func statusItem(withLength length: CGFloat) -> any BrainBarStatusItem
    func removeStatusItem(_ item: any BrainBarStatusItem)
}

@MainActor
final class SystemBrainBarStatusItemHost: BrainBarStatusItemHosting {
    private let bar = NSStatusBar.system

    private final class Item: BrainBarStatusItem {
        let native: NSStatusItem
        init(_ native: NSStatusItem) { self.native = native }
        var length: CGFloat { native.length }
        var menu: NSMenu? {
            get { native.menu }
            set { native.menu = newValue }
        }
        var button: NSButton? { native.button }
    }

    func statusItem(withLength length: CGFloat) -> any BrainBarStatusItem {
        Item(bar.statusItem(withLength: length))
    }

    func removeStatusItem(_ item: any BrainBarStatusItem) {
        guard let item = item as? Item else { preconditionFailure("Status item belongs to another host") }
        bar.removeStatusItem(item.native)
    }
}

/// The small menu-bar status item (#963, vNext D5), like VoiceBar's: its icon draws the live
/// sparkline and badge, and every click opens a short menu. Dashboard and Settings open in the
/// one real BrainBar window.
@MainActor
final class BrainBarStatusPopoverController: NSObject, NSMenuDelegate {
    let statusItemForTesting: any BrainBarStatusItem
    let contextMenuForTesting: NSMenu

    private var menuQuit: () -> Void = { BrainBarProcessControl.quit() }
    private var menuRestart: () -> Void = { BrainBarProcessControl.restart() }
    private var diagnosticsOpener: (() -> Void)?
    private var newDesignCancellables: Set<AnyCancellable> = []
    private var hasNewDesignStore = false
    private struct NewIconRenderState: Equatable {
        let state: NDIcon.State
        let appearance: NSAppearance.Name?
    }
    private var lastNewIconRenderState: NewIconRenderState?
    private lazy var newDesignStore: NDStore = {
        hasNewDesignStore = true
        let store = dashboardPanelController?.newDesignStore ?? NDStore.shared(for: runtime, workspace: workspace)
        store.$model.receive(on: RunLoop.main).sink { [weak self] _ in
            self?.renderNewIcon()
        }.store(in: &newDesignCancellables)
        return store
    }()
    private lazy var newMenuBuilder: NDMenuBuilder = {
        let builder = NDMenuBuilder(store: newDesignStore, perform: { [weak self] action in self?.performNew(action) },
                                    openWindow: { [weak self] page in
                                        // After the menu's tracking ends, as before; a main-actor task, so `self` is
                                        // never sent across isolation (Swift 6.2 on CI rejected the dispatch closure).
                                        Task { @MainActor [weak self] in self?.dashboardPanelController?.showPage(page) }
                                    })
        builder.menuDismiss = { [weak self] in self?.contextMenuForTesting.cancelTracking() }
        builder.diagnosticsOpener = { [weak self] in self?.openDiagnostics(nil) }
        return builder
    }()

    private func performNew(_ action: BrainBarMenuAction) {
        contextMenuForTesting.cancelTracking()
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            switch action {
            case .settings: self.dashboardPanelController?.showSettings()
            case .quit: self.menuQuit()
            // A capture fixture never relaunches anything: Restart only quits it.
            case .restart: self.newDesignStore.isFixture ? self.menuQuit() : self.menuRestart()
            case .row(.openStorageSettings): self.dashboardPanelController?.showPage(.backups)
            case let .row(kind): self.newDesignStore.perform(kind)
            }
        }
    }

    /// The brain in the new design's state: the count beside it, and dimmed before the first reading.
    private func renderNewIcon() {
        guard !isStopped else { return }
        // F04: the store samples only while a surface shows the new design.
        newDesignStore.setIconActive(true)
        guard !isMenuTracking, let button = statusItemForTesting.button else { return }
        let model = newDesignStore.model
        let r1 = newDesignStore.r1
        let appearance = button.effectiveAppearance
        let rendered = NewIconRenderState(state: NDIcon.state(model, r1),
                                         appearance: appearance.bestMatch(from: Self.iconAppearances))
        // AppKit can notify effectiveAppearance again when setImage invalidates layout.
        // Replacing an identical icon here feeds that notification back indefinitely.
        if rendered != lastNewIconRenderState || button.image == nil {
            lastNewIconRenderState = rendered
            button.image = NDIcon.image(for: model, r1, appearance: appearance)
        }
        if button.alphaValue != 1 { button.alphaValue = 1 }
        let label = "BrainBar — " + r1.headline
        if button.image?.accessibilityDescription != label { button.image?.accessibilityDescription = label }
        if button.accessibilityLabel() != label { button.setAccessibilityLabel(label) }
        if button.toolTip != r1.headline { button.toolTip = r1.headline }
    }
    private let workspace: any BrainBarWorkspaceActing
    private let runtime: BrainBarRuntime
    private let dashboardPanelController: BrainBarDashboardPanelController?
    private let statusBar: any BrainBarStatusItemHosting
    private var isStopped = false
    private var isMenuTracking = false
    private var runtimeCancellables: Set<AnyCancellable> = []
    private var collectorCancellables: Set<AnyCancellable> = []
    /// S5: the shared status model's changes, which re-render the icon and tooltip.
    private var statusModelCancellables: Set<AnyCancellable> = []
    private let badgeReadQueue = DispatchQueue(label: "com.brainlayer.brainbar.badge-read", qos: .utility)
    private var badgeReadGeneration = UUID()
    private var badgePresentation = BadgeStatePresentation.failVisible("Badge state has not been read yet.")
    /// The badge as read, before reconciling with the job-alert state; re-reconciled on menu open.
    private var rawBadgePresentation: BadgeStatePresentation?
    private var jobAlertsURL: URL?
    private var appearanceObservation: NSKeyValueObservation?
    private var appAppearanceObservation: NSKeyValueObservation?
    init(
        workspace: any BrainBarWorkspaceActing,
        runtime: BrainBarRuntime,
        dashboardPanelController: BrainBarDashboardPanelController?,
        statusBar: any BrainBarStatusItemHosting
    ) {
        self.workspace = workspace
        self.runtime = runtime
        self.dashboardPanelController = dashboardPanelController
        self.statusBar = statusBar
        statusItemForTesting = statusBar.statusItem(withLength: NSStatusItem.variableLength)
        contextMenuForTesting = NSMenu(title: "BrainBar")
        super.init()

        configureContextMenu()
        configureStatusItem()
        bindRuntime()

        dashboardPanelController?.statusItemButton = statusItemForTesting.button
    }

    /// Includes the attention prefix and ellipsis, so long errors cannot widen the menu.
    nonisolated private static let statusLineTitleMaxCharacters = 60

    /// The menu's first, informational row; its tooltip retains the full reason.
    nonisolated static func statusLineTitle(for badge: BadgeStatePresentation) -> String {
        guard badge.badgeOn || !badge.activeMessages.isEmpty else { return "Nothing needs attention" }
        let prefix = badge.badgeOn ? "Needs attention: " : "Info: "
        let title = prefix + badge.reason
        guard title.count > statusLineTitleMaxCharacters else { return title }

        let reasonPrefix = badge.reason.prefix(statusLineTitleMaxCharacters - prefix.count - 1)
        let boundary = reasonPrefix.lastIndex(where: { $0.isWhitespace }) ?? reasonPrefix.endIndex
        let shortenedReason = String(reasonPrefix[..<boundary]).trimmingCharacters(in: .whitespacesAndNewlines)
        return prefix + shortenedReason + "…"
    }

    /// The menu's first row from the shared snapshot (S5).
    nonisolated static func statusLineTitle(for verdict: BrainBarStatusVerdict) -> String {
        if verdict.wakeCatchUpPending, !verdict.needsAttention { return "Checking after sleep…" }
        if let dot = verdict.dotOverride { return verdict.overrideHeadline(dot) }
        if verdict.needsAttention {
            let reason = verdict.attention.joined(separator: "; ")
            return statusLineTitle(for: BadgeStatePresentation(badgeOn: true, reason: reason, activeCodes: []))
        }
        if !verdict.notices.isEmpty {
            let reason = verdict.notices.joined(separator: "; ")
            return statusLineTitle(for: BadgeStatePresentation(badgeOn: false, reason: reason, activeCodes: [],
                                                               activeMessages: verdict.notices))
        }
        return verdict.isChecking ? "Checking status…" : "Nothing needs attention"
    }

    /// The failing job behind an active job-alert badge code (`job_alert_<key>`), or nil.
    static func jobAlertKey(for badge: BadgeStatePresentation) -> String? {
        guard badge.badgeOn else { return nil }
        return badge.activeCodes.first { $0.hasPrefix(jobAlertCodePrefix) }.map { String($0.dropFirst(jobAlertCodePrefix.count)) }
    }

    private static let jobAlertCodePrefix = "job_alert_"
    static let showLogTitle = "Show log"

    /// The menu's rows as titles, in order; "" is a separator. The render harness draws these.
    /// `showLogItem` is the Show log row's title, when it differs from "Show log".
    static func menuRowTitles(for badge: BadgeStatePresentation, showLogItem: String? = nil) -> [String] {
        [statusLineTitle(for: badge)] + (jobAlertKey(for: badge) == nil ? [] : [showLogItem ?? showLogTitle])
            + ["", "Open Dashboard", "Settings…", "", "Restart BrainBar", "", "Quit BrainBar"]
    }

    /// An action label, never a claim that a file or folder has already opened.
    static func showLogItemTitle(
        for badge: BadgeStatePresentation,
        paths: BrainBarBackupSources.Paths,
        fileExists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }
    ) -> String? {
        guard let key = jobAlertKey(for: badge) else { return nil }
        return showLogItemTitle(forKey: key, paths: paths, fileExists: fileExists)
    }

    private static func showLogItemTitle(
        forKey key: String, paths: BrainBarBackupSources.Paths,
        fileExists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }
    ) -> String {
        if let log = BrainBarJobAlerts.logURL(forKey: key, paths: paths), fileExists(log) { return showLogTitle }
        return "Open logs folder"
    }

    func toggle(_ sender: Any?) {
        dashboardPanelController?.toggle(anchoredTo: statusItemForTesting.button)
    }

    func show(_ sender: Any?) {
        dashboardPanelController?.show(anchoredTo: statusItemForTesting.button)
    }

    func close(_ sender: Any?) {
        dashboardPanelController?.dismiss()
    }

    func stop() {
        guard !isStopped else { return }
        isStopped = true
        runtimeCancellables.removeAll()
        collectorCancellables.removeAll()
        statusModelCancellables.removeAll()
        newDesignCancellables.removeAll()
        if hasNewDesignStore { newDesignStore.setIconActive(false) }
        badgeReadGeneration = UUID()
        appearanceObservation?.invalidate()
        appearanceObservation = nil
        appAppearanceObservation?.invalidate()
        appAppearanceObservation = nil
        NSWorkspace.shared.notificationCenter.removeObserver(self,
            name: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification, object: nil)
        NotificationCenter.default.removeObserver(self, name: NSMenu.didBeginTrackingNotification, object: contextMenuForTesting)
        contextMenuForTesting.cancelTracking()
        isMenuTracking = false
        close(nil)
        dashboardPanelController?.statusItemButton = nil
        contextMenuForTesting.delegate = nil
        statusItemForTesting.menu = nil
        statusBar.removeStatusItem(statusItemForTesting)
    }

    private func configureStatusItem() {
        statusItemForTesting.menu = contextMenuForTesting
        guard let button = statusItemForTesting.button else { return }
        renderNewIcon()
        observeAppearance(of: button)
    }

    private func bindRuntime() {
        runtime.$collector
            .receive(on: RunLoop.main)
            .sink { [weak self] collector in
                self?.bindCollector(collector)
            }
            .store(in: &runtimeCancellables)
        runtime.$jobsModel
            .receive(on: RunLoop.main)
            .sink { [weak self] model in
                self?.bindStatusModel(model)
            }
            .store(in: &runtimeCancellables)
    }

    func openNotificationDestination() {
        let button: NSButton? = statusItemForTesting.button
        BrainBarNotificationClick.perform(hasButton: button != nil, popup: {
            guard let button, button.window != nil else { return false }
            NSApp.activate()
            return contextMenuForTesting.popUp(positioning: nil, at: NSPoint(x: 0, y: button.bounds.minY), in: button)
        }, settings: { self.openSettings(nil) })
    }

    /// S5: the icon and its tooltip follow the one shared snapshot, refreshed whenever the model
    /// publishes, whether or not the Dashboard is open.
    private func bindStatusModel(_ model: BrainBarSettingsViewModel?) {
        guard !isStopped else { return }
        statusModelCancellables.removeAll()
        // B6: the binding consumes the published snapshot; it never reads a file itself.
        model?.$publishedStatus
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in self?.renderCurrentStatus() }
            .store(in: &statusModelCancellables)
        renderCurrentStatus()
    }

    /// The verdict every surface shares; without the shared model, the badge alone.
    private var currentVerdict: BrainBarStatusVerdict {
        if let model = runtime.jobsModel { return model.publishedStatus.verdict }
        let badge = badgePresentation
        if let health = badge.healthVerdict {
            let fresh = health.isFresh(now: Date())
            return .init(attention: health.checks.filter { $0.state == .red && health.dot == .red }.map(\.text),
                         notices: (fresh ? [] : [health.fallbackNotice(now: Date())]) + Self.verdictRows(health).map(\.text),
                         isChecking: false, dotOverride: fresh ? health.renderedDot : health.staleRenderedDot,
                         healthVerdictIsStale: !fresh)
        }
        var notices: [String] = []
        if badge.healthVerdictUnreadable { notices.append("Health check result could not be read") }
        return badge.badgeOn ? .init(attention: [badge.reason], notices: notices, isChecking: false)
            : .init(attention: [], notices: notices + badge.activeMessages, isChecking: false)
    }

    private func renderCurrentStatus() {
        renderNewIcon()
    }

    private func bindCollector(_ collector: StatsCollector?) {
        guard !isStopped else { return }
        collectorCancellables.removeAll()
        badgeReadGeneration = UUID()
        badgePresentation = .failVisible("Badge state has not been read yet.")
        rawBadgePresentation = nil
        guard let collector else { return }

        Publishers.CombineLatest(collector.$stats, collector.$state)
            .receive(on: RunLoop.main)
            .sink { [weak self] _, _ in
                self?.renderStatusIcon()
            }
            .store(in: &collectorCancellables)

        let cadence = ObservabilityReader.installedHealthCheckCadence
        let generation = badgeReadGeneration
        let history = BadgeReadHistory()
        let badgeURL = BadgeStateReader.url(dbPath: collector.databasePathForObservability)
        let alertsURL = BrainBarJobAlerts.producerURL(
            dbPath: collector.databasePathForObservability, producerLabel: BrainBarJobAlerts.badgeProducerLabel
        )
        jobAlertsURL = alertsURL
        refreshBadge(url: badgeURL, alertsURL: alertsURL, cadence: cadence, history: history, generation: generation)
        Timer.publish(every: max(cadence.interval, 1), on: .main, in: .common)
            .autoconnect()
            .sink { [weak self] _ in
                self?.refreshBadge(url: badgeURL, alertsURL: alertsURL, cadence: cadence, history: history, generation: generation)
            }
            .store(in: &collectorCancellables)
    }

    private func refreshBadge(
        url: URL,
        alertsURL: URL,
        cadence: ObservabilityCadence,
        history: BadgeReadHistory,
        generation: UUID
    ) {
        // B6: in the app, the model's one sampler reads the badge and alerts; no second timer read.
        guard runtime.jobsModel == nil else { return }
        badgeReadQueue.async { [weak self] in
            let raw = BadgeStateReader.read(url: url, now: Date(), cadence: cadence, history: history)
            // B2: a recovered job alert clears here exactly as on Backups and the Dashboard.
            let alerts = BrainBarJobAlerts.read(url: alertsURL)
            let badge = raw.reconciled(with: alerts)
            Task { @MainActor [weak self] in
                guard let self, self.badgeReadGeneration == generation else { return }
                self.rawBadgePresentation = raw
                self.badgePresentation = badge
                self.renderCurrentStatus()
            }
        }
    }

    private func renderStatusIcon() {
        // Setting NSStatusBarButton.image relayouts its variable-length status item.
        // Keep AppKit's tracking anchor stable.
        guard !isStopped, !isMenuTracking else { return }
        renderNewIcon()
    }

    struct VerdictRow: Equatable {
        let text: String
        var state: BrainBarHealthVerdict.State? = nil
        var isOld = false
    }

    nonisolated static func problemRows(_ verdict: BrainBarStatusVerdict, health: BrainBarHealthVerdict?) -> [VerdictRow] {
        var seen = Set<String>()
        return (verdict.currentRows + verdict.oldNotices).filter { seen.insert($0).inserted }.map { text in
            VerdictRow(text: text, state: health?.dot == .green ? nil
                : health?.checks.first(where: { $0.text == text })?.state
                    ?? (verdict.attention.contains(text) ? .red : nil), isOld: verdict.oldNotices.contains(text))
        }
    }

    nonisolated static func verdictRows(_ verdict: BrainBarHealthVerdict, details: [String] = []) -> [VerdictRow] {
        let primary = verdict.checks.filter { $0.state != .green }.map {
            VerdictRow(text: $0.text, state: verdict.dot == .green ? nil : $0.state)
        } + verdict.notes.map { VerdictRow(text: $0.message) }
        let shown = Set(primary.map(\.text))
        return primary + details.filter { !shown.contains($0) }.map { VerdictRow(text: $0) }
    }

    static let menuWidth: CGFloat = 390

    static func backupReceiptColor(_ tone: ObservabilityStatusTone, verdictMode: Bool) -> NSColor {
        if verdictMode { return .secondaryLabelColor }
        return switch tone {
        case .green: BrainBarDesignTokens.Colors.statusOK
        case .red: BrainBarDesignTokens.Colors.statusError
        case .amber: BrainBarDesignTokens.Colors.statusAttention
        case .neutral: BrainBarDesignTokens.Colors.statusUnknown
        }
    }

    /// A menu row never wraps past this many lines; its tooltip keeps the full text.
    static let menuRowLineLimit = 2

    static func verdictDetailRow(_ row: VerdictRow, width: CGFloat, separator: Bool = false,
                                 lineLimit: Int? = menuRowLineLimit) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if separator { Divider() }
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                if let state = row.state {
                    Circle().fill(state == .red ? Color.red : Color.orange).frame(width: 6, height: 6)
                }
                Text(row.text).foregroundStyle(row.isOld || row.state == nil ? .secondary : .primary)
                    .lineLimit(lineLimit)
                    .truncationMode(.tail)
                    .fixedSize(horizontal: false, vertical: true)
                    .opacity(row.isOld ? 0.58 : 1)
            }
        }.font(.system(size: 13)).frame(width: width, alignment: .leading)
    }

    /// The headline's dot: the same color the menu-bar icon draws.
    static func headlineDotImage(_ dot: BrainBarRenderedDot) -> NSImage {
        let color: NSColor = switch dot {
        case .green: BrainBarDesignTokens.Colors.statusOK
        case .amber: BrainBarDesignTokens.Colors.statusAttention
        case .red: BrainBarDesignTokens.Colors.statusError
        }
        let image = NSImage(size: NSSize(width: 9, height: 9), flipped: false) { rect in
            color.setFill()
            NSBezierPath(ovalIn: rect.insetBy(dx: 0.5, dy: 0.5)).fill()
            return true
        }
        image.accessibilityDescription = "Status \(dot.rawValue)"
        return image
    }

    static let iconAppearances: [NSAppearance.Name] = [.aqua, .darkAqua, .accessibilityHighContrastAqua,
                                                       .accessibilityHighContrastDarkAqua]

    static func statusIconImage(stats: BrainDatabase.DashboardStats, badgeOn: Bool, dot: BrainBarRenderedDot? = nil) -> NSImage {
        return SparklineRenderer.renderStatusBarIcon(
            agent: stats.recentAgentWriteBuckets,
            watcher: stats.recentWatcherWriteBuckets,
            badgeOn: badgeOn,
            dot: dot,
            size: NSSize(width: 26, height: 14)
        )
    }

    /// R2-1: an appearance or contrast change re-renders (after tracking ends, via the guard).
    private func observeAppearance(of button: NSButton) {
        appearanceObservation = button.observe(\.effectiveAppearance, options: [.new]) { [weak self] _, _ in
            DispatchQueue.main.async { self?.renderCurrentStatus() }
        }
        // System-wide changes (dark mode, Increase Contrast) also arrive as the app's appearance.
        appAppearanceObservation = NSApplication.shared.observe(\.effectiveAppearance, options: [.new]) { [weak self] _, _ in
            DispatchQueue.main.async { self?.renderCurrentStatus() }
        }
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(accessibilityDisplayOptionsDidChange(_:)),
            name: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification, object: nil)
    }

    @objc private func accessibilityDisplayOptionsDidChange(_: Notification) {
        renderCurrentStatus()
    }

#if DEBUG
    func setDiagnosticsOpenerForTesting(_ opener: @escaping () -> Void) { diagnosticsOpener = opener }
    func setMenuTrackingForTesting(_ tracking: Bool) { isMenuTracking = tracking }
    var statusVerdictForTesting: BrainBarStatusVerdict { currentVerdict }
    var statusDotForTesting: Bool { currentVerdict.needsAttention }
    func renderStatusIconForTesting(stats _: BrainDatabase.DashboardStats, state _: PipelineState) {
        renderStatusIcon()
    }
    func setBadgeForTesting(_ raw: BadgeStatePresentation, alertsURL: URL) {
        rawBadgePresentation = raw
        badgePresentation = raw
        jobAlertsURL = alertsURL
        runtime.jobsModel?.applyHealthBadge(raw, alertsRead: BrainBarJobAlerts.readResult(url: alertsURL))
    }
#endif

    @objc private func menuTrackingDidBegin(_ notification: Notification) {
        guard let menu = notification.object as? NSMenu else { return }
        menuWillOpen(menu)
    }

    func menuWillOpen(_ menu: NSMenu) {
        guard menu === contextMenuForTesting, !isStopped else { return }
        isMenuTracking = true
        Task { [driveAuth = runtime.driveAuth] in await driveAuth.refreshIfStale() }
    }

    func menuDidClose(_ menu: NSMenu) {
        guard menu === contextMenuForTesting, isMenuTracking else { return }
        isMenuTracking = false
        // menuDidClose is still inside AppKit's tracking teardown. Apply only after
        // it returns, and never flush a prior close into an immediately reopened menu.
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isStopped, !self.isMenuTracking else { return }
            // Flush the latest shared verdict now that the tracking anchor is released.
            self.renderCurrentStatus()
        }
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        if let model = runtime.jobsModel {
            // B6: opening the menu reads no file. It shows the sampler's cached inputs, and only
            // re-publishes from them (e.g. a Drive change that landed since the last tick).
            if let raw = model.healthBadge { badgePresentation = raw.reconciled(with: model.liveJobAlerts) }
            model.republishStatus()
            renderCurrentStatus()
        } else {
            reconcileBadgeFromAlertFile()
        }
        newDesignStore.refresh()
        newMenuBuilder.populate(menu)
        renderNewIcon()
    }

    @objc private func openDiagnostics(_ sender: Any?) {
        contextMenuForTesting.cancelTracking()
        Task { @MainActor [weak self] in
            guard let self else { return }
            if let diagnosticsOpener { diagnosticsOpener() } else { newDesignStore.showDiagnostics() }
        }
    }

    func menu(_ menu: NSMenu, willHighlight item: NSMenuItem?) {
        newMenuBuilder.menu(menu, willHighlight: item)
    }

    /// Without the shared model, the menu reconciles the badge with the alert file.
    private func reconcileBadgeFromAlertFile() {
        guard let raw = rawBadgePresentation, let jobAlertsURL else { return }
        badgePresentation = raw.reconciled(with: BrainBarJobAlerts.read(url: jobAlertsURL))
        // The icon and its tooltip follow the menu (Macroscope #1062), not the next read.
        renderCurrentStatus()
    }

    private func configureContextMenu() {
        contextMenuForTesting.delegate = self
        // Native tracking begins before menuNeedsUpdate reconciles badge/job alerts.
        NotificationCenter.default.addObserver(self, selector: #selector(menuTrackingDidBegin(_:)),
            name: NSMenu.didBeginTrackingNotification, object: contextMenuForTesting)
        contextMenuForTesting.autoenablesItems = false
        newMenuBuilder.populate(contextMenuForTesting)
    }

    @objc private func openSettings(_ sender: Any?) {
        BrainBarSettingsActions.openSettingsWindow(databasePath: runtime.databasePath)
    }
}
