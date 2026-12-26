import AppKit
import BrainBarLifecycle
import Combine
import SwiftUI

enum BrainBarAppMenuCommands {
    static let settingsSceneTitle = "Settings…"
    static let settingsSceneEntryCount = 0
    static let manualCommandTitles = [settingsSceneTitle]

    static func isSettingsTitle(_ title: String) -> Bool {
        title.replacingOccurrences(of: "...", with: "…") == settingsSceneTitle
    }

    static var settingsEntryCountForTesting: Int {
        settingsSceneEntryCount + manualCommandTitles.filter(isSettingsTitle).count
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let runtime = BrainBarRuntime()

    private var statusPopoverController: BrainBarStatusPopoverController?
    private var collector: StatsCollector?
    private var faultNotifications: BrainBarFaultNotifications?
    private var dashboardPanel: BrainBarDashboardPanelController?
    private let windowActivationPolicy = BrainBarWindowActivationPolicy()
    private var toggleHotkey: HotkeyManager?
    private var pendingBrainBarURLs: [URL] = []
    private var hotkeyFileWatcher: DispatchSourceFileSystemObject?
    private var uiHeartbeatTimer: DispatchSourceTimer?
    private var daemonWatchdog: BrainBarLifecycleWatchdog?
    private var driveAuthTimer: Timer?
    private var driveTokenSamplingTask: Task<Void, Never>?
    /// S5: the shared status snapshot's one sampling cadence, for the app's lifetime.
    private var updateSamplingTask: Task<Void, Never>?
    private var statusSamplingTask: Task<Void, Never>?

    override init() { super.init() }

    init(dashboardPanel: BrainBarDashboardPanelController) {
        self.dashboardPanel = dashboardPanel
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
#if DEBUG && BRAINBAR_UI
        // Capture mode (stage 2): the real status item, dropdown and window, driven by one invented state. It starts no
        // server, sampler, watcher, hotkey or job, reads no file and writes none, and skips the one-instance check so it
        // can be captured beside an installed BrainBar.
        if let fixture = BrainBarDesignFixture.requested {
            launchDesignFixture(fixture)
            return
        }
#endif
        NSAppleEventManager.shared().setEventHandler(
            self,
            andSelector: #selector(handleGetURLEvent(_:withReplyEvent:)),
            forEventClass: AEEventClass(kInternetEventClass),
            andEventID: AEEventID(kAEGetURL)
        )

        startHotkeyFileWatcher()

        let runningInstances = NSRunningApplication.runningApplications(
            withBundleIdentifier: Bundle.main.bundleIdentifier ?? "com.brainlayer.BrainBar"
        )
        let otherInstances = runningInstances.filter { $0.processIdentifier != ProcessInfo.processInfo.processIdentifier }
        if let existingInstance = otherInstances.first {
            if BrainBarRestartHandoff.consumeIfMatches(existingPID: existingInstance.processIdentifier) {
                NSLog("[BrainBar] Continuing launch for requested restart while PID %d exits.", existingInstance.processIdentifier)
            } else {
                NSLog("[BrainBar] Another instance is already running (PID %d). Exiting.", existingInstance.processIdentifier)
                NSApp.terminate(nil)
                return
            }
        }

        NSApp.setActivationPolicy(.accessory)
        startUIHeartbeat()
        startDaemonWatchdog()
        configureRuntimeCallbacks()

        runtime.hotkeyStatus.onFallbackChange = { [weak self] in
            self?.configureToggleHotkey()
        }

        let workspace = BrainBarWorkspace()
        let dashboardPanel = BrainBarDashboardPanelController(
            workspace: workspace, runtime: runtime, activationPolicy: windowActivationPolicy
        )
        self.dashboardPanel = dashboardPanel
        statusPopoverController = BrainBarStatusPopoverController(workspace: workspace, runtime: runtime,
            dashboardPanelController: dashboardPanel,
            statusBar: SystemBrainBarStatusItemHost()
        )

        let dbPath = BrainBarServer.defaultDBPath()
        NSLog("[BrainBar] Starting UI shell; database at %@", dbPath)
        let collector = BrainBarAppSupport.makeUIStatsCollector(
            dbPath: dbPath,
            agentActivityMonitor: .live,
            brainBusEvents: BrainBusClient()
        )
        self.collector = collector
        BrainBarAppSupport.wireRuntime(runtime, dbPath: dbPath, collector: collector)

        let jobsModel = BrainBarSettingsViewModel(workspace: workspace,
            observabilityURL: BrainBarSettingsView.observabilityURL(databasePath: dbPath),
            watcherHealthURL: WatcherHealthReader.resolvedURL(),
            backupSources: .live(databasePath: dbPath),
            healthBadgeURL: BadgeStateReader.url(dbPath: dbPath),
            jobAlertsURL: BrainBarJobAlerts.producerURL(dbPath: dbPath, producerLabel: BrainBarJobAlerts.badgeProducerLabel),
            lifecycleLog: BrainBarLog.lifecycleLogFile())
        runtime.jobsModel = jobsModel
        collector.menuNeedsTextCoverage = { [weak jobsModel] in
            jobsModel.map { BrainBarMenuPresenter.needsKeywordCoverage($0.menuCapture(stats: nil)) } ?? false
        }
        runtime.updates.busy = { [weak jobsModel] in
            guard let model = jobsModel, model.hasCompletedLaunchdSample else { return "Job status unavailable" }
            for job in [BrainLayerLaunchdJob.backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
                if model.launchdObservations[job]?.calendarParentRunning == true { return "Maintenance calendar" }
                if model.launchdObservations[job]?.ownership == .supervisor,
                   model.launchdObservations[job]?.calendarParentRunning == nil { return "Job status unavailable" }
                if let observation = model.launchdObservations[job], observation.pid != nil || observation.loadState == .running { return job.title }
            }
            return nil
        }
        updateSamplingTask = Task { [updates = runtime.updates] in
            await updates.prepareInstaller()
            updates.resumeAttempt()
            await updates.check()
            var activity: NSObjectProtocol?
            defer { if let activity { ProcessInfo.processInfo.endActivity(activity) } }
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(2)) } catch { return }
                if updates.phase == .installing, activity == nil { activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: "BrainBar update") }
                if updates.phase != .installing, let current = activity { ProcessInfo.processInfo.endActivity(current); activity = nil }
                await updates.tick()
            }
        }
        let notifications = BrainBarFaultNotifications(center: BrainBarSystemNotificationCenter { [weak self] in
            self?.statusPopoverController?.openNotificationDestination()
        }, defaults: .standard)
        faultNotifications = notifications
        // This app-lifetime subscriber is independent of all menu rendering and its feature flag.
        notifications.observe(changes: jobsModel.objectWillChange.eraseToAnyPublisher()) { [weak jobsModel, weak collector] in
            guard let jobsModel else { return nil }
            let alerts: [String: String]?
            switch jobsModel.liveJobAlertsState {
            case .readable: alerts = jobsModel.liveJobAlerts?.active
            case .absent: alerts = [:]
            case .unread, .unavailable: alerts = nil
            }
            return .init(capture: jobsModel.menuCapture(stats: collector?.stats), jobAlerts: alerts)
        }
        // S5: one app-lifetime sampler feeds the icon, menu, Dashboard, Jobs and Backups, whether or
        // not a window is open; the views no longer start their own readers.
        statusSamplingTask = Task { await jobsModel.monitorStatus() }

        flushPendingBrainBarURLs()

        // Google Drive access for backups: checked at launch and every 30 minutes, so the
        // reconnect deadline appears at least 48 hours before expiry without opening Backups.
        runtime.driveAuth.install(runner: ProcessBrainLayerCLIRunner())
        let tokenURL = DriveTokenStatusSampler.tokenURL()
        let tokenSampler = DriveTokenStatusSampler(readStamp: { DriveTokenStatusSampler.stamp(url: tokenURL) }) {
            [driveAuth = runtime.driveAuth] in await driveAuth.refreshStatus()
        }
        driveTokenSamplingTask = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(2)) } catch { return }
                await tokenSampler.sample()
            }
        }
        runtime.maintenanceRetry.install(runner: ProcessBrainLayerCLIRunner())
        Task { [driveAuth = runtime.driveAuth] in await driveAuth.refreshStatus() }
        driveAuthTimer = Timer.scheduledTimer(withTimeInterval: 30 * 60, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in await self?.runtime.driveAuth.refreshStatus() }
        }

        collector.start()
        configureToggleHotkey()
        NSLog("[BrainBar] Runtime wired — launchMode=%@", String(describing: runtime.launchMode))
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        dashboardPanel?.prepareForClose()
        return .terminateNow
    }

#if DEBUG && BRAINBAR_UI
    private func launchDesignFixture(_ fixture: BrainBarDesignFixture.Name) {
        NSLog("[BrainBar] Design capture fixture: %@ (no services started)", fixture.rawValue)
        NSApp.setActivationPolicy(.accessory)
        let (dashboardPanel, status) = BrainBarDesignFixture.makeCaptureSurfaces(
            runtime: runtime, activationPolicy: windowActivationPolicy, statusBar: SystemBrainBarStatusItemHost())
        self.dashboardPanel = dashboardPanel
        statusPopoverController = status
        // Opens the fixture's page as before, or what BRAINBAR_DESIGN_OPEN / _TAB / _RANGE / _SCRIPT / _HOLD ask for.
        NDCaptureDriver.start(status: status, panel: dashboardPanel, fixturePage: fixture.page)
    }
#endif

    func applicationWillTerminate(_ notification: Notification) {
        faultNotifications?.stopObserving()
        faultNotifications = nil
        statusPopoverController?.stop()
        statusPopoverController = nil
        dashboardPanel?.dismiss()
        dashboardPanel = nil
        uiHeartbeatTimer?.cancel()
        uiHeartbeatTimer = nil
        daemonWatchdog?.stop()
        daemonWatchdog = nil
        driveTokenSamplingTask?.cancel()
        driveTokenSamplingTask = nil
        driveAuthTimer?.invalidate()
        driveAuthTimer = nil
        statusSamplingTask?.cancel()
        statusSamplingTask = nil
        hotkeyFileWatcher?.cancel()
        toggleHotkey?.stop()
        collector?.stop()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showDashboardPanel()
        return false // The existing window was handled, including when it was minimized.
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        ingestBrainBarURLs(urls)
    }

    private func configureRuntimeCallbacks() {
        runtime.onToggleRequested = { [weak self] in
            self?.toggleWindowSurface(nil)
        }
    }

    private func startUIHeartbeat() {
        let timer = BrainBarLifecycleWatchdog.makeHeartbeatTimer(
            path: BrainBarLifecycleWatchdog.uiHeartbeatPath,
            interval: 5,
            queue: .main
        )
        uiHeartbeatTimer = timer
    }

    private func startDaemonWatchdog() {
        let watchdog = BrainBarLifecycleWatchdog.makeDaemonWatchdog(socketPath: BrainBarServer.defaultSocketPath())
        daemonWatchdog = watchdog
        watchdog.start()
    }

    @objc private func handleGetURLEvent(_ event: NSAppleEventDescriptor, withReplyEvent reply: NSAppleEventDescriptor) {
        guard let urlString = event.paramDescriptor(forKeyword: AEKeyword(keyDirectObject))?.stringValue else {
            NSLog("[BrainBar] URL event missing direct object")
            return
        }
        guard let url = URL(string: urlString) else {
            NSLog("[BrainBar] Malformed URL in event (%d characters)", urlString.count)
            return
        }
        ingestBrainBarURLs([url])
    }

    // MARK: - Hotkey File Watcher

    private static let toggleFlagPath = "/tmp/.brainbar-toggle"

    private func startHotkeyFileWatcher() {
        let fd = Darwin.open("/tmp", O_EVTONLY)
        guard fd >= 0 else { return }
        let source = DispatchSource.makeFileSystemObjectSource(
            fileDescriptor: fd,
            eventMask: .write,
            queue: .main
        )
        source.setEventHandler { [weak self] in
            self?.checkHotkeyFlags()
        }
        source.setCancelHandler { Darwin.close(fd) }
        source.resume()
        hotkeyFileWatcher = source
    }

    private func checkHotkeyFlags() {
        if FileManager.default.fileExists(atPath: Self.toggleFlagPath) {
            try? FileManager.default.removeItem(atPath: Self.toggleFlagPath)
            runtime.handleToggleRequest()
        }
    }

    // MARK: - Menu Bar Popover

    @objc
    private func toggleWindowSurface(_ sender: Any?) {
        if let statusPopoverController {
            statusPopoverController.toggle(sender)
        }
    }

    func showDashboardPanel() {
        dashboardPanel?.show()
    }

    // MARK: - Hotkey

    private func configureToggleHotkey() {
        toggleHotkey?.stop()
        toggleHotkey = nil

        guard runtime.hotkeyStatus.useCGEventTapFallback else {
            runtime.hotkeyStatus.refreshStatusLine(eventTapActive: false)
            return
        }

        let gesture = GestureStateMachine()
        gesture.onSingleTap = { [weak self] in
            self?.runtime.handleToggleRequest()
        }
        gesture.onDoubleTap = { [weak self] in
            self?.runtime.handleToggleRequest()
        }

        let hotkey = HotkeyManager(gesture: gesture)
        hotkey.configure(keycodes: [118, 129], useModifierMode: false)
        let started = hotkey.start()
        toggleHotkey = started ? hotkey : nil
        runtime.hotkeyStatus.refreshStatusLine(eventTapActive: started)

        if !started {
            let permissions = HotkeyManager.permissionStatus()
            let message = BrainBarAppSupport.hotkeyPermissionFailureMessage(permissions: permissions)
            NSLog("[BrainBar.Hotkey] %@", message)

            let alert = NSAlert()
            alert.alertStyle = .warning
            alert.messageText = "BrainBar hotkey permission missing"
            alert.informativeText = message
            alert.addButton(withTitle: "OK")
            alert.runModal()
        }
    }

    private func ingestBrainBarURLs(_ urls: [URL]) {
        for url in urls {
            guard BrainBarURLAction.parse(url: url) != nil else { continue }
            if isReadyToHandleBrainBarURL() {
                handleBrainBarURL(url)
            } else {
                pendingBrainBarURLs.append(url)
            }
        }
    }

    private func flushPendingBrainBarURLs() {
        guard isReadyToHandleBrainBarURL(), !pendingBrainBarURLs.isEmpty else { return }
        let batch = pendingBrainBarURLs
        pendingBrainBarURLs.removeAll()
        for url in batch {
            handleBrainBarURL(url)
        }
    }

    private func isReadyToHandleBrainBarURL() -> Bool {
        dashboardPanel != nil && statusPopoverController != nil
    }

    private func handleBrainBarURL(_ url: URL) {
        guard let action = BrainBarURLAction.parse(url: url) else {
            NSLog("[BrainBar] Unhandled URL (scheme=%@ host=%@)", url.scheme ?? "", url.host ?? "")
            return
        }

        switch action {
        case .toggle:
            runtime.handleToggleRequest()
        case .dashboard, .settings:
            dashboardPanel?.showURLDestination(action)
        }
    }
}

struct BrainBarApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    /// The app's one SwiftUI scene owns no window. It used to be `Settings { EmptyView() }`; under the App lifecycle
    /// `NSApp.delegate` is SwiftUI's own app delegate (ours is only its adaptor), which itself answers AppKit's
    /// `applicationShouldOpenUntitledFile:` / `applicationOpenUntitledFile:` (asked at launch for the open-application
    /// event LaunchServices sends, e.g. `open`, Finder, Spotlight) and `showSettingsWindow:` by presenting a scene's
    /// window; with Settings the only scene, that was an empty "<app> Settings" window. A menu-bar extra that is never
    /// inserted has no window and no status item, so no route can present an empty window. Settings is reached only
    /// through the commands below and the status menu, which open the active design's own Settings surface.
    var body: some Scene {
        MenuBarExtra("BrainBar", isInserted: .constant(false)) {
            EmptyView()
        }
        .commands {
            CommandGroup(replacing: .appSettings) {
                Button(BrainBarAppMenuCommands.settingsSceneTitle) {
                    BrainBarSettingsActions.openSettingsWindow(databasePath: appDelegate.runtime.databasePath)
                }
                .keyboardShortcut(",", modifiers: [.command])
            }
        }
    }
}
