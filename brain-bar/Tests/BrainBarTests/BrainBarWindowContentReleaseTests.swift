import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// Memory audit 10 Dec 2026 (row 9 of 4A): the closed BrainBar window kept its whole SwiftUI tree, with its
/// CoreAnimation layers and IOSurfaces, because `isReleasedWhenClosed = false` and the hosting controller was
/// installed once and never let go. A closed window now drops that tree; the next open rebuilds it from `NDStore`,
/// which is where every piece of state that must survive a close already lives.
@MainActor
final class BrainBarWindowContentReleaseTests: XCTestCase {
    private final class MemoryDefaults: BrainBarKeyValueStoring {
        var values: [String: String] = [:]
        func string(forKey defaultName: String) -> String? { values[defaultName] }
        func setString(_ value: String?, forKey defaultName: String) { values[defaultName] = value }
    }

    private func makeController() -> BrainBarDashboardPanelController {
        let screen = NSRect(x: 0, y: 0, width: 2_560, height: 1_400)
        let controller = BrainBarDashboardPanelController(
            workspace: BrainBarRecordingWorkspace(), runtime: BrainBarRuntime(),
            frameStore: BrainBarWindowFrameStore(defaults: MemoryDefaults(),
                                                 key: BrainBarDashboardPanelController.frameDefaultsKey),
            screenFrames: { [screen] })
        controller.visibleFrameOverride = screen
        return controller
    }

    /// The release runs on the turn after the close, outside AppKit's close sequence. Each turn drains its own pool,
    /// as the app's main event loop does: AppKit's `contentViewController` setter autoreleases the controller it
    /// replaces, and XCTest's outer pool would otherwise hold it until the test returns.
    private func settle() {
        for _ in 0..<5 { autoreleasepool { RunLoop.main.run(until: Date().addingTimeInterval(0.02)) } }
    }

    private func findSubview<T: NSView>(ofType type: T.Type, in root: NSView) -> T? {
        if let match = root as? T { return match }
        for subview in root.subviews {
            if let match = findSubview(ofType: type, in: subview) { return match }
        }
        return nil
    }

    private func isWindowRoot(_ controller: NSViewController?) -> Bool {
        controller.map { String(describing: type(of: $0)).contains("NDWindowRoot") } ?? false
    }

    /// Builds and opens the window inside a pool: AppKit autoreleases the content controller while it shows and lays
    /// out the window, and XCTest's outer pool would keep those references until the test method returns.
    private func openedController(_ open: (BrainBarDashboardPanelController) -> Void = { $0.showDashboard() })
        -> BrainBarDashboardPanelController {
        autoreleasepool {
            let controller = makeController()
            open(controller)
            settle()
            return controller
        }
    }

    func testClosingTheWindowDeallocatesItsHostedContentTree() {
        let controller = openedController()
        defer { controller.dismiss() }

        weak var hosting: NSViewController?
        weak var hostedView: NSView?
        autoreleasepool {
            hosting = controller.windowForTesting.contentViewController
            hostedView = hosting?.view
            XCTAssertTrue(isWindowRoot(hosting), "precondition: the open window shows the dashboard")
            XCTAssertNotNil(hostedView)
        }

        autoreleasepool { controller.dismiss() }
        settle()

        XCTAssertNil(hosting, "a closed window must not keep the dashboard's hosting controller alive")
        XCTAssertNil(hostedView, "a closed window must not keep the dashboard's view tree (and its layers) alive")
        XCTAssertFalse(isWindowRoot(controller.windowForTesting.contentViewController),
                       "the closed window holds only a light placeholder")
    }

    func testClosingStopsTheVisibleOnlyObservers() throws {
        let controller = openedController()
        defer { controller.dismiss() }

        weak var swipeProbe: NDPageSwipeMonitor.Probe?
        weak var pagerClock: GlassTabPagerClock.ClockView?
        try autoreleasepool {
            let root = try XCTUnwrap(controller.windowForTesting.contentViewController?.view)
            swipeProbe = findSubview(ofType: NDPageSwipeMonitor.Probe.self, in: root)
            pagerClock = findSubview(ofType: GlassTabPagerClock.ClockView.self, in: root)
            XCTAssertNotNil(swipeProbe, "precondition: the open window listens for page swipes")
            XCTAssertNotNil(pagerClock, "precondition: the open window owns the pager's display clock")
        }

        autoreleasepool { controller.dismiss() }
        settle()

        // Each owns window notification observers (and the swipe probe a local event monitor while visible);
        // gone with its view, they can no longer fire for a window nobody sees.
        XCTAssertNil(swipeProbe, "the swipe monitor's view and its window observers are released on close")
        XCTAssertNil(pagerClock, "the pager clock's view and its close observer are released on close")
    }

    func testReopeningRebuildsTheContentAndKeepsThePage() {
        let controller = makeController()
        defer { controller.dismiss() }
        controller.showPage(.jobs)
        settle()
        let firstContent = ObjectIdentifier(controller.windowForTesting.contentViewController!)

        controller.dismiss()
        settle()
        controller.show()
        settle()

        let reopened = controller.windowForTesting.contentViewController
        XCTAssertTrue(isWindowRoot(reopened), "reopening shows the dashboard again")
        XCTAssertNotEqual(reopened.map(ObjectIdentifier.init), firstContent,
                          "reopening builds a fresh tree instead of reusing the released one")
        XCTAssertEqual(controller.newDesignStore.page, .jobs, "the selected page survives a close")
        XCTAssertEqual(controller.newDesignStore.shownPage, .jobs)
        let window = controller.windowForTesting
        XCTAssertEqual(reopened?.view.frame.size, window.contentRect(forFrameRect: window.frame).size,
                       "the rebuilt content fills the window on its first frame")
    }

    /// A station panel (`NDPanelPresenter`, a `@StateObject` in the tree) is a child window of the main window. Its owner
    /// goes with the released tree, so the panel must not stay attached and reappear with the next open.
    func testClosingDetachesAStationPanelLeftOpen() {
        let controller = openedController()
        defer { controller.dismiss() }
        let window = controller.windowForTesting
        let panel = NDKeyPanel(contentRect: NSRect(x: 0, y: 0, width: 200, height: 120), styleMask: [.borderless],
                               backing: .buffered, defer: true)
        panel.isReleasedWhenClosed = false
        window.addChildWindow(panel, ordered: .above)
        XCTAssertEqual(window.childWindows?.count, 1, "precondition: a station panel is open")

        autoreleasepool { controller.dismiss() }
        settle()
        XCTAssertEqual(window.childWindows?.count ?? 0, 0, "the closed window keeps no orphaned station panel")

        controller.show()
        settle()
        XCTAssertFalse(panel.isVisible, "reopening does not bring back a panel nobody owns")
    }

    func testReopeningBeforeTheDeferredReleaseKeepsTheLiveTree() {
        let controller = makeController()
        defer { controller.dismiss() }
        controller.showDashboard()
        settle()
        let content = controller.windowForTesting.contentViewController

        // Close and reopen inside one turn: the release scheduled by the close must not strip the shown window.
        controller.dismiss()
        controller.show()
        settle()

        XCTAssertTrue(controller.isShownForTesting)
        XCTAssertTrue(controller.windowForTesting.contentViewController === content,
                      "a window reopened before the release keeps the tree it is drawing")
    }

    func testTheWindowContentRebuildCostIsReported() throws {
        let controller = makeController()
        defer { controller.dismiss() }
        controller.showDashboard()
        settle()
        controller.dismiss()
        settle()

        // Open-to-first-layout: show() rebuilds, then the content is laid out once (what the first frame needs).
        var samples: [Double] = []
        for _ in 0..<5 {
            let start = CACurrentMediaTime()
            controller.show()
            controller.windowForTesting.contentView?.layoutSubtreeIfNeeded()
            samples.append((CACurrentMediaTime() - start) * 1_000)
            controller.dismiss()
            settle()
        }
        let sorted = samples.sorted()
        let line = "brainbar-window-rebuild-ms median=\(String(format: "%.1f", sorted[2])) " +
            "max=\(String(format: "%.1f", sorted[4])) samples=\(samples.map { String(format: "%.1f", $0) })"
        print(line)
        if let path = ProcessInfo.processInfo.environment["BRAINBAR_REBUILD_TIMING_PATH"] {
            try (line + "\n").write(toFile: path, atomically: true, encoding: .utf8)
        }
    }
}
