import AppKit
import QuartzCore
import SwiftUI
import XCTest
@testable import BrainBar

@MainActor
final class BrainBarNativeTabSelectionTests: XCTestCase {
    func testNativeDragReleaseOnTargetDoesNotStartAnotherSelectionAnimation() throws {
        for (path, press, target) in [([1], 0, 1), ([1, 2], 0, 2), ([2, 1], 1, 1)] {
            try checkPointerRelease(path: path, press: press, target: target) { control, pager in
                XCTAssertFalse(pager.needsFrames, "AppKit is already animating the release")
                XCTAssertNil(visibleLens(in: control), "Only the native highlight is visible after mouse-up")
            }
        }
    }

    func testNativeDragReleasePastEitherEndSelectsTheNearestTab() throws {
        try checkPointerRelease(path: [1, 2, 3], target: 2) { _, _ in }
        try checkPointerRelease(path: [1, 0, -1], start: 2, target: 0) { _, _ in }
    }

    func testHoverAfterNativeDragKeepsOnlyTheNativeSelection() throws {
        try checkPointerRelease(path: [1], target: 1) { control, pager in
            let point = try pointerPoint(for: 2, in: control)
            control.mouseMoved(with: try pointerEvent(.mouseMoved, point: point, in: control))
            XCTAssertNil(visibleLens(in: control), "Hover cannot reveal the pager's swipe lens")
            XCTAssertEqual(control.selectedSegment, 1)
            XCTAssertEqual(pager.shownSelection, 1)
        }
    }

    func testToolbarRebuildDoesNotRestoreAnUnselectedTabRollover() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("Requires the system glass toolbar") }
        let (window, toolbar) = TabInk.makeWindow(store: fixture(), appearance: .darkAqua, content: false)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let titlebar = try XCTUnwrap(window.contentView?.superview)
        BrainBarPageTabInkTests.applyUpdates(titlebar)
        let toolbarTabs = try XCTUnwrap(toolbar.toolbar.items.first { $0.itemIdentifier == NDToolbar.pages }?.view)
        let control = try control(in: toolbarTabs, named: "Pages")

        control.updateTrackingAreas()

        XCTAssertTrue(control.trackingAreas.allSatisfy { $0.userInfo?["item"] == nil },
                      "A titlebar rebuild cannot create a second pill on an unselected tab")
    }

    func testNativeClickStillUsesThePagerSpring() throws {
        guard #available(macOS 27.0, *) else { throw XCTSkip("Requires AppKit's glass press tracking") }
        let store = fixture()
        let host = HiddenHost(NDPageTabs(store: store), size: NSSize(width: 390, height: 80))
        defer { host.window.close() }
        let control = try control(in: host.view, named: "Pages")
        store.tabs.isLive = { true }

        try trackPointer(on: control, press: 1, path: [], release: 1)

        XCTAssertEqual(store.tabs.selection, 1)
        XCTAssertEqual(store.tabs.phase, .settling)
        XCTAssertNotNil(visibleLens(in: control))
    }

    func testNativeSelectionThroughSwipesAndActions() throws {
        let store = fixture()
        let attached = HiddenHost(NDPageTabs(store: store), size: NSSize(width: 390, height: 80))
        let barePager = GlassTabPager(count: 3)
        barePager.isLive = { true }
        let bare = HiddenHost(strip(barePager), size: NSSize(width: 390, height: 80))
        defer { attached.window.close(); bare.window.close() }
        let installed = try control(in: attached.view, named: "Pages")
        let standalone = try control(in: bare.view, named: "VoiceBar tabs")
        store.tabs.isLive = { true }
        for (control, pager, host) in [(installed, store.tabs, attached), (standalone, barePager, bare)] {
            func check(_ step: String) {
                host.layout()
                let moving = pager.phase != .resting
                XCTAssertEqual(visibleLens(in: control) != nil, moving, step)
                XCTAssertEqual((0..<control.segmentCount).count { control.isSelected(forSegment: $0) }, moving ? 0 : 1, step)
                XCTAssertEqual(control.selectedSegment, moving ? -1 : pager.shownSelection, step)
            }

            check("Rest")
            // macOS 15 leaves Overview selected when only the cell callbacks run in a hidden window.
            // The synthetic press-drag is verified on macOS 27. The native action is exercised on both.
            if #available(macOS 27.0, *) {
                try simulatePointerTracking(control, check: check)
                XCTAssertEqual(pager.selection, 1, "Lift action selected Backups in the pager")
            }
            pager.jump(to: 0)
            check("Reset")
            pager.grab(at: 1)
            for step in 1...20 {
                pager.drag(by: 0.05, at: 1 + Double(step) * 0.025)
                check("Slow swipe, step \(step)")
                if step != 10 {
                    XCTAssertEqual(pager.shownSelection, step < 10 ? 0 : 1, "Slow swipe, step \(step)")
                }
            }
            pager.release(at: 1.75)
            check("Slow release")
            XCTAssertEqual(pager.selection, 1)

            pager.jump(to: 0)
            pager.grab(at: 2)
            for step in 1...6 {
                pager.drag(by: 0.05, at: 2 + Double(step) * 0.005)
                check("Flick, step \(step)")
                XCTAssertEqual(pager.shownSelection, 0)
            }
            pager.release(at: 2.031)
            check("Flick release below halfway")
            XCTAssertEqual(pager.selection, 1)

            control.selectedSegment = 2
            XCTAssertTrue(control.sendAction(control.action, to: control.target))
            check("Native action")
            XCTAssertEqual(pager.selection, 2)
        }
    }

    func testRestingPageTabsHaveOneNativeSelection() throws {
        let store = fixture()
        let (toolbarWindow, toolbar) = TabInk.makeWindow(store: store, appearance: .darkAqua, content: false)
        defer { toolbarWindow.close(); withExtendedLifetime(toolbar) {} }
        let titlebar = try XCTUnwrap(toolbarWindow.contentView?.superview)
        titlebar.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        titlebar.layoutSubtreeIfNeeded()
        XCTAssertFalse(toolbarWindow.isVisible)

        let bare = HiddenHost(strip(store.tabs), size: NSSize(width: 390, height: 80))
        defer { bare.window.close() }
        let toolbarTabs = try XCTUnwrap(toolbar.toolbar.items.first { $0.itemIdentifier == NDToolbar.pages }?.view)
        for (root, label) in [(toolbarTabs, "Pages"), (bare.view, "VoiceBar tabs")] {
            _ = try control(in: root, named: label)
            let tree = views(in: root)
            XCTAssertEqual(tree.compactMap { $0 as? NSSegmentedControl }.count, 1, label)
            XCTAssertFalse(tree.contains { $0.identifier?.rawValue == "GlassTabMotionLens" }, label)
            if #available(macOS 26.0, *) {
                XCTAssertFalse(tree.contains { $0 is NSGlassEffectView || $0 is NSGlassEffectContainerView }, label)
            }
        }
    }

    func testMidpointWobbleChangesTheShownPageOnlyOnce() throws {
        let store = fixture()
        let host = HiddenHost(NDPageTabs(store: store), size: NSSize(width: 390, height: 80))
        defer { host.window.close() }
        let control = try control(in: host.view, named: "Pages")
        let pager = store.tabs
        pager.grab(at: 1)
        var positions = [0.0, 0.25, 0.45, 0.50]
        positions += Array(repeating: [0.55, 0.45], count: 8).flatMap { $0 }
        var previous = 0.0
        var selected: [Int] = []
        for (index, position) in positions.enumerated() {
            pager.drag(by: position - previous, at: 1 + Double(index) * 0.05)
            previous = position
            host.layout()
            XCTAssertNotNil(visibleLens(in: control))
            selected.append(pager.shownSelection)
        }
        XCTAssertEqual(Array(selected.prefix(3)), [0, 0, 0])
        XCTAssertEqual(Array(selected.dropFirst(3)), Array(repeating: 1, count: positions.count - 3))
        pager.drag(by: -0.06, at: 3)
        host.layout()
        XCTAssertEqual(pager.shownSelection, 0, "Crossing the return threshold switches it back")
    }

    func testLongHeldSwipeKeepsBackupsSelectedThroughRelease() throws {
        let store = fixture()
        let host = HiddenHost(NDPageTabs(store: store), size: NSSize(width: 390, height: 80))
        defer { host.window.close() }
        let control = try control(in: host.view, named: "Pages")
        let pager = store.tabs
        XCTAssertEqual(control.selectedSegment, 0, "Starts on Overview")

        pager.grab(at: 1)
        for step in 1...16 {
            pager.drag(by: 0.1, at: 1 + Double(step) * 0.05)
            host.layout()
            XCTAssertNotNil(visibleLens(in: control))
            XCTAssertEqual(pager.shownSelection, step < 5 ? 0 : 1, "Held at step \(step)")
        }
        host.layout(turn: 0.06)
        XCTAssertEqual(pager.shownSelection, 1, "Backups while paused")
        let picker = NDPageTabs(store: store).bar.accessibilitySelection
        XCTAssertEqual(picker.wrappedValue, 0, "VoiceOver still reports Overview during the hold")
        pager.release(at: 2.1)
        host.layout()
        XCTAssertEqual(control.selectedSegment, 1, "Backups after lifting")
        XCTAssertEqual(picker.wrappedValue, 1, "VoiceOver reports Backups on commit")
        XCTAssertEqual(pager.selection, 1)
    }

    func testSwipeInterruptingAJobsClickHighlightsAReachableTab() throws {
        let store = fixture()
        let host = HiddenHost(NDPageTabs(store: store), size: NSSize(width: 390, height: 80))
        defer { host.window.close() }
        let control = try control(in: host.view, named: "Pages")
        let pager = store.tabs
        pager.isLive = { true }
        pager.select(2, at: 1)
        pager.tick(at: 1.01)
        XCTAssertLessThan(pager.progress, 0.5, "The slide is still over Overview")

        pager.grab(at: 1.02)
        host.layout()
        XCTAssertEqual(pager.shownSelection, 1, "Backups is the nearest tab reachable from Jobs")
        XCTAssertNotNil(visibleLens(in: control))
        pager.release(at: 1.3)
        host.layout()
        XCTAssertEqual(pager.selection, 1, "Lifting settles on Backups")
        XCTAssertNotNil(visibleLens(in: control))
    }

    // Offscreen, Core Animation can return a presentation layer that never advances (observed on macOS 15 CI).
    // This pins the pager's offset and the lens frame; presented page travel needs a visible window.
    func testSwipeEventDeltaUpdatesPagerOffsetAndLensOffscreen() throws {
        let store = fixture()
        let width: CGFloat = 400
        let host = HiddenHost(NDPageTabs(store: store), size: NSSize(width: width, height: 80))
        defer { host.window.close() }
        let tabs = try control(in: host.view, named: "Pages")

        store.drivePages(.grab(-192), at: 1, width: width)
        host.layout()
        let before = store.tabs.progress
        XCTAssertEqual(before, 0.48, accuracy: 0.001)
        let beforeLens = try XCTUnwrap(visibleLens(in: tabs)).frame

        let delta: CGFloat = -16
        store.drivePages(.move(delta), at: 1.05, width: width)
        host.layout()
        let after = store.tabs.progress
        XCTAssertEqual(after - before, 0.04, accuracy: 0.001)
        XCTAssertEqual(store.tabs.phase, .tracking)
        let afterLens = try XCTUnwrap(visibleLens(in: tabs)).frame
        XCTAssertGreaterThan(afterLens.midX, beforeLens.midX)
        host.layout(turn: 0.06)
        XCTAssertEqual(store.tabs.progress, after, accuracy: 0.001)
        XCTAssertEqual(visibleLens(in: tabs)?.frame, afterLens, "The lens holds with the pages")
    }

    func testRangeAndPageTabsHaveTheSameRestGeometry() throws {
        let store = fixture()
        let pager = store.tabs
        let host = HiddenHost(
            HStack(spacing: 24) {
                NDPageTabs(store: store).controlSize(.small)
                NDRangeControl(store: store)
            },
            size: NSSize(width: 520, height: 80)
        )
        defer { host.window.close() }
        let pages = try control(in: host.view, named: "Pages")
        let range = try control(in: host.view, named: "Range")
        XCTAssertTrue(pages is GlassTabSegmentedControl)
        XCTAssertTrue(range is GlassTabSegmentedControl)
        XCTAssertEqual(ObjectIdentifier(type(of: pages)), ObjectIdentifier(type(of: range)),
                       "Page tabs and range switch must use the same AppKit control")
        XCTAssertEqual(pages.controlSize, .small)
        XCTAssertEqual(pages.controlSize, range.controlSize)
        XCTAssertEqual(pages.bounds.height, range.bounds.height, accuracy: 0.5)
        if #available(macOS 26.0, *) {
            XCTAssertEqual(pages.borderShape, .capsule)
            XCTAssertEqual(range.borderShape, .capsule)
        }
        for control in [pages, range] where control.responds(to: NSSelectorFromString("role")) {
            XCTAssertEqual((control.value(forKey: "role") as? NSNumber)?.intValue, 1)
        }

        store.range = .hour
        host.layout()
        let pageSelected = try snapshot(pages)
        let rangeSelected = try snapshot(range)
        pager.jump(to: 1)
        store.range = .threeHours
        host.layout(turn: 0.3)
        let pagePill = try firstSegmentSelectionRows(selected: pageSelected, other: snapshot(pages))
        let rangePill = try firstSegmentSelectionRows(selected: rangeSelected, other: snapshot(range))
        XCTAssertEqual(Double(pagePill.lowerBound), Double(rangePill.lowerBound), accuracy: 2, "Top inset in 2× pixels")
        XCTAssertEqual(Double(pagePill.upperBound), Double(rangePill.upperBound), accuracy: 2, "Bottom inset in 2× pixels")

        pager.grab(at: 1)
        pager.drag(to: 1.5, at: 1.1)
        host.layout()
        XCTAssertNotNil(visibleLens(in: pages))
        XCTAssertFalse(range.subviews.contains { $0.identifier?.rawValue == "GlassTabMotionLens" })
        XCTAssertEqual(range.selectedSegment, 1, "The range switch keeps its native selection during a page swipe")
    }

    func testIntrinsicWidthUpdatesBeforeExternalLayout() {
        let initial = ["A", "B", "C"]
        #if W440_MAIN
        let measuredView = GlassTabSegmentsView(frame: .zero)
        func configure(_ labels: [String], _ size: NSControl.ControlSize, _ look: GlassTabCapsule) {
            measuredView.configure(labels: labels, accessibilityLabel: "Tabs", controlSize: size, capsule: look)
        }
        #else
        let measuredView = GlassTabSegmentedControl(labels: initial)
        func configure(_ labels: [String], _ size: NSControl.ControlSize, _ look: GlassTabCapsule) {
            measuredView.configure(labels: labels, selected: 0, accessibilityLabel: "Tabs", controlSize: size, capsule: look)
        }
        #endif
        configure(initial, .small, .system)
        let shortWidth = measuredView.intrinsicContentSize.width
        XCTAssertGreaterThan(shortWidth, 0, "Initial labels")
        let labels = ["Overview", "All scheduled backups", "Jobs"]
        configure(labels, .small, .system)
        let longWidth = measuredView.intrinsicContentSize.width
        XCTAssertGreaterThan(longWidth, shortWidth, "Longer labels must be measured immediately")
        configure(labels, .large, .system)
        let largeWidth = measuredView.intrinsicContentSize.width
        XCTAssertGreaterThan(largeWidth, longWidth, "Larger text must be measured immediately")
        configure(labels, .large, .automatic)
        let capsuleWidth = measuredView.intrinsicContentSize.width
        XCTAssertGreaterThan(capsuleWidth, 0, "Changing the capsule must leave a measurable control")
        measuredView.layoutSubtreeIfNeeded()
        #if W440_MAIN
        let laidOutWidth = measuredView.control.intrinsicContentSize.width
        #else
        let laidOutWidth = measuredView.laidOutIntrinsicWidthForTesting
        #endif
        XCTAssertEqual(laidOutWidth, capsuleWidth, accuracy: 0.5, "AppKit width of the laid-out native control")
    }

    func testWriteNativeTabStateSheets() throws {
        guard let path = ProcessInfo.processInfo.environment["W440_STATE_SHEET_OUT"] else {
            throw XCTSkip("Set W440_STATE_SHEET_OUT to write the dark and light state sheets")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let settings = ["General", "Narration", "Dictionary", "Transcription", "History"]
        let symbols = ["gearshape", "speaker.wave.2", "text.book.closed", "waveform", "clock.arrow.circlepath"]
        let size = NSSize(width: 800, height: 320)

        for (suffix, appearance) in NDRenderHarness.appearances {
            let rest = fixture()
            rest.range = .hour
            let swipe = [0.25, 0.50, 0.75].map { position in
                let store = fixture()
                store.tabs.grab(at: 1)
                store.tabs.drag(by: position, at: 1.1)
                return store
            }
            let textPager = GlassTabPager(count: 3)
            let iconPager = GlassTabPager(count: settings.count, selection: 2)
            let root = VStack(alignment: .leading, spacing: 18) {
                Text("Native tab states · \(suffix.capitalized)").font(.title2.bold())
                HStack(spacing: 40) {
                    plate("BrainBar page tabs · small · Overview") {
                        NDPageTabs(store: rest).controlSize(.small)
                    }
                    plate("Activity range · small · 1 h") { NDRangeControl(store: rest) }
                }
                HStack(spacing: 24) {
                    plate("Swipe · 25% · Overview") { NDPageTabs(store: swipe[0]) }
                    plate("Swipe · 50% · Backups") { NDPageTabs(store: swipe[1]) }
                    plate("Swipe · 75% · Backups") { NDPageTabs(store: swipe[2]) }
                }
                plate("VoiceBar · 3 text tabs · Overview") { strip(textPager) }
                plate("VoiceBar Settings · 5 icon tabs · large · Dictionary") {
                    strip(iconPager, text: settings, symbols: symbols)
                }
            }
            .padding(24)
            .frame(width: size.width, height: size.height, alignment: .topLeading)
            .background(Color(nsColor: .windowBackgroundColor))
            // Window-less, like every BrainBar render: a captured window draws a native selected segment as a blank pill
            // with no label, main's own range switch included (w436 look round 2).
            try NDRenderHarness.write(NDRenderHarness.host(root, size: size, appearance: appearance),
                                      name: "state-sheet-\(suffix)", in: directory)
        }
        try writeSwipeFrames(in: directory)
    }

    private func writeSwipeFrames(in directory: URL) throws {
        let store = fixture()
        let size = NSSize(width: NDGrid.windowWidth, height: 272)
        let host = NSHostingView(rootView: NDWindowRoot(store: store, drawsTrafficLights: true))
        host.frame = NSRect(origin: .zero, size: size)
        host.appearance = NSAppearance(named: .darkAqua)
        store.tabs.grab(at: 1)
        for index in 0...20 {
            if index > 0 {
                let target = Double(index) / 20
                store.tabs.drag(by: target - store.tabs.trackingPosition, at: 1 + Double(index) / 30)
            }
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.04))
            host.layoutSubtreeIfNeeded()
            try NDRenderHarness.write(snapshot(host), name: String(format: "swipe-%02d", index), in: directory)
        }
    }

    private func plate<V: View>(_ title: String, @ViewBuilder content: () -> V) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            content()
        }
    }

    private func fixture() -> NDStore {
        NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
    }

    private func strip(_ pager: GlassTabPager, text: [String] = ["Overview", "Backups", "Jobs"],
                       symbols: [String] = [], size: ControlSize = .large) -> GlassTabSegments {
        GlassTabSegments(pager: pager, tabs: text.enumerated().map { index, title in
            GlassTab(title: title, spokenLabel: title, symbol: symbols.indices.contains(index) ? symbols[index] : nil)
        }, accessibilityLabel: "VoiceBar tabs", capsule: .automatic, size: size)
    }

    private func views(in root: NSView) -> [NSView] {
        [root] + root.subviews.flatMap { views(in: $0) }
    }

    private func control(in root: NSView, named label: String) throws -> NSSegmentedControl {
        try XCTUnwrap(views(in: root).compactMap { $0 as? NSSegmentedControl }.first { control in
            control.accessibilityLabel() == label && control.segmentCount == 3
        }, "Missing \(label) control")
    }

    private func visibleLens(in control: NSSegmentedControl) -> NSView? {
        control.subviews.first { $0.identifier?.rawValue == "GlassTabMotionLens" && !$0.isHidden }
    }

    private func checkPointerRelease(path: [Int], start: Int = 0, press: Int? = nil, target: Int,
                                     check: (NSSegmentedControl, GlassTabPager) throws -> Void) throws {
        guard #available(macOS 27.0, *) else { throw XCTSkip("Requires AppKit's glass press-and-drag tracking") }
        let store = fixture()
        store.tabs.jump(to: start)
        let host = HiddenHost(NDPageTabs(store: store), size: NSSize(width: 390, height: 80))
        defer { host.window.close() }
        let control = try control(in: host.view, named: "Pages")
        let pager = store.tabs
        pager.isLive = { true }
        XCTAssertEqual(control.selectedSegment, start)

        var nativeSelections: [Int] = []
        var requestedFrames = 0
        pager.onNeedsFrames = { if $0 { requestedFrames += 1 } }
        let releaseFrames = pager.presentationChanges.sink { nativeSelections.append(control.selectedSegment) }
        defer { releaseFrames.cancel() }

        try trackPointer(on: control, press: press ?? start, path: path, release: XCTUnwrap(path.last))
        try check(control, pager)
        XCTAssertEqual(pager.selection, target)
        XCTAssertEqual(pager.progress, Double(target), "The page adopts the native release immediately")
        XCTAssertEqual(control.selectedSegment, target, "The native selection stays on the release tab")
        let release = CACurrentMediaTime()
        for frame in 1...60 {
            pager.tick(at: release + Double(frame) / 120)
            nativeSelections.append(control.selectedSegment)
        }
        host.layout()
        XCTAssertEqual(requestedFrames, 0, "No pager spring after native mouse-up")
        XCTAssertEqual(Set(nativeSelections), [target], "Every frame keeps the native release selection")
        XCTAssertEqual(control.selectedSegment, target, "A SwiftUI update preserves the release selection")
        XCTAssertNil(visibleLens(in: control))
    }

    private func trackPointer(on control: NSSegmentedControl, press: Int, path: [Int], release: Int) throws {
        let down = try pointerEvent(.leftMouseDown, point: pointerPoint(for: press, in: control), in: control)
        let drags = try path.map { index in
            try pointerEvent(.leftMouseDragged, point: pointerPoint(for: index, in: control), in: control)
        }
        let up = try pointerEvent(.leftMouseUp, point: pointerPoint(for: release, in: control), in: control)
        // Feed AppKit's own cell tracking loop without posting anything to the desktop session.
        for event in drags + [up] { NSApplication.shared.postEvent(event, atStart: false) }
        control.mouseDown(with: down)
        XCTAssertEqual(control.window?.currentEvent?.type, .leftMouseUp, "AppKit consumed the queued release")
        XCTAssertEqual(control.window?.currentEvent?.locationInWindow, up.locationInWindow,
                       "AppKit consumed this gesture's mouse-up")
    }

    private func pointerPoint(for index: Int, in control: NSSegmentedControl) throws -> NSPoint {
        let window = try XCTUnwrap(control.window)
        let children = try XCTUnwrap(control.cell?.accessibilityChildren() as? [NSAccessibilityElement])
        let frames = children.map { window.convertFromScreen($0.accessibilityFrame()) }
        XCTAssertEqual(frames.count, control.segmentCount)
        if frames.indices.contains(index) { return NSPoint(x: frames[index].midX, y: frames[index].midY) }
        let bounds = control.convert(control.bounds, to: nil)
        return NSPoint(x: index < 0 ? bounds.minX - 12 : bounds.maxX + 12, y: bounds.midY)
    }

    private func pointerEvent(_ type: NSEvent.EventType, point: NSPoint, in control: NSSegmentedControl) throws -> NSEvent {
        let window = try XCTUnwrap(control.window)
        return try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                               timestamp: CACurrentMediaTime(), windowNumber: window.windowNumber,
                                               context: nil, eventNumber: 0, clickCount: 1,
                                               pressure: type == .leftMouseUp ? 0 : 1))
    }

    private func simulatePointerTracking(_ control: NSSegmentedControl, check: (String) -> Void) throws {
        let window = try XCTUnwrap(control.window)
        XCTAssertFalse(window.isVisible)
        let cell = try XCTUnwrap(control.cell as? NSSegmentedCell)
        let start = NSPoint(x: control.bounds.width / 6, y: control.bounds.midY)
        let end = NSPoint(x: control.bounds.width / 2, y: control.bounds.midY)
        let hover = try XCTUnwrap(NSEvent.mouseEvent(with: .mouseMoved, location: control.convert(start, to: nil),
                                                    modifierFlags: [], timestamp: 0.1, windowNumber: window.windowNumber,
                                                    context: nil, eventNumber: 0, clickCount: 0, pressure: 0))
        control.mouseMoved(with: hover)
        check("Hover")
        // Drive the cell's synchronous tracking callbacks. No AppKit event loop or event posting is needed.
        _ = cell.startTracking(at: start, in: control)
        check("Press")
        _ = cell.continueTracking(last: start, current: end, in: control)
        check("Drag")
        XCTAssertEqual(control.selectedSegment, 0, "Overview while the drag is held")
        cell.stopTracking(last: start, current: end, in: control, mouseIsUp: true)
        XCTAssertEqual(control.selectedSegment, 1, "The cell selects Backups on lift")
        // The offscreen cell callbacks update selection. Dispatch the control action that AppKit sends on lift.
        XCTAssertTrue(control.sendAction(control.action, to: control.target))
        check("Lift")
    }

    private func snapshot(_ view: NSView) throws -> NSBitmapImageRep {
        let rep = try NDRenderHarness.bitmap(view.bounds.size)
        view.cacheDisplay(in: view.bounds, to: rep)
        return rep
    }

    private func firstSegmentSelectionRows(selected: NSBitmapImageRep, other: NSBitmapImageRep) throws -> ClosedRange<Int> {
        let rows = (0..<selected.pixelsHigh).filter { y in
            (0..<(selected.pixelsWide / 4)).count { x in
                guard let a = selected.colorAt(x: x, y: y), let b = other.colorAt(x: x, y: y) else { return false }
                return abs(a.redComponent - b.redComponent) > 0.04 || abs(a.alphaComponent - b.alphaComponent) > 0.04
            } > 6
        }
        return try XCTUnwrap(rows.first, "No selected pill detected")...XCTUnwrap(rows.last)
    }

    @MainActor private final class HiddenHost {
        let window: NSWindow
        let view: NSHostingView<AnyView>

        init<V: View>(_ root: V, size: NSSize, appearance: NSAppearance.Name = .darkAqua) {
            window = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.borderless],
                              backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.appearance = NSAppearance(named: appearance)
            view = NSHostingView(rootView: AnyView(root.frame(width: size.width, height: size.height)))
            window.contentView = view
            window.setContentSize(size)
            layout(turn: 0.05)
        }

        func layout(turn: TimeInterval = 0.012) {
            view.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(turn))
            view.layoutSubtreeIfNeeded()
            XCTAssertFalse(window.isVisible)
        }
    }
}
