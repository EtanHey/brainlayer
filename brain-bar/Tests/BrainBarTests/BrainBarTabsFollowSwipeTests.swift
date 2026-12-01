import AppKit
import Combine
import SwiftUI
import XCTest
@testable import BrainBar

/// w391: the page tabs' selection follows the swipe, frame by frame. Etan, 30 Nov 2026, on the installed 1.6.17: "BrainBar
/// tabs do not update until the next page locks in; the selection jumps at the end." The QA judge measured the jump at the
/// page's halfway point (14.6 → 14.7 s), and a press-and-drag on the tabs moved only the system's lens while the pages
/// waited for the release. These tests use only what main already had (the window's `NDPageTabs`, its store's pager, the
/// system control it hosts), so on main they fail on behaviour, not on a missing name.
@MainActor
final class BrainBarTabsFollowSwipeTests: XCTestCase {
    /// (a) Between two tabs the selection is between them: at 0.25, 0.5 and 0.75 of the way from Overview to Backups, its
    /// x and width interpolate between the two resting frames. On main the control can show only whole tabs and nothing
    /// else draws a selection.
    func testTheSelectionIsBetweenTheTwoTabsAtEveryPointOfASwipe() throws {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        store.tabs.isLive = { true }
        let (window, host) = Self.windowed(NDPageTabs(store: store).fixedSize())
        defer { window.close() }
        let control = try XCTUnwrap(BrainBarPageTabInkTests.segmentedControl(in: host))
        store.tabs.jump(to: 0)
        let overview = try Self.indicator(beside: control, in: host)
        store.tabs.jump(to: 1)
        let backups = try Self.indicator(beside: control, in: host)
        XCTAssertLessThan(overview.maxX, backups.maxX)
        XCTAssertNotEqual(overview.width, backups.width, "the segments are sized to their labels")

        store.tabs.jump(to: 0)
        store.tabs.grab(at: 0)
        for (step, position) in [0.25, 0.5, 0.75].enumerated() {
            store.tabs.drag(to: position, at: Double(step + 1) * 0.016)
            let frame = try Self.indicator(beside: control, in: host)
            let t = CGFloat(position)
            print("[w391] p=\(position) indicator=\(frame) overview=\(overview) backups=\(backups)")
            XCTAssertGreaterThan(frame.minX, overview.minX, "p \(position): the selection has left Overview")
            XCTAssertLessThan(frame.minX, backups.minX, "p \(position): the selection has not reached Backups")
            XCTAssertGreaterThan(frame.width, min(overview.width, backups.width), "p \(position): width")
            XCTAssertLessThan(frame.width, max(overview.width, backups.width), "p \(position): width")
            XCTAssertEqual(frame.minX, overview.minX + (backups.minX - overview.minX) * t, accuracy: 0.5, "p \(position): x")
            XCTAssertEqual(frame.width, overview.width + (backups.width - overview.width) * t, accuracy: 0.5, "p \(position): width")
            XCTAssertEqual(control.selectedSegment, -1, "p \(position): the control draws no selection of its own")
        }
    }

    /// (b) Press on the tabs and drag half a segment: the pages move about half a page before the release, from the first
    /// point the pointer moves (no dead zone, no jump). The events go through the window as AppKit delivers them. On main
    /// the system control tracked the press itself and the pager did not move until the release.
    func testPressAndDragMovesThePagesWithThePointerBeforeTheRelease() throws {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        store.tabs.isLive = { true }
        let (window, host) = Self.windowed(NDPageTabs(store: store).fixedSize())
        defer { window.close() }
        let control = try XCTUnwrap(BrainBarPageTabInkTests.segmentedControl(in: host))
        // The press starts on Overview's label centre; half a segment is half the way to Backups' centre. On main there
        // is no indicator to measure, so the segments' centres come from the control's own width split.
        let centres: (CGFloat, CGFloat)
        if let overview = Self.indicatorIfDrawn(beside: control, in: host) {
            store.tabs.jump(to: 1)
            let backups = try Self.indicator(beside: control, in: host)
            store.tabs.jump(to: 0)
            centres = (overview.midX, backups.midX)
        } else {
            centres = (control.bounds.width / 6, control.bounds.width / 2)
        }
        let half = (centres.1 - centres.0) / 2

        var tracked: [Double] = []
        let watch = store.tabs.$progress.sink { value in
            MainActor.assumeIsolated { if store.tabs.phase == .tracking { tracked.append(value) } }
        }
        defer { watch.cancel() }

        let start = CACurrentMediaTime()
        func event(_ type: NSEvent.EventType, dx: CGFloat, at step: Int) throws -> NSEvent {
            let point = control.convert(NSPoint(x: centres.0 + dx, y: control.bounds.midY), to: nil)
            return try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                                    timestamp: start + Double(step) * 0.016, windowNumber: window.windowNumber,
                                                    context: nil, eventNumber: step, clickCount: 1,
                                                    pressure: type == .leftMouseUp ? 0 : 1))
        }
        // The drags and the release wait in the queue: a control that tracks the press itself (main) takes them from
        // there; one that leaves the pointer to the window gets them below, in order.
        for step in 1...4 { NSApp.postEvent(try event(.leftMouseDragged, dx: half * CGFloat(step) / 4, at: step), atStart: false) }
        NSApp.postEvent(try event(.leftMouseUp, dx: half, at: 6), atStart: false)
        // Straight to the control, as the window does once it has hit-tested the press (a window that is not key would
        // first take the click to activate itself).
        control.mouseDown(with: try event(.leftMouseDown, dx: 0, at: 0))
        while let next = NSApp.nextEvent(matching: [.leftMouseDragged, .leftMouseUp], until: Date(), inMode: .default,
                                         dequeue: true) {
            if next.type == .leftMouseUp {
                XCTAssertEqual(store.tabs.phase, .tracking, "held until the release")
                control.mouseUp(with: next)
            } else {
                control.mouseDragged(with: next)
            }
        }

        print("[w391] press-drag half=\(half) tracked=\(tracked)")
        let last = try XCTUnwrap(tracked.last, "the pages did not move while the pointer was down")
        XCTAssertEqual(last, 0.5, accuracy: 0.05, "half a segment of drag moves the pages half a page before the release")
        XCTAssertEqual(tracked.first ?? 0, 0.125, accuracy: 0.03, "the first move moves the pages: no dead zone, no jump")
        XCTAssertEqual(tracked, tracked.sorted(), "the pages move with the pointer, one way")
        XCTAssertNotEqual(store.tabs.phase, .tracking, "the release lets go, through the swipe's own rule")
    }

    /// VoiceOver hears the selection when the user commits to a tab, never per frame: mid-swipe past halfway the
    /// picker still reads the tab the swipe started on, and the release's pick right after. On main it read the
    /// control's tab, which changed at the halfway point.
    func testVoiceOverHearsTheSelectionOnCommitNotEachFrame() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let bar = GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Pages")
        pager.grab(at: 0)
        for (step, position) in [0.2, 0.45, 0.55, 0.7].enumerated() {
            pager.drag(to: position, at: Double(step + 1) * 0.016)
            XCTAssertEqual(bar.accessibilitySelection.wrappedValue, 0, "p \(position): still Overview to VoiceOver")
        }
        pager.release(at: 0.3)
        XCTAssertEqual(pager.selection, 1)
        XCTAssertEqual(bar.accessibilitySelection.wrappedValue, 1, "the release commits Backups")
    }

    /// The tabs in a window that is never ordered in (no pointer, nothing brought to the front): the system lays the
    /// segments out for a window.
    static func windowed<V: View>(_ view: V) -> (NSWindow, NSView) {
        let host = NSHostingView(rootView: view)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 360, height: 80), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        return (window, host)
    }

    /// The selection's frame when something beside the control draws one, else nil, recording no failure (a probe for
    /// builds whose control can show only whole tabs).
    static func indicatorIfDrawn(beside control: NSSegmentedControl, in host: NSView) -> CGRect? {
        BrainBarPageTabInkTests.applyUpdates(host)
        guard let container = control.superview else { return nil }
        let selector = NSSelectorFromString("indicatorFrameValue")
        guard container.responds(to: selector),
              let value = container.perform(selector)?.takeUnretainedValue() as? NSValue, !value.rectValue.isEmpty
        else { return nil }
        return value.rectValue
    }

    /// The selection's frame in the control's coordinates, as the tabs draw it now (`indicatorFrameValue`: the glass
    /// view's frame, or where the cell draws the system's selected segment). Read by selector, so this file also builds
    /// against main, where nothing draws a selection apart from the control's own whole tabs.
    static func indicator(beside control: NSSegmentedControl, in host: NSView) throws -> CGRect {
        BrainBarPageTabInkTests.applyUpdates(host)
        let container = try XCTUnwrap(control.superview)
        let selector = NSSelectorFromString("indicatorFrameValue")
        let value = container.responds(to: selector) ? container.perform(selector)?.takeUnretainedValue() as? NSValue : nil
        let frame = try XCTUnwrap(value, "nothing draws a selection apart from the control: it can show only whole tabs").rectValue
        XCTAssertFalse(frame.isEmpty, "the selection has no frame")
        return frame
    }
}
