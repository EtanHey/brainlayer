import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

@MainActor
final class BrainBarTabLensTests: XCTestCase {
    func testLensTravelsWithThePages() throws {
        let pager = GlassTabPager(count: 3)
        let host = try Host(pager)
        defer { host.window.close() }
        let segments = try host.segmentFrames()
        XCTAssertNotEqual(segments[0].width, segments[1].width)

        func check(_ position: Double, _ message: String = "") throws {
            let lens = try host.indicatorFrame(segments)
            let first = segments[0].midX
            let second = segments[1].midX
            XCTAssertEqual(lens.midX, first + (second - first) * position, accuracy: 1,
                           "\(message) progress \(position)")
        }

        pager.grab(at: 1)
        for position in [0.25, 0.5, 0.75] {
            pager.drag(to: position, at: 1 + position)
            try check(position, "forward")
        }

        pager.jump(to: 1)
        pager.grab(at: 3)
        pager.drag(to: 0.5, at: 3.25)
        try check(0.5, "reverse")

        pager.jump(to: 0)
        pager.grab(at: 4)
        pager.drag(to: 0.3, at: 4.2)
        pager.release(at: 4.4)
        try check(0.3, "cancel begins where the fingers let go")
        pager.tick(at: 4.45)
        XCTAssertLessThan(pager.progress, 0.3)
        try check(pager.progress, "cancel follows the settle")
        for frame in 1...90 { pager.tick(at: 4.45 + Double(frame) / 120) }
        XCTAssertEqual(pager.phase, .resting)
        XCTAssertNil(host.lens)
        try check(0, "cancel returns to the native selection")
    }

    func testMidpointWobbleMovesOnlyTheLensBackAndForth() throws {
        let pager = GlassTabPager(count: 3)
        let host = try Host(pager)
        defer { host.window.close() }
        let segments = try host.segmentFrames()

        pager.grab(at: 1)
        var centers: [CGFloat] = []
        var shownLabels: [Int] = []
        for (index, position) in [0.46, 0.54, 0.46, 0.54].enumerated() {
            pager.drag(to: position, at: 1 + Double(index) * 0.2)
            centers.append(try host.indicatorFrame(segments).midX)
            shownLabels.append(pager.shownSelection)
        }

        let step = (segments[1].midX - segments[0].midX) * 0.08
        XCTAssertEqual(centers[1] - centers[0], step, accuracy: 0.25)
        XCTAssertEqual(centers[0], centers[2], accuracy: 0.25)
        XCTAssertEqual(centers[1], centers[3], accuracy: 0.25)
        XCTAssertEqual(shownLabels, [0, 1, 1, 1])
    }

    func testLensHandoffClampingAndReduceMotion() throws {
        let pager = GlassTabPager(count: 3)
        let host = try Host(pager)
        defer { host.window.close() }
        let segments = try host.segmentFrames()
        XCTAssertNil(host.lens)
        XCTAssertEqual(host.tabs.selectedSegment, 0)

        pager.grab(at: 1)
        let first = try XCTUnwrap(host.lens).frame
        XCTAssertEqual(host.tabs.selectedSegment, -1, "The grab replaces the native selection in the same turn")
        pager.drag(to: -0.5, at: 1.1)
        XCTAssertLessThan(pager.progress, 0)
        XCTAssertEqual(host.lens?.frame, first)

        pager.jump(to: 2)
        XCTAssertNil(host.lens)
        XCTAssertEqual(host.tabs.selectedSegment, 2, "The native selection returns in the same turn")
        pager.grab(at: 2)
        let last = try XCTUnwrap(host.lens).frame
        pager.drag(to: 2.5, at: 2.1)
        XCTAssertGreaterThan(pager.progress, 2)
        XCTAssertEqual(host.lens?.frame, last)

        pager.jump(to: 0)
        pager.reduceMotion = true
        pager.grab(at: 3)
        pager.drag(to: 0.7, at: 3.1)
        pager.release(at: 3.25)
        XCTAssertEqual(pager.progress, 0.7)
        let reduced = try XCTUnwrap(host.lens).frame
        XCTAssertEqual(reduced.midX, segments[1].midX, accuracy: 1, "The lens goes directly to the target")
        for frame in 1...90 { pager.tick(at: 3.25 + Double(frame) / 120) }
        XCTAssertEqual(pager.phase, .resting)
        XCTAssertNil(host.lens)
        XCTAssertEqual(host.tabs.selectedSegment, 1)
    }

    func testLensResizesWithTheControlWhileDragging() throws {
        let pager = GlassTabPager(count: 3)
        let host = try Host(pager)
        defer { host.window.close() }
        pager.grab(at: 1)
        let firstWidth = try XCTUnwrap(host.lens).frame.width
        pager.drag(to: 1, at: 1.1)
        let secondWidth = try XCTUnwrap(host.lens).frame.width
        pager.drag(to: 0.5, at: 1.2)
        let narrow = try XCTUnwrap(host.lens).frame
        XCTAssertEqual(narrow.width, (firstWidth + secondWidth) / 2, accuracy: 0.25)

        host.view.rootView = GlassTabSegments(pager: pager,
                                             tabs: Host.labels(["Overview", "Daily and weekly scheduled backups", "Jobs"]),
                                             accessibilityLabel: "Pages")
        host.layout()
        let wide = try XCTUnwrap(host.lens).frame
        let segments = try host.segmentFrames()
        XCTAssertGreaterThan(wide.width, narrow.width + 10)
        XCTAssertEqual(wide.midX, (segments[0].midX + segments[1].midX) / 2, accuracy: 1)
    }

    func testWindowMovesKeepTheLensInControlCoordinates() throws {
        let pager = GlassTabPager(count: 3)
        let host = try Host(pager)
        defer { host.window.close() }
        let initial = try host.segmentFrames()
        pager.grab(at: 1)
        pager.drag(to: 0.5, at: 1.1)
        let midpoint = try XCTUnwrap(host.lens).frame
        let expected = (initial[0].midX + initial[1].midX) / 2

        // A positive move and a negative desktop origin, as on a display to the left of the primary one.
        for (step, offset) in [NSPoint(x: 250, y: 190), NSPoint(x: -1800, y: 230)].enumerated() {
            host.window.setFrameOrigin(offset)
            XCTAssertEqual(host.window.frame.origin, offset)
            pager.drag(to: 0.46, at: 2 + Double(step))
            pager.drag(to: 0.5, at: 2.1 + Double(step))
            XCTAssertEqual(host.lens?.frame, midpoint, "The filled cache is already in control coordinates")
            host.tabs.viewDidChangeBackingProperties()
            host.layout()
            XCTAssertEqual(try XCTUnwrap(host.lens).frame.midX, expected, accuracy: 1,
                           "The refreshed segment rects are relative to their own window")
        }
    }

    @MainActor private final class Host {
        let window: NSWindow
        let view: NSHostingView<GlassTabSegments>
        let tabs: GlassTabSegmentedControl

        init(_ pager: GlassTabPager) throws {
            let labels = Self.labels(["Overview", "Scheduled Backups", "Jobs"])
            window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 390, height: 80),
                              styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            view = NSHostingView(rootView: GlassTabSegments(pager: pager, tabs: labels, accessibilityLabel: "Pages"))
            window.contentView = view
            view.frame.size = CGSize(width: 390, height: 80)
            Self.layout(view)
            tabs = try XCTUnwrap(Self.findTabs(view))
            pager.isLive = { true }
            // The view copies the Mac's Reduce Motion setting on appear, and CI runners have it on.
            // These tests model the default; the Reduce Motion case opts in itself.
            pager.reduceMotion = false
        }

        static func labels(_ titles: [String]) -> [GlassTab] {
            titles.map { GlassTab(title: $0, spokenLabel: $0) }
        }

        func layout() { Self.layout(view) }

        var lens: NSView? {
            tabs.subviews.first { $0.identifier?.rawValue == "GlassTabMotionLens" && !$0.isHidden }
        }

        func segmentFrames() throws -> [CGRect] {
            let cell = try XCTUnwrap(tabs.cell)
            let segments = try XCTUnwrap(cell.accessibilityChildren() as? [NSAccessibilityElement])
            XCTAssertEqual(segments.count, tabs.segmentCount)
            return segments.map { tabs.convert(window.convertFromScreen($0.accessibilityFrame()), from: nil) }
        }

        func indicatorFrame(_ segments: [CGRect]) throws -> CGRect {
            Self.layout(view)
            if let lens { return lens.frame }
            // On the base, the indicator is AppKit's selected segment.
            return segments[try XCTUnwrap(segments.indices.contains(tabs.selectedSegment) ? tabs.selectedSegment : nil)]
        }

        private static func layout(_ view: NSView) {
            BrainBarPageTabInkTests.applyUpdates(view)
        }

        private static func findTabs(_ view: NSView) -> GlassTabSegmentedControl? {
            if let tabs = view as? GlassTabSegmentedControl { return tabs }
            return view.subviews.lazy.compactMap(findTabs).first
        }
    }
}
