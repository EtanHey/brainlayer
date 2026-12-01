import AppKit
import XCTest
@testable import BrainBar

/// w391: what a pointer press on the system's page tabs does to the pager, without a window (`GlassTabSegmentPress`,
/// `GlassTabSegmentGeometry`). The window-level path is in `BrainBarTabsFollowSwipeTests`.
@MainActor
final class BrainBarTabSegmentPressTests: XCTestCase {
    /// The page tabs' segment rects as the toolbar lays them out (macOS 27, 36 pt capsule).
    let geometry = GlassTabSegmentGeometry(segments: [CGRect(x: 0, y: 0, width: 78.5, height: 36),
                                                      CGRect(x: 78.5, y: 0, width: 84.5, height: 36),
                                                      CGRect(x: 163, y: 0, width: 52.5, height: 36)])

    func testTheIndicatorInterpolatesAndRestsInsideItsSegmentWithEqualInsets() {
        XCTAssertEqual(geometry.inset, 4.5, "the system's own selection inset in the 36 pt capsule")
        XCTAssertEqual(geometry.indicatorFrame(progress: 0), CGRect(x: 4.5, y: 4.5, width: 69.5, height: 27))
        XCTAssertEqual(geometry.indicatorFrame(progress: 2), CGRect(x: 167.5, y: 4.5, width: 43.5, height: 27))
        let half = geometry.indicatorFrame(progress: 0.5)
        XCTAssertEqual(half.minX, 4.5 + 78.5 / 2, accuracy: 1e-9)
        XCTAssertEqual(half.width, (69.5 + 75.5) / 2, accuracy: 1e-9)
        // Past an end the indicator stays on that end (the pages rubber-band, the selection does not leave the bar).
        XCTAssertEqual(geometry.indicatorFrame(progress: -0.3), geometry.indicatorFrame(progress: 0))
        XCTAssertEqual(geometry.indicatorFrame(progress: 2.4), geometry.indicatorFrame(progress: 2))
        // The drag mapping is the inverse of the centre's interpolation.
        for p in [0.0, 0.25, 0.5, 1.0, 1.75, 2.0] {
            XCTAssertEqual(geometry.progress(forCentre: geometry.indicatorFrame(progress: p).midX), p, accuracy: 1e-9)
        }
    }

    /// A press on the moving selection during a settle holds the pages where they are drawn; the first move then moves
    /// them by that move only (no jump to where they were when the press began).
    func testAPressDuringASettleHoldsThePagesAndTheFirstMoveDoesNotJump() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        pager.select(2, at: 0)
        pager.tick(at: 0.05)
        XCTAssertEqual(pager.phase, .settling)
        let held = pager.progress
        let onSelection = geometry.indicatorFrame(progress: held).midX
        var press = GlassTabSegmentPress.begin(at: onSelection, geometry: geometry, pager: pager, time: 0.06)
        XCTAssertEqual(pager.phase, .tracking, "held")
        XCTAssertEqual(pager.progress, held, accuracy: 1e-9)
        pager.tick(at: 0.2)
        XCTAssertEqual(pager.progress, held, accuracy: 1e-9, "a held pager does not keep settling")
        press.move(to: onSelection + 1, geometry: geometry, pager: pager, time: 0.07)
        // Between two segment centres the indicator's centre moves (w0 + w1) / 2 points per tab.
        let perTab: Double = held < 1 ? (78.5 + 84.5) / 2 : (84.5 + 52.5) / 2
        XCTAssertEqual(pager.progress, held + 1 / perTab, accuracy: 1e-6, "one point of pointer, one point of indicator")
    }

    /// w393 (1): a press that takes hold of a settle out of an overscroll keeps the overscroll: one point outward
    /// continues outward. At 69a36e84 the first move jumped inward (-0.348 → -0.007 tab).
    func testRegrabWhileSettlingFromOverscrollIsContinuous() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        pager.grab(at: 0)
        pager.drag(to: -1, at: 0.02)
        pager.release(at: 0.2)
        pager.tick(at: 0.21)
        XCTAssertEqual(pager.phase, .settling)
        let held = pager.progress
        var press = GlassTabSegmentPress.begin(at: 39, geometry: geometry, pager: pager, time: 0.22)
        press.move(to: 38, geometry: geometry, pager: pager, time: 0.23)
        XCTAssertLessThan(pager.progress, held, "a fresh one-point outward drag continues outward")
        XCTAssertEqual(pager.progress, held, accuracy: 0.02, "and by about one point, not a jump")
    }

    /// w393 (2): the tabs' widths change mid-press (a badge count arrives): the drag goes on the way it was going. At
    /// 69a36e84 a one-point rightward move after Backups grew 20 pt jumped back (1.0 → 0.902 tab).
    func testBadgeRelayoutDoesNotMakeADragMoveBackwards() {
        var updated = geometry
        updated.segments[1].size.width += 20
        updated.segments[2].origin.x += 20
        updated = GlassTabSegmentGeometry(segments: updated.segments)
        let pager = GlassTabPager(count: 3, selection: 1)
        let start = geometry.indicatorFrame(progress: 1).midX
        var press = GlassTabSegmentPress.begin(at: start, geometry: geometry, pager: pager, time: 0)
        press.move(to: start + 1, geometry: updated, pager: pager, time: 0.02)
        XCTAssertGreaterThan(pager.progress, 1, "a one-point rightward drag continues right after a badge grows")
        press.move(to: start + 2, geometry: updated, pager: pager, time: 0.04)
        XCTAssertGreaterThan(pager.progress, 1, "and keeps going right")
    }

    /// w392 (2): a press on a tab that is not selected sends the selection there at once (on the pager's spring, as
    /// the system's lens goes to a pressed segment, provisionally); dragging then moves it from there, under the pointer. At
    /// 69a36e84 the selection left Overview while the pointer was over Jobs.
    func testAPressOnAnotherTabSpringsThereThenFollowsThePointer() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        let jobs = geometry.segments[2].midX
        var press = GlassTabSegmentPress.begin(at: jobs, geometry: geometry, pager: pager, time: 0)
        XCTAssertEqual(pager.springTarget, 2, "the pressed tab is the spring's target at once")
        XCTAssertEqual(pager.selection, 0, "and nothing is selected until the click or release")
        XCTAssertEqual(pager.phase, .settling, "on the spring")
        var t = 0.0
        while pager.phase == .settling, t < 2 { t += 1.0 / 120; pager.tick(at: t) }
        XCTAssertEqual(pager.progress, 2, "the selection is under the pointer")
        // Drag left half way to Backups' centre: the selection follows from Jobs.
        let half = (geometry.indicatorFrame(progress: 2).midX - geometry.indicatorFrame(progress: 1).midX) / 2
        press.move(to: jobs - 1, geometry: geometry, pager: pager, time: t + 0.01)
        press.move(to: jobs - half, geometry: geometry, pager: pager, time: t + 0.02)
        // The spring heads for the pointer's place and arrives under it (it holds the pager 1:1 once caught up).
        var u = t + 0.02
        while u < t + 1 { u += 1.0 / 120; pager.tick(at: u) }
        XCTAssertEqual(pager.progress, 1.5, accuracy: 0.02, "half the way back to Backups, from Jobs")
        press.move(to: jobs - half - 1, geometry: geometry, pager: pager, time: u + 0.01)
        XCTAssertEqual(pager.phase, .tracking, "caught up: the drag holds the pages")
    }

    /// A click (under `clickSlop`) on a segment selects it, even when the pages moved by that much; a drag lets go
    /// through the release rule, which may land on any tab.
    func testAClickSelectsItsSegmentAndADragReleasesLikeASwipe() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { false }
        var click = GlassTabSegmentPress.begin(at: 190, geometry: geometry, pager: pager, time: 0)
        XCTAssertEqual(click.segment, 2)
        click.move(to: 191.5, geometry: geometry, pager: pager, time: 0.02)
        XCTAssertGreaterThan(pager.progress, 0, "no dead zone: the pages moved with the jitter")
        click.end(at: CGPoint(x: 191.5, y: 18), bounds: CGRect(x: 0, y: 0, width: 215.5, height: 36), geometry: geometry,
                  pager: pager, time: 0.05)
        XCTAssertEqual(pager.selection, 2, "a click on Jobs")
        pager.jump(to: 0)
        var drag = GlassTabSegmentPress.begin(at: 39.25, geometry: geometry, pager: pager, time: 1)
        for step in 1...20 { drag.move(to: 39.25 + CGFloat(step) * 7.5, geometry: geometry, pager: pager, time: 1 + Double(step) * 0.016) }
        // Pause, then let go over Jobs' centre: no flick, so the release lands on the nearest tab.
        drag.end(at: CGPoint(x: 189.25, y: 18), bounds: CGRect(x: 0, y: 0, width: 215.5, height: 36), geometry: geometry,
                 pager: pager, time: 2)
        XCTAssertEqual(pager.selection, 2, "a drag from Overview to Jobs lands on Jobs")
    }
}
