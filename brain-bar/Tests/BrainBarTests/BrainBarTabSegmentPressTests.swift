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

    /// A press during a settle anywhere on the tabs holds the pages where they are drawn; the first move then moves
    /// them by that move only (no jump to where they were when the press began).
    func testAPressDuringASettleHoldsThePagesAndTheFirstMoveDoesNotJump() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        pager.select(2, at: 0)
        pager.tick(at: 0.05)
        XCTAssertEqual(pager.phase, .settling)
        let held = pager.progress
        var press = GlassTabSegmentPress.begin(at: 200, geometry: geometry, pager: pager, time: 0.06)
        XCTAssertEqual(pager.phase, .tracking, "held")
        XCTAssertEqual(pager.progress, held, accuracy: 1e-9)
        pager.tick(at: 0.2)
        XCTAssertEqual(pager.progress, held, accuracy: 1e-9, "a held pager does not keep settling")
        press.move(to: 201, geometry: geometry, pager: pager, time: 0.07)
        // Between two segment centres the indicator's centre moves (w0 + w1) / 2 points per tab.
        let perTab: Double = held < 1 ? (78.5 + 84.5) / 2 : (84.5 + 52.5) / 2
        XCTAssertEqual(pager.progress, held + 1 / perTab, accuracy: 1e-6, "one point of pointer, one point of indicator")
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
