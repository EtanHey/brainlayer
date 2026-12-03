import AppKit
import XCTest
@testable import BrainBar

@MainActor
/// What is left of w398's round-2 probes on #1924 once the tabs' press became the system control's own (w436): the pager
/// and page-strip rules a press or click still goes through.
final class BrainBarTabsPressCommitTests: XCTestCase {
    /// Reduce Motion (w403 minor): a settle dissolves straight from the page it started on to its target; a click
    /// Overview → Jobs never shows Backups.
    func testUnderReduceMotionAClickDissolvesStraightToItsTarget() {
        for progress in stride(from: 0.0, through: 2.0, by: 0.25) {
            let backups = NDPageStrip.reduceMotionOpacity(1, progress: progress, phase: .settling, origin: 0, target: 2)
            XCTAssertEqual(backups, 0, "p \(progress): Backups never shows")
            let overview = NDPageStrip.reduceMotionOpacity(0, progress: progress, phase: .settling, origin: 0, target: 2)
            let jobs = NDPageStrip.reduceMotionOpacity(2, progress: progress, phase: .settling, origin: 0, target: 2)
            XCTAssertEqual(overview + jobs, 1, accuracy: 1e-9, "p \(progress): one dissolve")
        }
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(1, progress: 0.7, phase: .tracking, origin: 0, target: 0), 0.7,
                       accuracy: 1e-9, "while the fingers hold the pages, neighbours cross-fade by distance")
    }

    /// CodeRabbit (#1924, GlassTabPager.swift:260): with a `commitDistance`, a settle toward Backups that a press on
    /// Jobs takes over must not hand Backups to the app as the spring passes it on its way to the press's target.
    func testNoArrivalCommitWhileAPressPreviewIsPending() {
        let pager = GlassTabPager(count: 3, commitDistance: 0.25)
        pager.isLive = { true }
        var committed: [Int] = []
        pager.onSelect = { committed.append($0) }
        pager.select(1, at: 0)
        var t = 0.0
        while pager.progress < 0.6, t < 1 { t += 1.0 / 120; pager.tick(at: t) }
        pager.preview(position: 2, at: t)  // what a press on Jobs does
        for _ in 0..<60 { t += 1.0 / 120; pager.tick(at: t) }
        XCTAssertGreaterThan(pager.progress, 1.25, "the spring went past Backups toward Jobs")
        XCTAssertEqual(committed, [], "nothing is handed to the app while the press is pending")
    }

    /// CodeRabbit (NDWindow.swift:219): under Reduce Motion, a press preview whose target still rounds to the page the
    /// settle started on keeps that page shown (it is one page, not two fade ends).
    func testUnderReduceMotionAPreviewThatRoundsToItsOriginKeepsThePage() {
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(0, progress: 0.02, phase: .settling, origin: 0, target: 0.25), 1)
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(1, progress: 0.02, phase: .settling, origin: 0, target: 0.25), 0)
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(2, progress: 0.02, phase: .settling, origin: 0, target: 0.25), 0)
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(2, progress: 1.0, phase: .settling, origin: 0, target: 2), 0.5,
                       accuracy: 1e-9, "a distinct target still dissolves")
    }

}
