import XCTest
import SwiftUI
@testable import BrainBar

/// w315: how the Activity chart turns counts into heights. w487: saves, session lines and reads by agents share ONE
/// scale on one chart, and the chart's full-height count is drawn once, beside it, for all three.
@MainActor final class BrainBarActivityScaleTests: XCTestCase {
    private let up = NDWaveform.extents(.hero).saves

    /// The owner's case: one save, one read by an agent and three session lines in one bucket.
    private func ownerWave(lines: [Int] = [3, 30], calls: [Int] = [1, 8], saves: [Int] = [1, 0]) -> NDWave {
        NDWave(saves: saves, reads: lines, agentReads: calls, readable: true)
    }

    /// R2 (Cursor C1): the shared upper peak keeps a leaving agent-read bucket for as long as `outgoing` holds it, so save
    /// heights, the upper number, its colour and its dashed line do not jump while that bucket slides out. Uses only API
    /// that existed before the fix, so it fails on 6636a59c (the peak fell to 1 the moment the 9 left).
    func testALeavingAgentReadPeakKeepsTheSharedScaleUntilItHasLeft() throws {
        let width = 60.0
        let t0 = Date(timeIntervalSinceReferenceDate: width * 1_000)
        func sample(_ calls: [Int], saves: [Int], at k: Double) -> NDWave {
            NDWave(saves: saves, reads: Array(repeating: 2, count: calls.count), agentReads: calls, readable: true,
                   endsAt: t0.addingTimeInterval(k * width))
        }
        // On screen: the only 9 reads are in the leftmost bucket; saves never exceed 1.
        let before = sample([9, 1, 1, 0], saves: [1, 1, 0, 1], at: 0).linked(after: nil, minutes: 4)
        XCTAssertEqual(NDWaveform.savesScale(before), 9)
        // One bucket later: the 9 is the outgoing bucket sliding out under the clip.
        let shifting = sample([1, 1, 0, 1], saves: [1, 0, 1, 1], at: 1).linked(after: before, minutes: 4)
        XCTAssertNotNil(shifting.outgoing, "a one-bucket shift")
        XCTAssertEqual(NDWaveform.savesScale(shifting), 9, "the leaving peak still sets the scale")
        XCTAssertEqual(NDWaveform.savedHeight(shifting, saves: 1, size: .hero), up / 9, accuracy: 0.001)
        let tick = try XCTUnwrap(NDActivitySection.scaleTicks(shifting).first)
        XCTAssertEqual(tick.count, 9)
        XCTAssertEqual(tick, NDActivitySection.scaleTicks(before).first, "number and line hold")
        // The heights are the wave's, not the animation phase's: every strip position draws the same save height.
        let pitch = NDActivitySection.plotWidth / 4
        for offset in [pitch, pitch / 2, 1, 0] {
            for item in NDWaveform.strip(shifting, width: NDActivitySection.plotWidth, size: .hero, offset: offset)
            where item.bucket.saves == 1 {
                XCTAssertEqual(NDWaveform.savedHeight(shifting, saves: item.bucket.saves, size: .hero), up / 9, accuracy: 0.001)
            }
        }
        // Once the next sample has no outgoing 9, the scale follows what is on screen (the session lines' 2).
        let after = sample([1, 0, 1, 1], saves: [0, 1, 1, 1], at: 2).linked(after: shifting, minutes: 4)
        XCTAssertEqual(NDWaveform.savesScale(after), 2)
        XCTAssertEqual(NDActivitySection.scaleTicks(after).first?.count, 2)
    }

    /// Final pass on 4f74d09a: reads by agents turn unavailable on the very sample that shifts their only peak out.
    /// The leaving 9 is still on screen, so the shared scale holds at 9 until it has gone.
    func testALeavingAgentReadPeakHoldsTheScaleWhenReadsTurnUnavailable() {
        let width = 60.0
        let t0 = Date(timeIntervalSinceReferenceDate: width * 1_000)
        let before = NDWave(saves: [1, 1], reads: [2, 2], agentReads: [9, 1], readable: true, endsAt: t0)
            .linked(after: nil, minutes: 2)
        let shifting = NDWave(saves: [1, 1], reads: [2, 2], agentReads: nil, readable: true,
                              endsAt: t0.addingTimeInterval(width))
            .linked(after: before, minutes: 2)
        XCTAssertNotNil(shifting.outgoing, "a one-bucket shift")
        XCTAssertEqual(shifting.outgoingAgentReads, 9)
        XCTAssertEqual(NDWaveform.savesScale(shifting), 9, "the leaving peak still sets the scale")
        XCTAssertEqual(NDWaveform.savedHeight(shifting, saves: 1, size: .hero),
                       NDWaveform.savedHeight(before, saves: 1, size: .hero), accuracy: 0.001)
        // With no reads at all on screen or leaving, there is no reads peak; the session lines' 2 sets the scale.
        let gone = NDWave(saves: [1, 1], reads: [2, 2], agentReads: nil, readable: true,
                          endsAt: t0.addingTimeInterval(2 * width))
            .linked(after: shifting, minutes: 2)
        XCTAssertNil(gone.agentReadsPeak)
        XCTAssertEqual(NDWaveform.savesScale(gone), 2)
    }

    func testOneSaveOneSessionLineAndOneAgentReadDrawTheSameHeight() {
        let wave = ownerWave()
        let canvas = NDActivitySection.canvas
        let axis = NDWaveform.charts(canvas, nowTick: true, size: .hero).baselines[0].midY
        let save = NDWaveform.savedHeight(wave, saves: 1, size: .hero)
        let line = NDWaveform.readHeight(wave, reads: 1, size: .hero)
        let read = axis - NDActivitySection.agentReadY(count: 1, peak: NDWaveform.sharedScale(wave), canvas: canvas)
        XCTAssertEqual(NDWaveform.sharedScale(wave), 30, "the largest bucket of any series: 30 session lines")
        XCTAssertEqual(save, line)
        XCTAssertEqual(save, read, accuracy: 0.001)
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 30, size: .hero), up, accuracy: 0.001, "30 fills the chart")
        XCTAssertEqual(axis - NDActivitySection.agentReadY(count: 8, peak: 30, canvas: canvas),
                       NDWaveform.readHeight(wave, reads: 8, size: .hero), accuracy: 0.001, "8 reads stand as high as 8 lines")
    }

    func testHeightsAreProportionalToCountsAcrossEverySeries() {
        let wave = NDWave(saves: [2, 6], reads: [10, 20], agentReads: [4, 0], readable: true)
        XCTAssertEqual(NDWaveform.sharedScale(wave), 20)
        XCTAssertEqual(NDWaveform.savesScale(wave), 20)
        XCTAssertEqual(NDWaveform.linesScale(wave), 20)
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 6, size: .hero), up * 6 / 20, accuracy: 0.001)
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 20, size: .hero), up, accuracy: 0.001)
        // The ratio of any two heights is the ratio of their counts, whichever series each belongs to.
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 10, size: .hero)
                       / NDWaveform.savedHeight(wave, saves: 2, size: .hero), 5, accuracy: 0.001)
        // Reads by agents can set the scale too.
        let busy = NDWave(saves: [3, 0], reads: [10, 0], agentReads: [288, 0], readable: true)
        XCTAssertEqual(NDWaveform.sharedScale(busy), 288)
    }

    /// w487: one axis: the full height's tick at the chart's top, the baseline's "0" at its foot, one span.
    func testTheAxisHasOneFullHeightTickAndAZeroTick() {
        let canvas = NDActivitySection.canvas
        let charts = NDWaveform.charts(canvas, nowTick: true, size: .hero)
        XCTAssertEqual(charts.baselines.count, 1, "one chart, one baseline")
        XCTAssertEqual(charts.savesFoot, charts.linesFoot, "saves and session lines stand on the same line")
        let ticks = NDActivitySection.scaleTicks(ownerWave())
        XCTAssertEqual(ticks, [.init(count: 30, y: 0), .init(count: 0, y: charts.baselines[0].midY)])
        XCTAssertEqual(charts.savesFoot - NDWaveform.readHeight(ownerWave(), reads: 30, size: .hero), ticks[0].y)
        XCTAssertEqual(NDActivitySection.tickLabel(ticks[0], unit: "/24 min"), "30/24 min")
        XCTAssertEqual(NDActivitySection.tickLabel(ticks[1], unit: "/24 min"), "0")
        XCTAssertEqual(NDActivitySection.scaleAccessibility(ownerWave(), known: true, minutes: 2),
                       " One scale for saves, session lines and reads by agents: full height is 30 a minute.")
        XCTAssertEqual(NDActivitySection.scaleAccessibility(ownerWave(), known: true, minutes: 48),
                       " One scale for saves, session lines and reads by agents: full height is 30 per 24 minutes.")
    }

    func testNoCueForAnEmptyChartAnUnknownChartOrUnconfirmedCounts() {
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [0, 0], reads: [0, 0], agentReads: [0, 0])), [])
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [0, 0], reads: [4, 0], agentReads: nil)).first?.count, 4)
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [0, 2], reads: [0, 0])).first?.count, 2)
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [3], reads: [3], readable: false)), [])
        XCTAssertEqual(NDActivitySection.scaleTicks(ownerWave(), known: false), [])
        XCTAssertEqual(NDActivitySection.scaleTicks(nil), [])
        XCTAssertEqual(NDActivitySection.scaleAccessibility(nil, known: true), "")
    }

    func testTinyCountsStayVisibleWithoutPassingForLargerOnes() {
        let wave = NDWave(saves: [1, 300], reads: [1, 3000], agentReads: [0, 0], readable: true)
        let min = NDWaveform.minVisible(.hero)
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 1, size: .hero), min)
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 1, size: .hero), min)
        XCTAssertLessThanOrEqual(min / up, 0.05, "the floor is a sliver, not a bar")
        // The floor only lifts bars that would draw thinner; above it heights stay linear.
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 1_500, size: .hero), up / 2, accuracy: 0.001)
        // Monotone across series: a larger count never draws shorter, whichever series it is.
        var last: CGFloat = 0
        for count in stride(from: 1, through: 3_000, by: 7) {
            let s = NDWaveform.savedHeight(wave, saves: count, size: .hero)
            let l = NDWaveform.readHeight(wave, reads: count, size: .hero)
            XCTAssertEqual(s, l, "the same count draws the same height in either series")
            XCTAssertGreaterThanOrEqual(s, last)
            XCTAssertLessThanOrEqual(s, up)
            last = s
        }
        // The agent-read line lifts a lone read off the axis by the same floor.
        let canvas = NDActivitySection.canvas
        let axis = NDWaveform.charts(canvas, nowTick: true, size: .hero).baselines[0].midY
        XCTAssertEqual(axis - NDActivitySection.agentReadY(count: 1, peak: 3_000, canvas: canvas), min)
    }

    func testEmptyBucketsDrawNothing() {
        let wave = ownerWave()
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 0, size: .hero), 0)
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 0, size: .hero), 0)
        XCTAssertEqual(NDWaveform.scaledHeight(0, peak: 0, extent: up, minVisible: 2), 0)
        XCTAssertEqual(NDWaveform.scaledHeight(5, peak: 0, extent: up, minVisible: 2), 0)
        let canvas = NDActivitySection.canvas
        XCTAssertEqual(NDActivitySection.agentReadY(count: 0, peak: 8, canvas: canvas), NDWaveform.charts(canvas, nowTick: true, size: .hero).baselines[0].midY)
    }

    /// w487: a bucket's two bars stand side by side on the one baseline, saves left, session lines right, inside the pitch.
    func testABucketsTwoBarsStandSideBySide() throws {
        let wave = NDWave(saves: [3, 0], reads: [26, 0], readable: true)
        let canvas = NDActivitySection.canvas
        let charts = NDWaveform.charts(canvas, nowTick: true, size: .hero)
        let (bw, gap) = NDWaveform.layout(width: NDActivitySection.plotWidth, count: 60, size: .hero)
        XCTAssertEqual(bw, 2 * NDWaveform.heroBar + NDWaveform.heroPairGap)
        XCTAssertGreaterThan(gap, 2, "buckets stay apart")
        let bars = NDWaveform.barRects(wave, bucket: .init(saves: 3, reads: 26), x: 10, width: bw, charts: charts, size: .hero)
        let saves = try XCTUnwrap(bars.saves), lines = try XCTUnwrap(bars.lines)
        XCTAssertEqual(saves.minX, 10)
        XCTAssertEqual(saves.width, NDWaveform.heroBar)
        XCTAssertEqual(lines.minX - saves.maxX, NDWaveform.heroPairGap)
        XCTAssertEqual(lines.maxX, 10 + bw)
        XCTAssertEqual(saves.maxY, lines.maxY, "one baseline")
        XCTAssertGreaterThan(lines.height, saves.height, "26 lines stand taller than 3 saves")
    }

    /// w487: the readout sits over the column's TALLEST mark, whichever series it is.
    func testTheColumnTopIsTheTallestMark() {
        let canvas = NDActivitySection.canvas
        let foot = NDWaveform.charts(canvas, nowTick: true, size: .hero).savesFoot
        let wave = NDWave(saves: [34, 3], reads: [344, 1], agentReads: [5, 30], readable: true)
        XCTAssertEqual(NDWaveform.columnTop(wave, index: 0, canvas: canvas, nowTick: true, size: .hero), foot - up, accuracy: 0.001)
        XCTAssertEqual(NDWaveform.columnTop(wave, index: 1, canvas: canvas, nowTick: true, size: .hero),
                       foot - up * 30 / 344, accuracy: 0.001, "the reads-by-agents point is the column's tallest")
    }

    func testTheDropdownSparklineKeepsItsOwnScales() {
        let wave = ownerWave()
        XCTAssertEqual(NDWaveform.savesScale(wave, size: .menu), 1)
        XCTAssertEqual(NDWaveform.linesScale(wave, size: .menu), 30)
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 1, size: .menu), NDWaveform.extents(.menu).saves)
        let menu = NDWaveform.charts(CGSize(width: 172, height: 20), nowTick: false, size: .menu)
        XCTAssertEqual(menu.baselines.count, 1)
        XCTAssertFalse(menu.linesGrowUp)
    }

    /// The gutter: count and span on ONE unbroken line, "all three" under it; the widest real scale fits at full size.
    func testTheGutterNamesTheScaleOnceForAllThree() {
        XCTAssertEqual(NDActivitySection.scaleLabel(3, unit: NDActivitySection.scaleUnit(nil, minutes: 1)), "3/min")
        XCTAssertEqual(NDActivitySection.scaleLabel(36, unit: "/3 min"), "36/3 min")
        XCTAssertEqual(NDActivitySection.scaleLabel(1_511, unit: "/24 min"), "1,511/24 min")
        let font = NSFont.monospacedDigitSystemFont(ofSize: NDScale.caption, weight: .regular)
        let widest = NSAttributedString(string: "1,511/24 min", attributes: [.font: font]).size().width
        XCTAssertLessThanOrEqual(widest, NDActivitySection.gutter - 6, "1,511/24 min fits without shrinking")
        XCTAssertEqual(BrainBarMenuPresenter.SurfaceSay.activityAxisName, "all three")
        let name = NSAttributedString(string: BrainBarMenuPresenter.SurfaceSay.activityAxisName,
                                      attributes: [.font: NSFont.systemFont(ofSize: NDScale.caption, weight: .medium)]).size().width
        XCTAssertLessThanOrEqual(name, NDActivitySection.gutter, "all three fits the gutter")
        XCTAssertEqual(BrainBarMenuPresenter.SurfaceSay.activityScaleAccessibility("1"),
                       "One scale for saves, session lines and reads by agents: full height is 1 a minute.")
    }
}
