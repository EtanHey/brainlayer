import XCTest
import SwiftUI
@testable import BrainBar

/// w315: how the Activity chart turns counts into heights. Saves and reads by agents share the upper chart's scale;
/// session lines keep the lower chart's own (w435: two charts, not two halves of one); each chart's full-height count is
/// drawn beside it.
@MainActor final class BrainBarActivityScaleTests: XCTestCase {
    private let up = NDWaveform.extents(.hero).saves
    private let down = NDWaveform.extents(.hero).lines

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
        let tick = try XCTUnwrap(NDActivitySection.scaleTicks(shifting).first { $0.chart == .top })
        XCTAssertEqual(tick.count, 9)
        XCTAssertTrue(tick.setByAgentReads, "still teal: the reads set it")
        XCTAssertEqual(tick, NDActivitySection.scaleTicks(before).first { $0.chart == .top }, "number, colour and line hold")
        // The heights are the wave's, not the animation phase's: every strip position draws the same save height.
        let pitch = NDActivitySection.plotWidth / 4
        for offset in [pitch, pitch / 2, 1, 0] {
            for item in NDWaveform.strip(shifting, width: NDActivitySection.plotWidth, size: .hero, offset: offset)
            where item.bucket.saves == 1 {
                XCTAssertEqual(NDWaveform.savedHeight(shifting, saves: item.bucket.saves, size: .hero), up / 9, accuracy: 0.001)
            }
        }
        // Once the next sample has no outgoing 9, the scale follows what is on screen.
        let after = sample([1, 0, 1, 1], saves: [0, 1, 1, 1], at: 2).linked(after: shifting, minutes: 4)
        XCTAssertEqual(NDWaveform.savesScale(after), 1)
        XCTAssertFalse(try XCTUnwrap(NDActivitySection.scaleTicks(after).first { $0.chart == .top }).setByAgentReads)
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
        // With no reads at all on screen or leaving, there is no reads peak.
        let gone = NDWave(saves: [1, 1], reads: [2, 2], agentReads: nil, readable: true,
                          endsAt: t0.addingTimeInterval(2 * width))
            .linked(after: shifting, minutes: 2)
        XCTAssertNil(gone.agentReadsPeak)
        XCTAssertEqual(NDWaveform.savesScale(gone), 1)
    }

    func testOneSaveAndOneAgentReadDrawTheSameHeightWhateverEachSeriesPeaks() {
        let wave = ownerWave()
        let canvas = NDActivitySection.canvas
        let axis = NDWaveform.charts(canvas, nowTick: true, size: .hero).baselines[0].midY
        let save = NDWaveform.savedHeight(wave, saves: 1, size: .hero)
        let read = axis - NDActivitySection.agentReadY(count: 1, peak: NDWaveform.savesScale(wave), canvas: canvas)
        XCTAssertEqual(save, read, accuracy: 0.001)
        XCTAssertEqual(save, up / 8, accuracy: 0.001, "one of eight, the upper chart's shared peak")
        // Eight reads reach the upper chart's full height; so would eight saves.
        XCTAssertEqual(axis - NDActivitySection.agentReadY(count: 8, peak: 8, canvas: canvas), up, accuracy: 0.001)
    }

    func testHeightsAreProportionalToCountsWithinEachHalfsScale() {
        let wave = ownerWave()
        XCTAssertEqual(NDWaveform.savesScale(wave), 8)
        XCTAssertEqual(NDWaveform.linesScale(wave), 30)
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 3, size: .hero), down * 3 / 30, accuracy: 0.001)
        XCTAssertEqual(NDWaveform.readHeight(wave, reads: 30, size: .hero), down, accuracy: 0.001)
        // Within a chart, the ratio of heights is the ratio of counts.
        let sharedPeak = NDWave(saves: [2, 6], reads: [10, 20], agentReads: [4, 0], readable: true)
        XCTAssertEqual(NDWaveform.savedHeight(sharedPeak, saves: 6, size: .hero)
                       / NDWaveform.savedHeight(sharedPeak, saves: 2, size: .hero), 3, accuracy: 0.001)
        XCTAssertEqual(NDWaveform.readHeight(sharedPeak, reads: 20, size: .hero)
                       / NDWaveform.readHeight(sharedPeak, reads: 10, size: .hero), 2, accuracy: 0.001)
        // When the session-line peak is the owner's three, three lines fill their chart.
        let quiet = ownerWave(lines: [3, 0], calls: [1, 0])
        XCTAssertEqual(NDWaveform.readHeight(quiet, reads: 3, size: .hero), down, accuracy: 0.001)
    }

    /// w435: was "each half"; each chart's tick is now at the top of its own chart (upper 0, lower 67), not at the far
    /// ends of one mirrored plot (upper 0, lower 107.5).
    func testEachChartCarriesItsScaleCueAtItsFullHeight() {
        let canvas = NDActivitySection.canvas
        let charts = NDWaveform.charts(canvas, nowTick: true, size: .hero)
        let ticks = NDActivitySection.scaleTicks(ownerWave())
        XCTAssertEqual(ticks, [.init(chart: .top, count: 8, y: charts.savesFoot - up, setByAgentReads: true),
                               .init(chart: .bottom, count: 30, y: charts.linesFoot - down)])
        XCTAssertEqual(ticks.map(\.y), [0, 67], "the upper chart's top, then the lower chart's, 10 pt under the upper baseline")
        // R1 (N1): the upper number is the reads' colour only when reads by agents set the shared peak.
        XCTAssertFalse(NDActivitySection.scaleTicks(ownerWave(calls: [1, 0], saves: [8, 0]))[0].setByAgentReads, "saves set it")
        XCTAssertFalse(NDActivitySection.scaleTicks(ownerWave(calls: [4, 0], saves: [4, 0]))[0].setByAgentReads, "a tie is the saves'")
        // The tallest bar in each chart ends exactly at its tick, growing up from that chart's own baseline.
        XCTAssertEqual(charts.savesFoot - NDWaveform.savedHeight(ownerWave(calls: [1, 0], saves: [8, 0]), saves: 8, size: .hero), ticks[0].y)
        XCTAssertEqual(charts.linesFoot - NDWaveform.readHeight(ownerWave(), reads: 30, size: .hero), ticks[1].y)
        XCTAssertEqual(NDActivitySection.scaleAccessibility(ownerWave(), known: true, minutes: 2),
                       " Upper chart, saved and read by agents: full height is 8 reads by agents a minute."
                       + " Lower chart, session lines ingested: full height is 30 a minute.")
        XCTAssertEqual(NDActivitySection.scaleAccessibility(ownerWave(), known: true, minutes: 48),
                       " Upper chart, saved and read by agents: full height is 8 reads by agents per 24 minutes."
                       + " Lower chart, session lines ingested: full height is 30 per 24 minutes.")
    }

    func testNoCueForAnEmptyChartAnUnknownChartOrUnconfirmedCounts() {
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [0, 0], reads: [0, 0], agentReads: [0, 0])), [])
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [0, 0], reads: [4, 0], agentReads: nil)),
                       [.init(chart: .bottom, count: 4, y: 67)])
        XCTAssertEqual(NDActivitySection.scaleTicks(NDWave(saves: [0, 2], reads: [0, 0])),
                       [.init(chart: .top, count: 2, y: 0)])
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
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 150, size: .hero), up / 2, accuracy: 0.001)
        // Monotone: a larger count never draws shorter.
        var last: CGFloat = 0
        for count in 1...300 {
            let h = NDWaveform.savedHeight(wave, saves: count, size: .hero)
            XCTAssertGreaterThanOrEqual(h, last)
            XCTAssertLessThanOrEqual(h, up)
            last = h
        }
        // The agent-read line lifts a lone read off the axis by the same floor.
        let canvas = NDActivitySection.canvas
        let axis = NDWaveform.charts(canvas, nowTick: true, size: .hero).baselines[0].midY
        XCTAssertEqual(axis - NDActivitySection.agentReadY(count: 1, peak: 300, canvas: canvas), min)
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

    func testTheDropdownSparklineDrawsNoReadLineSoItsSavesKeepTheirOwnScale() {
        let wave = ownerWave()
        XCTAssertEqual(NDWaveform.savesScale(wave, size: .menu), 1)
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 1, size: .menu), NDWaveform.extents(.menu).saves)
    }

    /// w435: each chart's gutter group (scale line, then name; caption lines about 13 pt tall, centred on their y) sits
    /// inside its own chart, so the lower chart's count never stands next to the upper chart's name.
    /// w435 round 2 (QA BB-4, "the top label names the series it belongs to"): the upper chart's scale is shared, so its
    /// name says both series in every range, whichever of them set the number; VoiceOver says the same and names the
    /// series that set the count. At 291462a0 the name was "saved" alone, under a teal reads-by-agents number at 24 h.
    func testTheUpperChartsNameSaysBothSeriesInEveryRange() {
        let savesSet = ownerWave(calls: [1, 0], saves: [3, 0])   // 1 h shape: saves set the shared scale
        let readsSet = ownerWave(calls: [288, 0], saves: [3, 0]) // 24 h shape: reads by agents set it (teal number)
        XCTAssertFalse(NDActivitySection.scaleTicks(savesSet)[0].setByAgentReads)
        XCTAssertTrue(NDActivitySection.scaleTicks(readsSet)[0].setByAgentReads)
        let top = NDActivitySection.chartNameWords(.top)
        XCTAssertEqual(top.map(\.word).joined(), "saved · read")
        XCTAssertEqual(top.map(\.ink), [.saved, .separator, .agentRead], "each word in its own series' colour")
        XCTAssertEqual(NDActivitySection.chartNameWords(.bottom).map(\.word), ["lines"])
        XCTAssertEqual(NDActivitySection.chartNameWords(.bottom).map(\.ink), [.lines])
        // The name fits the gutter on one line at full size.
        let font = NSFont.systemFont(ofSize: NDScale.caption, weight: .medium)
        let width = NSAttributedString(string: "saved · read", attributes: [.font: font]).size().width
        XCTAssertLessThanOrEqual(width, NDActivitySection.gutter, "saved · read fits the gutter")
        // VoiceOver: the same name in both cases; the count names the series that set it, like the number's colour.
        let savesSpeech = " Upper chart, saved and read by agents: full height is 3 saves a minute."
            + " Lower chart, session lines ingested: full height is 30 a minute."
        let readsSpeech = " Upper chart, saved and read by agents: full height is 288 reads by agents a minute."
            + " Lower chart, session lines ingested: full height is 30 a minute."
        XCTAssertEqual(Array(NDActivitySection.scaleAccessibility(savesSet, known: true, minutes: 2).utf8),
                       Array(savesSpeech.utf8))
        XCTAssertEqual(Array(NDActivitySection.scaleAccessibility(readsSet, known: true, minutes: 2).utf8),
                       Array(readsSpeech.utf8))
        XCTAssertEqual(BrainBarMenuPresenter.SurfaceSay.activityScaleAccessibility(top: "1", bottom: nil), "Upper chart, saved and read by agents: full height is 1 save a minute.")
        XCTAssertEqual(BrainBarMenuPresenter.SurfaceSay.activityScaleAccessibility(top: "1", bottom: nil, topSetByAgentReads: true),
                       "Upper chart, saved and read by agents: full height is 1 read by agents a minute.")
    }

    func testEachChartsGutterGroupStaysInItsOwnChart() {
        let canvas = NDActivitySection.canvas
        let c = NDWaveform.charts(canvas, nowTick: true, size: .hero)
        let half: CGFloat = 6.5
        let top = (NDWaveform.savesTop(canvas, nowTick: true) - half, NDActivitySection.nameY(.top) + half)
        let bottom = (NDWaveform.linesTop(canvas, nowTick: true) - half, NDActivitySection.nameY(.bottom) + half)
        XCTAssertEqual(NDWaveform.savesTop(canvas, nowTick: true), 0)
        XCTAssertEqual(NDWaveform.linesTop(canvas, nowTick: true), 67)
        XCTAssertLessThanOrEqual(top.1, c.savesFoot, "the upper group ends above the upper baseline")
        XCTAssertLessThanOrEqual(bottom.1, c.linesFoot, "the lower group ends above the lower baseline")
        XCTAssertGreaterThanOrEqual(bottom.0 - top.1, 20, "the two groups stand clearly apart")
        // Lead look (w435 r1): count and span on ONE unbroken line, the name under it; the widest real scale fits the
        // gutter at full size, 6 pt clear of the plot.
        XCTAssertEqual(NDActivitySection.scaleLabel(3, unit: NDActivitySection.scaleUnit(nil, minutes: 1)), "3/min")
        XCTAssertEqual(NDActivitySection.scaleLabel(36, unit: "/3 min"), "36/3 min")
        XCTAssertEqual(NDActivitySection.scaleLabel(1_511, unit: "/24 min"), "1,511/24 min")
        XCTAssertEqual(NDActivitySection.nameY(.top), 13, "the name is the group's second line")
        let font = NSFont.monospacedDigitSystemFont(ofSize: NDScale.caption, weight: .regular)
        let widest = NSAttributedString(string: "1,511/24 min", attributes: [.font: font]).size().width
        XCTAssertLessThanOrEqual(widest, NDActivitySection.gutter - 6, "1,511/24 min fits without shrinking")
        // The dropdown keeps its mirrored sparkline (w435 leaves `.menu` alone): one shared line, lines hang below it.
        let menu = NDWaveform.charts(CGSize(width: 172, height: 20), nowTick: false, size: .menu)
        XCTAssertEqual(menu.baselines.count, 1)
        XCTAssertFalse(menu.linesGrowUp)
        XCTAssertEqual(menu.savesFoot, menu.baselines[0].minY)
        XCTAssertEqual(menu.linesFoot, menu.baselines[0].maxY)
    }
}
