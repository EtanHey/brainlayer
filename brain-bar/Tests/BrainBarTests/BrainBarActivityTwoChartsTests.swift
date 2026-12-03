import XCTest
import SwiftUI
@testable import BrainBar

/// w435: the Activity card draws two charts, not one mirrored chart with two scales. Etan's 08:54 moment on 1.6.20: in
/// one minute 3 saved by agents and 26 session lines ingested, and the 26 bar drew far shorter than the 3 bar, because
/// both hung off one line on scales of 3 and 105.
///
/// This test renders the real `NDWaveform` with a probe palette (saves red, session lines green, baselines blue) and
/// measures what was drawn, so it uses only API that exists on main and is red there for the reason above.
@MainActor final class BrainBarActivityTwoChartsTests: XCTestCase {
    private static let probe = NDPalette(id: "probe", ink: .black, ink2: .black, track: Color(red: 0, green: 0, blue: 1),
                                         saves: Color(red: 1, green: 0, blue: 0), reads: Color(red: 0, green: 1, blue: 0),
                                         fault: .black, warn: .black, plane: .clear)

    /// The 0854 shape: saves peak 3, session lines peak 105, reads by agents peak 1, and the (3 saves, 26 lines) bucket.
    static let owner = 43, linesPeak = 50, quiet = 20
    static func ownerWave() -> NDWave {
        var saves = Array(repeating: 0, count: 60), lines = saves, calls = saves
        saves[owner] = 3; lines[owner] = 26
        lines[linesPeak] = 105
        saves[10] = 1; lines[10] = 4
        saves[30] = 2; lines[30] = 60
        calls[12] = 1
        return NDWave(saves: saves, reads: lines, agentReads: calls, readable: true)
    }

    private enum Ink { case saves, lines, base }
    private struct Run { let ink: Ink; let top: CGFloat; let bottom: CGFloat; var height: CGFloat { bottom - top } }

    /// The runs of probe colour down one bucket's centre, in points.
    private func runs(_ rep: NSBitmapImageRep, bucket: Int, count: Int, scale: CGFloat) -> [Run] {
        let pitch = NDActivitySection.plotWidth / CGFloat(count)
        let x = Int(((CGFloat(bucket) + 0.5) * pitch * scale).rounded(.down))
        var out: [Run] = []
        var current: (ink: Ink, start: Int)?
        func ink(_ y: Int) -> Ink? {
            guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB), c.alphaComponent > 0.5 else { return nil }
            if c.redComponent > 0.6, c.greenComponent < 0.4, c.blueComponent < 0.4 { return .saves }
            if c.greenComponent > 0.6, c.redComponent < 0.4, c.blueComponent < 0.4 { return .lines }
            if c.blueComponent > 0.6, c.redComponent < 0.4, c.greenComponent < 0.4 { return .base }
            return nil
        }
        for y in 0...rep.pixelsHigh {
            let here = y < rep.pixelsHigh ? ink(y) : nil
            if let cur = current, cur.ink != here {
                out.append(Run(ink: cur.ink, top: CGFloat(cur.start) / scale, bottom: CGFloat(y) / scale))
                current = nil
            }
            if current == nil, let here { current = (here, y) }
        }
        return out
    }

    func testNoLargerCountDrawsShorterWithinOnePlotAndTheTwoPlotsAreApartEachWithItsOwnScale() throws {
        let wave = Self.ownerWave()
        let canvas = NDActivitySection.canvas
        let scale: CGFloat = 2
        let renderer = ImageRenderer(content: NDWaveform(wave: wave, size: .hero, nowTick: true)
            .environment(\.ndPalette, Self.probe).frame(width: canvas.width, height: canvas.height))
        renderer.scale = scale
        let rep = NSBitmapImageRep(cgImage: try XCTUnwrap(renderer.cgImage))

        // The baselines, down a bucket with nothing in it.
        let baselines = runs(rep, bucket: Self.quiet, count: wave.count, scale: scale).filter { $0.ink == .base }
        XCTAssertFalse(baselines.isEmpty, "a readable chart draws its baseline")

        // Every bar, with the count it stands for and the baseline it stands on.
        struct Bar { let ink: Ink; let count: Int; let run: Run; let base: Int? }
        var bars: [Bar] = []
        for bucket in [Self.owner, Self.linesPeak, 10, 30] {
            for run in runs(rep, bucket: bucket, count: wave.count, scale: scale) where run.ink != .base {
                let count = run.ink == .saves ? wave.saves[bucket] : wave.reads[bucket]
                // A bar stands on a baseline when its foot (its bottom) meets that baseline's top.
                let base = baselines.firstIndex { abs($0.top - run.bottom) <= 0.5 }
                bars.append(Bar(ink: run.ink, count: count, run: run, base: base))
            }
        }
        let owner = try XCTUnwrap(bars.first { $0.ink == .saves && $0.count == 3 }, "the 3 saves bar")
        let ownerLines = try XCTUnwrap(bars.first { $0.ink == .lines && $0.count == 26 }, "the 26 lines bar")

        // 1. Each bar grows UP from its own chart's baseline (nothing hangs down from a shared line).
        for bar in bars {
            XCTAssertNotNil(bar.base, "\(bar.ink) \(bar.count) hangs from a line instead of standing on one (top \(bar.run.top))")
        }

        // 2. Within one plot (bars on the same baseline, or the one shared line on main), a larger count never draws
        //    shorter than a smaller one.
        func plotOf(_ bar: Bar) -> Int {
            bar.base ?? baselines.firstIndex { abs($0.bottom - bar.run.top) <= 0.5 } ?? -1
        }
        for a in bars {
            for b in bars where plotOf(a) == plotOf(b) && a.count > b.count {
                XCTAssertGreaterThanOrEqual(a.run.height + 0.5, b.run.height,
                                            "in one plot \(a.count) \(a.ink) draws \(a.run.height) pt, shorter than \(b.count) \(b.ink) at \(b.run.height) pt")
            }
        }

        // 3. Two charts: two baselines, saves on the upper, session lines on the lower.
        XCTAssertEqual(baselines.count, 2, "one baseline is one mirrored chart")
        guard baselines.count == 2, let upper = owner.base, let lower = ownerLines.base else { return }
        XCTAssertEqual(upper, 0, "saves stand on the upper chart's baseline")
        XCTAssertEqual(lower, 1, "session lines stand on the lower chart's baseline")

        // 4. Each chart has its own scale tick, at the top of its own plot, and the two plots do not overlap.
        let ticks = NDActivitySection.scaleTicks(wave).sorted { $0.y < $1.y }
        XCTAssertEqual(ticks.map(\.count), [3, 105], "the upper chart's count (saves and reads by agents), then the lower's")
        guard ticks.count == 2 else { return }
        let top = CGRect(x: 0, y: ticks[0].y, width: canvas.width, height: baselines[0].bottom - ticks[0].y)
        let bottom = CGRect(x: 0, y: ticks[1].y, width: canvas.width, height: baselines[1].bottom - ticks[1].y)
        XCTAssertLessThan(ticks[0].y, baselines[0].top, "the upper tick sits above the upper baseline")
        XCTAssertGreaterThan(ticks[1].y, baselines[0].bottom, "the lower tick sits below the upper chart")
        XCTAssertLessThan(ticks[1].y, baselines[1].top, "the lower tick sits above the lower baseline")
        XCTAssertFalse(top.intersects(bottom), "the plots overlap: \(top) and \(bottom)")
        XCTAssertGreaterThanOrEqual(bottom.minY - top.maxY, 8, "a visible gap between the two charts")
        // The peaks reach their own tick exactly.
        let linesPeakBar = try XCTUnwrap(bars.first { $0.ink == .lines && $0.count == 105 })
        XCTAssertEqual(linesPeakBar.run.top, ticks[1].y, accuracy: 0.5, "105 lines fill the lower chart to its tick")
        XCTAssertEqual(owner.run.top, ticks[0].y, accuracy: 0.5, "3 saves fill the upper chart to its tick")
    }
}
