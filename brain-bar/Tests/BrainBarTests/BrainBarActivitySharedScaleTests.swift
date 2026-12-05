import XCTest
import SwiftUI
@testable import BrainBar

/// w487 (Etan's 1.6.23 review, R5): "A taller mark always means a bigger number." On 1.6.23 the Activity card drew two
/// stacked charts on two scales: saves scaled to their own peak in a 56 pt upper chart, session lines to theirs in a
/// 44 pt lower chart. A bucket of 34 saves therefore stood 56 pt tall beside a bucket of 344 session lines at 44 pt,
/// under two numbers ("34/24 min" and "344/24 min") that read as one axis. Before that (1.6.20) one mirrored line on two
/// scales drew 26 session lines shorter than 3 saves.
///
/// This test renders the real `NDWaveform` with a probe palette (saves red, session lines green, baseline blue) and
/// measures the drawn ink, and checks the section's axis ticks and its reads-by-agents line. It calls only API that
/// exists on main (30211972b), where it is red for the reason above.
@MainActor final class BrainBarActivitySharedScaleTests: XCTestCase {
    private static let probe = NDPalette(id: "probe", ink: .black, ink2: .black, track: Color(red: 0, green: 0, blue: 1),
                                         saves: Color(red: 1, green: 0, blue: 0), reads: Color(red: 0, green: 1, blue: 0),
                                         fault: .black, warn: .black, plane: .clear)

    /// The 34-versus-344 fixture: one bucket holds 34 saves and 344 session lines, and nothing elsewhere is larger; a
    /// second bucket holds 3 saves beside 26 lines (1.6.20). Reads by agents stay small (at most 5), so the 34 saves set
    /// the saves' own peak, as in the owner's 24 h view. `agentReads344` adds a bucket of 34 saves beside 344 reads by
    /// agents (the teal line).
    static let both = 40, agentBucket = 20, owner0854 = 10
    static func fixture(agentReads344: Bool = false) -> NDWave {
        var saves = Array(repeating: 0, count: 60), lines = saves, calls = saves
        saves[both] = 34; lines[both] = 344
        saves[owner0854] = 3; lines[owner0854] = 26
        for index in stride(from: 1, to: 60, by: 7) { calls[index] = 1 + index % 5 }
        if agentReads344 { saves[agentBucket] = 34; calls[agentBucket] = 344 }
        return NDWave(saves: saves, reads: lines, agentReads: calls, readable: true)
    }

    private enum Ink { case saves, lines, base }
    private struct Run { let ink: Ink; let top: CGFloat; let bottom: CGFloat; var height: CGFloat { bottom - top } }

    /// Every run of probe colour down every pixel column of one bucket's pitch, in points.
    private func runs(_ rep: NSBitmapImageRep, bucket: Int, count: Int, scale: CGFloat) -> [Run] {
        let pitch = NDActivitySection.plotWidth / CGFloat(count)
        let x0 = Int((CGFloat(bucket) * pitch * scale).rounded(.up)), x1 = Int((CGFloat(bucket + 1) * pitch * scale).rounded(.down))
        func ink(_ x: Int, _ y: Int) -> Ink? {
            guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB), c.alphaComponent > 0.5 else { return nil }
            if c.redComponent > 0.6, c.greenComponent < 0.4, c.blueComponent < 0.4 { return .saves }
            if c.greenComponent > 0.6, c.redComponent < 0.4, c.blueComponent < 0.4 { return .lines }
            if c.blueComponent > 0.6, c.redComponent < 0.4, c.greenComponent < 0.4 { return .base }
            return nil
        }
        var out: [Run] = []
        for x in x0..<x1 {
            var current: (ink: Ink, start: Int)?
            for y in 0...rep.pixelsHigh {
                let here = y < rep.pixelsHigh ? ink(x, y) : nil
                if let cur = current, cur.ink != here {
                    out.append(Run(ink: cur.ink, top: CGFloat(cur.start) / scale, bottom: CGFloat(y) / scale))
                    current = nil
                }
                if current == nil, let here { current = (here, y) }
            }
        }
        return out
    }

    /// The tallest run of one ink in a bucket.
    private func tallest(_ ink: Ink, _ runs: [Run]) -> Run? { runs.filter { $0.ink == ink }.max { $0.height < $1.height } }

    private func render(_ wave: NDWave) throws -> (NSBitmapImageRep, CGFloat) {
        let canvas = NDActivitySection.canvas
        let scale: CGFloat = 2
        let renderer = ImageRenderer(content: NDWaveform(wave: wave, size: .hero, nowTick: true)
            .environment(\.ndPalette, Self.probe).frame(width: canvas.width, height: canvas.height))
        renderer.scale = scale
        return (NSBitmapImageRep(cgImage: try XCTUnwrap(renderer.cgImage)), scale)
    }

    func testThe344MarkIsDrawnTallerThanThe34MarkAndOneLabelledAxisNamesTheScale() throws {
        let wave = Self.fixture()
        let (rep, scale) = try render(wave)

        // 1. The drawn ink: in the 34/344 bucket the session-lines bar (344) stands taller than the saved bar (34), both
        //    on the same baseline, in proportion.
        let both = runs(rep, bucket: Self.both, count: wave.count, scale: scale)
        let saved34 = try XCTUnwrap(tallest(.saves, both), "the 34 saves bar is drawn")
        let lines344 = try XCTUnwrap(tallest(.lines, both), "the 344 session-lines bar is drawn")
        XCTAssertGreaterThan(lines344.height, saved34.height,
                             "344 session lines draw \(lines344.height) pt, not taller than 34 saves at \(saved34.height) pt")
        XCTAssertEqual(lines344.bottom, saved34.bottom, accuracy: 0.5, "both bars stand on one baseline")
        XCTAssertEqual(lines344.height / saved34.height, 344.0 / 34.0, accuracy: 0.6, "the heights keep the counts' ratio")

        // 2. The 1.6.20 shape: 26 session lines never draw shorter than 3 saves.
        let owner = runs(rep, bucket: Self.owner0854, count: wave.count, scale: scale)
        let saved3 = try XCTUnwrap(tallest(.saves, owner)), lines26 = try XCTUnwrap(tallest(.lines, owner))
        XCTAssertGreaterThan(lines26.height, saved3.height, "26 session lines draw shorter than 3 saves")

        // 3. Across the whole plot, ink by ink, a larger count is never drawn shorter than a smaller one.
        var marks: [(count: Int, height: CGFloat)] = []
        for bucket in 0..<wave.count {
            let r = runs(rep, bucket: bucket, count: wave.count, scale: scale)
            if let s = tallest(.saves, r) { marks.append((wave.saves[bucket], s.height)) }
            if let l = tallest(.lines, r) { marks.append((wave.reads[bucket], l.height)) }
        }
        for a in marks { for b in marks where a.count > b.count {
            XCTAssertGreaterThanOrEqual(a.height + 0.5, b.height, "\(a.count) draws \(a.height) pt, shorter than \(b.count) at \(b.height) pt")
        } }

        // 4. The reads-by-agents line (the teal "read" line) is on the same scale: its 344 point stands above the 34 save
        //    beside it, as high as the 344 session lines.
        let canvas = NDActivitySection.canvas
        let withReads = Self.fixture(agentReads344: true)
        let peak = NDWaveform.savesScale(withReads)
        let axisY = NDActivitySection.agentReadY(count: 0, peak: peak, canvas: canvas)
        let read344 = axisY - NDActivitySection.agentReadY(count: 344, peak: peak, canvas: canvas)
        XCTAssertGreaterThan(read344, NDWaveform.savedHeight(withReads, saves: 34, size: .hero), "344 reads draw below 34 saves")
        XCTAssertEqual(read344, lines344.height, accuracy: 1, "344 reads and 344 session lines stand equally high")

        // 5. One labelled axis: a single full-height count, the 344, at the top of the tallest mark, with its span.
        let ticks = NDActivitySection.scaleTicks(wave).filter { $0.count > 0 }
        XCTAssertEqual(ticks.map(\.count), [344], "one full-height count for every series, not one per chart")
        if let top = ticks.first {
            XCTAssertEqual(lines344.top, top.y, accuracy: 0.5, "the 344 bar reaches the axis's 344 line")
        }
        XCTAssertEqual(NDActivitySection.scaleLabel(344, unit: NDActivitySection.scaleUnit(wave, minutes: 1440)), "344/24 min")
        XCTAssertEqual(NDActivitySection.scaleLabel(344, unit: NDActivitySection.scaleUnit(wave, minutes: 60)), "344/min")
    }
}
