import XCTest
import SwiftUI
@testable import BrainBar

/// w315: the Activity chart's heights read honestly. w487: one chart, one scale for all three series; the
/// `owner-34-344-*` cases are Etan's 1.6.23 shape (34 saves beside 344 session lines in one bucket). Renders go to
/// `BRAINBAR_ACTIVITY_SCALE_PROOF_DIR`; the w487 before/after set is committed under `docs/evidence/w487/`.
final class BrainBarActivityScaleRenderTests: XCTestCase {
    enum Case: String, CaseIterable {
        /// The owner's moment: one save, one read by an agent and three session lines in one bucket (index 40), with
        /// session lines reaching 30 elsewhere in the hour.
        case ownerCase = "owner-case"
        /// One save in a bucket while reads by agents reach 8 elsewhere: the two up series on one scale or not.
        case sharedUp = "shared-up"
        /// The busy 24 h fixture (calm, its 24 h wave).
        case busyDay = "busy-24h"
        /// w487, Etan's 1.6.23 shape: 34 saves beside 344 session lines in one bucket, at 1 h and at 24 h.
        case owner344Hour = "owner-34-344-1h"
        case owner344Day = "owner-34-344-24h"

        var range: NDRange { self == .busyDay || self == .owner344Day ? .day : .hour }
        var hover: Int { self == .busyDay ? 48 : 40 }

        /// w487: the one axis's full-height count: the largest bucket of any series.
        var expectedScale: Int {
            switch self {
            case .ownerCase, .sharedUp: 30
            case .busyDay: 1_511
            case .owner344Hour, .owner344Day: 344
            }
        }
    }

    @MainActor
    static func inputs(_ c: Case) -> NDInputs {
        var inputs = BrainBarDesignFixture.inputs(.calm)
        guard c != .busyDay else { return inputs }
        if c == .owner344Hour || c == .owner344Day {
            // A quiet range with one busy bucket: 34 saves and 344 session lines at the hovered column, smaller traffic
            // elsewhere, reads by agents at most 12.
            var saves = Array(repeating: 0, count: 60), lines = saves, calls = saves
            for index in 0..<60 {
                lines[index] = 20 + (index * 37) % 140
                if index.isMultiple(of: 4) { saves[index] = 2 + index % 9 }
                if index % 6 == 1 { calls[index] = 3 + index % 10 }
            }
            saves[40] = 34; lines[40] = 344
            let end = inputs.heroWaves[c.range]?.endsAt
            inputs.heroWaves[c.range] = NDWave(saves: saves, reads: lines, agentReads: calls, agentReadsPeakPerMinute: calls.max(),
                                               readable: true, endsAt: end)
            return inputs
        }
        let end = inputs.heroWaves[.hour]?.endsAt
        var saves = Array(repeating: 0, count: 60), lines = saves, calls = saves
        for index in 0..<60 {
            lines[index] = 5 + (index * 7) % 26
            if index.isMultiple(of: 9) { saves[index] = 1 }
            if index % 11 == 3 { calls[index] = c == .sharedUp ? 8 : 1 }
        }
        lines[12] = 30
        saves[40] = 1; calls[40] = 1; lines[40] = 3
        inputs.heroWaves[.hour] = NDWave(saves: saves, reads: lines, agentReads: calls, agentReadsPeakPerMinute: calls.max(),
                                         readable: true, endsAt: end)
        return inputs
    }

    /// One save draws one thirtieth of the chart when session lines reach 30, and eight reads by agents stand as high as
    /// eight session lines: every series on the one scale.
    @MainActor
    func testOneSaveDrawsOneThirtiethWhenSessionLinesReachThirty() throws {
        let wave = try XCTUnwrap(Self.inputs(.sharedUp).heroWaves[.hour])
        XCTAssertEqual(wave.savesPeak, 1)
        XCTAssertEqual(wave.agentReads?.max(), 8)
        XCTAssertEqual(NDWaveform.savedHeight(wave, saves: 1, size: .hero), NDWaveform.extents(.hero).saves / 30, accuracy: 0.001)
    }

    /// Before and after renders, dark and light, at rest and with the case's column hovered.
    /// `BRAINBAR_ACTIVITY_SCALE_PROOF_DIR=<abs dir>` writes them.
    @MainActor
    func testRenderActivityScaleProof() throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let output = ProcessInfo.processInfo.environment["BRAINBAR_ACTIVITY_SCALE_PROOF_DIR"]
        let canvas = NDActivitySection.canvas
        // w487: one chart on one baseline (foot 111).
        let charts = NDWaveform.charts(canvas, nowTick: true, size: .hero)
        let axis = charts.baselines[0].midY
        let up = NDWaveform.extents(.hero).saves
        for c in Case.allCases {
            let store = NDStore(fixture: Self.inputs(c), page: .overview)
            store.range = c.range
            // R2 (Cursor C3): the wave actually hosted below carries the expected cues and heights.
            let wave = try XCTUnwrap(store.inputs.heroWaves[c.range], c.rawValue)
            XCTAssertEqual(NDActivitySection.scaleTicks(wave),
                           [.init(count: c.expectedScale, y: charts.savesFoot - up), .init(count: 0, y: axis)], c.rawValue)
            func height(_ n: Int) -> CGFloat { n == 0 ? 0 : max(NDWaveform.minVisible(.hero), CGFloat(n) / CGFloat(c.expectedScale) * up) }
            let saves = wave.saves[c.hover], lines = wave.reads[c.hover], calls = wave.agentReads?[c.hover] ?? 0
            XCTAssertEqual(NDWaveform.savedHeight(wave, saves: saves, size: .hero), height(saves), accuracy: 0.001, c.rawValue)
            XCTAssertEqual(NDWaveform.readHeight(wave, reads: lines, size: .hero), height(lines), accuracy: 0.001, c.rawValue)
            XCTAssertEqual(NDWaveform.columnTop(wave, index: c.hover, canvas: canvas, nowTick: true, size: .hero),
                           charts.savesFoot - max(height(saves), height(lines), height(calls)), accuracy: 0.001,
                           "\(c.rawValue): the readout sits on the column's tallest mark")
            XCTAssertEqual(axis - NDActivitySection.agentReadY(count: calls, peak: NDWaveform.sharedScale(wave), canvas: canvas),
                           height(calls), accuracy: 0.001, "\(c.rawValue): reads by agents on the same scale")
            if c == .owner344Hour || c == .owner344Day {
                XCTAssertGreaterThan(height(344), height(34), "\(c.rawValue): 344 stands taller than 34")
            }
            for (name, appearance) in NDRenderHarness.appearances {
                for (mode, hover) in [("rest", nil), ("hover", c.hover)] as [(String, Int?)] {
                    let rep = try NDRenderHarness.host(
                        NDActivitySection(store: store, hover: hover).padding(NDGrid.pageSide)
                            .frame(width: NDGrid.windowWidth, height: 250, alignment: .topLeading).background(ND.bg),
                        size: NSSize(width: NDGrid.windowWidth, height: 250), appearance: appearance)
                    XCTAssertNotNil(rep.cgImage)
                    if let output {
                        let directory = URL(fileURLWithPath: output)
                        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                        try NDRenderHarness.write(rep, name: "\(c.rawValue)-\(mode)-\(name)", in: directory)
                    }
                }
            }
        }
    }
}
