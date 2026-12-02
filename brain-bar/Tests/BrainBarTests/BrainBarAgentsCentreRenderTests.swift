import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w417, the owner's call (2 Dec): "make sure the numbers and the logos are centered as one when there are both? the dull
/// ones can stay centered as now." Measured from the rendered pixels of the agents column at 2×, so it reads the same on
/// main (red: the icon sits on the centre line and the count hangs off to its right) and on the fix (green).
@MainActor final class BrainBarAgentsCentreRenderTests: XCTestCase {
    typealias L = NDPipelineLayout

    /// Every family carries 7, 12 and 120 once, with one idle row in each scenario.
    static let scenarios: [[AgentFamily: Int]] = [
        [.claude: 7, .codex: 12, .cursor: 120, .gemini: 0],
        [.claude: 12, .codex: 120, .cursor: 0, .gemini: 7],
        [.claude: 120, .codex: 0, .cursor: 7, .gemini: 12],
        [.claude: 0, .codex: 7, .cursor: 12, .gemini: 120],
    ]
    static let idle: [AgentFamily: Int] = [.claude: 0, .codex: 0, .cursor: 0, .gemini: 0]

    static func render(_ running: [AgentFamily: Int], appearance: NSAppearance.Name,
                       fixture: BrainBarDesignFixture.Name = .calm) throws -> NSBitmapImageRep {
        let store = NDStore(fixture: BrainBarAgentsPerHarnessRenderTests.inputs(fixture, running.mapValues { Optional($0) }),
                            page: .overview)
        let chart = NDPipelineChart(state: store.r1.pipeline, memories: nil, items: store.r1.stationItems, interactive: false)
        return try NDRenderHarness.host(chart, size: L.size, appearance: appearance)
    }

    /// The row's horizontal ink inside the column's border, in points: the first and last pixel columns that differ
    /// from the card, the pixel edges included.
    static func inkSpan(_ rep: NSBitmapImageRep, row y: CGFloat) throws -> ClosedRange<CGFloat> {
        let scale = CGFloat(rep.pixelsWide) / L.size.width
        XCTAssertEqual(scale, 2, "a 2× render")
        let card = try XCTUnwrap(rep.colorAt(x: Int(L.agentsFrame.midX * scale), y: Int(48 * scale))?.usingColorSpace(.sRGB))
        let x0 = Int(((L.agentsFrame.minX + 0.75) * scale).rounded(.up)), x1 = Int(((L.agentsFrame.maxX - 0.75) * scale).rounded(.down))
        let y0 = Int(((y - 8) * scale).rounded(.down)), y1 = Int(((y + 8) * scale).rounded(.up))
        var lo = Int.max, hi = Int.min
        for py in y0..<y1 {
            for px in x0..<x1 {
                guard let p = rep.colorAt(x: px, y: py)?.usingColorSpace(.sRGB) else { continue }
                let d = max(abs(p.redComponent - card.redComponent), abs(p.greenComponent - card.greenComponent),
                            abs(p.blueComponent - card.blueComponent))
                if d > 0.2 { lo = min(lo, px); hi = max(hi, px) }
            }
        }
        XCTAssertLessThanOrEqual(lo, hi, "row \(y) draws something")
        return CGFloat(lo) / scale...CGFloat(hi + 1) / scale
    }

    static func row(_ family: AgentFamily) -> CGFloat { L.agentRows.first { $0.0 == family }?.1 ?? 0 }

    /// Fail-first: with a count, the icon + count group's ink is centred on the column's centre line within 0.5 pt,
    /// for 7, 12 and 120 on every harness, in both appearances. An idle row's icon does not move by a pixel.
    func testIconAndCountAreCentredAsOneGroupAndIdleIconsStayPut() throws {
        var worst: CGFloat = 0
        for (suffix, appearance) in NDRenderHarness.appearances {
            let rest = try Self.render(Self.idle, appearance: appearance)
            for scenario in Self.scenarios {
                let rep = try Self.render(scenario, appearance: appearance)
                for family in AgentFamily.allCases {
                    let span = try Self.inkSpan(rep, row: Self.row(family))
                    let running = scenario[family, default: 0]
                    if running > 0 {
                        let error = abs((span.lowerBound + span.upperBound) / 2 - L.agentsFrame.midX)
                        worst = max(worst, error)
                        XCTAssertLessThanOrEqual(error, 0.5, "\(family) \(running) \(suffix): ink \(span) is off the centre line by \(error) pt")
                    } else {
                        XCTAssertEqual(span, try Self.inkSpan(rest, row: Self.row(family)), "\(family) idle \(suffix) did not move")
                    }
                }
            }
        }
        print(String(format: "W417 group centre error max %.3f pt", worst))
    }

    /// Offscreen 2× renders of the agents column, both appearances. Only when `BRAINBAR_W417_RENDER=<absolute dir>` names
    /// where to write them; `BRAINBAR_W417_PREFIX` (before/after) prefixes the names.
    func testRenderTheAgentsColumn() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["BRAINBAR_W417_RENDER"], NSString(string: path).isAbsolutePath else {
            throw XCTSkip("set BRAINBAR_W417_RENDER=<absolute dir> to write the w417 renders")
        }
        let prefix = env["BRAINBAR_W417_PREFIX"] ?? "after"
        let dir = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cases: [(String, BrainBarDesignFixture.Name, [AgentFamily: Int])] = [
            ("running", .calm, [.claude: 7, .codex: 2, .cursor: 3, .gemini: 0]),
            ("wide", .calm, [.claude: 12, .codex: 120, .cursor: 0, .gemini: 0]),
            // The fixture faults Cursor: its ring and badge move with the icon.
            ("fault", .agentNotRead, [.claude: 4, .codex: 0, .cursor: 12, .gemini: 0]),
            ("idle", .calm, Self.idle),
        ]
        let crop = CGRect(x: 0, y: 6, width: 110, height: 132)
        for (suffix, appearance) in NDRenderHarness.appearances {
            for (name, fixture, running) in cases {
                let rep = try Self.render(running, appearance: appearance, fixture: fixture)
                let scale = CGFloat(rep.pixelsWide) / L.size.width
                let px = CGRect(x: crop.minX * scale, y: crop.minY * scale, width: crop.width * scale, height: crop.height * scale)
                guard let cg = rep.cgImage?.cropping(to: px) else { throw XCTSkip("crop failed") }
                let out = NSBitmapImageRep(cgImage: cg)
                out.size = crop.size
                try NDRenderHarness.write(out, name: "\(prefix)-agents-\(name)-\(suffix)", in: dir)
            }
        }
    }
}
