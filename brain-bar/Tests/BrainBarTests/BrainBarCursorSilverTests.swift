import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w395, the owner's call (1 Dec): Cursor's mark is grey-white or black-and-white, so a running Cursor is silver, not
/// an invented pink. Running and idle differ by brightness and the count, never by hue.
@MainActor final class BrainBarCursorSilverTests: XCTestCase {
    private func srgb(_ color: NSColor, _ appearance: NSAppearance.Name) throws -> NSColor {
        let look = try XCTUnwrap(NSAppearance(named: appearance))
        var out: NSColor?
        look.performAsCurrentDrawingAppearance { out = color.usingColorSpace(.sRGB) }
        return try XCTUnwrap(out, "\(color) has no sRGB form in \(appearance.rawValue)")
    }

    private func luminance(_ color: NSColor, _ appearance: NSAppearance.Name) throws -> CGFloat {
        let c = try srgb(color, appearance)
        func lin(_ v: CGFloat) -> CGFloat { v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
        return 0.2126 * lin(c.redComponent) + 0.7152 * lin(c.greenComponent) + 0.0722 * lin(c.blueComponent)
    }

    private func contrast(_ a: CGFloat, _ b: CGFloat) -> CGFloat { (max(a, b) + 0.05) / (min(a, b) + 0.05) }

    /// Fails on main (orchid: saturation 0.40 dark / 0.64 light, and only 1.05 : 1 from idle on dark).
    func testCursorIsSilverAndReadsBrighterThanIdleByLuminanceAlone() throws {
        let cursor = NDColor.harness(.cursor)
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            XCTAssertLessThanOrEqual(try srgb(cursor, appearance).saturationComponent, 0.08,
                                     "Cursor is achromatic in \(appearance.rawValue)")
            // Idle is drawn in the label colour (`agentIconColor` → `.neutral` → t2).
            let run = try luminance(cursor, appearance), idle = try luminance(NDColor.t2, appearance)
            if appearance == .darkAqua {
                XCTAssertGreaterThan(run, idle, "running Cursor is brighter than idle on dark")
            } else {
                XCTAssertLessThan(run, idle, "running Cursor is darker than idle on light")
            }
            XCTAssertGreaterThanOrEqual(contrast(run, idle), 1.8, "running vs idle, \(appearance.rawValue)")
        }
    }

    /// The numbers the PR quotes, printed by the test run.
    func testPrintTheCursorNumbers() throws {
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let run = try luminance(NDColor.harness(.cursor), appearance), idle = try luminance(NDColor.t2, appearance)
            let card = try luminance(NDColor.card, appearance)
            let c = try srgb(NDColor.harness(.cursor), appearance)
            print(String(format: "W395 %@ cursor sat %.3f running/idle %.2f running/card %.2f idle/card %.2f",
                         appearance.rawValue, c.saturationComponent, contrast(run, idle), contrast(run, card), contrast(idle, card)))
        }
    }

    /// Offscreen 2x renders of the agents column, Cursor running and idle, in both appearances. Only when
    /// `BRAINBAR_W395_RENDER=<absolute dir>` names where to write them.
    func testRenderTheAgentsColumnWithCursorRunningAndIdle() throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_W395_RENDER"], NSString(string: path).isAbsolutePath else {
            throw XCTSkip("set BRAINBAR_W395_RENDER=<absolute dir> to write the w395 renders")
        }
        let dir = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let crop = CGRect(x: 0, y: 6, width: 110, height: 132)
        for (suffix, appearance) in NDRenderHarness.appearances {
            for (name, cursor) in [("cursor-running", 3), ("cursor-idle", 0)] {
                let inputs = BrainBarAgentsPerHarnessRenderTests.inputs(.calm, [.claude: 7, .codex: 2, .cursor: cursor, .gemini: 0])
                let store = NDStore(fixture: inputs, page: .overview)
                let chart = NDPipelineChart(state: store.r1.pipeline, memories: nil, items: store.r1.stationItems, interactive: false)
                let rep = try NDRenderHarness.host(chart, size: NDPipelineLayout.size, appearance: appearance)
                let scale = CGFloat(rep.pixelsWide) / NDPipelineLayout.size.width
                let px = CGRect(x: crop.minX * scale, y: crop.minY * scale, width: crop.width * scale, height: crop.height * scale)
                guard let cg = rep.cgImage?.cropping(to: px) else { throw XCTSkip("crop failed") }
                let out = NSBitmapImageRep(cgImage: cg)
                out.size = crop.size
                try NDRenderHarness.write(out, name: "agents-\(name)-\(suffix)", in: dir)
                // The icon's ink as drawn: the pixel farthest from the card inside the Cursor icon.
                let c = NDPipelineChart.drawnIconCentre(.cursor, state: store.r1.pipeline), half = NDPipelineLayout.iconSize / 2
                let cardL = try luminance(NDColor.card, appearance)
                var best: (CGFloat, String) = (1, "")
                var y = c.y - half
                while y < c.y + half {
                    var x = c.x - half
                    while x < c.x + half {
                        if let p = rep.colorAt(x: Int(x * scale), y: Int(y * scale))?.usingColorSpace(.sRGB) {
                            let l = try luminance(p, appearance), k = contrast(l, cardL)
                            if k > best.0 {
                                best = (k, String(format: "#%02X%02X%02X", Int(p.redComponent * 255 + 0.5),
                                                  Int(p.greenComponent * 255 + 0.5), Int(p.blueComponent * 255 + 0.5)))
                            }
                        }
                        x += 0.5
                    }
                    y += 0.5
                }
                print(String(format: "W395 render %@ %@ icon ink %@ on card %.2f", name, suffix, best.1, best.0))
            }
        }
    }
}
