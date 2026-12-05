import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w307: running agents per harness in the Pipeline's agents column. A harness with N > 0 running agents is drawn in its
/// colour with N beside its icon; at 0 (or unmeasured) it stays neutral with no number. The hover panel lists every
/// harness with its count, VoiceOver reads "<harness>, N agents running", and a count never reaches a connector.
@MainActor final class BrainBarAgentsPerHarnessTests: XCTestCase {
    typealias Say = BrainBarMenuPresenter.SurfaceSay
    typealias L = NDPipelineLayout
    typealias Fixture = BrainBarDesignFixture

    private func inputs(_ running: [AgentFamily: Int?], fixture: Fixture.Name = .calm) -> NDInputs {
        BrainBarAgentsPerHarnessRenderTests.inputs(fixture, running)
    }

    private let mixed: [AgentFamily: Int?] = [.claude: 7, .codex: 2, .cursor: 0, .gemini: 1]
    private let zero: [AgentFamily: Int?] = [.claude: 0, .codex: 0, .cursor: 0, .gemini: 0]
    private let unmeasured: [AgentFamily: Int?] = [.claude: nil, .codex: nil, .cursor: nil, .gemini: nil]

    func testTheChartCarriesTheMonitorsCounts() {
        let state = NDPipelineState.make(inputs(mixed))
        XCTAssertEqual(state.agentsRunning, [.claude: 7, .codex: 2, .cursor: 0, .gemini: 1])
        XCTAssertEqual(NDPipelineState.make(inputs(unmeasured)).agentsRunning, [:], "unknown liveness is not zero")
        // The count is BrainBar's own measurement, not the verdict's: a stale verdict keeps it.
        let stale = NDPipelineState.make(inputs(mixed, fixture: .notConfirmed))
        XCTAssertTrue(stale.allUnconfirmed)
        XCTAssertEqual(stale.agentsRunning[.claude], 7)
    }

    func testCountsAppearOnlyForRunningHarnesses() {
        let state = NDPipelineState.make(inputs(mixed))
        XCTAssertEqual(AgentFamily.allCases.map { NDPipelineChart.agentCount($0, state: state) }, [7, 2, nil, 1])
        for sessions in [zero, unmeasured] {
            let quiet = NDPipelineState.make(inputs(sessions))
            XCTAssertTrue(AgentFamily.allCases.allSatisfy { NDPipelineChart.agentCount($0, state: quiet) == nil })
        }
    }

    func testIconIsInItsHarnessColourOnlyWhileAgentsRun() {
        let state = NDPipelineState.make(inputs(mixed))
        XCTAssertEqual(AgentFamily.allCases.map { NDPipelineChart.agentTone($0, state: state) }, [.harness, .harness, .neutral, .harness])
        for sessions in [zero, unmeasured] {
            let quiet = NDPipelineState.make(inputs(sessions))
            XCTAssertTrue(AgentFamily.allCases.allSatisfy { NDPipelineChart.agentTone($0, state: quiet) == .neutral })
        }
        // A fault keeps its own treatment; the count stays beside it.
        let faulted = NDPipelineState.make(inputs([.claude: 4, .codex: 23, .cursor: 0, .gemini: 0], fixture: .agentNotRead))
        XCTAssertFalse(faulted.agentFaults.isEmpty, "the agent-not-read fixture names a provider")
        for (family, sev) in faulted.agentFaults {
            XCTAssertEqual(NDPipelineChart.agentTone(family, state: faulted), .fault(sev))
        }
        XCTAssertEqual(NDPipelineChart.agentCount(.codex, state: faulted), 23)
    }

    func testVoiceOverReadsEachHarnessWithItsCount() {
        let state = NDPipelineState.make(inputs(mixed))
        XCTAssertEqual(AgentFamily.allCases.map { NDPipelineChart.providerLabel($0, state: state) },
                       ["Claude, 7 agents running", "Codex, 2 agents running", "Grok Build, no agents running", "Antigravity, 1 agent running"])
        let unknown = NDPipelineState.make(inputs(unmeasured))
        XCTAssertEqual(NDPipelineChart.providerLabel(.codex, state: unknown), "Codex, running agents not known")
    }

    func testTheHoverPanelListsEveryHarnessWithItsCount() {
        let i = inputs(mixed)
        let rows = NDStationPopover.rows(.agents, i, NDModel.make(i))
        XCTAssertEqual(rows.map(\.label), ["Claude", "Codex", "Grok Build", "Antigravity"])
        XCTAssertEqual(rows.map(\.value), ["7 running", "2 running", "none running", "1 running"])
        // #1899 R1 (N1): idle and unknown rows are quiet (t2 regular); running ones keep the value style.
        XCTAssertEqual(rows.map(\.quiet), [false, false, true, false])
        let u = inputs(unmeasured)
        XCTAssertEqual(NDStationPopover.rows(.agents, u, NDModel.make(u)).map(\.value), Array(repeating: "not known", count: 4))
        XCTAssertTrue(NDStationPopover.rows(.agents, u, NDModel.make(u)).allSatisfy(\.quiet))
        // The calm panel carries them; a fault panel stays the fault's (title, who is still read, Copy report), which has
        // no room for four more rows under the column. The counts stay on the icons there.
        let calm = NDStore(fixture: inputs(mixed), page: .overview)
        let explain = NDStationPopover.model(.agents, item: calm.r1.stationItems[.agents], calm.inputs, calm.model, calm.r1.pipeline)
        XCTAssertEqual(explain.rows.map(\.value), ["7 running", "2 running", "none running", "1 running"])
        let store = NDStore(fixture: inputs(mixed, fixture: .agentNotRead), page: .overview)
        let fault = NDStationPopover.model(.agents, item: store.r1.stationItems[.agents], store.inputs, store.model, store.r1.pipeline)
        XCTAssertNotNil(fault.action, "the fault panel")
        XCTAssertEqual(fault.rows, [])
    }

    /// The connectors' strokes (at their widest, 2.5 pt) and their arrowheads, as rectangles.
    private func connectorRects() -> [(String, CGRect)] {
        var out: [(String, CGRect)] = []
        for c in L.connections {
            let pts = c.line.points
            for (a, b) in zip(pts, pts.dropFirst()) {
                out.append(("\(c.pipe)", CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y))
                    .insetBy(dx: -1.25, dy: -1.25)))
            }
            if let first = pts.first, let last = pts.last {
                out.append(("\(c.pipe) end", CGRect(x: last.x - 6, y: last.y - 6, width: 12, height: 12)))
                if c.bothWays { out.append(("\(c.pipe) start", CGRect(x: first.x - 6, y: first.y - 6, width: 12, height: 12))) }
            }
        }
        return out
    }

    /// What a count puts on the chart: its ink, and its plate where it has one.
    private func footprint(_ family: AgentFamily, _ count: Int, _ faulted: Bool) -> CGRect {
        L.countPlate(family, count: count, faulted: faulted) ?? L.countInk(family, count: count, faulted: faulted)
    }

    func testACountNeverReachesAConnectorAnIconOrAnotherCount() {
        let lines = connectorRects()
        XCTAssertFalse(lines.isEmpty)
        for count in [7, 42, 88, 999] {
            for faulted in [false, true] {
                // w417: each icon is drawn where its group centres it.
                let icons = L.agentRows.map { family, _ -> CGRect in
                    let c = L.iconCentre(family, count: count, faulted: faulted)
                    return CGRect(x: c.x - L.iconSize / 2, y: c.y - L.iconSize / 2, width: L.iconSize, height: L.iconSize)
                }
                let marks = L.agentRows.map { footprint($0.0, count, faulted) }
                for (index, (family, _)) in L.agentRows.enumerated() {
                    let mark = marks[index]
                    let label = "\(family) \(count) faulted \(faulted)"
                    for (name, line) in lines { XCTAssertFalse(mark.intersects(line), "\(label) reaches \(name)") }
                    for icon in icons { XCTAssertFalse(mark.intersects(icon), "\(label) covers an icon") }
                    for (j, other) in marks.enumerated() where j != index {
                        XCTAssertFalse(mark.intersects(other), "\(label) touches another count")
                    }
                    XCTAssertGreaterThanOrEqual(mark.minX, 0)
                    XCTAssertLessThan(mark.maxX, L.point(.read).x - L.lineEnd, "\(label) stays left of Read")
                    if faulted {
                        // The ring (r 12, 1.5 pt) and the badge (r 7.2 at +8.5, -8.5) keep 1.5 pt to the figures.
                        let c = L.iconCentre(family, count: count, faulted: true)
                        let ink = L.countInk(family, count: count, faulted: true)
                        XCTAssertGreaterThanOrEqual(ink.minX, c.x + 12.75 + 1.5, "\(label) clears the ring")
                        let badge = CGPoint(x: c.x + 8.5, y: c.y - 8.5)
                        let nearest = CGPoint(x: max(ink.minX, min(badge.x, ink.maxX)), y: max(ink.minY, min(badge.y, ink.maxY)))
                        XCTAssertGreaterThanOrEqual(hypot(nearest.x - badge.x, nearest.y - badge.y), 7.2 + 1.5, "\(label) clears the badge")
                    }
                }
            }
        }
        // The counts are the only new thing: the column and every connector are where they were.
        XCTAssertEqual(L.agentsFrame, CGRect(x: 16, y: 18, width: 44, height: 108))
        XCTAssertEqual(L.agentRows.map(\.1), [36, 60, 84, 108])
    }

    /// #1899 R1 (B3): counts sit inside the column's border (its inner edge at x 59.5) with no plate. w417: centred with
    /// its icon, a 3-digit count fits too; only a faulted ring beside 3 digits still breaks the border on a plate.
    func testCountsStayInsideTheColumnAndOnlyAFaultedWideGroupBreaksItsBorder() {
        let inner = L.agentsFrame.maxX - 0.5
        for family in AgentFamily.allCases {
            for count in [1, 7, 10, 12, 23, 47, 88, 99, 100, 128, 999] {
                let ink = L.countInk(family, count: count, faulted: false)
                XCTAssertLessThanOrEqual(ink.maxX, inner - 0.5, "\(family) \(count) ends inside the border")
                let c = L.iconCentre(family, count: count, faulted: false)
                XCTAssertGreaterThanOrEqual(ink.minX, c.x + L.iconSize / 2 + 1.5, "\(family) \(count) clears the icon")
                XCTAssertNil(L.countPlate(family, count: count, faulted: false), "\(family) \(count) needs no plate")
            }
            for count in [100, 128, 999] {
                XCTAssertNotNil(L.countPlate(family, count: count, faulted: true), "\(family) \(count) faulted breaks the border")
            }
        }
        XCTAssertEqual(L.countFontSize, 9)
    }

    func testACountUsesTheChartsFigureStyle() {
        XCTAssertEqual(L.countText(1234), "1234")
        // Monospaced figures: every 3-digit count's box is as wide as every other.
        XCTAssertEqual(L.countRect(.claude, count: 111, faulted: false).width, L.countRect(.claude, count: 888, faulted: false).width)
        XCTAssertLessThan(L.countRect(.claude, count: 7, faulted: false).width, L.countRect(.claude, count: 77, faulted: false).width)
        XCTAssertEqual(L.countFont.pointSize, 9)
    }

    /// A dynamic colour resolved to sRGB in an appearance.
    private func srgb(_ color: NSColor, _ appearance: NSAppearance.Name) throws -> NSColor {
        let look = try XCTUnwrap(NSAppearance(named: appearance))
        var out: NSColor?
        look.performAsCurrentDrawingAppearance { out = color.usingColorSpace(.sRGB) }
        return try XCTUnwrap(out, "\(color) has no sRGB form in \(appearance.rawValue)")
    }

    /// WCAG relative luminance of a dynamic colour in an appearance.
    private func luminance(_ color: NSColor, _ appearance: NSAppearance.Name) throws -> CGFloat {
        let c = try srgb(color, appearance)
        func lin(_ v: CGFloat) -> CGFloat { v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
        return 0.2126 * lin(c.redComponent) + 0.7152 * lin(c.greenComponent) + 0.0722 * lin(c.blueComponent)
    }

    private func contrast(_ a: NSColor, _ b: NSColor, _ appearance: NSAppearance.Name) throws -> CGFloat {
        let x = try luminance(a, appearance), y = try luminance(b, appearance)
        return (max(x, y) + 0.05) / (min(x, y) + 0.05)
    }

    /// The owner's call (29 Nov): Codex is blue, not OpenAI green. Its hue sits in the blue band in both appearances,
    /// at least 10° from the focus/accent blue, so a running Codex count never reads as a control.
    func testCodexIsBlue() throws {
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let hue = try srgb(NDColor.harness(.codex), appearance).hueComponent * 360
            XCTAssertTrue((225...255).contains(hue), "Codex hue \(hue)° in \(appearance.rawValue) is not blue")
        }
    }

    func testHarnessColoursHoldTheirContrast() throws {
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            var seen: Set<String> = []
            for family in AgentFamily.allCases {
                let color = NDColor.harness(family)
                // The number's bar, 4.5 : 1, which also covers the icon's 3 : 1.
                XCTAssertGreaterThanOrEqual(try contrast(color, NDColor.card, appearance), 4.5, "\(family) on the card, \(appearance.rawValue)")
                // Distinct from each other and from the fault and notice colours they sit beside.
                let c = try srgb(color, appearance)
                seen.insert(String(format: "%.2f %.2f %.2f", c.redComponent, c.greenComponent, c.blueComponent))
                // w395: a grey has no hue (AppKit reports 0°, which is red's), so it cannot be read as a hue.
                guard c.saturationComponent > 0.08 else { continue }
                for other in [NDColor.red, NDColor.orange, NDColor.focus] {
                    let b = try srgb(other, appearance)
                    let hueGap = abs(c.hueComponent - b.hueComponent)
                    XCTAssertGreaterThanOrEqual(min(hueGap, 1 - hueGap), 10.0 / 360, "\(family) is not read as \(other)")
                }
            }
            XCTAssertEqual(seen.count, AgentFamily.allCases.count, "four distinct colours in \(appearance.rawValue)")
        }
    }
}

/// w307: the agents panel with its four count rows opens whole under the column (no scrolling), in every fixture.
@MainActor final class BrainBarAgentsPanelFitTests: XCTestCase {
    func testTheAgentsPanelFitsWithItsRows() {
        for name in BrainBarDesignFixture.Name.allCases {
            let store = NDStore(fixture: BrainBarDesignFixture.inputs(name), page: .overview)
            let chart = NDPipelineChart(state: store.r1.pipeline, memories: nil, items: store.r1.stationItems, interactive: false)
            let panel = chart.panel(.agents, content: AnyView(NDStationPopover(store: store, station: .agents)))
            XCTAssertFalse(panel.scrolls, "\(name.rawValue): the agents panel is cut short")
        }
    }
}

/// The owner's call (29 Nov): a running Antigravity shows its real logo colours, Google's yellow, red, green and blue
/// across the arch, not one flat tint. Idle, unmeasured and faulted icons keep their single colour.
@MainActor final class BrainBarAntigravityRealColoursTests: XCTestCase {
    /// Pixels inside the Antigravity icon, bucketed by hue family.
    private func hueFamilies(running: Int?, appearance: NSAppearance.Name) throws -> Set<String> {
        let inputs = BrainBarAgentsPerHarnessRenderTests.inputs(.calm, [.claude: 0, .codex: 0, .cursor: 0, .gemini: running])
        let store = NDStore(fixture: inputs, page: .overview)
        let chart = NDPipelineChart(state: store.r1.pipeline, memories: nil, items: store.r1.stationItems, interactive: false)
        let rep = try NDRenderHarness.host(chart, size: NDPipelineLayout.size, appearance: appearance)
        let scale = CGFloat(rep.pixelsWide) / NDPipelineLayout.size.width
        let c = NDPipelineChart.drawnIconCentre(.gemini, state: store.r1.pipeline), half = NDPipelineLayout.iconSize / 2
        var families: Set<String> = []
        var y = c.y - half
        while y < c.y + half {
            var x = c.x - half
            while x < c.x + half {
                if let color = rep.colorAt(x: Int(x * scale), y: Int(y * scale))?.usingColorSpace(.sRGB),
                   color.saturationComponent > 0.45, color.brightnessComponent > 0.45 {
                    let h = color.hueComponent * 360
                    switch h {
                    case 30..<70: families.insert("yellow")
                    case 90..<170: families.insert("green")
                    case 200..<250: families.insert("blue")
                    case 340..., ..<20: families.insert("red")
                    default: break
                    }
                }
                x += 0.5
            }
            y += 0.5
        }
        return families
    }

    func testARunningAntigravityShowsItsRealColours() throws {
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let seen = try hueFamilies(running: 1, appearance: appearance)
            XCTAssertEqual(seen, ["yellow", "red", "green", "blue"], "Antigravity's arch in \(appearance.rawValue)")
        }
    }

    func testAnIdleAntigravityStaysOneNeutralColour() throws {
        XCTAssertTrue(try hueFamilies(running: 0, appearance: .darkAqua).isEmpty, "idle stays neutral grey")
    }
}
