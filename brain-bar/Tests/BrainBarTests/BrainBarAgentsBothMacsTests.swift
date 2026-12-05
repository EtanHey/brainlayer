import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w356: the agents panel shows each Mac T3 Code knows (Etan, 30 Nov: "cant it just read it through t3 code? then show
/// both macs easily?"). The column's icons light for agents on any Mac; the panel names each Mac, this Mac first, with its
/// four harnesses and their running counts, or "not reachable"; without T3 it keeps this Mac's own counts plus one quiet
/// line about the other Mac. Every state fits the room under Save queue with no scroll.
@MainActor
final class BrainBarAgentsBothMacsTests: XCTestCase {
    private typealias L = NDPipelineLayout
    private typealias Say = BrainBarMenuPresenter.SurfaceSay

    // MARK: fixtures

    static let takenAt = Date(timeIntervalSinceReferenceDate: 0)

    static func mac(_ name: String, thisMac: Bool, _ running: [AgentFamily: Int]?) -> MacAgents {
        let full = running.map { r in Dictionary(uniqueKeysWithValues: AgentFamily.allCases.map { ($0, r[$0] ?? 0) }) }
        return MacAgents(id: thisMac ? "local" : "env-\(name)", name: name, isThisMac: thisMac, running: full)
    }

    /// The popover's render fixtures, keyed by capture name.
    static let states: [(String, T3AgentSnapshot?)] = [
        ("one-mac-busy", T3AgentSnapshot(macs: [mac("MacBook Pro", thisMac: true, [.claude: 2]),
                                                mac("Local\u{2019}s MacBook Pro", thisMac: false, [:])], source: .t3, takenAt: takenAt)),
        ("both-busy", T3AgentSnapshot(macs: [mac("MacBook Pro", thisMac: true, [.claude: 2, .cursor: 1]),
                                             mac("Local\u{2019}s MacBook Pro", thisMac: false, [.codex: 5, .claude: 1, .gemini: 1])],
                                      source: .t3, takenAt: takenAt)),
        ("both-two-digit", T3AgentSnapshot(macs: [
            mac("Etan’s MacBook Pro", thisMac: true, [.claude: 24, .codex: 18, .cursor: 32, .gemini: 16]),
            mac("Office MacBook Pro", thisMac: false, [.claude: 12, .codex: 26, .cursor: 14, .gemini: 28]),
        ], source: .t3, takenAt: takenAt)),
        ("other-unreachable", T3AgentSnapshot(macs: [mac("MacBook Pro", thisMac: true, [.claude: 2, .codex: 1]),
                                                     mac("Local\u{2019}s MacBook Pro", thisMac: false, nil)], source: .t3, takenAt: takenAt)),
        ("processes-only", T3AgentSnapshot(macs: [], source: .processesOnly(reason: "T3 Code is not running"), takenAt: takenAt)),
    ]

    static func inputs(_ snapshot: T3AgentSnapshot?) -> NDInputs {
        var i = BrainBarDesignFixture.inputs(.calm)
        i.t3Agents = snapshot
        return i
    }

    static func store(_ snapshot: T3AgentSnapshot?) -> NDStore {
        NDStore(fixture: inputs(snapshot), page: .overview)
    }

    private func model(_ snapshot: T3AgentSnapshot?) -> NDStationPopover.Model {
        let store = Self.store(snapshot)
        return NDStationPopover.model(.agents, item: store.r1.stationItems[.agents], store.inputs, store.model, store.r1.pipeline)
    }

    private func snapshot(_ name: String) throws -> T3AgentSnapshot? {
        try XCTUnwrap(Self.states.first { $0.0 == name }).1
    }

    // MARK: the column's sums (agentsRunning stays this Mac's; the column reads columnRunning)

    func testTheColumnCountsAgentsOnEveryMac() throws {
        let state = NDPipelineState.make(Self.inputs(try snapshot("both-busy")))
        XCTAssertEqual(state.columnRunning, [.claude: 3, .codex: 5, .cursor: 1, .gemini: 1])
        XCTAssertEqual(NDPipelineChart.agentTone(.codex, state: state), .harness, "a busy M1 lights Codex on the M4's chart")
        XCTAssertEqual(NDPipelineChart.agentCount(.codex, state: state), 5)
        XCTAssertEqual(NDPipelineChart.providerLabel(.codex, state: state), "Codex, 5 agents running")
    }

    func testTheSumReplacesTheProcessCountsRatherThanAddingToThem() {
        // The calm fixture's processes say Claude 5, Codex 3; T3's this-Mac count already holds this Mac.
        let snapshot = T3AgentSnapshot(macs: [Self.mac("MacBook Pro", thisMac: true, [.claude: 1])], source: .t3, takenAt: Self.takenAt)
        let state = NDPipelineState.make(Self.inputs(snapshot))
        XCTAssertEqual(state.columnRunning, [.claude: 1, .codex: 0, .cursor: 0, .gemini: 0])
        XCTAssertEqual(state.agentsRunning[.claude], 5, "agentsRunning stays this Mac's own count (w355)")
    }

    func testAnUnreachableMacAddsNothingAndNoReachableMacKeepsTheProcessCounts() throws {
        let partial = NDPipelineState.make(Self.inputs(try snapshot("other-unreachable")))
        XCTAssertEqual(partial.columnRunning, [.claude: 2, .codex: 1, .cursor: 0, .gemini: 0])

        let processes = NDPipelineState.make(Self.inputs(nil)).agentsRunning
        let none = T3AgentSnapshot(macs: [Self.mac("MacBook Pro", thisMac: true, nil)], source: .t3, takenAt: Self.takenAt)
        XCTAssertEqual(NDPipelineState.make(Self.inputs(none)).columnRunning, processes, "nothing counted is not zero")
        XCTAssertEqual(NDPipelineState.make(Self.inputs(try snapshot("processes-only"))).columnRunning, processes)
        XCTAssertEqual(NDPipelineState.make(Self.inputs(nil)).columnRunning, processes)
        XCTAssertEqual(processes[.claude], 5, "the calm fixture's own processes")
    }

    func testThisMacComesFirstWhateverOrderArrives() {
        let snapshot = T3AgentSnapshot(macs: [Self.mac("Local\u{2019}s MacBook Pro", thisMac: false, [:]), Self.mac("MacBook Pro", thisMac: true, [:])],
                                       source: .t3, takenAt: Self.takenAt)
        XCTAssertEqual(model(snapshot).macs.map(\.name), ["MacBook Pro", "Local\u{2019}s MacBook Pro"])
    }

    // MARK: the panel's words

    func testTheT3PanelNamesEachMacWithItsFourHarnesses() throws {
        let m = model(try snapshot("both-busy"))
        XCTAssertEqual(m.title, "Your agents")
        XCTAssertEqual(m.lines, [], "the Macs say it all")
        XCTAssertEqual(m.rows, [], "no single-Mac rows beside the Macs")
        XCTAssertEqual(m.macs.map(\.name), ["MacBook Pro", "Local\u{2019}s MacBook Pro"])
        XCTAssertEqual(m.macs.map(\.isThisMac), [true, false])
        XCTAssertEqual(m.macs[1].counts?.map(\.label), ["Claude", "Codex", "Grok Build", "Antigravity"])
        XCTAssertEqual(m.macs[1].counts?.map(\.running), [1, 5, 0, 1])
    }

    func testAnUnreachableMacIsOneQuietLineNotFourUnknowns() throws {
        let m = model(try snapshot("other-unreachable"))
        XCTAssertNotNil(m.macs[0].counts)
        XCTAssertNil(m.macs[1].counts, "drawn as one \"not reachable\" line")
        XCTAssertEqual(m.macs[1].spoken, "Local\u{2019}s MacBook Pro: not reachable.")
    }

    func testProcessesOnlyKeepsTodaysRowsAndSaysTheOtherMacNeedsT3() throws {
        let m = model(try snapshot("processes-only"))
        XCTAssertEqual(m.macs, [])
        XCTAssertEqual(m.lines, [Say.agentsPanelThisMacLine, Say.agentsOtherMacNeedsT3])
        XCTAssertEqual(m.rows.map(\.label), ["Claude", "Codex", "Grok Build", "Antigravity"])
        XCTAssertEqual(m.rows.map(\.value), ["5 running", "3 running", "none running", "none running"])
    }

    func testWithNoT3SourceThePanelIsUnchanged() {
        let m = model(nil)
        XCTAssertEqual(m.macs, [])
        XCTAssertEqual(m.lines, [Say.agentsPanelLine])
        XCTAssertEqual(m.rows.map(\.value), ["5 running", "3 running", "none running", "none running"])
    }

    func testVoiceOverReadsOneSentencePerMac() {
        XCTAssertEqual(Say.agentsRunning(mac: "MacBook Pro", isThisMac: true, [.claude: 2, .codex: 0, .cursor: 0, .gemini: 0]),
                       "MacBook Pro, this Mac: Claude 2 running, Codex none running, Grok Build none running, Antigravity none running.")
        XCTAssertEqual(Say.agentsRunning(mac: "Local\u{2019}s MacBook Pro", isThisMac: false, [.codex: 5]),
                       "Local\u{2019}s MacBook Pro: Claude none running, Codex 5 running, Grok Build none running, Antigravity none running.")
        XCTAssertEqual(Say.agentsRunning(mac: "MacBook Pro", isThisMac: true, nil), "MacBook Pro, this Mac: not reachable.")
    }

    func testGrokBuildIsNamedInBothPopoverModesAndVoiceOver() throws {
        let t3 = model(try snapshot("both-busy"))
        XCTAssertEqual(t3.macs.first?.counts?[2].label, "Grok Build")
        XCTAssertTrue(t3.macs.first?.spoken.contains("Grok Build 1 running") == true)
        XCTAssertEqual(model(try snapshot("processes-only")).rows[2].label, "Grok Build")
        let pipeline = Self.store(try snapshot("both-busy")).r1.pipeline
        XCTAssertEqual(NDPipelineChart.providerLabel(.cursor, state: pipeline), "Grok Build, 1 agent running")
        XCTAssertEqual(AgentFamily.cursor.rawValue, "cursor")
    }

    func testEachPopoverProviderDrawsItsPipelineLogo() throws {
        let t3 = model(try snapshot("both-busy"))
        let local = model(try snapshot("processes-only"))
        for (index, (family, _)) in L.agentRows.enumerated() {
            // Hide the provider text so only the artwork can match the strip silhouette.
            var perMac = t3
            var mac = try XCTUnwrap(t3.macs.first)
            var count = try XCTUnwrap(mac.counts?[index])
            count.label = ""
            mac.counts = [count]
            perMac.macs = [mac]

            var processes = local
            var row = local.rows[index]
            row.label = ""
            processes.rows = [row]

            for (name, original) in [("linked Mac", perMac), ("local processes", processes)] {
                var panel = original
                panel.lines = []
                panel.title = ""
                let view = NDStationPanelBody(model: panel)
                    .frame(width: 300, height: 100, alignment: .topLeading)
                    .background(Color.white)
                    .environment(\.colorScheme, .light)
                let rep = try NDRenderHarness.host(view, size: NSSize(width: 300, height: 100), appearance: .aqua)
                XCTAssertTrue(Self.containsLogo(family, in: rep), "\(name): missing \(family) pipeline logo")
            }
        }
    }

    private static func containsLogo(_ family: AgentFamily, in rep: NSBitmapImageRep) -> Bool {
        // Compare the actual 2x ink pattern at the panel's leading inset to the strip's vector path.
        let icon = NDProvider.icon(family)
        let pixels = 24
        let shape = NDSVGPath.path(icon.path, viewBox: icon.viewBox, in: CGRect(x: 0, y: 0, width: pixels, height: pixels))
        let mask = (0..<pixels).flatMap { y in
            (0..<pixels).map { x in shape.contains(CGPoint(x: Double(x) + 0.5, y: Double(y) + 0.5), eoFill: icon.evenOdd) }
        }
        for x in 27...29 {
            let ink = (0..<rep.pixelsHigh).flatMap { y in
                (0..<pixels).map { dx in
                    guard let color = rep.colorAt(x: x + dx, y: y)?.usingColorSpace(.sRGB) else { return false }
                    return color.alphaComponent > 0.9 && color.redComponent < 0.65
                }
            }
            for y in 0...(rep.pixelsHigh - pixels) {
                let candidate = ink[(y * pixels)..<((y + pixels) * pixels)]
                let pairs = zip(mask, candidate)
                let common = pairs.count { $0.0 && $0.1 }
                let combined = pairs.count { $0.0 || $0.1 }
                if Double(common) > Double(combined) * 0.8 { return true }
            }
        }
        return false
    }

    func testAMacWithNoNameStillReadsAsAMac() {
        let snapshot = T3AgentSnapshot(macs: [Self.mac(" ", thisMac: true, [:]), Self.mac("", thisMac: false, nil)], source: .t3, takenAt: Self.takenAt)
        XCTAssertEqual(model(snapshot).macs.map(\.name), ["This Mac", "Other Mac"])
    }

    // MARK: the room under Save queue

    func testTwoDigitMacGridStaysWithinTheWindowInset() throws {
        let store = Self.store(try snapshot("both-two-digit"))
        let chart = NDPipelineChart(state: store.r1.pipeline, memories: store.model.memories, items: store.r1.stationItems,
                                    backupProgress: store.inputs.backupProgress)
        let content = AnyView(NDStationPopover(store: store, station: .agents))
        let panel = chart.panel(.agents, content: content)
        XCTAssertGreaterThanOrEqual(panel.outer.minX, L.windowInside.minX)
    }

    func testBothMacsHaveRoomForTwoDigitCountsAndFullProviderNames() throws {
        let snapshot = try snapshot("both-two-digit")
        let store = Self.store(snapshot)
        let chart = NDPipelineChart(state: store.r1.pipeline, memories: store.model.memories, items: store.r1.stationItems,
                                    backupProgress: store.inputs.backupProgress)
        let content = AnyView(NDStationPopover(store: store, station: .agents))
        let panel = chart.panel(.agents, content: content)
        let gap = NDStationPanelBody.macColumnGap
        XCTAssertGreaterThanOrEqual(gap, 12)
        let column = (panel.body.width - 28 - gap) / 2
        for mac in model(snapshot).macs {
            let counts = try XCTUnwrap(mac.counts)
            XCTAssertEqual(counts.count, 4)
            for count in counts {
                XCTAssertTrue((10...99).contains(count.running))
                let label = L.textWidth(count.label, size: NDType.panelBodySize)
                let value = L.textWidth(String(count.running), size: NDType.panelBodySize, weight: .semibold)
                // The logo slot, its label gap, and the space before the count all consume column width.
                XCTAssertGreaterThanOrEqual(column, 12 + 4 + label + 6 + value, "\(mac.name): \(count.label)")
            }
        }
    }

    func testEveryStateFitsItsPanelWithNoScroll() throws {
        for (name, snapshot) in Self.states + [("no-t3-source", nil)] {
            let store = Self.store(snapshot)
            let chart = NDPipelineChart(state: store.r1.pipeline, memories: store.model.memories, items: store.r1.stationItems,
                                        backupProgress: store.inputs.backupProgress)
            let state = NDPipelineChart.drawingState(store.r1.pipeline, progress: store.inputs.backupProgress)
            let content = AnyView(NDStationPopover(store: store, station: .agents))
            let panel = chart.panel(.agents, content: content)
            let context = "\(name) edge=\(panel.edge) body=\(panel.body)"
            XCTAssertGreaterThanOrEqual(panel.outer.minX, L.windowInside.minX, context)
            XCTAssertFalse(panel.scrolls, "\(context): no new scroll")
            let measured = NDStationPopover.measure(content, width: panel.body.width).height
            XCTAssertGreaterThanOrEqual(panel.body.height + 0.01, measured, "\(context): holds all of its content")
            for other in NDStation.allCases where other != .agents {
                XCTAssertFalse(panel.body.intersects(L.circle(other)), "\(context): covers \(other)")
                if other == .queue, panel.clearanceException == .agentsGridOverQueueWords {
                    XCTAssertEqual(state.agentsSource, .t3, context)
                    continue
                }
                for rect in L.labelRects(other, state) {
                    XCTAssertFalse(panel.outer.intersects(rect), "\(context): covers \(other)'s words \(rect)")
                }
            }
        }
    }

    /// `AGENTS_PANEL_PROOF=<absolute dir>`: the hover renders for the PR, light and dark.
    func testRenderRequestedProof() throws {
        guard let path = ProcessInfo.processInfo.environment["AGENTS_PANEL_PROOF"] else { return }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        for (suffix, appearance) in NDRenderHarness.appearances {
            for (name, snapshot) in Self.states + [("no-t3-source", nil)] {
                _ = try NDRenderHarness.hover(Self.store(snapshot), station: .agents, name: "agents-\(name)-\(suffix)",
                                              appearance: appearance, in: directory)
            }
        }
    }
}
