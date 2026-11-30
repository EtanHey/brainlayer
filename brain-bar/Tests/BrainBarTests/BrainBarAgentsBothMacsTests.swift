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

    /// The four states the PR's renders show, keyed by their render name.
    static let states: [(String, T3AgentSnapshot?)] = [
        ("one-mac-busy", T3AgentSnapshot(macs: [mac("MacBook Pro", thisMac: true, [.claude: 2]),
                                                mac("Local\u{2019}s MacBook Pro", thisMac: false, [:])], source: .t3, takenAt: takenAt)),
        ("both-busy", T3AgentSnapshot(macs: [mac("MacBook Pro", thisMac: true, [.claude: 2, .cursor: 1]),
                                             mac("Local\u{2019}s MacBook Pro", thisMac: false, [.codex: 5, .claude: 1, .gemini: 1])],
                                      source: .t3, takenAt: takenAt)),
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
        XCTAssertEqual(m.macs[1].counts?.map(\.label), ["Claude", "Codex", "Cursor", "Antigravity"])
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
        XCTAssertEqual(m.rows.map(\.label), ["Claude", "Codex", "Cursor", "Antigravity"])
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
                       "MacBook Pro, this Mac: Claude 2 running, Codex none running, Cursor none running, Antigravity none running.")
        XCTAssertEqual(Say.agentsRunning(mac: "Local\u{2019}s MacBook Pro", isThisMac: false, [.codex: 5]),
                       "Local\u{2019}s MacBook Pro: Claude none running, Codex 5 running, Cursor none running, Antigravity none running.")
        XCTAssertEqual(Say.agentsRunning(mac: "MacBook Pro", isThisMac: true, nil), "MacBook Pro, this Mac: not reachable.")
    }

    func testAMacWithNoNameStillReadsAsAMac() {
        let snapshot = T3AgentSnapshot(macs: [Self.mac(" ", thisMac: true, [:]), Self.mac("", thisMac: false, nil)], source: .t3, takenAt: Self.takenAt)
        XCTAssertEqual(model(snapshot).macs.map(\.name), ["This Mac", "Other Mac"])
    }

    // MARK: the room under Save queue

    func testEveryStateFitsItsPanelWithNoScroll() throws {
        for (name, snapshot) in Self.states + [("no-t3-source", nil)] {
            let store = Self.store(snapshot)
            let chart = NDPipelineChart(state: store.r1.pipeline, memories: store.model.memories, items: store.r1.stationItems,
                                        backupProgress: store.inputs.backupProgress)
            let state = NDPipelineChart.drawingState(store.r1.pipeline, progress: store.inputs.backupProgress)
            let content = AnyView(NDStationPopover(store: store, station: .agents))
            let panel = chart.panel(.agents, content: content)
            let context = "\(name) edge=\(panel.edge) body=\(panel.body)"
            XCTAssertFalse(panel.scrolls, "\(context): no new scroll")
            let measured = NDStationPopover.measure(content, width: panel.body.width).height
            XCTAssertGreaterThanOrEqual(panel.body.height + 0.01, measured, "\(context): holds all of its content")
            for other in NDStation.allCases where other != .agents {
                XCTAssertFalse(panel.body.intersects(L.circle(other)), "\(context): covers \(other)")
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
