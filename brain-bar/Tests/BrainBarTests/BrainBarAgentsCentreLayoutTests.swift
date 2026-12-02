import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w417: the layout side of "the numbers and the logos centred as one". The pixel proof is
/// `BrainBarAgentsCentreRenderTests`; this pins the geometry every consumer reads.
@MainActor final class BrainBarAgentsCentreLayoutTests: XCTestCase {
    typealias L = NDPipelineLayout

    /// The group: the mark's left edge (the logo's ink, or a faulted icon's ring) to the count's right ink edge.
    private func group(_ family: AgentFamily, _ count: Int, faulted: Bool) -> ClosedRange<CGFloat> {
        let c = L.iconCentre(family, count: count, faulted: faulted)
        return (c.x - L.markLeft(family, faulted: faulted))...L.countInk(family, count: count, faulted: faulted).maxX
    }

    /// The logos' ink edges: Cursor's cube is inset 1 pt in its box; the others fill it.
    func testTheMarkIsTheLogosInk() {
        XCTAssertEqual(L.markLeft(.cursor, faulted: false), 7, accuracy: 0.1)
        for family in [AgentFamily.claude, .codex, .gemini] { XCTAssertEqual(L.markLeft(family, faulted: false), 8, accuracy: 0.3, "\(family)") }
        for family in AgentFamily.allCases { XCTAssertEqual(L.markLeft(family, faulted: true), 12.75) }
    }

    func testTheGroupSitsOnTheColumnsCentreLine() {
        for family in AgentFamily.allCases {
            for count in [1, 7, 12, 88, 120, 999, 1234] {
                let g = group(family, count, faulted: false)
                XCTAssertEqual((g.lowerBound + g.upperBound) / 2, L.agentsFrame.midX, accuracy: 0.25, "\(family) \(count)")
                // Snapped to the 2× pixel grid.
                let x = L.iconCentre(family, count: count, faulted: false).x * 2
                XCTAssertEqual(x, x.rounded(), "\(family) \(count) on the pixel grid")
                XCTAssertEqual(L.iconCentre(family, count: count, faulted: false).y, L.iconCentre(family).y, "rows keep their height")
            }
            // Beside a faulted ring, 1 and 2 digits centre the same way, ring included.
            for count in [7, 12, 88] {
                let g = group(family, count, faulted: true)
                XCTAssertEqual((g.lowerBound + g.upperBound) / 2, L.agentsFrame.midX, accuracy: 0.25, "\(family) \(count) faulted")
            }
        }
    }

    /// No count: the icon stays exactly on the column's centre line, faulted or not.
    func testIdleIconsDoNotMove() {
        for family in AgentFamily.allCases {
            for faulted in [false, true] {
                XCTAssertEqual(L.iconCentre(family, count: nil, faulted: faulted), L.iconCentre(family))
                XCTAssertEqual(L.iconCentre(family, count: 0, faulted: faulted), L.iconCentre(family))
            }
            XCTAssertEqual(L.iconCentre(family).x, L.agentsFrame.midX)
        }
    }

    /// Every mark stays inside the column's border. Only a faulted ring beside 3+ digits is wider than the column's inside:
    /// its ring holds 1 pt inside the left border and the count breaks the right one on its plate, as before.
    func testMarksStayInsideTheColumn() {
        for family in AgentFamily.allCases {
            for count in [1, 7, 12, 88, 120, 999, 1234] {
                for faulted in [false, true] {
                    let g = group(family, count, faulted: faulted)
                    XCTAssertGreaterThanOrEqual(g.lowerBound, L.agentsFrame.minX + 1, "\(family) \(count) faulted \(faulted) left")
                    let fits = g.upperBound - g.lowerBound <= L.agentsFrame.width - 2
                    if fits {
                        XCTAssertLessThanOrEqual(g.upperBound, L.agentsFrame.maxX - 1, "\(family) \(count) faulted \(faulted) right")
                        XCTAssertNil(L.countPlate(family, count: count, faulted: faulted), "\(family) \(count) faulted \(faulted) plate")
                    } else {
                        XCTAssertTrue(faulted && count >= 100, "\(family) \(count): only a faulted 3+ digit group overflows")
                        XCTAssertNotNil(L.countPlate(family, count: count, faulted: faulted))
                    }
                }
            }
        }
    }

    /// The drawing and VoiceOver read one point: the chart's drawn centre, with the fault decided as the drawing decides it.
    func testTheDrawingAndVoiceOverFollowTheMovedIcon() throws {
        let running: [AgentFamily: Int?] = [.claude: 4, .codex: 0, .cursor: 12, .gemini: 0]
        let state = NDStore(fixture: BrainBarAgentsPerHarnessRenderTests.inputs(.agentNotRead, running), page: .overview).r1.pipeline
        XCTAssertNotNil(state.agentFaults[.cursor], "the fixture faults Cursor")
        XCTAssertEqual(NDPipelineChart.drawnIconCentre(.cursor, state: state), L.iconCentre(.cursor, count: 12, faulted: true))
        XCTAssertEqual(NDPipelineChart.drawnIconCentre(.claude, state: state), L.iconCentre(.claude, count: 4, faulted: false))
        XCTAssertEqual(NDPipelineChart.drawnIconCentre(.codex, state: state), L.iconCentre(.codex))
        let chart = try String(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources/BrainBar/NewDesign/NDPipelineChart.swift"), encoding: .utf8)
        let voiceOver = try XCTUnwrap(chart.components(separatedBy: "ForEach(NDPipelineLayout.agentRows").last?.components(separatedBy: ".position(c)").first)
        XCTAssertTrue(voiceOver.contains("let c = Self.drawnIconCentre(family, state: state)"))
        let draw = try XCTUnwrap(chart.components(separatedBy: "static func drawAgents").last?.components(separatedBy: "static func drawHub").first)
        XCTAssertTrue(draw.contains("let c = drawnIconCentre(family, state: state)"))
        // The column, its hit area and the connectors stay put.
        XCTAssertEqual(L.agentsFrame, CGRect(x: 16, y: 18, width: 44, height: 108))
        XCTAssertEqual(L.hitRect(.agents), L.agentsFrame)
    }
}
