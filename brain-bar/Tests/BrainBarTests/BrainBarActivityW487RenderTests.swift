import XCTest
import SwiftUI
@testable import BrainBar

/// w487: before and after renders of the Activity card for Etan's 1.6.23 shape (34 saves beside 344 session lines in
/// one bucket) and the calm fixture, at 1 h and 24 h, light and dark, at rest and with the 34/344 column hovered. Uses
/// only API that exists on main (30211972b), so the same file renders the "before" set there.
/// `BRAINBAR_W487_PROOF_DIR=<abs dir>` writes them; without it the test only checks that each render hosts.
final class BrainBarActivityW487RenderTests: XCTestCase {
    static let busy = 40

    @MainActor
    static func inputs(owner344 range: NDRange?) -> NDInputs {
        var inputs = BrainBarDesignFixture.inputs(.calm)
        guard let range else { return inputs }
        var saves = Array(repeating: 0, count: 60), lines = saves, calls = saves
        for index in 0..<60 {
            lines[index] = 20 + (index * 37) % 140
            if index.isMultiple(of: 4) { saves[index] = 2 + index % 9 }
            if index % 6 == 1 { calls[index] = 3 + index % 10 }
        }
        saves[busy] = 34; lines[busy] = 344
        let end = inputs.heroWaves[range]?.endsAt
        inputs.heroWaves[range] = NDWave(saves: saves, reads: lines, agentReads: calls, agentReadsPeakPerMinute: calls.max(),
                                         readable: true, endsAt: end)
        return inputs
    }

    @MainActor
    func testRenderActivityW487Proof() throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let output = ProcessInfo.processInfo.environment["BRAINBAR_W487_PROOF_DIR"]
        for range in [NDRange.hour, .day] {
            for (label, owner) in [("owner-34-344", true), ("calm", false)] {
                let store = NDStore(fixture: Self.inputs(owner344: owner ? range : nil), page: .overview)
                store.range = range
                let hovers: [(String, Int?)] = owner ? [("rest", nil), ("hover", Self.busy)] : [("rest", nil)]
                for (name, appearance) in NDRenderHarness.appearances {
                    for (mode, hover) in hovers {
                        let rep = try NDRenderHarness.host(
                            NDActivitySection(store: store, hover: hover).padding(NDGrid.pageSide)
                                .frame(width: NDGrid.windowWidth, height: 250, alignment: .topLeading).background(ND.bg),
                            size: NSSize(width: NDGrid.windowWidth, height: 250), appearance: appearance)
                        XCTAssertNotNil(rep.cgImage)
                        if let output {
                            let directory = URL(fileURLWithPath: output)
                            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                            try NDRenderHarness.write(rep, name: "\(label)-\(range.rawValue)-\(mode)-\(name)", in: directory)
                        }
                    }
                }
            }
        }
    }
}
