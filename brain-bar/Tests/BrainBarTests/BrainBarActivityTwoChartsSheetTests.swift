import XCTest
import SwiftUI
@testable import BrainBar

/// w435: the Activity card's state sheet, offscreen, dark and light. Uses only API that also exists on main
/// (2a55915c), so the same file renders the "before" column there and the "after" column on the branch.
/// `BRAINBAR_W435_SHEET_DIR=<abs dir>` writes `<state>-<appearance>.png`.
final class BrainBarActivityTwoChartsSheetTests: XCTestCase {
    enum State: String, CaseIterable {
        case owner0854 = "owner-0854", hover0843 = "hover-0843", empty, savesOnly = "saves-only", linesOnly = "lines-only"
        case noData = "no-data", threeHours = "range-3h", day = "range-24h"
    }

    /// The 08:43 bucket when the hour ends at 08:54.
    static let hovered = 49

    /// Etan's 08:54 window: 14 saved (peak 3), 985 session lines (peak 105), 13 reads by agents (peak 1); the 08:43
    /// bucket holds 3 saves and 26 lines.
    static func ownerWave(endsAt: Date?, saves keepSaves: Bool = true, lines keepLines: Bool = true) -> NDWave {
        var saves = Array(repeating: 0, count: 60), calls = saves
        for (i, n) in [5: 1, 12: 1, 19: 2, 25: 1, 30: 1, 38: 2, 44: 1, 49: 3, 52: 1, 55: 1] { saves[i] = n }
        for i in stride(from: 2, to: 60, by: 4).prefix(13) { calls[i] = 1 }
        let lines = [4, 18, 9, 23, 14, 5, 19, 10, 24, 15, 6, 20, 11, 25, 16, 7, 21, 12, 26, 17, 8, 22, 13, 4, 18, 9, 23, 14, 5, 19,
                     10, 24, 15, 6, 20, 11, 25, 16, 7, 21, 12, 26, 17, 8, 22, 13, 4, 18, 9, 26, 105, 5, 19, 10, 24, 15, 6, 20, 10, 24]
        return NDWave(saves: keepSaves ? saves : Array(repeating: 0, count: 60),
                      reads: keepLines ? lines : Array(repeating: 0, count: 60),
                      agentReads: keepSaves ? calls : Array(repeating: 0, count: 60), agentReadsPeakPerMinute: keepSaves ? 1 : 0,
                      readable: true, endsAt: endsAt)
    }

    @MainActor
    static func store(_ state: State) -> NDStore {
        var inputs = BrainBarDesignFixture.inputs(state == .noData ? .notConfirmed : .calm)
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = inputs.capture.timeZone
        let at0854 = calendar.date(bySettingHour: 8, minute: 54, second: 0, of: inputs.capture.now)
        switch state {
        case .owner0854, .hover0843: inputs.heroWaves[.hour] = ownerWave(endsAt: at0854)
        case .empty:
            inputs.heroWaves[.hour] = NDWave(saves: Array(repeating: 0, count: 60), reads: Array(repeating: 0, count: 60),
                                             agentReads: Array(repeating: 0, count: 60), readable: true, endsAt: at0854)
        case .savesOnly: inputs.heroWaves[.hour] = ownerWave(endsAt: at0854, lines: false)
        case .linesOnly: inputs.heroWaves[.hour] = ownerWave(endsAt: at0854, saves: false)
        case .noData:
            // The last confirmed check 20 minutes before the hour ends: the right third is hatched.
            let checked = inputs.capture.verdict?.evaluatedAt ?? inputs.capture.now
            inputs.heroWaves[.hour] = ownerWave(endsAt: checked.addingTimeInterval(20 * 60))
        case .threeHours, .day: break
        }
        let store = NDStore(fixture: inputs, page: .overview)
        store.range = state == .threeHours ? .threeHours : state == .day ? .day : .hour
        return store
    }

    @MainActor
    func testRenderTwoChartsStateSheet() throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let output = ProcessInfo.processInfo.environment["BRAINBAR_W435_SHEET_DIR"]
        for state in State.allCases {
            let store = Self.store(state)
            XCTAssertNotNil(store.inputs.heroWaves[store.range], state.rawValue)
            for (name, appearance) in NDRenderHarness.appearances {
                let rep = try NDRenderHarness.host(
                    NDActivitySection(store: store, hover: state == .hover0843 ? Self.hovered : nil).padding(NDGrid.pageSide)
                        .frame(width: NDGrid.windowWidth, height: 250, alignment: .topLeading).background(ND.bg),
                    size: NSSize(width: NDGrid.windowWidth, height: 250), appearance: appearance)
                XCTAssertNotNil(rep.cgImage)
                if let output {
                    let directory = URL(fileURLWithPath: output)
                    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                    try NDRenderHarness.write(rep, name: "\(state.rawValue)-\(name)", in: directory)
                }
            }
        }
    }
}
