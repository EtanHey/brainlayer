import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// Window-less captures of the resting tabs: the BrainBar window's top at its desktop width, and the hosted control in a
/// 390 pt layout. Window-less like every BrainBar render: a captured window draws a native selected segment as a blank pill
/// with no label, main's own range switch included (w436 look round 2).
/// To render the base revision, copy this test there and omit the capsule argument.
@MainActor
final class GlassTabVisualProofTests: XCTestCase {
    func testWriteRestingCaptures() throws {
        guard let path = ProcessInfo.processInfo.environment["W429_PROOF_OUT"] else {
            throw XCTSkip("Set W429_PROOF_OUT to write the resting tab captures")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        try NDRenderHarness.write(
            NDRenderHarness.host(NDWindowRoot(store: store, drawsTrafficLights: true),
                                 size: NSSize(width: NDGrid.windowWidth, height: 272), appearance: .darkAqua),
            name: "desktop", in: directory)

        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let pager = GlassTabPager(count: tabs.count)
        let root = GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Tabs", capsule: .automatic)
            .frame(width: 390, height: 80)
            .background(Color(nsColor: NSColor(srgbRed: 0.13, green: 0.13, blue: 0.14, alpha: 1)))
        try NDRenderHarness.write(NDRenderHarness.host(root, size: NSSize(width: 390, height: 80), appearance: .darkAqua),
                                  name: "390px", in: directory)
    }
}
