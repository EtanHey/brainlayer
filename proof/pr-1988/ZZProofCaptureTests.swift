import AppKit
import XCTest
@testable import BrainBar

/// PR #1988 visual proof only (never committed to the PR): renders the REOPENED BrainBar window (open, close, open)
/// at its desktop size and at a 390 px content width, so main and the branch can be compared pixel for pixel.
@MainActor
final class ZZProofCaptureTests: XCTestCase {
    private final class MemoryDefaults: BrainBarKeyValueStoring {
        var values: [String: String] = [:]
        func string(forKey defaultName: String) -> String? { values[defaultName] }
        func setString(_ value: String?, forKey defaultName: String) { values[defaultName] = value }
    }

    private func settle() {
        for _ in 0..<10 { autoreleasepool { RunLoop.main.run(until: Date().addingTimeInterval(0.03)) } }
    }

    private var outDir: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../.build.noindex/proof", isDirectory: true).standardizedFileURL
    }

    private func png(_ view: NSView, to name: String) throws {
        view.layoutSubtreeIfNeeded()
        let rep = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: rep)
        let data = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        try data.write(to: outDir.appendingPathComponent(name))
    }

    func testCaptureReopenedWindow() throws {
        let label = try String(contentsOf: outDir.appendingPathComponent("label.txt"), encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let screen = NSRect(x: 0, y: 0, width: 2_560, height: 1_400)
        let controller = BrainBarDashboardPanelController(
            workspace: BrainBarRecordingWorkspace(), runtime: BrainBarRuntime(),
            frameStore: BrainBarWindowFrameStore(defaults: MemoryDefaults(),
                                                 key: BrainBarDashboardPanelController.frameDefaultsKey),
            screenFrames: { [screen] })
        controller.visibleFrameOverride = screen
        controller.reduceMotionForTesting = true
        defer { controller.dismiss() }
        let window = controller.windowForTesting
        window.appearance = NSAppearance(named: .darkAqua)

        controller.showPage(.overview)
        settle()
        controller.dismiss()
        settle()
        controller.show()
        settle()

        let content = try XCTUnwrap(window.contentViewController?.view)
        try png(content, to: "\(label)-desktop.png")

        // The same reopened tree at a 390 px content width (the window itself is fixed at 900 pt).
        content.frame = NSRect(x: 0, y: 0, width: 390, height: content.frame.height)
        settle()
        try png(content, to: "\(label)-390.png")
        print("PROOF captured \(label) desktop=\(window.frame.size) content=\(content.frame.size)")
    }
}
