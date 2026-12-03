import AppKit
import XCTest
@testable import BrainBar

final class BrainBarCoherenceD1Tests: XCTestCase {
    private static let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()

    private static func source(_ path: String) throws -> String {
        try String(contentsOf: package.appendingPathComponent(path), encoding: .utf8)
    }

    func testWindowAndMenuControllersHaveOneImplementation() throws {
        for name in ["BrainBarStatusPopoverController", "BrainBarDashboardPanelController"] {
            let text = try Self.source("Sources/BrainBar/\(name).swift")
            XCTAssertFalse(text.contains("BRAINBAR_UI"), "\(name) should only compile into the UI target")
        }
    }

    func testRemovedMenuAndIconHelpersHaveNoSwiftReferences() throws {
        let deletedNames = ["RenderedIcon", "infoItem", "overflowItem", "publishRenderedStatus"]
        let pattern = "\\b(" + deletedNames.joined(separator: "|") + ")\\b"
        for directory in ["Sources", "Tests"] {
            let root = Self.package.appendingPathComponent(directory)
            let paths = try FileManager.default.subpathsOfDirectory(atPath: root.path)
            for path in paths where path.hasSuffix(".swift") {
                let url = root.appendingPathComponent(path)
                guard url.path != #filePath else { continue }
                let text = try Self.source("\(directory)/\(path)")
                XCTAssertNil(text.range(of: pattern, options: .regularExpression), "Legacy reference in \(directory)/\(path)")
            }
        }
    }

    func testDaemonDoesNotCompileRemovedUIDependencies() throws {
        let root = Self.package.appendingPathComponent("Sources/BrainBarDaemon")
        let paths = try FileManager.default.subpathsOfDirectory(atPath: root.path)
        let removedFiles = [
            "BrainBarCompactNotices.swift",
            "BrainBarDashboardPanelController.swift",
            "BrainBarDriveAuthViews.swift",
            "BrainBarSettingsActions.swift",
            "BrainBarStatusPopoverController.swift",
            "BrainBarURLAction.swift",
            "BrainBarWindowRootView.swift",
            "BrainBarWorkspace.swift",
            "SparklineRenderer.swift",
            "ExpirationPill.swift",
            "WrappingPillLayout.swift",
        ]
        let compiledNames = Set(paths.map { URL(fileURLWithPath: $0).lastPathComponent })
        XCTAssertEqual(compiledNames.intersection(removedFiles), [])
    }

    #if DEBUG
    @MainActor
    func testRenderFullNewDesignSurfaceSet() throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_COHERENCE_D1_RENDER"] else {
            throw XCTSkip("Set BRAINBAR_COHERENCE_D1_RENDER to capture the offscreen surface set.")
        }
        guard NSString(string: path).isAbsolutePath else {
            return XCTFail("BRAINBAR_COHERENCE_D1_RENDER must name an absolute directory.")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let images = try NDRenderHarness.renderAll(to: directory)
        XCTAssertFalse(images.filter { $0.hasSuffix("-dark") }.isEmpty)
        XCTAssertFalse(images.filter { $0.hasSuffix("-light") }.isEmpty)
    }
    #endif
}
