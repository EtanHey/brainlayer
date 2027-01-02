import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

final class NDDiagnosticsCoherenceTests: XCTestCase {
    @MainActor func testDiagnosticsUsesSharedTypographyAndPalette() throws {
        let source = try BrainBarNewDesignR1131Tests.source("NDDiagnostics.swift")
        let inlineStyles = [".system(size:", ".secondary", "Color.red", "Color.primary"]
        XCTAssertEqual(inlineStyles.filter { source.contains($0) }, [], "Diagnostics styles outside shared tokens")
        XCTAssertTrue(source.contains(".background(ND.bg)"))
        XCTAssertTrue(source.contains(".environment(\\.ndPalette, .window)"))
    }

    @MainActor func testRenderDiagnosticsStates() throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_DIAGNOSTICS_SHEET_OUT"] else {
            throw XCTSkip("Set BRAINBAR_DIAGNOSTICS_SHEET_OUT to render Diagnostics offscreen")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let calm = BrainBarDesignFixture.inputs(.calm)
        var mixed = calm
        mixed.capture.verdict = .init(dot: .red, checks: [
            .init(name: "ingest", state: .red, note: "Indexing paused"),
            .init(name: "embedding", state: .amber, note: "Behind by one hour"),
        ], notes: [], evaluatedAt: mixed.capture.now)
        var unreadable = calm
        unreadable.capture.verdict = nil
        var failed = calm
        failed.copyReportFailed = true
        let cases = [("all-green", calm), ("red-and-amber", mixed), ("unreadable", unreadable), ("copy-failed", failed)]

        for (theme, appearance) in NDRenderHarness.appearances {
            for width in [560, 390] {
                for (name, inputs) in cases {
                    let content = NDDiagnosticsView(store: NDStore(fixture: inputs))
                        .frame(width: CGFloat(max(width, 400)), height: 460)
                        // Inspect the left 390 pt of the native 400 pt minimum at the requested narrow viewport.
                        .frame(width: CGFloat(width), alignment: .leading)
                        .clipped()
                        .background(Color(nsColor: .windowBackgroundColor))
                        .environment(\.colorScheme, appearance == .darkAqua ? .dark : .light)
                    let size = NSSize(width: width, height: 460)
                    let image = try NDRenderHarness.host(content, size: size, appearance: appearance)
                    try NDRenderHarness.write(image, name: "\(width)-\(theme)-\(name)", in: directory)
                }
            }
        }
    }
}
