import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// Offscreen captures of the resting tabs in a toolbar and a 390 pt host.
/// To render the base revision, copy this test there and omit the capsule argument.
@MainActor
final class GlassTabVisualProofTests: XCTestCase {
    func testWriteRestingCaptures() throws {
        guard let path = ProcessInfo.processInfo.environment["W429_PROOF_OUT"] else {
            throw XCTSkip("Set W429_PROOF_OUT to write the resting tab captures")
        }
        guard #available(macOS 26.0, *) else { throw XCTSkip("Requires macOS 26 glass") }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        let (window, toolbar) = TabInk.makeWindow(store: store, appearance: .darkAqua, content: false)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        try write(window, top: NDGrid.titleBar, to: directory.appendingPathComponent("desktop.png"))

        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let pager = GlassTabPager(count: tabs.count)
        let root = GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Tabs", capsule: .automatic)
            .frame(width: 390, height: 80)
            .background(Color(nsColor: Self.backdrop))
        let hosted = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 390, height: 80),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        hosted.isReleasedWhenClosed = false
        defer { hosted.close() }
        hosted.appearance = NSAppearance(named: .darkAqua)
        hosted.contentView = NSHostingView(rootView: root)
        hosted.setContentSize(NSSize(width: 390, height: 80))
        try write(hosted, top: nil, to: directory.appendingPathComponent("390px.png"))
    }

    private static let backdrop = NSColor(srgbRed: 0.13, green: 0.13, blue: 0.14, alpha: 1)

    private func write(_ window: NSWindow, top: CGFloat?, to url: URL) throws {
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        frame.layoutSubtreeIfNeeded()
        XCTAssertFalse(window.isVisible)
        var rect = frame.bounds
        if let top {
            rect.origin.y = rect.maxY - top
            rect.size.height = top
        }
        let capture = try XCTUnwrap(frame.bitmapImageRepForCachingDisplay(in: rect))
        let image = try XCTUnwrap(frame.bitmapImageRepForCachingDisplay(in: rect))
        frame.cacheDisplay(in: rect, to: capture)
        let context = try XCTUnwrap(NSGraphicsContext(bitmapImageRep: image))
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        let output = NSRect(origin: .zero, size: rect.size)
        Self.backdrop.setFill()
        output.fill()
        capture.draw(in: output, from: .zero, operation: .sourceOver, fraction: 1,
                     respectFlipped: false, hints: nil)
        NSGraphicsContext.restoreGraphicsState()
        try XCTUnwrap(image.representation(using: .png, properties: [:])).write(to: url)
    }
}
