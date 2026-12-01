import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w391 round 2 (reviews w392/w393 of #1924): the page tabs drawn offscreen, the way they are drawn on macOS 26 and
/// later (the toolbar's glass look) and off glass (outside a toolbar). No window is ever ordered in and nothing takes
/// the pointer: the windows are drawn with `cacheDisplay`, and presses go straight to the control.
@MainActor
final class BrainBarTabsGlassRenderTests: XCTestCase {
    /// The tabs in the app's toolbar window (`TabInk.makeWindow`), drawn offscreen.
    private func toolbar(_ appearance: NSAppearance.Name) throws -> (NDStore, NSWindow, NDToolbar, NSView, GlassTabSegmentsView) {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        let (window, toolbar) = TabInk.makeWindow(store: store, appearance: appearance, content: false)
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        frame.layoutSubtreeIfNeeded()
        let tabs = try XCTUnwrap(Self.find(GlassTabSegmentsView.self, in: frame))
        return (store, window, toolbar, frame, tabs)
    }

    /// The control's rect drawn by its window, at 2× where the screen is.
    private func render(_ frame: NSView, _ tabs: GlassTabSegmentsView) throws -> (NSBitmapImageRep, CGRect) {
        frame.layoutSubtreeIfNeeded()
        let rect = tabs.control.convert(tabs.control.bounds, to: frame).integral
        let rep = try XCTUnwrap(frame.bitmapImageRepForCachingDisplay(in: rect))
        frame.cacheDisplay(in: rect, to: rep)
        return (rep, rect)
    }

    private static func luminance(_ rep: NSBitmapImageRep, _ x: Int, _ y: Int) -> CGFloat {
        guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return 0 }
        return (c.redComponent + c.greenComponent + c.blueComponent) / 3
    }

    /// w392 (1, HIGH): a press shows on macOS 26's glass look. At 69a36e84 nothing changed: AppKit draws that control
    /// without its cell, so the cell's pressed dim never drew. Now the selection (the glass, drawn there) swells while
    /// the press is held, and the window's own drawing of the tabs changes with it.
    func testAPressShowsOnTheGlassLook() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the toolbar's glass look exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let (_, window, toolbar, frame, tabs) = try self.toolbar(appearance)
            defer { window.close(); withExtendedLifetime(toolbar) {} }
            XCTAssertTrue(tabs.drawsGlass, "the toolbar's tabs sit in the system's glass capsule")
            let rest = tabs.indicatorFrame
            let (before, _) = try render(frame, tabs)
            let point = tabs.control.convert(NSPoint(x: rest.midX, y: rest.midY), to: nil)
            let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: point, modifierFlags: [],
                                                        timestamp: CACurrentMediaTime(), windowNumber: window.windowNumber,
                                                        context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
            tabs.control.mouseDown(with: down)
            let pressed = tabs.indicatorFrame
            let (after, _) = try render(frame, tabs)
            let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp, location: point, modifierFlags: [],
                                                      timestamp: CACurrentMediaTime(), windowNumber: window.windowNumber,
                                                      context: nil, eventNumber: 1, clickCount: 1, pressure: 0))
            tabs.control.mouseUp(with: up)
            XCTAssertGreaterThan(pressed.width, rest.width, "the selection swells while pressed")
            XCTAssertEqual(tabs.indicatorFrame, rest, "the release lets the swell go")
            var changed = 0
            for y in 0..<min(before.pixelsHigh, after.pixelsHigh) {
                for x in 0..<min(before.pixelsWide, after.pixelsWide)
                    where abs(Self.luminance(before, x, y) - Self.luminance(after, x, y)) > 2.0 / 255 { changed += 1 }
            }
            print("[w391-r2] \(appearance.rawValue) pressed: pixels changed=\(changed) rest=\(rest) pressed=\(pressed)")
            XCTAssertGreaterThan(changed, 40, "\(appearance.rawValue): the press is visible in the window's drawing")
        }
    }

    /// w392 (4): at rest the selection is centred on its label's ink, with the system's padding (8.5 pt in the 36 pt
    /// capsule) and its ends 4.5 pt inside the capsule. Measured on the window's own drawing of every tab, in both
    /// appearances. At 69a36e84 the selection was the hit area inset 4.5 pt: Overview 69.5 pt wide, its label padded
    /// 16 / 13 px, Jobs 14 / 18 px.
    func testAtRestTheSelectionIsCentredOnEveryLabel() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the toolbar's glass look exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let (store, window, toolbar, frame, tabs) = try self.toolbar(appearance)
            defer { window.close(); withExtendedLifetime(toolbar) {} }
            let glass = tabs.glassIndicator
            for index in 0..<3 {
                store.tabs.jump(to: index)
                let selection = tabs.indicatorFrame
                glass?.isHidden = true
                let (rep, rect) = try render(frame, tabs)
                glass?.isHidden = false
                let scale = CGFloat(rep.pixelsWide) / rect.width
                // The label's ink inside the selection: the columns that stand out from the capsule beside it.
                let lo = Int(selection.minX * scale), hi = Int(selection.maxX * scale)
                let rows = Array(Int(CGFloat(rep.pixelsHigh) * 0.3)..<Int(CGFloat(rep.pixelsHigh) * 0.7))
                let base = rows.map { (Self.luminance(rep, max(lo, 0), $0) + Self.luminance(rep, min(hi, rep.pixelsWide - 1), $0)) / 2 }
                let ink = (lo...hi).filter { x in rows.indices.contains { abs(Self.luminance(rep, x, rows[$0]) - base[$0]) > 0.12 } }
                let first = try XCTUnwrap(ink.first), last = try XCTUnwrap(ink.last)
                let leading = first - lo, trailing = hi - (last + 1)
                print("[w391-r2] \(appearance.rawValue) tab \(index): selection=\(selection) ink px \(first)...\(last) padding px \(leading)/\(trailing)")
                // ±1 px, and the ends may give up to the 4.5 pt the selection keeps from the capsule (as the system's
                // own Overview selection does: 18 / 17 px on the installed 1.6.17).
                XCTAssertLessThanOrEqual(abs(leading - trailing), 2, "\(appearance.rawValue) tab \(index): \(leading) / \(trailing) px")
                XCTAssertEqual(CGFloat(leading + trailing) / 2, 8.5 * scale, accuracy: 2, "\(appearance.rawValue) tab \(index): the system's padding")
            }
            store.tabs.jump(to: 0)
            frame.layoutSubtreeIfNeeded()
            XCTAssertGreaterThanOrEqual(tabs.indicatorFrame.minX, tabs.geometry.inset - 0.01, "4.5 pt from the capsule before Overview")
            store.tabs.jump(to: 2)
            frame.layoutSubtreeIfNeeded()
            XCTAssertLessThanOrEqual(tabs.indicatorFrame.maxX, tabs.control.bounds.maxX - tabs.geometry.inset + 0.01,
                                     "4.5 pt from the capsule after Jobs")
        }
    }

    /// w392 (3): off glass (outside a toolbar, and every look but the toolbar's glass) the system's separators never
    /// cross the selection: at p 0.5 the column between Overview and Backups, inside the selection, is the selection's
    /// own colour. At 69a36e84 a separator crossed it (133 against a fill of 88, dark).
    func testOffGlassNoSeparatorCrossesTheSelection() throws {
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
            let host = NSHostingView(rootView: NDPageTabs(store: store).fixedSize().padding(12))
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 360, height: 70), styleMask: [.titled],
                                  backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.appearance = NSAppearance(named: appearance)
            window.contentView = host
            defer { window.close() }
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
            host.layoutSubtreeIfNeeded()
            let tabs = try XCTUnwrap(Self.find(GlassTabSegmentsView.self, in: host))
            XCTAssertFalse(tabs.drawsGlass)
            store.tabs.present(0.5)
            host.layoutSubtreeIfNeeded()
            let segments = tabs.geometry.segments
            let boundary = (segments[0].maxX + segments[1].minX) / 2
            let rect = tabs.control.convert(tabs.control.bounds, to: host).integral
            let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: rect))
            host.cacheDisplay(in: rect, to: rep)
            let scale = CGFloat(rep.pixelsWide) / rect.width
            let x = Int(boundary * scale)
            // Rows away from the labels: 2 pt inside the selection's top and bottom (bitmap rows run top-down).
            let selection = tabs.indicatorFrame
            func row(_ y: CGFloat) -> Int { Int(((tabs.control.isFlipped ? y : rect.height - y)) * scale) }
            let rows = [row(selection.maxY - 2), row(selection.minY + 2)]
            var worst: CGFloat = 0
            for y in rows where y >= 0 && y < rep.pixelsHigh {
                let line = Self.luminance(rep, x, y)
                let beside = (Self.luminance(rep, x - Int(4 * scale), y) + Self.luminance(rep, x + Int(4 * scale), y)) / 2
                worst = max(worst, abs(line - beside))
            }
            print("[w391-r2] \(appearance.rawValue) off glass p0.5: boundary x=\(boundary) worst separator contrast=\(worst * 255)")
            XCTAssertLessThan(worst, 12.0 / 255, "\(appearance.rawValue): a separator crosses the selection")
        }
    }

    /// w392 (8): the glass is drawn behind the labels. AppKit's glass-era labels are plus-lighter layers inside the
    /// control, so their ink takes in whatever is behind them; the order is what this code owns. Offscreen drawing of
    /// `NSGlassEffectView` dims that ink under it (dark 250 → 220 with the cell drawing, 126 → 84 with AppKit's), the
    /// same with the glass's layer forced to z −1, any tint and either style, and not at all with it hidden: the
    /// on-screen recording settles what is seen.
    func testTheGlassSitsBehindTheLabels() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the toolbar's glass look exists on macOS 26 and later") }
        let (_, window, toolbar, _, tabs) = try self.toolbar(.darkAqua)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let glass = try XCTUnwrap(tabs.glassIndicator)
        let order = tabs.subviews
        XCTAssertLessThan(try XCTUnwrap(order.firstIndex(of: glass)), try XCTUnwrap(order.firstIndex(of: tabs.control)),
                          "the glass is below the control")
        XCTAssertFalse(glass.isHidden)
        XCTAssertGreaterThanOrEqual(tabs.control.layer?.zPosition ?? 0, glass.layer?.zPosition ?? 0)
    }

    static func find<T: NSView>(_ type: T.Type, in view: NSView) -> T? {
        if let match = view as? T { return match }
        for sub in view.subviews { if let found = find(type, in: sub) { return found } }
        return nil
    }
}
