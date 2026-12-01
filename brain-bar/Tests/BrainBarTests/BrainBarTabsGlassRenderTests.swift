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

    /// w399 (3): under Reduce Motion a click does not slide the selection: it shows the target at once while the pages
    /// cross-fade. At 18f145ae it slid for about 0.3 s.
    func testUnderReduceMotionAClickShowsTheTargetAtOnce() throws {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        store.tabs.isLive = { true }
        let (window, host) = BrainBarTabsFollowSwipeTests.windowed(NDPageTabs(store: store).fixedSize())
        defer { window.close() }
        BrainBarPageTabInkTests.applyUpdates(host)
        let tabs = try XCTUnwrap(Self.find(GlassTabSegmentsView.self, in: host))
        let atJobs = tabs.geometry.indicatorFrame(progress: 2)
        store.tabs.reduceMotion = true
        let now = CACurrentMediaTime()
        store.tabs.select(2, at: now)
        store.tabs.tick(at: now + 1.0 / 120)  // the first frame
        XCTAssertEqual(store.tabs.phase, .settling, "the pages cross-fade on the spring")
        XCTAssertLessThan(store.tabs.progress, 1, "the pages are near the start of the cross-fade")
        XCTAssertEqual(tabs.indicatorFrame, atJobs, "the selection is on Jobs from the first frame")
    }

    /// An existing rollover clears on press and the window's drawing returns to its unhovered state.
    /// The M1 recording covers the onscreen provider with a live pointer.
    func testTheSystemHoverDrawsNothingWhilePressed() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the toolbar's glass look exists on macOS 26 and later") }
        let (_, window, toolbar, frame, tabs) = try self.toolbar(.darkAqua)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let control = tabs.control
        func hover(_ type: NSEvent.EventType, _ index: Int) throws {
            let areas = control.trackingAreas.filter { $0.userInfo?["item"] != nil }.sorted { $0.rect.minX < $1.rect.minX }
            let area = try XCTUnwrap(areas.indices.contains(index) ? areas[index] : nil)
            let location = control.convert(NSPoint(x: area.rect.midX, y: area.rect.midY), to: nil)
            let event = try XCTUnwrap(NSEvent.enterExitEvent(with: type, location: location, modifierFlags: [],
                                                             timestamp: CACurrentMediaTime(), windowNumber: window.windowNumber,
                                                             context: nil, eventNumber: 0,
                                                             trackingNumber: unsafeBitCast(area, to: Int.self), userData: nil))
            let owner = area.owner as AnyObject?
            if type == .mouseEntered { owner?.mouseEntered?(with: event) } else { owner?.mouseExited?(with: event) }
            RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        }
        func shot() throws -> NSBitmapImageRep { try render(frame, tabs).0 }
        func changed(_ a: NSBitmapImageRep, _ b: NSBitmapImageRep) -> Int {
            var count = 0
            for y in 0..<min(a.pixelsHigh, b.pixelsHigh) {
                for x in 0..<min(a.pixelsWide, b.pixelsWide) where abs(Self.luminance(a, x, y) - Self.luminance(b, x, y)) > 3.0 / 255 {
                    count += 1
                }
            }
            return count
        }
        func mouse(_ type: NSEvent.EventType) throws -> NSEvent {
            let rest = tabs.indicatorFrame
            let point = control.convert(NSPoint(x: rest.midX, y: rest.midY), to: nil)
            return try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [], timestamp: CACurrentMediaTime(),
                                                    windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                                    clickCount: 1, pressure: type == .leftMouseUp ? 0 : 1))
        }
        let base = try shot()
        try hover(.mouseEntered, 1)
        let hovered = try shot()
        print("[w391-r4] hover at rest: pixels changed=\(changed(base, hovered))")
        XCTAssertGreaterThan(changed(base, hovered), 1000, "at rest the system's hover draws")
        control.mouseDown(with: try mouse(.leftMouseDown))
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        let pressed = try shot()
        control.mouseUp(with: try mouse(.leftMouseUp))
        for index in 0..<3 { try hover(.mouseExited, index) }
        control.mouseDown(with: try mouse(.leftMouseDown))
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        let pressedClean = try shot()
        print("[w391-r4] hover shown at the press: pixels left=\(changed(pressedClean, pressed))")
        XCTAssertLessThan(changed(pressedClean, pressed), 50, "the hover showing when the press began was cleared")
        control.mouseUp(with: try mouse(.leftMouseUp))
    }

    /// AppKit rebuilds the cell's tracking areas as the toolbar geometry changes during a drag.
    func testTrackingAreaRebuildCannotRearmHoverWhilePressedOrMoving() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("requires the glass toolbar") }
        let (store, window, toolbar, _, tabs) = try toolbar(.darkAqua)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let control = tabs.control
        store.tabs.isLive = { true }
        func areaCount() -> Int {
            control.trackingAreas.filter { $0.userInfo?["item"] != nil }.count
        }
        control.updateTrackingAreas()
        XCTAssertEqual(areaCount(), 3, "the native per-segment tracking areas exist at rest")

        let rest = tabs.indicatorFrame
        let point = control.convert(NSPoint(x: rest.midX, y: rest.midY), to: nil)
        func event(_ type: NSEvent.EventType) throws -> NSEvent {
            try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                            timestamp: CACurrentMediaTime(), windowNumber: window.windowNumber,
                                            context: nil, eventNumber: 0, clickCount: 1,
                                            pressure: type == .leftMouseUp ? 0 : 1))
        }
        func rebuild() {
            let before = control.frame
            control.setFrameSize(NSSize(width: before.width + 1, height: before.height))
            control.frame = before
            control.updateTrackingAreas()
        }

        control.mouseDown(with: try event(.leftMouseDown))
        rebuild()
        XCTAssertEqual(areaCount(), 0, "rebuilding during the hold cannot restore segment hover")
        control.mouseUp(with: try event(.leftMouseUp))
        XCTAssertEqual(areaCount(), 3, "the tracking areas come back on release at rest")

        store.tabs.grab(at: 1)
        XCTAssertEqual(areaCount(), 0, "a swipe disables hover before its first progress update")
        store.tabs.drag(to: 0.4, at: 1.02)
        rebuild()
        XCTAssertEqual(areaCount(), 0, "rebuilding during a swipe cannot restore segment hover")
        store.tabs.release(at: 1.03)
        rebuild()
        XCTAssertEqual(areaCount(), 0, "hover stays disabled through the settle")
        store.tabs.jump(to: 0)
        XCTAssertEqual(areaCount(), 3, "the tracking areas come back when the pager rests")
    }

    static func find<T: NSView>(_ type: T.Type, in view: NSView) -> T? {
        if let match = view as? T { return match }
        for sub in view.subviews { if let found = find(type, in: sub) { return found } }
        return nil
    }
}
