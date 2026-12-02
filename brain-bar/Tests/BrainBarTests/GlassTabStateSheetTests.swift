import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w424: the STATE SHEET for the shared glass tabs. Rows: BrainBar's toolbar (3 tabs, the reference), the bar's own
/// capsule with 3 tabs, and with 5 tabs and icons (VoiceBar's Settings row). Columns: rest, pressed, dragging, mid-swipe,
/// released, each tab selected at least once across a row. Dark, then light.
///
/// Offscreen only (Etan's M4 rule): no window is ordered in, nothing takes the pointer, and no event is posted to the
/// window server. Presses are handed straight to the control's own `mouseDown`/`mouseDragged`/`mouseUp`, and windows are
/// drawn with `cacheDisplay`. Writes the sheet only when `W424_STATE_SHEET_OUT` names a directory.
@MainActor
final class GlassTabStateSheetTests: XCTestCase {
    static let settings: [GlassTab] = [
        ("General", "gearshape"), ("Narration", "speaker.wave.2"), ("Dictionary", "text.book.closed"),
        ("Transcription", "waveform"), ("History", "clock.arrow.circlepath"),
    ].map { GlassTab(title: $0.0, spokenLabel: $0.0, symbol: $0.1) }
    static let pages: [GlassTab] = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }

    enum Column: String, CaseIterable { case rest, hover, pressed, dragging, midSwipe = "mid-swipe", released }

    /// A bar to draw: its window's frame view, the tabs, the pager, and what to keep alive.
    struct Bar {
        let window: NSWindow
        let frame: NSView
        let tabs: GlassTabSegmentsView
        let pager: GlassTabPager
        let keep: AnyObject?
    }

    static func backdrop(_ appearance: NSAppearance.Name) -> NSColor {
        appearance == .darkAqua ? NSColor(srgbRed: 0.13, green: 0.13, blue: 0.14, alpha: 1)
            : NSColor(srgbRed: 0.93, green: 0.93, blue: 0.94, alpha: 1)
    }

    /// BrainBar's own toolbar window (the reference row).
    static func toolbarBar(_ appearance: NSAppearance.Name) throws -> Bar {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        let (window, toolbar) = TabInk.makeWindow(store: store, appearance: appearance, content: false)
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        frame.layoutSubtreeIfNeeded()
        let tabs = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: frame))
        return Bar(window: window, frame: frame, tabs: tabs, pager: store.tabs, keep: toolbar)
    }

    /// The bar outside a toolbar, through the SwiftUI API VoiceBar uses, on a plain backdrop.
    static func hostedBar(_ appearance: NSAppearance.Name, tabs list: [GlassTab],
                          capsule: GlassTabCapsule = .automatic, capsuleHeight: CGFloat? = nil,
                          layoutDirection: LayoutDirection = .leftToRight) throws -> Bar {
        let pager = GlassTabPager(count: list.count)
        let root = GlassTabSegments(pager: pager, tabs: list, accessibilityLabel: "Tabs", capsule: capsule,
                                    capsuleHeight: capsuleHeight)
            .environment(\.layoutDirection, layoutDirection)
            .padding(24)
            .background(Color(nsColor: backdrop(appearance)))
        let host = NSHostingView(rootView: root)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 760, height: 100), styleMask: [.borderless],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: appearance)
        window.backgroundColor = backdrop(appearance)
        window.contentView = host
        window.setContentSize(host.fittingSize)
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        let tabs = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: frame))
        return Bar(window: window, frame: frame, tabs: tabs, pager: pager, keep: host)
    }

    /// A pointer event at `x` (control coordinates, mid-height), handed straight to the control.
    static func send(_ type: NSEvent.EventType, x: CGFloat, to bar: Bar) throws {
        let control = bar.tabs.control
        let point = control.convert(NSPoint(x: x, y: control.bounds.midY), to: nil)
        let event = try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                                     timestamp: CACurrentMediaTime(), windowNumber: bar.window.windowNumber,
                                                     context: nil, eventNumber: 0, clickCount: 1,
                                                     pressure: type == .leftMouseUp ? 0 : 1))
        switch type {
        case .leftMouseDown: control.mouseDown(with: event)
        case .leftMouseDragged: control.mouseDragged(with: event)
        default: control.mouseUp(with: event)
        }
    }

    /// AppKit's hover on `segment`: the event its tracking area sends, handed to the area's owner. False: no area.
    static func hover(_ type: NSEvent.EventType, segment: Int, bar: Bar) throws -> Bool {
        let control = bar.tabs.control
        control.updateTrackingAreas()
        let areas = control.trackingAreas.filter { $0.userInfo?["item"] != nil }.sorted { $0.rect.minX < $1.rect.minX }
        guard areas.indices.contains(segment) else { return false }
        let area = areas[segment]
        let location = control.convert(NSPoint(x: area.rect.midX, y: area.rect.midY), to: nil)
        let event = try XCTUnwrap(NSEvent.enterExitEvent(with: type, location: location, modifierFlags: [],
                                                         timestamp: CACurrentMediaTime(), windowNumber: bar.window.windowNumber,
                                                         context: nil, eventNumber: 0,
                                                         trackingNumber: unsafeBitCast(area, to: Int.self), userData: nil))
        let owner = area.owner as AnyObject?
        if type == .mouseEntered { owner?.mouseEntered?(with: event) } else { owner?.mouseExited?(with: event) }
        RunLoop.main.run(until: Date().addingTimeInterval(0.4))
        return true
    }

    /// The reference strips (committed beside the sheet, 2× captures like the sheet's cells).
    static let references: [(String, String)] = [
        ("BrainBar 1.6.17, installed (Etan's reference)", "reference-brainbar-1.6.17-rest.png"),
        ("VoiceBar 2.4.8, Settings row", "reference-voicebar-2.4.8-settings.png"),
    ]
    static let rendersDirectory = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("docs/ui-renders/2026-12-02-w424-shared-glass-tabs")

    /// The bar's drawing (its window's own), with a margin, at the screen's scale.
    static func shot(_ bar: Bar) throws -> NSBitmapImageRep {
        bar.frame.layoutSubtreeIfNeeded()
        let shape = bar.tabs.hostedCapsule ?? bar.tabs.control
        let indicator = bar.tabs.control.convert(bar.tabs.indicatorFrame, to: bar.frame)
        let rect = shape.convert(shape.bounds, to: bar.frame).insetBy(dx: -10, dy: -8).union(indicator).integral
            .intersection(bar.frame.bounds)
        let rep = try XCTUnwrap(bar.frame.bitmapImageRepForCachingDisplay(in: rect))
        // The title bar band is transparent in the toolbar window: lay the window's backdrop under it.
        let base = try XCTUnwrap(bar.frame.bitmapImageRepForCachingDisplay(in: rect))
        bar.frame.cacheDisplay(in: rect, to: rep)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: base)
        backdrop(bar.window.appearance?.name ?? .darkAqua).setFill()
        NSRect(origin: .zero, size: rect.size).fill()
        rep.draw(in: NSRect(origin: .zero, size: rect.size), from: .zero, operation: .sourceOver, fraction: 1,
                 respectFlipped: false, hints: nil)
        NSGraphicsContext.restoreGraphicsState()
        return base
    }

    /// Puts the bar in `column`'s state (tab picks spread so every tab is selected once in a row), draws it, and
    /// returns it to rest.
    static func render(_ bar: Bar, column: Column) throws -> (NSBitmapImageRep, String) {
        let count = bar.pager.count, last = count - 1
        let geometry = { bar.tabs.geometry }
        func centre(_ p: Double) -> CGFloat { geometry().centre(forProgress: p) }
        switch column {
        case .rest:
            bar.pager.jump(to: 0)
            return (try shot(bar), "\(0)")
        case .hover:
            // The pointer over a tab that is not selected (AppKit's own hover, through the control's tracking areas).
            bar.pager.jump(to: last)
            if bar.tabs.hostedCapsule != nil {
                bar.tabs.pointerHover(atControlX: centre(1))
                let image = try shot(bar)
                bar.tabs.pointerHover(atControlX: nil)
                return (image, "hover on 1 (selected \(last))")
            }
            let tracked = try hover(.mouseEntered, segment: 1, bar: bar)
            let image = try shot(bar)
            if tracked { _ = try hover(.mouseExited, segment: 1, bar: bar) }
            return (image, tracked ? "hover on 1 (selected \(last))" : "hover on 1: the system tracks none here")
        case .pressed:
            bar.pager.jump(to: 1)
            try send(.leftMouseDown, x: centre(1), to: bar)
            let image = try shot(bar)
            try send(.leftMouseUp, x: centre(1), to: bar)
            return (image, "press on 1")
        case .dragging:
            let from = count > 3 ? 2 : min(1, last), to = min(from + 1, last)
            bar.pager.jump(to: from)
            try send(.leftMouseDown, x: centre(Double(from)), to: bar)
            try send(.leftMouseDragged, x: centre(Double(from)) + 4, to: bar)
            try send(.leftMouseDragged, x: centre(Double(from) + 0.55 * Double(to - from)), to: bar)
            let image = try shot(bar)
            try send(.leftMouseUp, x: centre(Double(from) + 0.55 * Double(to - from)), to: bar)
            bar.pager.jump(to: 0)
            return (image, "drag \(from)→\(to)")
        case .midSwipe:
            let from = count > 3 ? 3 : last
            let to = from - 1
            bar.pager.jump(to: from)
            bar.pager.grab(at: 1)
            bar.pager.drag(to: Double(from) - 0.45, at: 1.05)
            let image = try shot(bar)
            bar.pager.release(at: 1.6)
            bar.pager.jump(to: 0)
            return (image, "swipe \(from)→\(to)")
        case .released:
            bar.pager.jump(to: max(last - 1, 0))
            bar.pager.grab(at: 2)
            bar.pager.drag(to: Double(last) - 0.3, at: 2.05)
            bar.pager.release(at: 2.1)
            if bar.pager.phase != .resting { bar.pager.jump(to: bar.pager.selection) }
            let image = try shot(bar)
            return (image, "released on \(bar.pager.selection)")
        }
    }

    func testStateSheet() throws {
        guard let out = ProcessInfo.processInfo.environment["W424_STATE_SHEET_OUT"] else {
            throw XCTSkip("set W424_STATE_SHEET_OUT to write the state sheet")
        }
        try writeStateSheet(to: out, columns: Column.allCases, pressBubble: false)
    }

    func testPressBubbleStateSheet() throws {
        guard let out = ProcessInfo.processInfo.environment["W431_STATE_SHEET_OUT"] else {
            throw XCTSkip("Set W431_STATE_SHEET_OUT to write the press-bubble state sheet")
        }
        try writeStateSheet(to: out, columns: [.rest, .pressed, .dragging], pressBubble: true)
    }

    func testPointerGrowsAClearLensOutsideTheCapsuleWhileSwipeKeepsItsRestingHeight() throws {
        guard #available(macOS 26, *) else { throw XCTSkip("Requires macOS 26 glass") }
        let bars = [
            try Self.toolbarBar(.darkAqua),
            try Self.hostedBar(.darkAqua, tabs: Self.pages),
            try Self.hostedBar(.darkAqua, tabs: Self.settings),
        ]
        defer { bars.forEach { $0.window.close() } }
        for bar in bars {
            bar.pager.reduceMotion = true
            bar.pager.jump(to: 1)
            let control = bar.tabs.control
            let capsule = bar.tabs.hostedCapsule.map { control.convert($0.bounds, from: $0) }
                ?? GlassTabSegmentsView.bezel(of: control)
            let rest = bar.tabs.indicatorFrame
            let start = bar.tabs.geometry.centre(forProgress: 1)
            let end = bar.tabs.geometry.centre(forProgress: 1.5)
            try Self.send(.leftMouseDown, x: start, to: bar)
            let pressed = bar.tabs.indicatorFrame
            XCTAssertEqual(pressed.midX, rest.midX, accuracy: 0.01)
            XCTAssertEqual(pressed.midY, rest.midY, accuracy: 0.01)
            XCTAssertEqual(pressed.height, 1.20 * capsule.height, accuracy: 0.01)
            XCTAssertLessThan(pressed.minY, capsule.minY)
            XCTAssertGreaterThan(pressed.maxY, capsule.maxY)
            let lens = try XCTUnwrap(bar.tabs.pressLens as? NSGlassEffectContainerView)
            let material = try XCTUnwrap(lens.contentView as? NSGlassEffectView)
            XCTAssertTrue(lens.superview === bar.frame)
            XCTAssertEqual(lens.frame, control.convert(pressed, to: bar.frame))
            XCTAssertTrue(bar.frame.bounds.contains(lens.frame))
            XCTAssertEqual(material.style, .clear)
            XCTAssertNil(material.tintColor)
            XCTAssertGreaterThan(lens.alphaValue, 0)
            XCTAssertLessThan(lens.alphaValue, 1)
            XCTAssertNil(lens.hitTest(NSPoint(x: lens.frame.midX, y: lens.frame.midY)))
            let lensIndex = try XCTUnwrap(bar.frame.subviews.firstIndex(of: lens))
            let foreground = try XCTUnwrap(bar.frame.subviews.dropFirst(lensIndex + 1).first)
            XCTAssertEqual(foreground.frame, control.convert(control.bounds, to: bar.frame))
            XCTAssertNil(foreground.hitTest(foreground.frame.origin))
            XCTAssertEqual(control.alphaValue, 0)
            let shown = try Self.shot(bar).representation(using: .png, properties: [:])
            foreground.isHidden = true
            let unlabelled = try Self.shot(bar).representation(using: .png, properties: [:])
            foreground.isHidden = false
            XCTAssertNotEqual(shown, unlabelled, "The foreground contributes visible tab content")
            XCTAssertEqual(bar.tabs.glassIndicator?.alphaValue, 0)
            try Self.send(.leftMouseDragged, x: end, to: bar)
            XCTAssertEqual(bar.tabs.indicatorFrame.midX, end, accuracy: 0.01)
            XCTAssertEqual(bar.tabs.indicatorFrame.height, pressed.height, accuracy: 0.01)
            try Self.send(.leftMouseUp, x: end, to: bar)
            XCTAssertLessThanOrEqual(bar.tabs.indicatorFrame.height, rest.height)
            XCTAssertNil(lens.superview)
            XCTAssertNil(foreground.superview)
            XCTAssertEqual(control.alphaValue, 1)
            XCTAssertEqual(bar.tabs.glassIndicator?.alphaValue, 1)

            bar.pager.grab(at: 1)
            bar.pager.drag(to: 1.5, at: 1.1)
            XCTAssertEqual(bar.tabs.indicatorFrame, bar.tabs.geometry.indicatorFrame(progress: 1.5))
            XCTAssertNil(lens.superview)
        }
    }

    private func writeStateSheet(to out: String, columns: [Column], pressBubble: Bool) throws {
        var blocks: [(String, [(String, [(NSBitmapImageRep, String)])])] = []
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            var rows: [(String, [(NSBitmapImageRep, String)])] = []
            let makers: [(String, () throws -> Bar)] = [
                ("BrainBar toolbar, 3 tabs", { try Self.toolbarBar(appearance) }),
                ("Own capsule, 3 tabs", { try Self.hostedBar(appearance, tabs: Self.pages) }),
                ("Own capsule, 5 tabs with icons", { try Self.hostedBar(appearance, tabs: Self.settings) }),
                ("Off toolbar today (.system), 3 tabs", { try Self.hostedBar(appearance, tabs: Self.pages, capsule: .system) }),
            ]
            for (name, make) in pressBubble ? Array(makers.dropLast()) : makers {
                let bar = try make()
                defer { bar.window.close(); withExtendedLifetime(bar.keep) {} }
                XCTAssertFalse(bar.window.isVisible)
                var cells: [(NSBitmapImageRep, String)] = []
                for column in columns { cells.append(try Self.render(bar, column: column)) }
                rows.append((name, cells))
            }
            blocks.append((appearance == .darkAqua ? "Dark" : "Light", rows))
        }
        let strips = try (pressBubble ? [] : Self.references).map { name, file -> (String, NSBitmapImageRep) in
            let data = try Data(contentsOf: Self.rendersDirectory.appendingPathComponent(file))
            return (name, try XCTUnwrap(NSBitmapImageRep(data: data)))
        }
        let sheet = try Self.compose(blocks, columns: columns, references: strips,
                                     title: pressBubble ? "Press bubble · offscreen geometry" : "GlassTabPager: shared glass tabs")
        let url = URL(fileURLWithPath: out).appendingPathComponent("state-sheet.png")
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try XCTUnwrap(sheet.representation(using: .png, properties: [:])).write(to: url)
        print("[w424] state sheet: \(url.path) \(sheet.pixelsWide)x\(sheet.pixelsHigh)")
    }

    /// Lays the cells out in a grid (pixels, 2×), with the column and row names.
    static func compose(_ blocks: [(String, [(String, [(NSBitmapImageRep, String)])])],
                        columns: [Column] = Column.allCases, references: [(String, NSBitmapImageRep)] = [],
                        title: String = "GlassTabPager: shared glass tabs") throws -> NSBitmapImageRep {
        let gap = 24, label = 300, header = 56, caption = 30
        let referencesHeight = references.reduce(0) { $0 + $1.1.pixelsHigh + gap }
        let columnWidth = blocks.flatMap { $0.1.flatMap { $0.1.map(\.0.pixelsWide) } }.max() ?? 0
        let rowHeight = (blocks.flatMap { $0.1.flatMap { $0.1.map(\.0.pixelsHigh) } }.max() ?? 0) + caption
        let rowsTotal = blocks.reduce(0) { $0 + $1.1.count }
        let width = label + columns.count * (columnWidth + gap) + gap
        let height = header + referencesHeight + blocks.count * header + rowsTotal * (rowHeight + gap) + gap
        let rep = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
                                                 bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                 colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 32))
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        let context = NSGraphicsContext(bitmapImageRep: rep)
        NSGraphicsContext.current = context
        NSColor(white: 0.5, alpha: 1).setFill()
        NSRect(x: 0, y: 0, width: width, height: height).fill()
        // Top-down layout in a bottom-up context.
        var y = height
        func text(_ string: String, x: Int, top: Int, size: CGFloat, weight: NSFont.Weight = .regular, colour: NSColor = .white) {
            let attributed = NSAttributedString(string: string, attributes: [.font: NSFont.systemFont(ofSize: size, weight: weight),
                                                                           .foregroundColor: colour])
            attributed.draw(at: NSPoint(x: x, y: top - Int(attributed.size().height)))
        }
        text(title,
             x: gap, top: y - 12, size: 26, weight: .semibold)
        y -= header
        // The references at the sheet's own zoom (pixel for pixel).
        for (name, strip) in references {
            text(name, x: gap, top: y - 10, size: 20)
            strip.draw(in: NSRect(x: label + gap, y: y - strip.pixelsHigh, width: strip.pixelsWide, height: strip.pixelsHigh),
                       from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: false, hints: nil)
            y -= strip.pixelsHigh + gap
        }
        for (blockName, rows) in blocks {
            text(blockName, x: gap, top: y - 10, size: 24, weight: .semibold)
            for (i, column) in columns.enumerated() {
                text(column.rawValue, x: label + i * (columnWidth + gap) + gap, top: y - 14, size: 22)
            }
            y -= header
            for (rowName, cells) in rows {
                let background = blockName == "Dark" ? NSColor(white: 0.2, alpha: 1) : NSColor(white: 0.8, alpha: 1)
                background.setFill()
                NSRect(x: 0, y: y - rowHeight - gap / 2, width: width, height: rowHeight + gap).fill()
                let ink: NSColor = blockName == "Dark" ? .white : .black
                text(rowName, x: gap, top: y - 10, size: 20, colour: ink)
                for (i, (cell, note)) in cells.enumerated() {
                    let x = label + i * (columnWidth + gap) + gap
                    let cellY = y - cell.pixelsHigh
                    cell.draw(in: NSRect(x: x, y: cellY, width: cell.pixelsWide, height: cell.pixelsHigh), from: .zero,
                              operation: .sourceOver, fraction: 1, respectFlipped: false, hints: nil)
                    text(note, x: x, top: cellY - 2, size: 17, colour: ink.withAlphaComponent(0.7))
                }
                y -= rowHeight + gap
            }
        }
        context?.flushGraphics()
        return rep
    }
}
