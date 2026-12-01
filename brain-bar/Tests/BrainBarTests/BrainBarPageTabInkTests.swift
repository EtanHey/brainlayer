import AppKit
import Combine
import SwiftUI
import XCTest
@testable import BrainBar

/// The page tabs as the window's real toolbar draws them, measured from pixels at 2× (w360). Etan's 1.6.16 screenshot
/// (30 Nov) showed more room after "Jobs" than before "Overview", a selection inset that was not even, and two tones
/// under the selection; frame arithmetic (w359) passed on that build, so these tests read ink instead.
///
/// Two sources, one set of measurements (`TabInk`):
/// - Offscreen (always, macOS 26+): the app's window configuration drawn with `cacheDisplay`. AppKit draws a toolbar
///   segmented control's capsule, rim and labels there, though not the glass inside it: the selection comes out about
///   the fill's own colour, so its inset is measured on screen only. A bar that draws its own pill inside a toolbar
///   item has no system capsule there at all.
/// - On screen (`BRAINBAR_W360_CAPTURE=<dir>`): the same window ordered in and captured by window id, glass included.
///   Adds the selection's inset, and writes swipe frames. The xctest host cannot become the active app, so its toolbar
///   draws the system control in the inactive (dimmed) style; the geometry measured is the same. The PR's stills of the
///   active window come from the app's own design-capture mode (`BRAINBAR_DESIGN_FIXTURE`), measured by the same code.
@MainActor
final class BrainBarPageTabInkTests: XCTestCase {
    /// ±1 px at 2×.
    static let tolerance = 1

    func testTheToolbarDrawsTheSystemCapsuleWithEvenInkGapsOnOneMaterial() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the toolbar's glass capsule exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            try check(appearance: appearance, label: "offscreen", measuresSelection: false) { page in
                let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: page)
                return try TabInk.offscreen(store: store, appearance: appearance)
            }
        }
    }

    /// Writes 2× stills of the real window (on screen, captured by window id, never the screen) and checks them like
    /// the offscreen draw: only with `BRAINBAR_W360_CAPTURE=<dir>`, on a Mac whose session may capture windows.
    func testTheWindowOnScreenMeasuresTheSameAndWritesTheVisualProof() throws {
        guard let directory = ProcessInfo.processInfo.environment["BRAINBAR_W360_CAPTURE"] else {
            throw XCTSkip("set BRAINBAR_W360_CAPTURE=<dir> to capture the window on screen")
        }
        guard #available(macOS 26.0, *) else { throw XCTSkip("the toolbar's glass capsule exists on macOS 26 and later") }
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let suffix = appearance == .darkAqua ? "dark" : "light"
            let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
            let (window, toolbar) = TabInk.makeWindow(store: store, appearance: appearance, content: true)
            window.setFrameOrigin(NSPoint(x: 160, y: 160))
            window.makeKeyAndOrderFront(nil)
            defer { window.orderOut(nil); window.close(); withExtendedLifetime(toolbar) {} }
            pump(1.0)
            // Each resting page, measured.
            try check(appearance: appearance, label: "on screen", measuresSelection: true) { page in
                store.tabs.jump(to: NDPage.allCases.firstIndex(of: page) ?? 0)
                pump(0.6)
                let file = url.appendingPathComponent("window-\(suffix)-\(page.rawValue).png")
                try Self.capture(window, to: file)
                return try TabInk(png: file)
            }
            // A two-finger swipe Overview → Backups, frame by frame: the pages and the selection follow the fingers
            // 1:1 (w391), and the release settles on Backups.
            store.tabs.jump(to: 0)
            pump(0.6)
            var time = CACurrentMediaTime()
            store.tabs.grab(at: time)
            for position in [0.0, 0.25, 0.45, 0.49, 0.51, 0.55, 0.75, 0.9] {
                time += 1.0 / 60
                store.tabs.drag(to: position, at: time)
                pump(0.35)
                print("[tab-swipe] \(suffix) p=\(store.tabs.progress) shown=\(store.tabs.shownSelection) phase=\(store.tabs.phase)")
                try Self.capture(window, to: url.appendingPathComponent(String(format: "swipe-%@-p%03d.png", suffix, Int(position * 100))))
            }
            store.tabs.release(at: time + 0.2)
            // The release frame at rest (w380: an earlier frame caught the outgoing page's scroller mid-settle).
            let deadline = Date().addingTimeInterval(3)
            while store.tabs.phase != .resting, Date() < deadline { pump(0.1) }
            pump(0.3)
            print("[tab-swipe] \(suffix) released p=\(store.tabs.progress) shown=\(store.tabs.shownSelection) phase=\(store.tabs.phase)")
            XCTAssertEqual(store.tabs.phase, .resting, "the release settles within 3 s")
            XCTAssertEqual(store.tabs.progress, 1, "at rest exactly on Backups")
            let released = url.appendingPathComponent("swipe-\(suffix)-released.png")
            try Self.capture(window, to: released)
            // At rest on Backups nothing of Overview shows: its scroller knob (scroll bars "Always") sat in the window's
            // left 6 pt below the title bar, a sliver of the old page on the new one (w380).
            let edge = try XCTUnwrap(NSImageRep(contentsOf: released) as? NSBitmapImageRep)
            let scale = Double(edge.pixelsWide) / Double(edge.size.width)
            let top = Int((Double(NDGrid.titleBar) + 40) * scale), bottom = edge.pixelsHigh - Int(60 * scale)
            let background = edge.colorAt(x: Int(20 * scale), y: top)?.usingColorSpace(.sRGB)
            var sliver = 0
            for x in 0..<Int(5 * scale) {
                for y in stride(from: top, to: bottom, by: 4) {
                    guard let c = edge.colorAt(x: x, y: y)?.usingColorSpace(.sRGB), let b = background else { continue }
                    if abs(c.redComponent - b.redComponent) > 0.2 || abs(c.greenComponent - b.greenComponent) > 0.2 { sliver += 1 }
                }
            }
            print("[tab-swipe] \(suffix) released: pixels of the old page in the left 5 pt=\(sliver)")
            XCTAssertEqual(sliver, 0, "\(suffix): the outgoing page shows at the window's left edge at rest")
        }
    }

    /// The page tabs are the system's segmented control, sized to its labels. It keeps no selection of its own (w391: a
    /// control that can show only whole tabs jumped at the halfway point); the indicator beside it follows the pager
    /// (`BrainBarTabsFollowSwipeTests`). The live page still changes at halfway with hysteresis (`shownSelection`), and
    /// a click on a segment goes through the pager.
    func testTheSystemControlKeepsNoSelectionAndAClickGoesThroughThePager() throws {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        store.tabs.isLive = { true }
        let host = NSHostingView(rootView: NDPageTabs(store: store).fixedSize())
        host.layoutSubtreeIfNeeded()
        let control = try XCTUnwrap(Self.segmentedControl(in: host), "the page tabs are an NSSegmentedControl")
        XCTAssertEqual(control.segmentDistribution, .fit, "segments sized to their labels")
        XCTAssertEqual((0..<control.segmentCount).map { control.label(forSegment: $0) }, ["Overview", "Backups", "Jobs"])
        /// The live page after SwiftUI applies the pager's change; the control never shows a selection of its own.
        func shown(after step: () -> Void) -> Int {
            step()
            Self.applyUpdates(host)
            XCTAssertEqual(control.selectedSegment, -1, "the control draws no selection: the indicator is the one selection")
            return store.tabs.shownSelection
        }
        store.tabs.grab(at: 0)
        XCTAssertEqual(shown { store.tabs.drag(to: 0.3, at: 0.01) }, 0)
        XCTAssertEqual(shown { store.tabs.drag(to: 0.49, at: 0.02) }, 0, "not yet halfway")
        XCTAssertEqual(store.tabs.progress, 0.49, "the pages are with the fingers")
        XCTAssertEqual(shown { store.tabs.drag(to: 0.5, at: 0.03) }, 1, "halfway: the live page is Backups")
        // Hysteresis: back towards Overview only at 0.4, so a swipe wobbling at halfway does not flicker.
        XCTAssertEqual(shown { store.tabs.drag(to: 0.45, at: 0.5) }, 1, "a wobble just under halfway keeps Backups")
        XCTAssertEqual(shown { store.tabs.drag(to: 0.52, at: 0.51) }, 1)
        XCTAssertEqual(shown { store.tabs.drag(to: 0.41, at: 0.52) }, 1)
        XCTAssertEqual(shown { store.tabs.drag(to: 0.4, at: 0.53) }, 0, "back at 0.4, with the fingers")
        XCTAssertEqual(shown { store.tabs.drag(to: 0.49, at: 0.54) }, 0, "and forward again only at halfway")
        // A slow release short of halfway settles back on Overview.
        XCTAssertEqual(shown { store.tabs.release(at: 0.7) }, 0)
        // A flick from 0.3 (projected past halfway) picks Backups at once, while the pages still travel.
        store.tabs.jump(to: 0)
        store.tabs.grab(at: 1)
        for (i, p) in [0.1, 0.2, 0.3].enumerated() { store.tabs.drag(to: p, at: 1 + Double(i + 1) * 0.008) }
        XCTAssertEqual(shown { store.tabs.release(at: 1.025) }, 1)
        XCTAssertLessThan(store.tabs.progress, 0.5, "the pages are still on their way")
        XCTAssertEqual(store.tabs.phase, .settling)
        // A click on Jobs (keyboard Space and accessibility press take the same action): handed to the pager's spring,
        // and the control lets go of it again.
        store.tabs.jump(to: 0)
        host.layoutSubtreeIfNeeded()
        control.selectedSegment = 2
        _ = control.sendAction(control.action, to: control.target)
        XCTAssertEqual(store.tabs.selection, 2)
        XCTAssertEqual(store.tabs.phase, .settling, "the pages slide on the spring")
        XCTAssertEqual(shown {}, 2)
        // The control's width never changes with the selection.
        let widths = (0..<3).map { page -> CGFloat in
            store.tabs.jump(to: page)
            host.layoutSubtreeIfNeeded()
            return host.fittingSize.width
        }
        XCTAssertEqual(Set(widths).count, 1, "\(widths)")
    }

    /// w381: a release whose pick is the tab the swipe started on, made while the live page is the other tab past
    /// halfway. The settle keeps the selection (0) and the position (0.55) and only starts the spring; the live page
    /// must be Overview at once, while the indicator stays where the pages are (w391: it never jumps to the pick).
    func testAReleaseBackToTheStartingTabShowsItAtOnce() throws {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        store.tabs.isLive = { true }
        let (window, host) = BrainBarTabsFollowSwipeTests.windowed(NDPageTabs(store: store).fixedSize())
        defer { window.close() }
        let control = try XCTUnwrap(Self.segmentedControl(in: host))
        let atOverview = try BrainBarTabsFollowSwipeTests.indicator(beside: control, in: host)
        store.tabs.grab(at: 0)
        store.tabs.drag(to: 0.70, at: 0.20)
        Self.applyUpdates(host)
        XCTAssertEqual(store.tabs.shownSelection, 1)
        store.tabs.drag(to: 0.55, at: 0.23)
        let before = try BrainBarTabsFollowSwipeTests.indicator(beside: control, in: host)
        XCTAssertEqual(store.tabs.shownSelection, 1)
        var published = 0
        let watch = store.tabs.objectWillChange.sink { published += 1 }
        defer { watch.cancel() }
        store.tabs.release(at: 0.23)  // velocity back towards Overview: the pick is Overview
        XCTAssertEqual(store.tabs.selection, 0)
        XCTAssertEqual(store.tabs.progress, 0.55, "no frame has run: the pages have not moved")
        XCTAssertEqual(store.tabs.phase, .settling)
        XCTAssertGreaterThan(published, 0, "the release itself publishes a change")
        let after = try BrainBarTabsFollowSwipeTests.indicator(beside: control, in: host)
        XCTAssertEqual(store.tabs.shownSelection, 0, "the release's pick is live before the first frame")
        XCTAssertEqual(after, before, "the indicator stays with the pages until the spring moves them")
        XCTAssertGreaterThan(after.minX, atOverview.minX, "and that is between the tabs, not on the pick")
        XCTAssertEqual(control.selectedSegment, -1)
    }

    /// w383: the live page (it takes clicks and VoiceOver reads it; `NDPageStrip` keys both `allowsHitTesting` and
    /// `accessibilityHidden` to `NDPageStrip.isLive`) is the tab the control shows. Checked at w381's states on the real
    /// pager. In-process, SwiftUI exposes neither its accessibility labels nor its hit regions to AppKit (both read empty,
    /// even in a window), so the rule is checked where both modifiers read it, and the rule b8a8609e used is evaluated
    /// beside it to show it fails these states.
    func testOnlyThePageOfTheShownTabIsLive() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        func live() -> [Int] { (0..<3).filter { NDPageStrip.isLive($0, shown: pager.shownSelection) } }
        /// b8a8609e: live while within half a page of the presented position.
        func liveByPosition() -> [Int] { (0..<3).filter { abs(Double($0) - pager.progress) < 0.5 } }
        XCTAssertEqual(live(), [0], "at rest: the shown page")
        // Exactly halfway, tracking: the control shows Backups.
        pager.grab(at: 0)
        pager.drag(to: 0.5, at: 0.01)
        XCTAssertEqual(pager.shownSelection, 1)
        XCTAssertEqual(live(), [1], "halfway: exactly one page, the shown one")
        XCTAssertEqual(liveByPosition(), [], "b8a8609e: no page was live at exactly halfway")
        // w381's release back to Overview: pages still at 0.55, control already on Overview.
        pager.drag(to: 0.70, at: 0.20)
        pager.drag(to: 0.55, at: 0.23)
        pager.release(at: 0.23)
        XCTAssertEqual(pager.phase, .settling)
        XCTAssertEqual(pager.progress, 0.55)
        XCTAssertEqual(pager.shownSelection, 0)
        XCTAssertEqual(live(), [0], "the release's pick is live at once; the page it left is not")
        XCTAssertEqual(liveByPosition(), [1], "b8a8609e: Backups stayed live while the control showed Overview")
        // Clicking Jobs from rest: live moves with the control at once, while the pages travel.
        pager.jump(to: 0)
        pager.select(2, at: 1)
        XCTAssertEqual(pager.progress, 0)
        XCTAssertEqual(live(), [2])
        XCTAssertEqual(liveByPosition(), [0], "b8a8609e: Overview stayed live until the pages passed halfway")
    }

    /// Lets SwiftUI apply pending model changes to a windowless hosting view: a layout pass, a short turn of the run loop
    /// (where macOS 14/15 commit the representable's update), and a layout pass again. No pager frames run here.
    static func applyUpdates(_ host: NSView) {
        host.layoutSubtreeIfNeeded()
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.03))
        host.layoutSubtreeIfNeeded()
    }

    static func segmentedControl(in view: NSView) -> NSSegmentedControl? {
        // More than one segment: the page tabs' system selection beside them is a one-segment control.
        if let control = view as? NSSegmentedControl, control.segmentCount > 1 { return control }
        for sub in view.subviews { if let found = segmentedControl(in: sub) { return found } }
        return nil
    }

    // MARK: The checks

    private func check(appearance: NSAppearance.Name, label: String, measuresSelection: Bool,
                       shot: (NDPage) throws -> TabInk) throws {
        let name = "\(label) \(appearance == .darkAqua ? "dark" : "light")"
        // The selection on the middle tab, so both outer labels are plain ink.
        let middle = try shot(.backups)
        let capsule = try XCTUnwrap(middle.capsule, "\(name): no toolbar capsule around the tabs")
        let ink = try XCTUnwrap(middle.labelInk(), "\(name): no label ink inside the capsule")
        let leading = ink.first - capsule.minX
        let trailing = capsule.maxX - ink.last
        print("[tab-ink] \(name) capsule=\(capsule) ink x=\(ink.first)...\(ink.last) gap before Overview/after Jobs px=\(leading)/\(trailing)")
        XCTAssertLessThanOrEqual(abs(leading - trailing), Self.tolerance,
                                 "\(name): \(leading) px before Overview, \(trailing) px after Jobs")
        // One material: down an unselected end, past the rim, the capsule's surface is the only one; a track drawn
        // inside the toolbar's capsule shows as a second edge (1.6.16: 53 then 67 on the red channel, dark).
        for leadingEnd in [true, false] {
            let edges = middle.innerEdges(atLeadingEnd: leadingEnd)
            print("[tab-material] \(name) \(leadingEnd ? "Overview" : "Jobs") end: edges inside the rim=\(edges.map(String.init) ?? "-")")
            XCTAssertEqual(edges, 0, "\(name): a second surface inside the capsule at the \(leadingEnd ? "Overview" : "Jobs") end")
        }
        for page in measuresSelection ? [NDPage.overview, .jobs] : [] {
            let end = try shot(page)
            let capsule = try XCTUnwrap(end.capsule, "\(name) \(page.title): no toolbar capsule around the tabs")
            let selection = try XCTUnwrap(end.selection(atLeadingEnd: page == .overview), "\(name) \(page.title): no selection drawn")
            let side = page == .overview ? selection.minX - capsule.minX : capsule.maxX - selection.maxX
            let top = selection.minY - capsule.minY
            let bottom = capsule.maxY - selection.maxY
            print("[tab-inset] \(name) \(page.title) capsule=\(capsule) selection=\(selection) inset side/top/bottom px=\(side)/\(top)/\(bottom)")
            XCTAssertLessThanOrEqual(abs(top - bottom), Self.tolerance, "\(name) \(page.title): top \(top) px, bottom \(bottom) px")
            XCTAssertLessThanOrEqual(abs(side - top), Self.tolerance, "\(name) \(page.title): side \(side) px, top \(top) px")
        }
    }

    private func pump(_ seconds: TimeInterval) {
        RunLoop.main.run(until: Date().addingTimeInterval(seconds))
    }

    static func capture(_ window: NSWindow, to url: URL) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        process.arguments = ["-x", "-o", "-l", String(window.windowNumber), url.path]
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0, FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("this session cannot capture windows (screencapture exit \(process.terminationStatus))")
        }
    }
}

/// The title bar band of the app's window at 2×, rows from the top; every measurement is in pixels.
@MainActor
struct TabInk {
    typealias RGB = (Double, Double, Double)
    struct Box: CustomStringConvertible {
        var minX: Int, maxX: Int, minY: Int, maxY: Int
        var description: String { "x \(minX)...\(maxX) y \(minY)...\(maxY)" }
    }

    let width: Int
    let height: Int
    private let pixels: [RGB]
    private let background: RGB
    /// The capsule around the tabs: its rim's outermost pixels that differ from the window behind it.
    private(set) var capsule: Box?

    /// The window as the app configures it (`BrainBarDashboardPanelController`): unified toolbar holding `NDToolbar`'s
    /// centred tabs, transparent title bar, full-size content. The toolbar holds its delegate weakly: keep both.
    static func makeWindow(store: NDStore, appearance: NSAppearance.Name, content: Bool) -> (NSWindow, NDToolbar) {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: NDGrid.windowWidth, height: 320),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: appearance)
        window.title = "BrainBar"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.contentView = content
            ? NSHostingView(rootView: NDWindowRoot(store: store))
            : NSHostingView(rootView: ND.bar.environment(\.ndPalette, .window))
        let toolbar = NDToolbar(store: store)
        window.toolbar = toolbar.toolbar
        window.toolbarStyle = .unified
        window.titlebarSeparatorStyle = .none
        window.setContentSize(NSSize(width: NDGrid.windowWidth, height: content ? 560 : 320))
        return (window, toolbar)
    }

    /// The window offscreen, its title bar drawn with `cacheDisplay` at 2×.
    static func offscreen(store: NDStore, appearance: NSAppearance.Name) throws -> TabInk {
        let (window, toolbar) = makeWindow(store: store, appearance: appearance, content: false)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        frame.layoutSubtreeIfNeeded()
        let band = NSRect(x: 0, y: frame.bounds.height - NDGrid.titleBar, width: frame.bounds.width, height: NDGrid.titleBar)
        func bitmap() throws -> NSBitmapImageRep {
            let rep = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(band.width * 2),
                                                     pixelsHigh: Int(band.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                                                     hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                                                     bytesPerRow: 0, bitsPerPixel: 32))
            rep.size = band.size
            return rep
        }
        let toolbarOnly = try bitmap()
        frame.cacheDisplay(in: band, to: toolbarOnly)
        // The window's background behind the toolbar's drawing (the title bar band is otherwise transparent).
        let rep = try bitmap()
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        (NSAppearance(named: appearance) ?? NSAppearance.currentDrawing()).performAsCurrentDrawingAppearance {
            NSColor.windowBackgroundColor.setFill()
            NSRect(origin: .zero, size: band.size).fill()
        }
        toolbarOnly.draw(in: NSRect(origin: .zero, size: band.size), from: .zero, operation: .sourceOver, fraction: 1,
                         respectFlipped: false, hints: nil)
        NSGraphicsContext.restoreGraphicsState()
        if let dump = ProcessInfo.processInfo.environment["BRAINBAR_W360_DUMP"] {
            let url = URL(fileURLWithPath: dump, isDirectory: true)
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            let name = "offscreen-\(store.page.rawValue)-\(appearance == .darkAqua ? "dark" : "light").png"
            try? rep.representation(using: .png, properties: [:])?.write(to: url.appendingPathComponent(name))
        }
        return TabInk(rep: rep, rows: rep.pixelsHigh)
    }

    /// A window capture: only its title bar band (the top `NDGrid.titleBar` points).
    init(png url: URL) throws {
        let rep = try XCTUnwrap(NSImageRep(contentsOf: url) as? NSBitmapImageRep, url.lastPathComponent)
        let scale = Double(rep.pixelsWide) / Double(rep.size.width)
        self.init(rep: rep, rows: Int(Double(NDGrid.titleBar) * scale))
    }

    private init(rep: NSBitmapImageRep, rows: Int) {
        width = rep.pixelsWide
        height = min(rows, rep.pixelsHigh)
        var pixels: [RGB] = []
        pixels.reserveCapacity(width * height)
        let srgb = NSColorSpace.sRGB
        for y in 0..<height {
            for x in 0..<width {
                let c = rep.colorAt(x: x, y: y)?.usingColorSpace(srgb) ?? .black
                pixels.append((Double(c.redComponent), Double(c.greenComponent), Double(c.blueComponent)))
            }
        }
        self.pixels = pixels
        // The window behind the toolbar, right of everything in it.
        background = pixels[(height / 2) * width + width - 12]
        capsule = findCapsule()
    }

    private func rgb(_ x: Int, _ y: Int) -> RGB { pixels[y * width + x] }

    private static func distance(_ a: RGB, _ b: RGB) -> Double { max(abs(a.0 - b.0), abs(a.1 - b.1), abs(a.2 - b.2)) }

    /// Columns out from the centre: a column belongs to the capsule while any of its pixels differ from the background
    /// (the rim at least); the first plain column is outside it.
    private func findCapsule() -> Box? {
        let threshold = 6.0 / 255
        // The band's own edges (the window's top highlight, the title bar's hairline) are not the capsule.
        let rows = (height / 8)..<(height - height / 8)
        func touched(_ x: Int) -> Bool { rows.contains { Self.distance(rgb(x, $0), background) > threshold } }
        let centre = width / 2
        guard touched(centre) else { return nil }
        var minX = centre, maxX = centre
        while minX > 0, touched(minX - 1) { minX -= 1 }
        while maxX < width - 1, touched(maxX + 1) { maxX += 1 }
        // Its vertical extent an eighth in from its left end (past the rim's curve, before any label).
        let x = minX + (maxX - minX) / 8
        let extent = rows.filter { Self.distance(rgb(x, $0), background) > threshold }
        // A bar of three tabs is several times wider than tall; a lone selected pill is not.
        guard let minY = extent.first, let maxY = extent.last, maxY - minY > 8, maxX - minX > 4 * (maxY - minY) else { return nil }
        return Box(minX: minX, maxX: maxX, minY: minY, maxY: maxY)
    }

    /// The capsule's own fill: the commonest colour in its top fifth, inside the rim (above the labels and the selection).
    private var fill: RGB? {
        guard let capsule else { return nil }
        let band = max(2, (capsule.maxY - capsule.minY) / 10)
        let y = capsule.minY + band
        var counts: [Int: (Int, RGB)] = [:]
        for x in (capsule.minX + (capsule.maxY - capsule.minY) / 2)...(capsule.maxX - (capsule.maxY - capsule.minY) / 2) {
            let c = rgb(x, y)
            let key = Int(c.0 * 63) << 12 | Int(c.1 * 63) << 6 | Int(c.2 * 63)
            counts[key, default: (0, c)].0 += 1
        }
        return counts.values.max { $0.0 < $1.0 }?.1
    }

    /// The outermost columns of label ink: pixels in the capsule's middle third far from its fill (labels differ from it
    /// by 0.25 and more, even the secondary ones; the rim, the glass and the selection's fill by under 0.1).
    func labelInk() -> (first: Int, last: Int)? {
        guard let capsule, let fill else { return nil }
        let third = (capsule.maxY - capsule.minY) / 3
        let rows = (capsule.minY + third)...(capsule.maxY - third)
        func ink(_ x: Int) -> Bool { rows.contains { Self.distance(rgb(x, $0), fill) > 0.18 } }
        let columns = (capsule.minX + 4)...(capsule.maxX - 4)
        guard let first = columns.first(where: ink), let last = columns.reversed().first(where: ink) else { return nil }
        return (first, last)
    }

    /// The selected segment at the capsule's leading or trailing end. Its top and bottom come from the column two
    /// thirds of a capsule height in from that end (past the rim's curve, before any label); its side from the middle
    /// row. Each edge is where the colour first crosses halfway from the capsule's fill to the selection's.
    func selection(atLeadingEnd leading: Bool) -> Box? {
        guard let capsule, let fill else { return nil }
        let h = capsule.maxY - capsule.minY
        guard h > 12 else { return nil }
        let x = leading ? capsule.minX + h * 2 / 3 : capsule.maxX - h * 2 / 3
        let mid = (capsule.minY + capsule.maxY) / 2
        func px(_ i: Int, horizontal: Bool) -> RGB { horizontal ? rgb(i, mid) : rgb(x, i) }
        /// From `start` towards `limit`: past the rim into the fill, then to the first pixel halfway to `inner`.
        func edge(from start: Int, step: Int, limit: Int, horizontal: Bool, inner: RGB) -> Int? {
            let span = Self.distance(inner, fill)
            var i = start
            while i != limit, Self.distance(px(i, horizontal: horizontal), fill) > span / 2 { i += step }
            while i != limit {
                if Self.distance(px(i, horizontal: horizontal), fill) > span / 2 { return i }
                i += step
            }
            return nil
        }
        // The selection's fill: the column's colour a fifth of a height above the middle (inside it, above the label).
        let inner = rgb(x, mid - h / 5)
        guard Self.distance(inner, fill) > 0.02,
              let minY = edge(from: capsule.minY, step: 1, limit: mid, horizontal: false, inner: inner),
              let maxY = edge(from: capsule.maxY, step: -1, limit: mid, horizontal: false, inner: inner),
              let side = edge(from: leading ? capsule.minX : capsule.maxX, step: leading ? 1 : -1, limit: x,
                              horizontal: true, inner: inner) else { return nil }
        return Box(minX: leading ? side : capsule.minX, maxX: leading ? capsule.maxX : side, minY: minY, maxY: maxY)
    }

    /// Edges of a second surface inside the capsule at an unselected end: walking down the column two thirds of a height
    /// in from that end, from the rim to above the labels, each step of 8/255 or more that follows four steady rows (the
    /// rim's own highlight and the glass's smooth gradient are not steady; a track drawn inside the capsule is).
    func innerEdges(atLeadingEnd leading: Bool) -> Int? {
        guard let capsule else { return nil }
        let h = capsule.maxY - capsule.minY
        guard h > 12 else { return nil }
        let x = leading ? capsule.minX + h * 2 / 3 : capsule.maxX - h * 2 / 3
        let mid = (capsule.minY + capsule.maxY) / 2
        var edges = 0, steady = 0
        for y in (capsule.minY + 1)...max(capsule.minY + 1, mid - h / 4) {
            let step = Self.distance(rgb(x, y), rgb(x, y - 1))
            if step >= 8.0 / 255, steady >= 4 { edges += 1 }
            steady = step <= 2.0 / 255 ? steady + 1 : 0
        }
        return edges
    }
}
