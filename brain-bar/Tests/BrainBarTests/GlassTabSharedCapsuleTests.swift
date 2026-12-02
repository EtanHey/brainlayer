import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w424: GlassTabPager is the one tab control for BrainBar and VoiceBar. Outside a toolbar (VoiceBar's notch drawers)
/// the default still draws the system's segmented look, with dividers and the system's selected segment; `.automatic`
/// hosts the bar's own glass capsule, glass at rest with no dividers. Icons sit before the title, the pair centred in its
/// segment. Ink tests on the window's own offscreen drawing: no window is ordered in and nothing takes the pointer.
@MainActor
final class GlassTabSharedCapsuleTests: XCTestCase {
    typealias Sheet = GlassTabStateSheetTests

    func testDrawerWithGlassAncestorCanHostItsOwnTextCapsule() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("requires native glass") }
        let drawer = NSGlassEffectView(frame: NSRect(x: 0, y: 0, width: 400, height: 180))
        let content = NSView(frame: drawer.bounds)
        drawer.contentView = content
        let tabs = GlassTabSegmentsView(frame: NSRect(x: 0, y: 0, width: 300, height: 36))
        content.addSubview(tabs)
        let labels = ["Dictations", "Recordings"]
        tabs.configure(labels: labels, accessibilityLabel: "History", controlSize: .large, capsule: .automatic)
        XCTAssertNil(tabs.hostedCapsule)
        tabs.configure(labels: labels, accessibilityLabel: "History", controlSize: .large, capsule: .hosted)
        tabs.layoutSubtreeIfNeeded()
        let capsule = try XCTUnwrap(tabs.hostedCapsule as? NSGlassEffectView)
        XCTAssertTrue(tabs.control.isDescendant(of: capsule))
        XCTAssertTrue(tabs.control.cell is GlassTabCapsuleCell)
        XCTAssertEqual(tabs.intrinsicContentSize.height, 36, accuracy: 0.5)
        tabs.configure(labels: labels, accessibilityLabel: "History", controlSize: .large, capsule: .automatic)
        XCTAssertNil(tabs.hostedCapsule)
    }

    func testExplicitDrawerCapsuleSizesToItsOwnContent() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("requires native glass") }
        let tabs = GlassTabSegmentsView(frame: .zero)
        let labels = ["Dictations", "Recordings"]
        tabs.configure(labels: labels, accessibilityLabel: "History", capsule: .hosted)
        XCTAssertEqual(tabs.control.controlSize, .large)
        XCTAssertEqual(tabs.intrinsicContentSize.height, 36, accuracy: 0.5)
        tabs.configure(labels: labels, accessibilityLabel: "History", capsule: .hosted, capsuleHeight: 1)
        XCTAssertEqual(tabs.intrinsicContentSize.height, tabs.minimumCapsuleHeight, accuracy: 0.5)
        tabs.configure(labels: labels, accessibilityLabel: "Settings", symbols: ["mic", "waveform"], capsule: .hosted)
        XCTAssertEqual(tabs.intrinsicContentSize.height, 46, accuracy: 0.5)
    }

    private static func luminance(_ rep: NSBitmapImageRep, _ x: Int, _ y: Int) -> CGFloat {
        guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return 0 }
        return (c.redComponent + c.greenComponent + c.blueComponent) / 3
    }

    /// The window's drawing of the bar's control rect (2×), the selection hidden or shown.
    private static func draw(_ bar: Sheet.Bar, selection: Bool) throws -> (NSBitmapImageRep, CGRect) {
        bar.frame.layoutSubtreeIfNeeded()
        let tabs = bar.tabs
        // The selection and the hover fill are glass and fill capsules, not dividers: hidden, so only what the control
        // draws is measured.
        let glass = tabs.glassIndicator?.isHidden ?? true, system = tabs.systemIndicator.isHidden
        let hover = tabs.hoverIndicator.isHidden
        if !selection {
            tabs.glassIndicator?.isHidden = true
            tabs.systemIndicator.isHidden = true
            tabs.hoverIndicator.isHidden = true
        }
        defer {
            tabs.glassIndicator?.isHidden = glass
            tabs.systemIndicator.isHidden = system
            tabs.hoverIndicator.isHidden = hover
        }
        let bezel = GlassTabSegmentsView.bezel(of: tabs.control)
        let rect = tabs.control.convert(bezel, to: bar.frame).integral
        let rep = try XCTUnwrap(bar.frame.bitmapImageRepForCachingDisplay(in: rect))
        bar.frame.cacheDisplay(in: rect, to: rep)
        return (rep, rect)
    }

    /// Divider columns: at each inner segment boundary, a column (±2 px) that stands out from the columns 4–6 px either
    /// side across the middle half of the bar, on most rows. Measured with the selection hidden.
    private static func dividers(_ bar: Sheet.Bar) throws -> [Int] {
        let (rep, rect) = try draw(bar, selection: false)
        let scale = CGFloat(rep.pixelsWide) / rect.width
        let bezel = GlassTabSegmentsView.bezel(of: bar.tabs.control)
        let rows = Array(Int(CGFloat(rep.pixelsHigh) * 0.3)..<Int(CGFloat(rep.pixelsHigh) * 0.7))
        var found: [Int] = []
        for segment in bar.tabs.geometry.segments.dropLast() {
            let boundary = Int(((segment.maxX - bezel.minX) * scale).rounded())
            let hits = (boundary - 2...boundary + 2).filter { x in
                guard x - 6 >= 0, x + 6 < rep.pixelsWide else { return false }
                let standing = rows.filter { y in
                    let side = (luminance(rep, x - 5, y) + luminance(rep, x + 5, y)) / 2
                    return abs(luminance(rep, x, y) - side) > 0.04
                }
                return standing.count * 2 > rows.count
            }
            if !hits.isEmpty { found.append(boundary) }
        }
        return found
    }

    /// Fail-first (red at main: `GlassTabCapsule` did not exist, and a bar outside a toolbar could only draw the
    /// system's segmented look): outside a toolbar the default keeps the system's look (dividers, the system's selected
    /// segment), and `.automatic` draws its own glass capsule with no dividers and the glass selection.
    func testOutsideAToolbarTheOwnCapsuleIsGlassWithNoDividers() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let today = try Sheet.hostedBar(appearance, tabs: Sheet.pages, capsule: .system)
            defer { today.window.close(); withExtendedLifetime(today.keep) {} }
            XCTAssertFalse(today.tabs.drawsGlass, "\(appearance.rawValue): off a toolbar the default is the system's look")
            XCTAssertNil(today.tabs.hostedCapsule)
            XCTAssertFalse(today.tabs.systemIndicator.isHidden, "the system's own selected segment")
            let todayDividers = try Self.dividers(today)
            print("[w424] \(appearance.rawValue) .system dividers at px \(todayDividers)")
            XCTAssertFalse(todayDividers.isEmpty, "\(appearance.rawValue): the system's look draws dividers (the rejected look)")

            let own = try Sheet.hostedBar(appearance, tabs: Sheet.pages, capsule: .automatic)
            defer { own.window.close(); withExtendedLifetime(own.keep) {} }
            XCTAssertTrue(own.tabs.hostedCapsule is NSGlassEffectView, "\(appearance.rawValue): its own glass capsule")
            XCTAssertTrue(own.tabs.drawsGlass, "the selection is the system's glass")
            XCTAssertTrue(own.tabs.systemIndicator.isHidden)
            XCTAssertEqual(own.tabs.glassIndicator?.isHidden, false)
            let ownDividers = try Self.dividers(own)
            print("[w424] \(appearance.rawValue) .automatic dividers at px \(ownDividers)")
            XCTAssertEqual(ownDividers, [], "\(appearance.rawValue): no dividers in the bar's own capsule")
            // Glass at rest: the capsule's drawing stands apart from the backdrop around it, near both ends.
            let capsule = try XCTUnwrap(own.tabs.hostedCapsule)
            let rect = capsule.convert(capsule.bounds, to: own.frame).insetBy(dx: -6, dy: -6).integral
            let rep = try XCTUnwrap(own.frame.bitmapImageRepForCachingDisplay(in: rect))
            own.frame.cacheDisplay(in: rect, to: rep)
            let mid = rep.pixelsHigh / 2, outside = Self.luminance(rep, 2, mid)
            let inside = Self.luminance(rep, rep.pixelsWide - 30, mid)
            print("[w424] \(appearance.rawValue) capsule inside \(inside) outside \(outside)")
            XCTAssertGreaterThan(abs(inside - outside), 0.01, "\(appearance.rawValue): the capsule is drawn at rest")
        }
    }

    /// Default sizing: the bar's own capsule is the toolbar's height at large (36 pt), and the selection keeps the
    /// toolbar's concentric 1/8 inset (4.5 pt); a taller capsule (VoiceBar's 38 pt) keeps the same ratio.
    func testTheOwnCapsuleHasTheToolbarsMetrics() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let bar = try Sheet.hostedBar(.darkAqua, tabs: Sheet.pages)
        defer { bar.window.close(); withExtendedLifetime(bar.keep) {} }
        let capsule = try XCTUnwrap(bar.tabs.hostedCapsule)
        XCTAssertEqual(capsule.bounds.height, 36, accuracy: 0.5)
        XCTAssertEqual(bar.tabs.geometry.inset, 4.5, accuracy: 0.25)
        let selection = bar.tabs.indicatorFrame
        XCTAssertEqual(selection.height, 36 - 9, accuracy: 0.5, "concentric: 4.5 pt above and below")
        XCTAssertGreaterThanOrEqual(selection.minX, bar.tabs.geometry.inset - 0.5)

        // VoiceBar's notch rows: a 38 pt capsule, never shorter than 2.4.8's (NotchTabLayout.rowHeight 46 − 8).
        let tall = try Sheet.hostedBar(.darkAqua, tabs: Sheet.settings, capsuleHeight: 38)
        defer { tall.window.close(); withExtendedLifetime(tall.keep) {} }
        // 38 pt is asked for; the icons over titles need their content plus 4.5 pt above and below (w425 P3: never clipped).
        let height = try XCTUnwrap(tall.tabs.hostedCapsule).bounds.height
        XCTAssertGreaterThanOrEqual(height, 38)
        XCTAssertEqual(height, max(38, tall.tabs.minimumCapsuleHeight), accuracy: 0.5)
        XCTAssertEqual(tall.tabs.geometry.inset, 4.5, accuracy: 0.01, "the toolbar's 4.5 pt at any height: concentric")
        XCTAssertEqual(tall.tabs.indicatorFrame.height, height - 9, accuracy: 0.5)
    }

    /// Fail-first (red at main: `GlassTab` had no symbol): each icon sits ABOVE its title (VoiceBar 2.4.8's Settings
    /// row; beside it is the 2.4.9 look Etan rejected), icon and title centred on each other, and the pair centred in
    /// its segment, across and down. The segment keeps its name for VoiceOver.
    func testIconsSitAboveTheTitleAndThePairIsCentred() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let bar = try Sheet.hostedBar(appearance, tabs: Sheet.settings)
            defer { bar.window.close(); withExtendedLifetime(bar.keep) {} }
            XCTAssertEqual(try XCTUnwrap(bar.tabs.hostedCapsule).bounds.height, 46, accuracy: 0.5,
                           "with icons the capsule is 2.4.8's 46 pt row by default, never shorter")
            // The control's own drawing on its own (transparent where it draws nothing): its ink is its alpha, clear of
            // the glass and its rim.
            let control = bar.tabs.control
            let bezel = GlassTabSegmentsView.bezel(of: control)
            let rep = try XCTUnwrap(control.bitmapImageRepForCachingDisplay(in: bezel))
            control.cacheDisplay(in: bezel, to: rep)
            let scale = CGFloat(rep.pixelsWide) / bezel.width
            for (i, segment) in bar.tabs.geometry.segments.enumerated() {
                let title = Sheet.settings[i].title
                let image = try XCTUnwrap(bar.tabs.control.image(forSegment: i), "\(title) has its icon")
                XCTAssertEqual(image.accessibilityDescription, title, "the segment keeps its name")
                XCTAssertEqual(bar.tabs.control.label(forSegment: i), "", "the title is drawn with the icon, under it")
                let blobs = Self.inkRuns(rep, scale: scale, segment: segment, bezel: bezel)
                print("[w424] \(appearance.rawValue) \(title): runs \(blobs.map { "y \($0.rows) x \($0.columns)" })")
                XCTAssertGreaterThanOrEqual(blobs.count, 2, "\(title): an icon and a title, one above the other")
                guard let icon = blobs.first, let text = blobs.last, blobs.count >= 2 else { continue }
                XCTAssertLessThan(icon.rows.upperBound, text.rows.lowerBound, "\(title): the icon is above the title")
                let iconCentre = (icon.columns.lowerBound + icon.columns.upperBound) / 2
                let textCentre = (text.columns.lowerBound + text.columns.upperBound) / 2
                XCTAssertEqual(iconCentre, textCentre, accuracy: 1.5, "\(title): icon centred over its title")
                let left = min(icon.columns.lowerBound, text.columns.lowerBound) - segment.minX
                let right = segment.maxX - max(icon.columns.upperBound, text.columns.upperBound)
                XCTAssertEqual(left, right, accuracy: 2.5, "\(title): the pair centred across its segment")
                let top = icon.rows.lowerBound - segment.minY, bottom = segment.maxY - text.rows.upperBound
                XCTAssertEqual(top, bottom, accuracy: 3, "\(title): the pair centred down the capsule")
            }
        }
    }

    // MARK: Codex review w425 (#1939 at e8f67f02)

    /// A bare bar in a borderless offscreen window (AppKit only), for what the SwiftUI path cannot set.
    private static func bareBar(labels: [String], symbols: [String?] = [], size: NSControl.ControlSize = .large,
                                capsuleHeight: CGFloat? = nil, rightToLeft: Bool = false) throws -> Sheet.Bar {
        let pager = GlassTabPager(count: labels.count)
        let tabs = GlassTabSegmentsView()
        if rightToLeft {
            tabs.userInterfaceLayoutDirection = .rightToLeft
            tabs.control.userInterfaceLayoutDirection = .rightToLeft
        }
        tabs.configure(labels: labels, accessibilityLabel: "Tabs", controlSize: size, symbols: symbols,
                       capsule: .automatic, capsuleHeight: capsuleHeight)
        tabs.attach(pager, now: CACurrentMediaTime)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 900, height: 120), styleMask: [.borderless],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: .darkAqua)
        let root = NSView(frame: NSRect(x: 0, y: 0, width: 900, height: 120))
        window.contentView = root
        root.addSubview(tabs)
        let fit = tabs.intrinsicContentSize
        tabs.frame = NSRect(x: 20, y: 20, width: fit.width, height: fit.height)
        let frame = try XCTUnwrap(root.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        let refit = tabs.intrinsicContentSize
        tabs.frame = NSRect(x: 20, y: 20, width: refit.width, height: refit.height)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        return Sheet.Bar(window: window, frame: frame, tabs: tabs, pager: pager, keep: nil)
    }

    /// w425 P2: right to left, each tab keeps its own frame. AppKit mirrors the segments (segment 0 on the right, the
    /// Codex probe measured 42/76/53 pt against 53/76/42 left to right); the rects were sorted by x and read as segment
    /// indexes, and the drag mapping assumed centres that grow with the index. Now the rects keep the accessibility
    /// children's (segment) order, and the geometry runs in either direction. Offscreen AppKit here does not mirror a
    /// control (neither `userInterfaceLayoutDirection` nor SwiftUI's `layoutDirection` reaches its layout), so the
    /// mirrored layout is given to the geometry directly: segment 0 the rightmost and widest.
    func testRightToLeftKeepsEachTabWithItsOwnFrame() throws {
        let segments = [CGRect(x: 100, y: 0, width: 150, height: 36), CGRect(x: 50, y: 0, width: 50, height: 36),
                        CGRect(x: 0, y: 0, width: 50, height: 36)]
        let geometry = GlassTabSegmentGeometry(segments: segments, fixedInset: 4.5)
        XCTAssertEqual(geometry.direction, -1)
        XCTAssertEqual(geometry.segment(at: 175), 0, "a press on the right lands on the first tab")
        XCTAssertEqual(geometry.segment(at: 25), 2)
        XCTAssertEqual(geometry.indicatorFrame(progress: 0), segments[0].insetBy(dx: 4.5, dy: 4.5), "its own (wide) frame")
        XCTAssertEqual(geometry.centre(forProgress: 0), segments[0].midX, accuracy: 1e-6)
        XCTAssertEqual(geometry.centre(forProgress: 1), segments[1].midX, accuracy: 1e-6)
        XCTAssertLessThan(geometry.centre(forProgress: 0.5), segments[0].midX, "moving on moves left")
        for p in [-0.3, 0, 0.25, 0.5, 1, 1.75, 2, 2.4] {
            XCTAssertEqual(geometry.progress(forCentre: geometry.centre(forProgress: p)), p, accuracy: 1e-6, "round trip at \(p)")
        }
        // A drag to the left from the first tab moves the pager forward, 1:1.
        XCTAssertEqual(geometry.progress(forCentre: segments[0].midX - 50), 50.0 / (segments[0].midX - segments[1].midX), accuracy: 1e-6)
    }

    /// w425 P2: an empty or unknown symbol keeps the tab's title (the label was cleared before the symbol resolved).
    func testAnEmptyOrUnknownSymbolKeepsTheTitle() throws {
        let tabs = GlassTabSegmentsView()
        tabs.configure(labels: ["One", "Two", "Three", "Four"], accessibilityLabel: "Tabs", controlSize: .large,
                       symbols: ["", "gearshape", nil, "no.such.symbol.w424"], capsule: .automatic)
        let control = tabs.control
        XCTAssertEqual(control.label(forSegment: 0), "One", "an empty symbol name: the title stays")
        XCTAssertNil(control.image(forSegment: 0))
        XCTAssertEqual(control.label(forSegment: 1), "", "a real symbol: the title is drawn under it")
        XCTAssertNotNil(control.image(forSegment: 1))
        XCTAssertEqual(control.label(forSegment: 2), "Three")
        XCTAssertEqual(control.label(forSegment: 3), "Four", "an unknown symbol: the title stays")
        XCTAssertNil(control.image(forSegment: 3))
    }

    func testOnlyResolvedIconsIncreaseTheDefaultCapsuleHeight() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let titles = try Self.bareBar(labels: ["One", "Two"], symbols: ["", "no.such.symbol"])
        defer { titles.window.close() }
        XCTAssertEqual(try XCTUnwrap(titles.tabs.hostedCapsule).bounds.height, 36, accuracy: 0.5)

        let settings = try Sheet.hostedBar(.darkAqua, tabs: Sheet.settings)
        defer { settings.window.close(); withExtendedLifetime(settings.keep) {} }
        XCTAssertEqual(try XCTUnwrap(settings.tabs.hostedCapsule).bounds.height, 46, accuracy: 0.5)
    }

    func testTabCountChangesRedrawEveryLabelAfterLayout() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let three = ["One", "Two", "Three"]
        let bar = try Self.bareBar(labels: three)
        defer { bar.window.close() }
        XCTAssertFalse(bar.window.isVisible)
        let control = bar.tabs.control
        control.wantsLayer = true
        let layer = try XCTUnwrap(control.layer)
        // Keep the control's bounds steady so resizing it cannot supply a redraw on its own.
        for labels in [three + ["Four", "Five"], three] {
            bar.tabs.configure(labels: labels, accessibilityLabel: "Tabs", controlSize: .large, capsule: .automatic)
            // Model the early display in refreshSegments when AppKit needs a draw to expose its accessibility rects.
            layer.displayIfNeeded()
            // Call layout before AppKit's subtree pass can consume a newly scheduled draw.
            bar.tabs.layout()
            let segments = bar.tabs.geometry.segments
            XCTAssertEqual(segments.count, labels.count)
            XCTAssertTrue(layer.needsDisplay(), "\(labels.count) tabs: layout queues the next draw")

            // Drain only scheduled drawing. cacheDisplay would force a draw even if layout forgot to request one.
            layer.displayIfNeeded()
            let bezel = GlassTabSegmentsView.bezel(of: control)
            let scale: CGFloat = 2
            let rep = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(ceil(bezel.width * scale)),
                                                    pixelsHigh: Int(ceil(bezel.height * scale)), bitsPerSample: 8,
                                                    samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
            let context = try XCTUnwrap(NSGraphicsContext(bitmapImageRep: rep)).cgContext
            context.scaleBy(x: scale, y: scale)
            context.translateBy(x: -bezel.minX, y: -bezel.minY)
            layer.render(in: context)
            for (label, segment) in zip(labels, segments) {
                XCTAssertNotNil(Self.contentBounds(rep, scale: scale, segment: segment, bezel: bezel,
                                                   flipped: control.isFlipped), "\(labels.count) tabs: \(label) has ink")
            }
        }
    }

    func testPressDragReleaseMovesHoverToTheReleaseTab() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let bar = try Self.bareBar(labels: ["One", "Two", "Three"])
        defer { bar.window.close() }
        let tabs = bar.tabs
        XCTAssertEqual(tabs.geometry.segments.count, 3)
        let first = try XCTUnwrap(tabs.geometry.segments.first).midX
        let last = try XCTUnwrap(tabs.geometry.segments.last).midX
        bar.pager.jump(to: 1)
        tabs.pointerHover(atControlX: first)
        XCTAssertFalse(tabs.hoverIndicator.isHidden, "hover starts on the first tab")
        try Sheet.send(.leftMouseDown, x: first, to: bar)
        try Sheet.send(.leftMouseDragged, x: last, to: bar)
        try Sheet.send(.leftMouseUp, x: last, to: bar)
        // Park selection elsewhere so the hover fill becomes observable when the pager is resting.
        bar.pager.jump(to: 1)
        XCTAssertFalse(tabs.hoverIndicator.isHidden)
        let hoverFrame = tabs.control.convert(tabs.hoverIndicator.bounds, from: tabs.hoverIndicator)
        XCTAssertEqual(hoverFrame.midX, last, accuracy: 0.5)
    }

    /// w425 P2: hover is tracked while another app is active (VoiceBar's notch drawer is a non-activating panel).
    func testHoverIsTrackedWhileAnotherAppIsActive() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let bar = try Self.bareBar(labels: ["One", "Two", "Three"])
        defer { bar.window.close() }
        bar.tabs.updateTrackingAreas()
        let area = try XCTUnwrap(bar.tabs.trackingAreas.first { ($0.owner as AnyObject?) === bar.tabs })
        XCTAssertTrue(area.options.contains(.activeAlways))
        XCTAssertFalse(area.options.contains(.activeInActiveApp))
    }

    /// w425 P3: icon tabs keep their tooltips across the cell swap the first layout makes.
    func testIconTabsKeepTheirTooltipsAcrossTheCellSwap() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let bar = try Self.bareBar(labels: ["One", "Two longer"], symbols: ["gearshape", "waveform"])
        defer { bar.window.close() }
        XCTAssertTrue(bar.tabs.control.cell is GlassTabCapsuleCell, "the first layout swapped the cell")
        XCTAssertEqual(bar.tabs.control.toolTip(forSegment: 0), "One")
        XCTAssertEqual(bar.tabs.control.toolTip(forSegment: 1), "Two longer")
    }

    /// w425 P3: an undersized `capsuleHeight` never clips the content: the capsule is at least the tallest content plus
    /// the selection's inset above and below.
    func testAnUndersizedCapsuleHeightNeverClipsTheContent() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        for size in [NSControl.ControlSize.mini, .large] {
            let bar = try Self.bareBar(labels: ["One", "Two"], symbols: ["gearshape", "waveform"], size: size, capsuleHeight: 1)
            defer { bar.window.close() }
            let image = try XCTUnwrap(bar.tabs.control.image(forSegment: 0))
            let capsule = try XCTUnwrap(bar.tabs.hostedCapsule).bounds
            let inset = GlassTabSegmentsView.capsuleInset(for: size)
            XCTAssertGreaterThanOrEqual(capsule.height, image.size.height + 2 * inset - 0.5, "\(size): the capsule holds it")
            XCTAssertGreaterThanOrEqual(bar.tabs.indicatorFrame.height, image.size.height - 0.5, "\(size): so does the selection")
        }
    }

    /// w425 P3: a selection made at rest (a jump) takes the hover fill off the newly selected tab.
    func testAJumpAtRestTakesTheHoverFillOffTheSelection() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        let bar = try Self.bareBar(labels: ["One", "Two", "Three"])
        defer { bar.window.close() }
        bar.tabs.pointerHover(atControlX: bar.tabs.geometry.segments[1].midX)
        XCTAssertFalse(bar.tabs.hoverIndicator.isHidden, "hovering a tab that is not selected")
        bar.pager.jump(to: 1)
        XCTAssertTrue(bar.tabs.hoverIndicator.isHidden, "the hovered tab is now the selection")
        bar.pager.jump(to: 0)
        XCTAssertFalse(bar.tabs.hoverIndicator.isHidden, "and back when the selection leaves it")
    }

    /// Look round 2 (lead, #1939 at f153dfb4): "Narration" sat about 1 pt above the other titles, because its speaker is
    /// shorter and each icon-and-title image was centred on its own height. Now the row's icons share one box, so in
    /// the 5-tab row every title's cap line (each title starts with a capital) agrees within 0.5 pt: one baseline.
    func testTheTitlesUnderTheIconsShareOneBaseline() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            let bar = try Sheet.hostedBar(appearance, tabs: Sheet.settings)
            defer { bar.window.close(); withExtendedLifetime(bar.keep) {} }
            let control = bar.tabs.control
            let bezel = GlassTabSegmentsView.bezel(of: control)
            let rep = try XCTUnwrap(control.bitmapImageRepForCachingDisplay(in: bezel))
            control.cacheDisplay(in: bezel, to: rep)
            let scale = CGFloat(rep.pixelsWide) / bezel.width
            var capLines: [CGFloat] = []
            for (i, segment) in bar.tabs.geometry.segments.enumerated() {
                let runs = Self.inkRuns(rep, scale: scale, segment: segment, bezel: bezel)
                let title = try XCTUnwrap(runs.last, "\(Sheet.settings[i].title) draws its title")
                XCTAssertGreaterThanOrEqual(runs.count, 2)
                capLines.append(title.rows.lowerBound)
            }
            print("[w424] r3 \(appearance.rawValue) title cap lines \(capLines)")
            let spread = (capLines.max() ?? 0) - (capLines.min() ?? 0)
            XCTAssertLessThanOrEqual(spread, 0.5, "\(appearance.rawValue): every title on one baseline (cap lines \(capLines))")
        }
    }

    /// Look round 1 (lead, #1939 at 0a25394c): in the icon row the selection missed its content (General's ring began at
    /// the capsule's inset with the gear to its right; History's cut through the "H"). Now, for every tab of both rows,
    /// the selection at rest on it holds the tab's whole content (icon and title, or title) with at least 4 pt on every
    /// side, and their centres agree within 1 pt.
    func testTheSelectionHoldsItsContentCentredOnEveryTab() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            for list in [Sheet.pages, Sheet.settings] {
                let bar = try Sheet.hostedBar(appearance, tabs: list)
                defer { bar.window.close(); withExtendedLifetime(bar.keep) {} }
                let control = bar.tabs.control
                let bezel = GlassTabSegmentsView.bezel(of: control)
                let rep = try XCTUnwrap(control.bitmapImageRepForCachingDisplay(in: bezel))
                control.cacheDisplay(in: bezel, to: rep)
                let scale = CGFloat(rep.pixelsWide) / bezel.width
                for (i, segment) in bar.tabs.geometry.segments.enumerated() {
                    let title = list[i].title
                    let content = try XCTUnwrap(Self.contentBounds(rep, scale: scale, segment: segment, bezel: bezel,
                                                                   flipped: control.isFlipped), "\(title) draws")
                    bar.pager.jump(to: i)
                    let selection = bar.tabs.indicatorFrame
                    let margins = (left: content.minX - selection.minX, right: selection.maxX - content.maxX,
                                   bottom: content.minY - selection.minY, top: selection.maxY - content.maxY)
                    print("[w424] r2 \(appearance.rawValue) \(list.count) tabs \(title): selection \(selection) content \(content) margins \(margins)")
                    XCTAssertGreaterThanOrEqual(min(margins.left, margins.right, margins.top, margins.bottom), 4,
                                                "\(title): the selection holds its content with 4 pt on every side")
                    XCTAssertEqual(content.midX, selection.midX, accuracy: 1, "\(title): centred across")
                    // A title alone centres optically on its cap band (baseline to cap height), as AppKit sets it:
                    // a descender ("p" in Backups) hangs below. An icon over a title centres on its whole ink.
                    var midY = content.midY
                    if list[i].symbol == nil {
                        let cap = (control.font ?? NSFont.systemFont(ofSize: NSFont.systemFontSize(for: control.controlSize))).capHeight
                        midY = control.isFlipped ? content.minY + cap / 2 : content.maxY - cap / 2
                    }
                    XCTAssertEqual(midY, selection.midY, accuracy: 1, "\(title): centred down")
                }
            }
        }
    }

    /// The bounds (control coordinates) of what the control draws in a segment: its alpha in the control's own drawing.
    private static func contentBounds(_ rep: NSBitmapImageRep, scale: CGFloat, segment: CGRect, bezel: CGRect,
                                      flipped: Bool) -> CGRect? {
        let lo = max(Int(((segment.minX - bezel.minX) * scale).rounded()), 0)
        let hi = min(Int(((segment.maxX - bezel.minX) * scale).rounded()) - 1, rep.pixelsWide - 1)
        guard lo <= hi else { return nil }
        var minX = Int.max, maxX = Int.min, minRow = Int.max, maxRow = Int.min
        for y in 0..<rep.pixelsHigh {
            for x in lo...hi where (rep.colorAt(x: x, y: y)?.alphaComponent ?? 0) > 0.3 {
                minX = min(minX, x); maxX = max(maxX, x); minRow = min(minRow, y); maxRow = max(maxRow, y)
            }
        }
        guard minX <= maxX else { return nil }
        let x0 = bezel.minX + CGFloat(minX) / scale, x1 = bezel.minX + CGFloat(maxX + 1) / scale
        // Bitmap rows run top-down.
        let top = CGFloat(minRow) / scale, bottom = CGFloat(maxRow + 1) / scale
        let y0 = flipped ? bezel.minY + top : bezel.maxY - bottom
        let y1 = flipped ? bezel.minY + bottom : bezel.maxY - top
        return CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }

    /// No divider in the bar's own capsule in any state: rest, hover, pressed, dragging, mid-swipe, released (the 2.4.9
    /// rows drew hairline dividers; so does the system's look off a toolbar). Measured with the selection hidden, so
    /// only what the control draws is tested.
    func testTheOwnCapsuleDrawsNoDividerInAnyState() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the system's glass exists on macOS 26 and later") }
        for appearance in [NSAppearance.Name.darkAqua, .aqua] {
            for list in [Sheet.pages, Sheet.settings] {
                let bar = try Sheet.hostedBar(appearance, tabs: list)
                defer { bar.window.close(); withExtendedLifetime(bar.keep) {} }
                let control = bar.tabs.control
                func centre(_ p: Double) -> CGFloat { bar.tabs.geometry.centre(forProgress: p) }
                func check(_ state: String) throws {
                    let found = try Self.dividers(bar)
                    XCTAssertEqual(found, [], "\(appearance.rawValue) \(list.count) tabs, \(state): no divider")
                }
                try check("rest")
                bar.tabs.pointerHover(atControlX: centre(1))
                XCTAssertFalse(bar.tabs.hoverIndicator.isHidden, "the hover fill shows on a tab that is not selected")
                try check("hover")
                bar.tabs.pointerHover(atControlX: nil)
                XCTAssertTrue(bar.tabs.hoverIndicator.isHidden)
                bar.pager.jump(to: 1)
                try Sheet.send(.leftMouseDown, x: centre(1), to: bar)
                XCTAssertEqual(control.segmentCell?.pressedSegment, 1)
                try check("pressed")
                try Sheet.send(.leftMouseDragged, x: centre(1) + 4, to: bar)
                try Sheet.send(.leftMouseDragged, x: centre(1.5), to: bar)
                try check("dragging")
                try Sheet.send(.leftMouseUp, x: centre(1.5), to: bar)
                bar.pager.jump(to: 0)
                bar.pager.grab(at: 1)
                bar.pager.drag(to: 0.5, at: 1.05)
                try check("mid-swipe")
                bar.pager.release(at: 1.2)
                if bar.pager.phase != .resting { bar.pager.jump(to: bar.pager.selection) }
                try check("released")
            }
        }
    }

    /// Vertical runs of ink (alpha) in a segment of the control's own drawing, top to bottom, each with its row extent
    /// (from the bezel's top edge, offset by the segment's minY) and column extent in control points.
    private static func inkRuns(_ rep: NSBitmapImageRep, scale: CGFloat,
                                segment: CGRect, bezel: CGRect) -> [(rows: ClosedRange<CGFloat>, columns: ClosedRange<CGFloat>)] {
        let lo = max(Int(((segment.minX - bezel.minX) * scale).rounded()), 0)
        let hi = min(Int(((segment.maxX - bezel.minX) * scale).rounded()) - 1, rep.pixelsWide - 1)
        guard lo < hi else { return [] }
        var inkRows: [(y: Int, xs: [Int])] = []
        for y in 0..<rep.pixelsHigh {
            let xs = (lo...hi).filter { (rep.colorAt(x: $0, y: y)?.alphaComponent ?? 0) > 0.3 }
            if !xs.isEmpty { inkRows.append((y, xs)) }
        }
        var runs: [[(y: Int, xs: [Int])]] = []
        for row in inkRows {
            if let lastRow = runs.last?.last, row.y - lastRow.y <= 1 { runs[runs.count - 1].append(row) } else { runs.append([row]) }
        }
        return runs.filter { $0.count >= 2 }.map { run in
            let xs = run.flatMap(\.xs)
            let minY = CGFloat(run.first?.y ?? 0) / scale, maxY = CGFloat((run.last?.y ?? 0) + 1) / scale
            let minX = CGFloat(xs.min() ?? 0) / scale, maxX = CGFloat((xs.max() ?? 0) + 1) / scale
            return (rows: (segment.minY + minY)...(segment.minY + maxY), columns: (bezel.minX + minX)...(bezel.minX + maxX))
        }
    }
}
