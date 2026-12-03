import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// The Activity range switch (1 h, 3 h, 24 h) on the system's segmented control (w382; Etan, 30 Nov: Apple's native
/// glass controls, not hand-drawn pills). w316 had drawn it as the page tabs' glass pill (`GlassTabBar`), so once the
/// page tabs moved to the system control (#1920) Overview showed two selection styles. Offscreen hosting views only.
@MainActor
final class BrainBarRangeSwitchGlassTests: XCTestCase {
    private func store(_ range: NDRange = .hour) -> NDStore {
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        store.range = range
        return store
    }

    private func host<V: View>(_ view: V) -> NSHostingView<V> {
        let host = NSHostingView(rootView: view)
        host.frame = NSRect(x: 0, y: 0, width: 400, height: 40)
        host.layoutSubtreeIfNeeded()
        return host
    }

    private func segmentedControls(in view: NSView) -> [NSSegmentedControl] {
        (view as? NSSegmentedControl).map { [$0] } ?? view.subviews.flatMap(segmentedControls(in:))
    }

    /// The one control a hosted switch holds.
    private func hostedControl(_ s: NDStore) throws -> (NSHostingView<NDRangeControl>, NSSegmentedControl) {
        let hosted = host(NDRangeControl(store: s))
        let controls = segmentedControls(in: hosted)
        XCTAssertEqual(controls.count, 1, "the range switch is one system segmented control")
        return (hosted, try XCTUnwrap(controls.first, "no NSSegmentedControl in the range switch"))
    }

    /// SwiftUI applies a store change to the hosted control on its next update pass.
    private func settle(_ hosted: NSView) {
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.05))
        hosted.layoutSubtreeIfNeeded()
    }

    // MARK: The switch is the system's control

    /// Plain labels on AppKit's own control: no drawn images, no custom widths, small size, segments sized to their
    /// labels, one selection. Red on 13c3a251 (main): the hosted switch was the hand-drawn `GlassTabBar`, with no
    /// NSSegmentedControl in it.
    func testTheRangeSwitchIsTheSystemSegmentedControl() throws {
        let s = store(.threeHours)
        let (hosted, control) = try hostedControl(s)
        XCTAssertEqual(control.segmentCount, 3)
        XCTAssertEqual((0..<3).map { control.label(forSegment: $0) }, ["1 h", "3 h", "24 h"])
        XCTAssertTrue((0..<3).allSatisfy { control.image(forSegment: $0) == nil }, "AppKit draws the labels, no images")
        XCTAssertTrue((0..<3).allSatisfy { control.width(forSegment: $0) == 0 }, "no fixed widths: AppKit sizes segments")
        XCTAssertEqual(control.trackingMode, .selectOne)
        XCTAssertEqual(control.segmentStyle, .automatic, "the system's style: glass on macOS 26, the standard look before")
        XCTAssertEqual(control.segmentDistribution, .fit, "segments sized to their labels")
        XCTAssertEqual(control.controlSize, .small)
        XCTAssertEqual(control.font?.pointSize, 11, "11 pt labels, as before")
        XCTAssertEqual(control.selectedSegment, 1, "3 h selected")
        XCTAssertEqual(control.accessibilityLabel(), "Range", "VoiceOver: a radio group named Range")
        print("[w436-range-size] fitting \(hosted.fittingSize) intrinsic \(control.intrinsicContentSize)")
        XCTAssertGreaterThan(hosted.fittingSize.width, 0, "the hosted switch takes its own width")
        XCTAssertLessThanOrEqual(hosted.fittingSize.height, 22, "fits the heading's 22 pt row")
        // The page tabs' look: a capsule, and the tabs role's neutral concentric selection where AppKit has it (27),
        // else the neutral selection colour (never the accent's).
        if #available(macOS 26.0, *) { XCTAssertEqual(control.borderShape, .capsule) }
        if control.responds(to: NSSelectorFromString("role")) {
            XCTAssertEqual(control.value(forKey: "role") as? Int, GlassTabSegmentedControl.tabsRole, "the tabs role")
        } else {
            XCTAssertEqual(control.selectedSegmentBezelColor, .unemphasizedSelectedContentBackgroundColor)
        }
    }

    /// The switch never changes size with the selection, so nothing beside it moves.
    func testTheSwitchKeepsItsSizeAcrossSelections() throws {
        var sizes: [CGSize] = []
        for range in NDRange.allCases {
            let (hosted, control) = try hostedControl(store(range))
            XCTAssertEqual(control.selectedSegment, NDRange.allCases.firstIndex(of: range))
            sizes.append(hosted.fittingSize)
        }
        for size in sizes { XCTAssertEqual(size, sizes[0], "the switch never changes size with the selection") }
    }

    // MARK: Selecting a range

    /// A click commits at once: the control's own selection is the store's range on the same turn (no pill travels
    /// any more, so nothing to wait for). The chart's own wait for the picked range's wave is
    /// `BrainBarRangeSwitchWaitTests`.
    func testAClickSetsTheRangeAtOnce() throws {
        let s = store(.hour)
        let (hosted, control) = try hostedControl(s)
        for (index, range) in [(2, NDRange.day), (1, .threeHours), (0, .hour)] {
            control.selectedSegment = index
            _ = control.sendAction(control.action, to: control.target)
            XCTAssertEqual(s.range, range, "the click's own turn")
            settle(hosted)
            XCTAssertEqual(control.selectedSegment, index, "the control keeps the pick")
        }
    }

    /// A click on the range already shown publishes nothing: no observer of the store re-evaluates for it.
    func testAClickOnTheShownRangePublishesNothing() throws {
        let s = store(.threeHours)
        let (_, control) = try hostedControl(s)
        var publications = 0
        let sink = s.objectWillChange.sink { publications += 1 }
        defer { sink.cancel() }
        control.selectedSegment = 1
        _ = control.sendAction(control.action, to: control.target)
        XCTAssertEqual(publications, 0)
        XCTAssertEqual(s.range, .threeHours)
    }

    /// A range set anywhere else (the capture driver, a test, a menu) moves the selection.
    func testARangeSetElsewhereMovesTheSelection() throws {
        let s = store(.hour)
        let (hosted, control) = try hostedControl(s)
        s.range = .day
        settle(hosted)
        XCTAssertEqual(control.selectedSegment, 2)
        s.range = .hour
        settle(hosted)
        XCTAssertEqual(control.selectedSegment, 0)
    }

    /// The page tabs keep their contract: no commit distance, the page reaches the store only at true rest.
    func testThePageTabsStillCommitAtTrueRest() {
        let s = store(.hour)
        XCTAssertNil(s.tabs.commitDistance)
        s.tabs.isLive = { true }
        var time = 7.0
        s.tabs.select(2, at: time)
        while s.tabs.phase != .resting {
            XCTAssertEqual(s.page, .overview, "no page commit before true rest (progress \(s.tabs.progress))")
            time += 1.0 / 120
            s.tabs.tick(at: time)
        }
        XCTAssertEqual(s.page, .jobs)
    }

    // MARK: Ink (offscreen, 2×)

    /// The control as the Activity heading draws it, measured from pixels: AppKit's own capsule, the room before "1 h"
    /// equal to the room after "24 h" (±1 px at 2×), and the switch the only thing drawn there. The selection sits on
    /// the middle range, so both outer labels are plain ink. macOS 26+: before 26 there is no capsule `borderShape`, and
    /// the plain pre-glass control is not this test's subject (CI's macos-15 runner measured 12 vs 14 px there).
    func testTheSwitchDrawsEvenEndsOnTheSystemCapsule() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("the capsule borderShape exists on macOS 26 and later") }
        for (suffix, appearance) in NDRenderHarness.appearances {
            let s = store(.threeHours)
            let (hosted, _) = try hostedControl(s)
            let size = hosted.fittingSize
            let pad: CGFloat = 8
            let canvas = NSSize(width: size.width + 2 * pad, height: size.height + 2 * pad)
            let rep = try NDRenderHarness.host(NDRangeControl(store: s).padding(pad).frame(width: canvas.width,
                                                                                            height: canvas.height)
                                                   .background(ND.bg), size: canvas, appearance: appearance)
            let ink = try XCTUnwrap(RangeInk(rep), "\(suffix): nothing drawn")
            let leading = ink.labels.lowerBound - ink.capsule.lowerBound
            let trailing = ink.capsule.upperBound - ink.labels.upperBound
            print("[w382-range-ink] \(suffix): capsule x \(ink.capsule) labels x \(ink.labels) ends \(leading)/\(trailing) px")
            XCTAssertGreaterThan(leading, 4, "\(suffix): the capsule holds room before the first label")
            XCTAssertLessThanOrEqual(abs(leading - trailing), 1, "\(suffix): even ends (\(leading) vs \(trailing) px)")
            // Everything drawn lies within the control's own frame plus AppKit's rim and shadow (measured 4-5 px a side
            // at 2×): no wider drawn track around it.
            XCTAssertLessThanOrEqual(ink.capsule.count, Int(size.width * 2) + 12,
                                     "\(suffix): drawn \(ink.capsule.count) px inside a \(size.width * 2) px control")
        }
    }

    // MARK: Renders (offscreen)

    /// The Activity block with each range selected, dark and light. `BRAINBAR_W316_RENDER_DIR` writes the PNGs and the
    /// state table; `BRAINBAR_W316_RENDER_PREFIX` names the side (before / after).
    func testRangeSwitchRenders() throws {
        guard let dir = ProcessInfo.processInfo.environment["BRAINBAR_W316_RENDER_DIR"] else { return }
        let prefix = ProcessInfo.processInfo.environment["BRAINBAR_W316_RENDER_PREFIX"] ?? "after"
        let url = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        var table = ["| side | appearance | range | control size (pt) |", "|---|---|---|---|"]
        for (suffix, appearance) in NDRenderHarness.appearances {
            for range in NDRange.allCases {
                let s = store(range)
                _ = try NDRenderHarness.activity(s, hover: nil, name: "\(prefix)-activity-\(range.rawValue)-\(suffix)",
                                                 appearance: appearance, in: url)
                let fitted = host(NDRangeControl(store: s)).fittingSize
                table.append("| \(prefix) | \(suffix) | \(range.label) | \(fitted.width) × \(fitted.height) |")
            }
        }
        try table.joined(separator: "\n").write(to: url.appendingPathComponent("\(prefix)-state-table.md"), atomically: true,
                                                 encoding: .utf8)
    }
}

/// Columns of a 2× render of the switch on the window background: where anything differs from the background (the
/// capsule), and where the label ink is (strong contrast against the background, within the capsule's middle rows).
struct RangeInk {
    let capsule: ClosedRange<Int>
    let labels: ClosedRange<Int>

    init?(_ rep: NSBitmapImageRep) {
        func rgb(_ x: Int, _ y: Int) -> (Double, Double, Double) {
            guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { return (0, 0, 0) }
            return (c.redComponent, c.greenComponent, c.blueComponent)
        }
        let bg = rgb(1, 1)
        func diff(_ x: Int, _ y: Int) -> Double {
            let c = rgb(x, y)
            return max(abs(c.0 - bg.0), abs(c.1 - bg.1), abs(c.2 - bg.2))
        }
        let w = rep.pixelsWide, h = rep.pixelsHigh
        var any: [Int] = []
        var rows: [Int] = []
        for x in 0..<w {
            var hit = false
            for y in 0..<h where diff(x, y) > 3.0 / 255 { hit = true; rows.append(y) }
            if hit { any.append(x) }
        }
        guard let x0 = any.first, let x1 = any.last, let y0 = rows.min(), let y1 = rows.max() else { return nil }
        // Labels: the middle half of the capsule's height, pixels at least 40 % off the background.
        let band = (y0 + (y1 - y0) / 4)...(y1 - (y1 - y0) / 4)
        var ink: [Int] = []
        for x in x0...x1 where band.contains(where: { diff(x, $0) > 0.4 }) { ink.append(x) }
        guard let i0 = ink.first, let i1 = ink.last else { return nil }
        capsule = x0...x1
        labels = i0...i1
    }
}
