import AppKit
import XCTest
@testable import BrainBar

@MainActor
/// w398's round-2 probes on #1924 (Codex functional re-check), adopted as tests. Probe 5 is adapted to the provisional
/// press (w398 finding 2): a press no longer commits on mouse-down, so it checks the target, no jump, and the commit on
/// the click instead of `selection` right after the press.
final class BrainBarTabsPressCommitTests: XCTestCase {
    private let geometry = GlassTabSegmentGeometry(segments: [
        CGRect(x: 0, y: 0, width: 78.5, height: 36),
        CGRect(x: 78.5, y: 0, width: 84.5, height: 36),
        CGRect(x: 163, y: 0, width: 52.5, height: 36)
    ])

    func testFastDragFromJobsDoesNotRubberBandAtOverview() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        let jobs = geometry.segments[2].midX
        var press = GlassTabSegmentPress.begin(at: jobs, geometry: geometry, pager: pager, time: 0)
        pager.tick(at: 0.008)
        let before = pager.progress
        press.move(to: jobs - 12, geometry: geometry, pager: pager, time: 0.010)
        let after = pager.progress
        print("[w398] fast Jobs-to-Backups drag progress \(before) -> \(after)")
        XCTAssertGreaterThan(after, 0, "A left drag starting on Jobs should not hit Overview's left rubber band")
    }

    func testMouseDownDoesNotCommitThePickerOrAppBeforeMouseUp() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        var committed: [Int] = []
        pager.onSelect = { committed.append($0) }
        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let picker = GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Pages")
        _ = GlassTabSegmentPress.begin(at: geometry.segments[2].midX, geometry: geometry, pager: pager, time: 0)
        XCTAssertEqual(picker.accessibilitySelection.wrappedValue, 0, "The picker retains the committed selection while the mouse is down")
        for step in 1...120 { pager.tick(at: Double(step) / 120) }
        XCTAssertEqual(committed, [], "The app must not commit an unconfirmed click")
    }

    func testClosingTheWindowClearsItsPressSwell() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("glass toolbar") }
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        let (window, toolbar) = TabInk.makeWindow(store: store, appearance: .darkAqua, content: false)
        defer { withExtendedLifetime(toolbar) {} }
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        frame.layoutSubtreeIfNeeded()
        let tabs = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: frame))
        let rest = tabs.indicatorFrame
        let point = tabs.control.convert(NSPoint(x: rest.midX, y: rest.midY), to: nil)
        let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: point, modifierFlags: [],
                                                    timestamp: CACurrentMediaTime(), windowNumber: window.windowNumber,
                                                    context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
        tabs.control.mouseDown(with: down)
        XCTAssertTrue(tabs.isPressed)
        XCTAssertGreaterThan(tabs.indicatorFrame.height, GlassTabSegmentsView.bezel(of: tabs.control).height)
        window.close()
        XCTAssertFalse(tabs.isPressed, "Closing cancels the press without mouse-up")
        XCTAssertEqual(tabs.indicatorFrame, rest)
    }

    func testBackToBackLayoutMeasuresTheLatestBadgeGeometry() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("glass toolbar") }
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        let (window, toolbar) = TabInk.makeWindow(store: store, appearance: .darkAqua, content: false)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let frame = try XCTUnwrap(window.contentView?.superview)
        frame.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.3))
        frame.layoutSubtreeIfNeeded()
        let tabs = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: frame))
        XCTAssertTrue(tabs.drawsGlass)
        func layout(_ number: String) {
            tabs.configure(labels: ["Overview", "Backups " + number, "Jobs"], accessibilityLabel: "Pages",
                           controlSize: tabs.control.controlSize)
            tabs.setFrameSize(tabs.intrinsicContentSize)
            tabs.layout()
        }
        layout("9999")
        let first = tabs.geometry.segments
        layout("999999999")
        let second = tabs.geometry.segments
        XCTAssertNotEqual(first, second, "the second layout supersedes the first pending measurement")
        RunLoop.main.run(until: Date().addingTimeInterval(0.15))
        let current = tabs.geometry
        let currentInk = try XCTUnwrap(tabs.labelInk(segments: current.segments))
        let expected = current.restFrames(labelInk: currentInk, in: GlassTabSegmentsView.bezel(of: tabs.control))
        print("[w398] badge expected \(expected), got \(current.rests)")
        XCTAssertEqual(current.rests, expected)
    }

    func testRetargetAnExistingSettleThenReleaseWithUnderThreePointsOfTravel() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        pager.select(2, at: 0)
        pager.tick(at: 0.008)
        let progressBeforePress = pager.progress
        let backups = geometry.segments[1].midX
        var press = GlassTabSegmentPress.begin(at: backups, geometry: geometry, pager: pager, time: 0.009)
        XCTAssertEqual(pager.selection, 2, "the press itself commits nothing")
        XCTAssertEqual(pager.springTarget, 1, "the spring heads for the pressed tab")
        XCTAssertEqual(pager.progress, progressBeforePress, accuracy: 1e-9)
        pager.tick(at: 0.010)
        let beforeMove = pager.progress
        press.move(to: backups + 2.5, geometry: geometry, pager: pager, time: 0.011)
        XCTAssertEqual(pager.progress, beforeMove, accuracy: 1e-9, "no jump: the spring keeps heading for the pointer")
        press.end(at: CGPoint(x: backups + 2.5, y: 18), bounds: CGRect(x: 0, y: 0, width: 215.5, height: 36),
                  geometry: geometry, pager: pager, time: 0.4)
        XCTAssertEqual(pager.selection, 1, "the small move still selects the clicked tab")
    }

    /// The M1 round-2 recording (w397, at 18f145ae): at rest on Overview, press Backups and drag straight on to Jobs
    /// with no hold, then let go. It settled on Backups (only after a 0.45 s hold did it reach Jobs). The release now
    /// lands where the pointer put the selection, and the pages chase the pointer the whole way, never backwards.
    func testAnImmediatePressDragFromBackupsToJobsLandsOnJobs() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        var committed: [Int] = []
        pager.onSelect = { committed.append($0) }
        let backups = geometry.segments[1].midX, jobs = geometry.segments[2].midX
        var press = GlassTabSegmentPress.begin(at: backups, geometry: geometry, pager: pager, time: 0)
        var seen: [Double] = []
        // 0.4 s from Backups' centre to Jobs' centre, one pointer event per 120 Hz frame, no hold.
        for step in 1...48 {
            let t = Double(step) / 120
            pager.tick(at: t)
            press.move(to: backups + (jobs - backups) * CGFloat(step) / 48, geometry: geometry, pager: pager, time: t)
            seen.append(pager.progress)
        }
        XCTAssertEqual(committed, [], "nothing is selected while the button is down")
        press.end(at: CGPoint(x: jobs, y: 18), bounds: CGRect(x: 0, y: 0, width: 215.5, height: 36), geometry: geometry,
                  pager: pager, time: 0.41)
        var t = 0.41
        while pager.phase != .resting, t < 3 { t += 1.0 / 120; pager.tick(at: t) }
        XCTAssertEqual(pager.selection, 2, "the drag lands on Jobs")
        XCTAssertEqual(pager.progress, 2)
        XCTAssertEqual(committed, [2])
        XCTAssertEqual(seen, seen.sorted(), "the pages chase the pointer one way")
        XCTAssertGreaterThan(seen.last ?? 0, 1, "and are past Backups by the time the pointer reaches Jobs")
    }

    /// The M1 round-3 clip (w403): at rest on Overview, press Jobs, move 55 pt straight down (x fixed), let go. Jobs was
    /// committed: the vertical drag events let the spring "catch up" and the drag take hold, so the release committed
    /// it. Driven through the control's real mouse handlers (events built in-process; nothing posted, no window
    /// ordered in), with the spring ticking between events.
    func testAReleaseStraightBelowTheBarCommitsNothingThroughTheRealHandlers() throws {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        var committed: [Int] = []
        pager.onSelect = { committed.append($0) }
        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let (window, host) = BrainBarTabsFollowSwipeTests.windowed(GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Pages").fixedSize())
        defer { window.close() }
        BrainBarPageTabInkTests.applyUpdates(host)
        let view = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: host))
        let control = view.control
        let jobs = try XCTUnwrap(view.geometry.segments.last)
        let start = CACurrentMediaTime()
        func event(_ type: NSEvent.EventType, down: CGFloat, at step: Int) throws -> NSEvent {
            let y = control.isFlipped ? jobs.midY + down : jobs.midY - down
            return try XCTUnwrap(NSEvent.mouseEvent(with: type, location: control.convert(NSPoint(x: jobs.midX, y: y), to: nil),
                                                    modifierFlags: [], timestamp: start + Double(step) / 60,
                                                    windowNumber: window.windowNumber, context: nil, eventNumber: step,
                                                    clickCount: 1, pressure: type == .leftMouseUp ? 0 : 1))
        }
        control.mouseDown(with: try event(.leftMouseDown, down: 0, at: 0))
        for step in 1...40 {
            pager.tick(at: start + Double(step) / 60)
            control.mouseDragged(with: try event(.leftMouseDragged, down: 55 * CGFloat(min(step, 10)) / 10, at: step))
        }
        XCTAssertEqual(pager.selection, 0, "still Overview while the button is down below the bar")
        control.mouseUp(with: try event(.leftMouseUp, down: 55, at: 41))
        for step in 42...200 { pager.tick(at: start + Double(step) / 60) }
        XCTAssertEqual(pager.selection, 0, "the release below the bar keeps Overview")
        XCTAssertEqual(pager.progress, 0, "and the pages are back on it")
        XCTAssertEqual(committed, [], "nothing was handed to the app")
    }

    /// Reduce Motion (w403 minor): a settle dissolves straight from the page it started on to its target; a click
    /// Overview → Jobs never shows Backups.
    func testUnderReduceMotionAClickDissolvesStraightToItsTarget() {
        for progress in stride(from: 0.0, through: 2.0, by: 0.25) {
            let backups = NDPageStrip.reduceMotionOpacity(1, progress: progress, phase: .settling, origin: 0, target: 2)
            XCTAssertEqual(backups, 0, "p \(progress): Backups never shows")
            let overview = NDPageStrip.reduceMotionOpacity(0, progress: progress, phase: .settling, origin: 0, target: 2)
            let jobs = NDPageStrip.reduceMotionOpacity(2, progress: progress, phase: .settling, origin: 0, target: 2)
            XCTAssertEqual(overview + jobs, 1, accuracy: 1e-9, "p \(progress): one dissolve")
        }
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(1, progress: 0.7, phase: .tracking, origin: 0, target: 0), 0.7,
                       accuracy: 1e-9, "while the fingers hold the pages, neighbours cross-fade by distance")
    }

    /// CodeRabbit (#1924, GlassTabPager.swift:260): with a `commitDistance`, a settle toward Backups that a press on
    /// Jobs takes over must not hand Backups to the app as the spring passes it on its way to the press's target.
    func testNoArrivalCommitWhileAPressPreviewIsPending() {
        let pager = GlassTabPager(count: 3, commitDistance: 0.25)
        pager.isLive = { true }
        var committed: [Int] = []
        pager.onSelect = { committed.append($0) }
        pager.select(1, at: 0)
        var t = 0.0
        while pager.progress < 0.6, t < 1 { t += 1.0 / 120; pager.tick(at: t) }
        pager.preview(position: 2, at: t)  // what a press on Jobs does
        for _ in 0..<60 { t += 1.0 / 120; pager.tick(at: t) }
        XCTAssertGreaterThan(pager.progress, 1.25, "the spring went past Backups toward Jobs")
        XCTAssertEqual(committed, [], "nothing is handed to the app while the press is pending")
    }

    /// CodeRabbit (GlassTabPager.swift:945): under Reduce Motion a settle draws the selection on its target at once; a
    /// press on that drawn selection takes hold of it instead of starting a preview.
    func testUnderReduceMotionAPressOnTheShownSelectionTakesHold() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        pager.reduceMotion = true
        pager.select(2, at: 0)
        XCTAssertLessThan(pager.progress, 1, "the pages are still cross-fading from Overview")
        _ = GlassTabSegmentPress.begin(at: geometry.segments[2].midX, geometry: geometry, pager: pager, time: 0.01)
        XCTAssertNil(pager.provisionalTarget, "a press on the drawn selection is not a press on another tab")
        XCTAssertEqual(pager.phase, .tracking, "it takes hold")
    }

    /// CodeRabbit (GlassTabPager.swift:972): press Jobs from Overview, let the spring arrive, drag 12 pt past Jobs'
    /// centre: the clamped spring has caught up, so the drag takes hold (and the rubber band and release rule apply).
    func testADragPastTheLastTabCatchesUpAndTracks() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        let jobs = geometry.segments[2].midX
        var press = GlassTabSegmentPress.begin(at: jobs, geometry: geometry, pager: pager, time: 0)
        var t = 0.0
        while t < 1 { t += 1.0 / 120; pager.tick(at: t) }
        XCTAssertEqual(pager.progress, 2, accuracy: 0.001)
        press.move(to: jobs + 12, geometry: geometry, pager: pager, time: t + 0.01)
        XCTAssertEqual(pager.phase, .tracking, "caught up at the end: the drag holds the pages")
        XCTAssertGreaterThan(pager.progress, 2, "past the end, under the rubber band")
    }

    /// CodeRabbit (GlassTabPager.swift:1496, MAJOR): a press before the segments' rects are known (before macOS 26 they
    /// can be missing after the first layout) re-reads them and still selects the pressed tab. Through the control's
    /// real mouse handlers, events built in-process.
    func testAPressBeforeTheSegmentsAreKnownStillSelects() throws {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { false }
        let tabs = ["Overview", "Backups", "Jobs"].map { GlassTab(title: $0, spokenLabel: $0) }
        let (window, host) = BrainBarTabsFollowSwipeTests.windowed(GlassTabSegments(pager: pager, tabs: tabs, accessibilityLabel: "Pages").fixedSize())
        defer { window.close() }
        BrainBarPageTabInkTests.applyUpdates(host)
        let view = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: host))
        let backups = try XCTUnwrap(view.geometry.segments.indices.contains(1) ? view.geometry.segments[1] : nil)
        view.forgetSegmentsForTesting()
        XCTAssertTrue(view.geometry.segments.isEmpty)
        let point = view.control.convert(NSPoint(x: backups.midX, y: backups.midY), to: nil)
        func event(_ type: NSEvent.EventType) throws -> NSEvent {
            try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [], timestamp: CACurrentMediaTime(),
                                             windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1,
                                             pressure: type == .leftMouseUp ? 0 : 1))
        }
        view.control.mouseDown(with: try event(.leftMouseDown))
        view.control.mouseUp(with: try event(.leftMouseUp))
        XCTAssertEqual(pager.selection, 1, "the click on Backups is not lost")
    }

    /// CodeRabbit (NDWindow.swift:219): under Reduce Motion, a press preview whose target still rounds to the page the
    /// settle started on keeps that page shown (it is one page, not two fade ends).
    func testUnderReduceMotionAPreviewThatRoundsToItsOriginKeepsThePage() {
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(0, progress: 0.02, phase: .settling, origin: 0, target: 0.25), 1)
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(1, progress: 0.02, phase: .settling, origin: 0, target: 0.25), 0)
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(2, progress: 0.02, phase: .settling, origin: 0, target: 0.25), 0)
        XCTAssertEqual(NDPageStrip.reduceMotionOpacity(2, progress: 1.0, phase: .settling, origin: 0, target: 2), 0.5,
                       accuracy: 1e-9, "a distinct target still dissolves")
    }

    /// w398 (2): a press on another tab let go off the bar with no drag leaves no committed page: the spring goes back.
    func testAPressLetGoOffTheBarCommitsNothing() {
        let pager = GlassTabPager(count: 3)
        pager.isLive = { true }
        var committed: [Int] = []
        pager.onSelect = { committed.append($0) }
        let press = GlassTabSegmentPress.begin(at: geometry.segments[2].midX, geometry: geometry, pager: pager, time: 0)
        for step in 1...30 { pager.tick(at: Double(step) / 120) }
        XCTAssertGreaterThan(pager.progress, 0, "the spring was heading for Jobs")
        press.end(at: CGPoint(x: geometry.segments[2].midX, y: 120), bounds: CGRect(x: 0, y: 0, width: 215.5, height: 36),
                  geometry: geometry, pager: pager, time: 0.3)
        for step in 37...240 { pager.tick(at: Double(step) / 120) }
        XCTAssertEqual(pager.selection, 0)
        XCTAssertEqual(pager.progress, 0, "back on Overview")
        XCTAssertEqual(pager.phase, .resting)
        XCTAssertEqual(committed, [], "nothing was handed to the app")
    }

    func testChangingAppearanceKeepsTheSameWindowCentred() throws {
        guard #available(macOS 26.0, *) else { throw XCTSkip("glass toolbar") }
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .overview)
        let (window, toolbar) = TabInk.makeWindow(store: store, appearance: .darkAqua, content: false)
        defer { window.close(); withExtendedLifetime(toolbar) {} }
        let frame = try XCTUnwrap(window.contentView?.superview)
        for appearance in [NSAppearance.Name.darkAqua, .aqua, .darkAqua] {
            window.appearance = NSAppearance(named: appearance)
            frame.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.3))
            frame.layoutSubtreeIfNeeded()
            let tabs = try XCTUnwrap(BrainBarTabsGlassRenderTests.find(GlassTabSegmentsView.self, in: frame))
            let geometry = tabs.geometry
            let ink = try XCTUnwrap(tabs.labelInk(segments: geometry.segments))
            let expected = geometry.restFrames(labelInk: ink, in: GlassTabSegmentsView.bezel(of: tabs.control))
            XCTAssertEqual(geometry.rests, expected, "same-window switch to \(appearance.rawValue)")
        }
    }
}
