import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// When the window measures its pages, on the controller's real path: a store publication, the observer, the fit. Counted
/// in layouts (`NDPageHeightProbe`); one measuring pass over the three pages is at most three. No window is ever shown.
@MainActor
final class BrainBarPageHeightTests: XCTestCase {
    private typealias Fixture = BrainBarDesignFixture
    private var layouts: [NDPage] = []
    private var passes: Int { layouts.filter { $0 == .overview }.count }

    override func tearDown() async throws {
        await MainActor.run {
            NDPageHeightProbe.measured = nil
            NDWindowSizing.perPageHeights = false
        }
    }

    private func makeController() -> BrainBarDashboardPanelController {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let suite = "BrainBarPageHeightTests." + UUID().uuidString
        addTeardownBlock { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let controller = BrainBarDashboardPanelController(
            workspace: BrainBarRecordingWorkspace(), runtime: BrainBarRuntime(),
            frameStore: BrainBarWindowFrameStore(defaults: UserDefaults(suiteName: suite)!,
                                                 key: BrainBarDashboardPanelController.frameDefaultsKey))
        controller.visibleHeightOverride = 2000
        controller.reduceMotionForTesting = true
        // No test here reads this Mac's backup logs.
        controller.newDesignStore.readHistory = { _, _, _ in
            (.unread, BrainBarBackupSources.Paths.live(databasePath: "/nonexistent/brainbar-page-height.db"))
        }
        publish(Fixture.inputs(.calm), to: controller)
        controller.fitPage(controller.newDesignStore.page)
        NDPageHeightProbe.measured = { [weak self] page in self?.layouts.append(page) }
        layouts = []
        return controller
    }

    private func publish(_ inputs: NDInputs, to controller: BrainBarDashboardPanelController) {
        controller.newDesignStore.setInputsForTesting(inputs)
    }

    /// One turn of the app's event loop: the observer's coalesced refit has run when this returns (it was queued before
    /// `ran`; a turn counted in time alone can end first), and what it autoreleased is let go. (Without the pool every
    /// hosting view ever measured would live on and answer each publication.)
    private func turn(_ seconds: TimeInterval = 0.001) {
        var ran = false
        Task { @MainActor in ran = true }
        autoreleasepool {
            let end = Date(timeIntervalSinceNow: seconds), giveUp = Date(timeIntervalSinceNow: 10)
            while !ran || Date() < end, Date() < giveUp { RunLoop.main.run(mode: .default, before: max(end, Date(timeIntervalSinceNow: 0.001))) }
        }
        XCTAssertTrue(ran, "the event loop did not turn")
    }

    private func shownHeight(_ controller: BrainBarDashboardPanelController) -> CGFloat {
        controller.windowForTesting.contentRect(forFrameRect: controller.windowForTesting.frame).height
    }

    /// The height a fresh measurement gives now, outside the count.
    private func freshHeight(_ controller: BrainBarDashboardPanelController) -> CGFloat {
        let probe = NDPageHeightProbe.measured
        NDPageHeightProbe.measured = nil
        defer { NDPageHeightProbe.measured = probe }
        return autoreleasepool {
            NDPageHeight.fitted(controller.newDesignStore, page: controller.newDesignStore.page,
                                screen: controller.fitScreenHeight, titleBarHeight: controller.fitTitleBarHeight)
        }
    }

    /// What the store publishes all day: another minute of traffic, another count, a later clock.
    private func ordinary(_ step: Int) -> NDInputs {
        var next = Fixture.ticked(Fixture.inputs(.calm), step: step % 50)
        next.memories = 297_412 + step
        next.watcherHeartbeatAgeS = Double(step % 40)
        next.savesWaiting = step % 3
        return next
    }

    func testFiveHundredPublicationsThatChangeNoHeightMeasureNothing() {
        let controller = makeController()
        let height = shownHeight(controller)
        for step in 0..<500 {
            publish(ordinary(step), to: controller)
            turn()
        }
        print("page-height layouts for 500 publications: \(layouts.count), passes: \(passes)")
        XCTAssertLessThanOrEqual(passes, 1)
        XCTAssertLessThanOrEqual(layouts.count, 3)
        XCTAssertEqual(shownHeight(controller), height)
        XCTAssertEqual(freshHeight(controller), height, accuracy: 20.5, "AppKit may add up to 20 pt of toolbar to the frame")
    }

    /// A single change, after a pause, is measured once and fitted in the turn that publishes it, though nobody can see the
    /// window. No part of it is on screen, and it is never uncovered here; `animatesPageSwitchForTesting` has the
    /// controller take it as open behind others, so its height moves as an open one's.
    func testASingleChangeFitsAnUnseenWindowOnceInItsTurn() {
        for covered in [true, false] {
            let name = covered ? "covered" : "closed"
            let controller = makeController()
            let window = controller.windowForTesting
            var resizes = 0
            if covered {
                controller.animatesPageSwitchForTesting = true
                controller.reduceMotionForTesting = false
                controller.pageFrameAnimatorForTesting = { target, _, _, finish in
                    resizes += 1
                    window.setFrame(target, display: false)
                    finish()
                }
            }
            XCTAssertFalse(window.occlusionState.contains(.visible), name)
            let before = shownHeight(controller)
            turn(0.3) // past the interval since the first measurement, so this change is no stream
            XCTAssertEqual(layouts.count, 0, name)

            publish(Fixture.inputs(.twoFaults), to: controller)
            turn()
            XCTAssertEqual(passes, 1, "\(name): one changed fact, one measurement")
            let height = shownHeight(controller)
            XCTAssertGreaterThan(height, before, name)
            XCTAssertEqual(height - before, freshHeight(controller) - calmHeight(controller), accuracy: 0.5, name)

            for step in 1...20 {
                var next = Fixture.inputs(.twoFaults)
                next.memories = 297_412 + step
                publish(next, to: controller)
                turn()
            }
            XCTAssertEqual(passes, 1, "\(name): another count measures nothing")
            XCTAssertEqual(shownHeight(controller), height, name)
            XCTAssertEqual(resizes, covered ? 1 : 0, name)
        }
    }

    /// A change soon after a measurement waits, also while nobody can see the window: the old height stays until the
    /// interval ends, and then the waiting fit brings the new one, with nothing published after it.
    func testAChangeInsideTheIntervalFitsAnUnseenWindowWhenTheIntervalEnds() throws {
        let controller = makeController()
        XCTAssertFalse(controller.windowForTesting.isVisible)
        XCTAssertFalse(controller.windowForTesting.occlusionState.contains(.visible))
        // Start beyond the controller's initial fit, then give calm a full interval of its own.
        let interval = NDPageHeights.interval
        let start = CACurrentMediaTime().rounded(.up) + interval
        controller.pageFitTimeForTesting = start
        publish(Fixture.inputs(.driveSignedOut), to: controller)
        turn()
        XCTAssertNil(controller.streamedPageFit, "settled")
        layouts = []
        let measuredAt = start + interval
        controller.pageFitTimeForTesting = measuredAt
        publish(Fixture.inputs(.calm), to: controller)
        turn()
        XCTAssertEqual(passes, 1, "calm is measured")
        let calm = shownHeight(controller)

        // Hold the actual refit task halfway through the interval. A busy run loop cannot miss this observation.
        let (gate, release) = AsyncStream<Void>.makeStream()
        var waits: [TimeInterval] = []
        controller.pageFitSleepForTesting = { delay in
            waits.append(delay)
            for await _ in gate {}
        }
        controller.pageFitTimeForTesting = measuredAt + interval / 2
        publish(Fixture.inputs(.twoFaults), to: controller)
        // Drain the observer and its task without advancing the measurement clock.
        for _ in 0..<200 where waits.isEmpty { turn(0.01) }
        XCTAssertEqual(waits, [interval / 2], "observed one fit waiting inside the interval")
        XCTAssertEqual(shownHeight(controller), calm, "still the old height")
        XCTAssertEqual(passes, 1, "the change is not measured yet")
        XCTAssertTrue(controller.streamedPageFit != nil, "one fit waits")

        controller.pageFitTimeForTesting = measuredAt + interval
        controller.pageFitSleepForTesting = nil
        release.finish()
        for _ in 0..<200 where controller.streamedPageFit != nil || shownHeight(controller) == calm { turn(0.01) }
        XCTAssertNil(controller.streamedPageFit)
        XCTAssertEqual(passes, 2, "the waiting fit measured once")
        XCTAssertEqual(shownHeight(controller) - calm, freshHeight(controller) - calmHeight(controller), accuracy: 0.5,
                       "the new height, with nothing published after the change")
        XCTAssertGreaterThan(shownHeight(controller), calm)
    }

    private func calmHeight(_ controller: BrainBarDashboardPanelController) -> CGFloat {
        let probe = NDPageHeightProbe.measured
        NDPageHeightProbe.measured = nil
        defer { NDPageHeightProbe.measured = probe }
        return autoreleasepool {
            NDPageHeight.fitted(NDStore(fixture: Fixture.inputs(.calm)), page: .overview, screen: controller.fitScreenHeight,
                                titleBarHeight: controller.fitTitleBarHeight)
        }
    }

    /// Height changes in a stream: a few measurements a second, and the window ends on the last one.
    func testAStreamOfHeightChangesIsMeasuredAFewTimesASecondAndEndsOnTheLast() {
        let controller = makeController()
        let calm = shownHeight(controller)
        let start = Date()
        var published = 0
        while Date().timeIntervalSince(start) < 1.5 {
            publish(Fixture.inputs(published.isMultiple(of: 2) ? .twoFaults : .driveSignedOut), to: controller)
            published += 1
            turn(0.005)
        }
        let elapsed = Date().timeIntervalSince(start)
        publish(Fixture.inputs(.twoFaults), to: controller)
        let streamed = passes
        XCTAssertGreaterThan(published, streamed, "not every change is measured")
        XCTAssertGreaterThanOrEqual(streamed, 2, "it keeps up while the stream runs")
        XCTAssertLessThanOrEqual(Double(streamed), elapsed / 0.25 + 2, "\(published) changes in \(elapsed) s")
        let expected = calm + freshHeight(controller) - calmHeight(controller)
        for _ in 0..<100 where abs(shownHeight(controller) - expected) > 0.5 { turn(0.02) }
        XCTAssertEqual(shownHeight(controller), expected, accuracy: 0.5, "the last change counts, with nothing published after it")
    }

    /// The window's height for every fixture and page is what a fresh measurement gives, in the fixtures' order and back
    /// (a kept height must not survive its page), under both sizing rules.
    func testEveryFixtureAndPageKeepsItsHeight() throws {
        for perPage in [false, true] {
            NDWindowSizing.perPageHeights = perPage
            let controller = makeController()
            let store = controller.newDesignStore
            let names = Fixture.Name.allCases
            for name in names + names.reversed() {
                publish(Fixture.inputs(name), to: controller)
                for page in NDPage.allCases {
                    autoreleasepool {
                        store.page = page
                        controller.fitPage(page)
                    }
                    let height = shownHeight(controller), fresh = freshHeight(controller)
                    let held = controller.windowWillResize(controller.windowForTesting, to: .zero).height
                    XCTAssertEqual(held, controller.windowForTesting.frameRect(
                        forContentRect: NSRect(x: 0, y: 0, width: NDGrid.windowWidth, height: fresh)).height,
                        "\(name.rawValue) \(page) perPage \(perPage)")
                    XCTAssertEqual(height, fresh, accuracy: 20.5, "\(name.rawValue) \(page)")
                }
            }
        }
    }

    // MARK: - Old against new (off unless asked for; the same file runs on both)

    /// `BRAINBAR_PAGE_HEIGHT_PROOF=<dir>`: each page of each fixture at the height the controller gives it, and the heights.
    func testWriteThePagesAndTheirHeights() throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_PAGE_HEIGHT_PROOF"] else {
            throw XCTSkip("Set BRAINBAR_PAGE_HEIGHT_PROOF to write the pages.")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        NDMarkView.captureClock = Date(timeIntervalSinceReferenceDate: 0.3)
        defer { NDMarkView.captureClock = nil }
        var heights: [String: Double] = [:]
        for perPage in [false, true] {
            NDWindowSizing.perPageHeights = perPage
            let controller = makeController()
            for name in Fixture.Name.allCases {
                publish(Fixture.inputs(name), to: controller)
                for page in NDPage.allCases {
                    controller.newDesignStore.page = page
                    controller.fitPage(page)
                    let size = NSSize(width: NDGrid.windowWidth, height: shownHeight(controller))
                    heights["\(name.rawValue) \(page.rawValue) \(perPage ? "own" : "tallest")"] = Double(size.height)
                    guard perPage else { continue }
                    let store = NDStore(fixture: Fixture.inputs(name), page: page)
                    for (theme, appearance) in NDRenderHarness.appearances {
                        _ = try NDRenderHarness.window(store, name: "\(name.rawValue)-\(page.rawValue)-\(theme)",
                                                       appearance: appearance, in: directory, size: size)
                    }
                }
            }
        }
        let json = try JSONSerialization.data(withJSONObject: heights, options: [.sortedKeys, .prettyPrinted])
        try json.write(to: directory.appendingPathComponent("heights.json"))
    }

    /// `BRAINBAR_PAGE_HEIGHT_CPU=<file>`: processor time of 500 ordinary publications, and the Mac's load.
    func testReportTheProcessorTimeOfFiveHundredPublications() throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_PAGE_HEIGHT_CPU"] else {
            throw XCTSkip("Set BRAINBAR_PAGE_HEIGHT_CPU to measure.")
        }
        let controller = makeController()
        var load = [Double](repeating: 0, count: 1)
        getloadavg(&load, 1)
        let start = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID)
        for step in 0..<500 {
            publish(ordinary(step), to: controller)
            turn()
        }
        let used = Double(clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - start) / 1e6
        let line = String(format: "cpu_ms=%.0f layouts=%d load=%.1f\n", used, layouts.count, load[0])
        print("page-height " + line)
        let file = URL(fileURLWithPath: path)
        let earlier = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
        try (earlier + line).write(to: file, atomically: true, encoding: .utf8)
    }
}
