import XCTest
@testable import BrainBar

@MainActor
final class BrainBarTabsSlowSwipeTests: XCTestCase {
    func testATouchDuringMomentumGrabsThePresentedOffset() {
        let width = NDGrid.windowWidth
        let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: .backups)
        let pager = store.tabs
        pager.isLive = { true }
        var swipe = NDPageSwipe()
        var time = 1.0
        let frame = 1.0 / 120
        func offset() -> CGFloat { -CGFloat(pager.progress) * width }
        @discardableResult
        func route(_ event: NDPageSwipe.Event) -> NDPageSwipe.Decision {
            let before = offset()
            let decision = swipe.route(event)
            if let drive = decision.drive { store.drivePages(drive, at: time, width: width) }
            XCTAssertLessThanOrEqual(abs(offset() - before), abs(event.dx) + 1e-8)
            return decision
        }

        route(.init(phase: .began))
        for _ in 0..<120 {
            time += frame
            route(.init(phase: .changed, dx: -3))
        }
        time += frame
        route(.init(phase: .ended))
        let releasedOffset = offset()
        XCTAssertEqual(pager.phase, .settling)
        XCTAssertEqual(pager.selection, 2)

        // Let the display advance independently of the scroll events for 75 ms before the second touch.
        for index in 0..<9 {
            time += frame
            pager.tick(at: time)
            let phase: NDPageSwipe.Event = index == 0 ? .init(momentumPhase: .began, dx: -4)
                : index == 8 ? .init(momentumPhase: .ended) : .init(momentumPhase: .changed, dx: -2)
            XCTAssertEqual(route(phase), .init(swallow: true))
        }
        let presentedOffset = offset()
        XCTAssertGreaterThan(releasedOffset - presentedOffset, 200, "the spring has travelled far enough to expose a stale origin")
        XCTAssertGreaterThan(presentedOffset, -2 * width)
        XCTAssertEqual(pager.phase, .settling)

        route(.init(phase: .began))
        time += frame / 2
        route(.init(phase: .changed, dx: -1))
        time += frame / 2
        route(.init(phase: .changed, dx: -2))
        XCTAssertEqual(offset(), presentedOffset, accuracy: 1e-8)
        time += frame / 2
        route(.init(phase: .changed, dx: -3))
        XCTAssertEqual(pager.phase, .tracking)
        XCTAssertEqual(offset(), presentedOffset - 3, accuracy: 1e-8)
        time += frame
        pager.tick(at: time)
        XCTAssertEqual(offset(), presentedOffset - 3, accuracy: 1e-8, "the interrupted spring no longer moves the pages")
        route(.init(phase: .changed, dx: -4))
        XCTAssertEqual(offset(), presentedOffset - 7, accuracy: 1e-8)
    }

    func testSlowScrollPhasesKeepThePagesWithinTheFingersAndTheReleaseDestination() throws {
        // A recorded-shape replay, with 1–4 pt scroll deltas for about 1.5 s. Input events and display frames
        // have separate clocks. The last few events put the release near the destination or reverse near halfway.
        let cycle: [CGFloat] = [1, 2, 3, 4]
        let steps = Array(repeating: cycle, count: 92).flatMap { $0 }
        let cases: [(name: String, from: NDPage, to: NDPage, deltas: [CGFloat])] = [
            ("Backups to Jobs", .backups, .jobs, steps.map { -$0 }),
            ("Jobs to Backups", .jobs, .backups, Array(steps.prefix(359))),
            ("reverse near halfway", .backups, .backups,
             steps.prefix(200).map { -$0 } + Array(steps.prefix(160))),
        ]
        for replay in cases {
            let width = NDGrid.windowWidth
            let store = NDStore(fixture: BrainBarDesignFixture.inputs(.calm), page: replay.from)
            let pager = store.tabs
            pager.isLive = { true }
            var swipe = NDPageSwipe()
            var time = 1.0
            var maxJump: CGFloat = 0
            var maxReverse: CGFloat = 0
            var maxSettleReverse: CGFloat = 0
            var maxSettleExcursion: CGFloat = 0
            var maxBehindRelease: CGFloat = 0
            func offset() -> CGFloat { -CGFloat(pager.progress) * width }
            @discardableResult
            func route(_ event: NDPageSwipe.Event) -> NDPageSwipe.Decision {
                let decision = swipe.route(event)
                if let drive = decision.drive { store.drivePages(drive, at: time, width: width) }
                return decision
            }

            route(.init(phase: .began))
            for dx in replay.deltas {
                time += 1.0 / 240
                let before = offset()
                route(.init(phase: .changed, dx: dx))
                pager.tick(at: time)
                let moved = offset() - before
                maxJump = max(maxJump, abs(moved) - abs(dx))
                maxReverse = max(maxReverse, dx > 0 ? -moved : moved)
            }
            XCTAssertEqual(pager.phase, .tracking, replay.name)
            XCTAssertEqual(maxJump, 0, accuracy: 1e-8, "\(replay.name): scroll event exceeded its own delta")
            XCTAssertEqual(maxReverse, 0, accuracy: 1e-8, "\(replay.name): tracking moved against the scroll")

            time += 1.0 / 240
            let release = offset()
            route(.init(phase: .ended))
            XCTAssertEqual(offset(), release, accuracy: 1e-8, replay.name)
            let targetIndex = try XCTUnwrap(NDPage.allCases.firstIndex(of: replay.to))
            let target = -CGFloat(targetIndex) * width
            // The reversal case comes back to the start along the same two-page corridor.
            let corridor = (-2 * width)...(-width)
            let direction: CGFloat = try XCTUnwrap(replay.deltas.last) > 0 ? 1 : -1
            for frame in 0..<120 {
                time += 1.0 / 120
                let before = offset()
                if frame < 8 {
                    let phase: NDPageSwipe.Event = frame == 0 ? .init(momentumPhase: .began, dx: direction * 3)
                        : frame == 7 ? .init(momentumPhase: .ended) : .init(momentumPhase: .changed, dx: direction * 2)
                    XCTAssertEqual(route(phase), .init(swallow: true), replay.name)
                    XCTAssertEqual(offset(), before, accuracy: 1e-8, "\(replay.name): momentum does not move pages")
                }
                pager.tick(at: time)
                let shown = offset()
                maxSettleReverse = max(maxSettleReverse, -(shown - before) * direction)
                maxSettleExcursion = max(maxSettleExcursion, corridor.lowerBound - shown, shown - corridor.upperBound)
                maxBehindRelease = max(maxBehindRelease, (release - shown) * direction)
            }
            XCTAssertEqual(maxSettleReverse, 0, accuracy: 1e-8, "\(replay.name): settle reversed direction")
            XCTAssertEqual(maxSettleExcursion, 0, accuracy: 1e-8, "\(replay.name): settle left its two-page corridor")
            XCTAssertEqual(maxBehindRelease, 0, accuracy: 1e-8, "\(replay.name): settle went back past the release point")
            XCTAssertEqual(offset(), target, accuracy: 1e-8, replay.name)
            XCTAssertEqual(store.page, replay.to, replay.name)
        }
    }
}
