import AppKit
import SwiftUI
import XCTest
@testable import BrainBar

/// w357 (after-weave item 15): a range picked on the Activity switch whose wave is not read yet. On 1.6.15 (M1, 29 Nov)
/// the 24 h selection sat over the fading 1 h plot, then the totals read "—" until the 24 h read came back. The chart now
/// keeps one range for its plot, totals, scale and axis (`NDStore.chartRange`), keeps the previous range's wave until the
/// new one is here, and is marked waiting meanwhile. Offscreen only; waves come from an injected read the test releases.
@MainActor
final class BrainBarRangeSwitchWaitTests: XCTestCase {
    /// Holds every hero read longer than an hour until the test opens it.
    private final class Gate: @unchecked Sendable {
        private let lock = NSLock()
        private var isOpen = false
        private var waiters: [CheckedContinuation<Void, Never>] = []
        func wait() async {
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                lock.lock()
                if isOpen { lock.unlock(); c.resume(); return }
                waiters.append(c)
                lock.unlock()
            }
        }
        func open() {
            lock.lock()
            isOpen = true
            let woken = waiters
            waiters = []
            lock.unlock()
            woken.forEach { $0.resume() }
        }
    }

    /// Each range's buckets carry its own height (minutes / 60 saves per bucket), so a total names its range.
    nonisolated private static func buckets(minutes: Int, count: Int) -> BrainDatabase.PipelineWindowBuckets {
        .init(activityWindowMinutes: minutes, bucketCount: count, allWriteBuckets: [],
              agentWriteBuckets: Array(repeating: minutes / 60, count: count),
              watcherWriteBuckets: Array(repeating: 2 * minutes / 60, count: count),
              enrichmentBuckets: [], watcherFlowReadability: .readable)
    }

    /// A store that has read only the 1 h wave, its longer reads held at `gate`; `unreadable` answers them with nothing.
    private func store(gate: Gate, unreadable: Bool = false) async -> NDStore {
        var inputs = BrainBarDesignFixture.inputs(.calm)
        inputs.heroWaves = [:]
        let store = NDStore(fixture: inputs, page: .overview)
        store.fetchWaveBuckets = { minutes, count in
            if minutes > 60 {
                await gate.wait()
                if unreadable { return nil }
            }
            return Self.buckets(minutes: minutes, count: count)
        }
        store.setWindowActive(true)
        await store.waitForWaveFetchForTesting()
        XCTAssertEqual(store.inputs.heroWaves[.hour]?.savesTotal, 60, "precondition: the 1 h wave is read")
        XCTAssertNil(store.inputs.heroWaves[.day], "precondition: 24 h is not")
        return store
    }

    /// What the chart's header reads: the totals of the wave for the chart's range (nil = "—").
    private func totals(_ s: NDStore) -> Int? {
        guard let wave = s.inputs.heroWaves[s.chartRange], wave.readable else { return nil }
        return wave.savesTotal
    }

    /// The defect's sequence: a click on 24 h from 1 h, through the switch's own control. The totals never read "—" (on
    /// 1.6.15 they did from the pick until the read came back), the chart draws ONE range throughout, and the switch's
    /// range equals the chart's range unless the chart is marked waiting; once the 24 h wave is here, the chart draws
    /// 24 h. Back to 1 h, the wave already in hand is drawn at once with no wait.
    func testTotalsNeverBlankAndThePlotFollowsTheSwitchOnceItsWaveIsHere() async throws {
        let gate = Gate()
        let s = await store(gate: gate)
        defer { s.setWindowActive(false) }
        let host = NSHostingView(rootView: NDRangeControl(store: s))
        host.layoutSubtreeIfNeeded()
        let control = try XCTUnwrap(Self.segmentedControl(in: host), "the switch is the system's segmented control")
        func click(_ index: Int) {
            control.selectedSegment = index
            _ = control.sendAction(control.action, to: control.target)
        }

        click(2)
        XCTAssertEqual(s.range, .day, "the pick lands at once")
        XCTAssertTrue(s.chartWaiting, "before the read: the chart is marked waiting")
        XCTAssertEqual(totals(s), 60, "the totals are the 1 h wave's until the 24 h wave is here, never \"—\"")
        XCTAssertEqual(s.chartRange, .hour, "the plot stays the 1 h plot while 24 h is read")
        for _ in 0..<5 {
            await Task.yield()
            XCTAssertEqual(totals(s), 60, "still the 1 h totals while the read is held")
            XCTAssertEqual(s.chartRange, .hour)
        }
        Self.pump(host)
        XCTAssertEqual(control.selectedSegment, 2, "the switch keeps showing the pick while the chart waits")

        gate.open()
        await s.waitForWaveFetchForTesting()
        XCTAssertEqual(s.chartRange, .day, "the 24 h wave is here: the chart draws 24 h")
        XCTAssertFalse(s.chartWaiting)
        XCTAssertEqual(totals(s), 24 * 60, "the 24 h totals")
        XCTAssertEqual(NDRange.allCases.firstIndex(of: s.chartRange), control.selectedSegment, "plot range = switch range")

        // Back to 1 h: its wave is in hand, so the chart answers on the click.
        click(0)
        XCTAssertEqual(s.chartRange, .hour, "a range already read is drawn at once")
        XCTAssertFalse(s.chartWaiting)
        XCTAssertNotNil(totals(s))
        await s.waitForWaveFetchForTesting()
        XCTAssertEqual(s.chartRange, .hour)
    }

    /// SwiftUI applies a store change to a hosted control on its next update pass.
    static func pump(_ host: NSView) {
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.05))
        host.layoutSubtreeIfNeeded()
    }

    static func segmentedControl(in view: NSView) -> NSSegmentedControl? {
        if let control = view as? NSSegmentedControl { return control }
        for sub in view.subviews { if let found = segmentedControl(in: sub) { return found } }
        return nil
    }

    /// A read that comes back with nothing settles too: "—" is then that range's true answer, not a wait that never ends.
    func testAnUnreadableReadEndsTheWait() async {
        let gate = Gate()
        let s = await store(gate: gate, unreadable: true)
        defer { s.setWindowActive(false) }
        s.range = .day
        XCTAssertTrue(s.chartWaiting)
        XCTAssertEqual(totals(s), 60)
        gate.open()
        await s.waitForWaveFetchForTesting()
        XCTAssertEqual(s.chartRange, .day)
        XCTAssertFalse(s.chartWaiting)
        XCTAssertNil(totals(s), "unreadable: \"—\", honestly")
    }

    /// CodeRabbit on #1914 (cr1): the pick's own read passes the hover hold, but closing the window cancels it and the
    /// reopen starts a new read. With the pointer resting on the plot when that read lands, the wave was parked in the
    /// hold and the chart stayed dimmed on 1 h until the pointer left. A read started while the chart waits now passes the
    /// hold too; an ordinary read afterwards still waits for the pointer.
    func testAReopenWhileHoveredStillSettlesTheWaitingChart() async {
        let gate = Gate()
        let s = await store(gate: gate)
        defer { s.setWindowActive(false) }
        s.range = .day
        XCTAssertTrue(s.chartWaiting, "picked 24 h, its read held at the gate")
        s.setWindowActive(false)
        s.setWindowActive(true)
        s.holdChart(true)
        gate.open()
        await s.waitForWaveFetchForTesting()
        XCTAssertEqual(s.chartRange, .day, "the reopen's read reached the chart through the hover hold")
        XCTAssertFalse(s.chartWaiting, "the dim is cleared")
        XCTAssertEqual(totals(s), 24 * 60)

        // Not waiting any more: an ordinary read under the pointer is held, as before.
        s.fetchWaveBuckets = { minutes, count in
            .init(activityWindowMinutes: minutes, bucketCount: count, allWriteBuckets: [],
                  agentWriteBuckets: Array(repeating: 0, count: count), watcherWriteBuckets: Array(repeating: 0, count: count),
                  enrichmentBuckets: [], watcherFlowReadability: .readable)
        }
        s.refreshWaves(force: true)
        await s.waitForWaveFetchForTesting()
        XCTAssertEqual(totals(s), 24 * 60, "held under the pointer")
        s.holdChart(false)
        XCTAssertEqual(totals(s), 0, "lands when the pointer leaves")
    }

    /// A store that reads no waves (fixtures, the render harness) never waits: the chart takes the range at once.
    func testAStoreThatReadsNothingNeverWaits() {
        var inputs = BrainBarDesignFixture.inputs(.calm)
        inputs.heroWaves[.day] = nil
        let s = NDStore(fixture: inputs, page: .overview)
        s.range = .day
        XCTAssertEqual(s.chartRange, .day)
        XCTAssertFalse(s.chartWaiting)
    }

    // MARK: Frames (offscreen)

    /// The defect's three moments as Activity renders, dark and light: 1 h at rest, the switch on 24 h with the read
    /// still held, the 24 h wave here. `BRAINBAR_W357_FRAMES_DIR` writes the PNGs and a table of what each frame
    /// shows (store state, plus the plot's measured ink: pixels off the card colour inside the plot); the prefix
    /// (`BRAINBAR_W357_FRAMES_PREFIX`, before / after) names the side.
    func testRangeSwitchFrames() async throws {
        guard let dir = ProcessInfo.processInfo.environment["BRAINBAR_W357_FRAMES_DIR"] else { return }
        let prefix = ProcessInfo.processInfo.environment["BRAINBAR_W357_FRAMES_PREFIX"] ?? "after"
        let url = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSApplication.shared.setActivationPolicy(.prohibited)
        var table = ["| frame | appearance | switch | chart range | waiting | header totals (saved) | plot ink px | plot mean alpha |",
                     "|---|---|---|---|---|---|---|---|"]
        for (suffix, appearance) in NDRenderHarness.appearances {
            let gate = Gate()
            let s = await store(gate: gate)
            func shoot(_ name: String) throws {
                let file = "\(prefix)-\(name)-\(suffix)"
                _ = try NDRenderHarness.activity(s, hover: nil, name: file, appearance: appearance, in: url)
                let ink = try Self.plotInk(url.appendingPathComponent(file + ".png"))
                table.append("| \(file) | \(suffix) | \(s.range.label) | \(s.chartRange.label) | "
                    + "\(s.chartWaiting) | \(totals(s).map(String.init) ?? "—") | \(ink.count) | \(String(format: "%.3f", ink.alpha)) |")
            }
            try shoot("f0-1h-rest")
            s.range = .day
            try shoot("f1-switch-24h-read-held")
            gate.open()
            await s.waitForWaveFetchForTesting()
            try shoot("f2-24h-wave-here")
            s.setWindowActive(false)
        }
        try table.joined(separator: "\n").appending("\n")
            .write(to: url.appendingPathComponent("\(prefix)-frames.md"), atomically: true, encoding: .utf8)
    }

    /// Ink inside the plot of an `NDRenderHarness.activity` render: pixels that differ from the plot's top-left corner (the
    /// card) by more than 24 levels in any channel, and their mean difference (0-1) as a stand-in for the plot's opacity.
    private static func plotInk(_ file: URL) throws -> (count: Int, alpha: Double) {
        let data = try Data(contentsOf: file)
        guard let rep = NSBitmapImageRep(data: data) else { throw NDRenderHarness.Failure("unreadable \(file.lastPathComponent)") }
        // The harness places the section at (pageSide, 60). The plot sits below the heading (22 + 8), the card's top and
        // leading insets (14, 16), the header (22) and its 14 pt gap, right of the gutter.
        let scale = Double(rep.pixelsWide) / Double(NDGrid.windowWidth)
        let x0 = Int((Double(NDGrid.pageSide) + 16 + Double(NDActivitySection.gutter)) * scale)
        let y0 = Int((60 + 30 + 14 + Double(NDActivitySection.headerHeight) + 14) * scale)
        let w = Int(Double(NDActivitySection.plotWidth - 40) * scale), h = Int(Double(NDActivitySection.plotHeight) * scale)
        guard let ref = rep.colorAt(x: x0, y: y0 - 4)?.usingColorSpace(.deviceRGB) else { return (0, 0) }
        var count = 0, sum = 0.0
        for y in stride(from: y0, to: min(y0 + h, rep.pixelsHigh), by: 2) {
            for x in stride(from: x0, to: min(x0 + w, rep.pixelsWide), by: 2) {
                guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                let d = max(abs(c.redComponent - ref.redComponent), abs(c.greenComponent - ref.greenComponent),
                            abs(c.blueComponent - ref.blueComponent))
                if d > 24.0 / 255 { count += 1; sum += d }
            }
        }
        return (count, count == 0 ? 0 : sum / Double(count))
    }
}
