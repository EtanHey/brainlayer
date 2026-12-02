import AppKit
import Combine
import QuartzCore
import SwiftUI

// A tab bar whose pages follow the fingers (tab-swipe spec, agreed by BrainBar and VoiceBar, 27 Nov 2026).
// Self-contained on purpose: no app types, so this one file can be handed to VoiceBar as it is.
//
// Two bars draw the same pager:
// - `GlassTabSegments`, the window's page tabs: the system's own segmented control (Etan, 30 Nov: "Why are BrainBar
//   and VoiceBar not using Apple's NATIVE glass controls?"). In a toolbar AppKit draws it as one glass capsule, its
//   segments sized to their labels; focus and keyboard are the system's. It cannot draw a selection between two tabs,
//   so it draws none, and one indicator of the system's glass under its labels follows `progress` with the pages.
// - `GlassTabBar`, a hand-drawn pill that follows the fingers too (the range switch, until it moves to the system's).
//
// 1. Live tracking: the pill and the content follow the fingers 1:1; the pill's frame (x, width) interpolates between
//    neighbouring slots by `progress`.
// 2. Release: one spring settles both to the tab picked by position + projected velocity; the pill ends at the
//    destination slot's resting size.
// 3. Click: the same spring, from the presented position; long press and drag take the same path.
// 4. No layout shift: fixed slot widths measured at the selected weight; the pill is an overlay; a selection never
//    re-lays out a label.
// 5. Interruptible: a new gesture or click retargets from the presented position, carrying velocity.
// 6. Reduce Motion: the content cross-fades; the pill moves without overshoot.

/// The one spring every settle uses: critically damped (damping ratio 1.0), response 0.30 s, velocity carried in.
/// Solved exactly per step, so the result does not depend on the frame rate.
struct GlassTabSpring: Equatable {
    static let standard = GlassTabSpring(response: 0.30)

    /// Seconds for one undamped period (SwiftUI's `response`).
    let response: Double
    var omega: Double { 2 * .pi / response }

    /// The offset from the target and the velocity after `dt` seconds (critically damped: no oscillation, and no
    /// overshoot at all when the incoming velocity is zero).
    func advance(offset x0: Double, velocity v0: Double, by dt: Double) -> (offset: Double, velocity: Double) {
        let w = omega
        let c2 = v0 + w * x0
        let decay = exp(-w * dt)
        return ((x0 + c2 * dt) * decay, (v0 - w * c2 * dt) * decay)
    }
}

/// The pager: one continuous `progress` (0 ... count-1) that the tab bar's pill and the pages both draw. It is moved by
/// tracking (fingers, a dragged pill) and by the spring (release, click, keyboard, an outside change). Every input
/// carries its own timestamp (seconds on the `CACurrentMediaTime` clock, as `NSEvent.timestamp` and display links are),
/// so tests drive it deterministically.
@MainActor final class GlassTabPager: ObservableObject {
    enum Phase: Equatable { case resting, tracking, settling }

    /// UIScrollView's normal deceleration rate (0.998 per ms) projects a release velocity this many seconds ahead.
    static let projection = 0.998 / (1 - 0.998) / 1000
    /// Velocity is measured over the last samples within this window; a pause longer than it means no flick.
    static let velocityWindow = 0.1
    /// A settle never starts faster than this (tabs per second): one frame at 120 Hz moves under 1/3 of a tab. (A click
    /// on a tab two away peaks near 15 on its own, so a retarget mid-settle keeps its real velocity.)
    static let maximumSpeed = 20.0
    /// Rest: closer than this (tabs) and slower than `restSpeed` snaps exactly to the target.
    static let restDistance = 1e-3
    static let restSpeed = 0.02
    /// Rubber band past the first and last tab (Apple's constant; one tab is the dimension).
    static let rubberBand = 0.55

    let count: Int
    let spring: GlassTabSpring
    /// The presented position: what the pill and the pages draw now.
    @Published private(set) var progress: Double
    /// The selected tab: the settle's target, and what VoiceOver and the app read.
    @Published private(set) var selection: Int
    private(set) var phase: Phase = .resting
    /// Reports only crossings between rest and motion, including a grab before any progress changes.
    private let motion = CurrentValueSubject<Bool, Never>(false)
    var motionChanges: AnyPublisher<Bool, Never> { motion.eraseToAnyPublisher() }
    /// Tabs per second.
    private(set) var velocity: Double = 0

    /// Reduce Motion: no velocity is carried into a settle (so the pill never overshoots), and no rubber band.
    var reduceMotion = false
    /// Whether frames are being drawn now (a visible window). When not, a change of selection lands at once.
    var isLive: () -> Bool = { false }
    /// A selection the user made here (click, release, keyboard, dragged pill), delivered when the pill and pages come
    /// to REST on it (or, with a `commitDistance`, as the settling pill arrives within it), never while it travels:
    /// whatever the app does on a selection (publish, rebuild, refit) can never cost a frame of the motion. Not called
    /// for `follow` (the app already has that selection).
    var onSelect: ((Int) -> Void)?
    /// The selection the app last has (reported through `onSelect`, or given by `follow`).
    private(set) var committed: Int
    /// The clock: true while the spring needs frames.
    var onNeedsFrames: ((Bool) -> Void)?
    /// The pill and the pages came to rest on `selection` (after a settle, a jump or a release that needed none). The
    /// app moves anything that must not move mid-swipe here (BrainBar: the window's height).
    var onRest: (() -> Void)?
    /// The pill and the pages leave rest (a swipe or a pressed pill takes hold, or a settle starts). The app finishes
    /// anything still moving from the last rest here (BrainBar: a running window resize).
    var onMove: (() -> Void)?
    /// The tab the current motion started from (the selection when the pager last left rest).
    private(set) var motionOrigin: Int

    private var raw: Double = 0
    private var origin = 0
    private var samples: [(time: Double, raw: Double)] = []
    private var lastTick: Double = 0

    /// How close (in tabs) the settling pill must be to its target before `onSelect` hands the selection to the app.
    /// nil (the default): only at rest. A plain selector whose app work is light (BrainBar's range switch) passes a
    /// small distance, so the app answers as the pill visibly arrives, not ~0.2 s later when the spring's tail
    /// reaches `restDistance`; nothing is handed over while the pill is still travelling. `onRest` stays at true rest.
    let commitDistance: Double?

    init(count: Int, selection: Int = 0, spring: GlassTabSpring = .standard, commitDistance: Double? = nil) {
        precondition(count >= 1)
        self.count = count
        self.spring = spring
        self.commitDistance = commitDistance
        let index = min(max(selection, 0), count - 1)
        self.selection = index
        committed = index
        motionOrigin = index
        progress = Double(index)
        shownSelection = index
    }

    var lastIndex: Int { count - 1 }
    /// The position the fingers hold, before the rubber band: while tracking, where a drag continues from (past an end
    /// it is further out than `progress`); otherwise `progress`.
    var trackingPosition: Double { phase == .tracking ? raw : progress }
    /// A target the spring heads for that is not a selection (a press on a tab, before its click or release commits
    /// it): `selection`, the picker and `onSelect` stay where they are. nil: the spring heads for `selection`.
    private(set) var provisionalTarget: Double?
    /// Where the spring is heading.
    var springTarget: Double { provisionalTarget ?? Double(selection) }
    /// Where the tabs draw the selection: `progress`, or under Reduce Motion during a settle its target (the pages
    /// cross-fade; the selection does not slide). Presses are hit-tested against it.
    var displayedPosition: Double { reduceMotion && phase == .settling ? springTarget : progress }
    var needsFrames: Bool { phase == .settling }

    /// How far past halfway the fingers must come back before the shown tab returns towards where the swipe started:
    /// forward at 0.5, back at 0.4, so a swipe that wobbles at the halfway point does not flicker the selection.
    static let returnHysteresis = 0.1

    /// The one tab that is live now (BrainBar: the page that takes clicks and is read by VoiceOver, `NDPageStrip`):
    /// while the fingers hold the pages, the nearest one, so it moves at the halfway point (with `returnHysteresis`
    /// on the way back); otherwise the selection, which a release, click or key already picked, so it lands there at
    /// once while the pages still settle. Published, and recomputed on every change of position or phase: a release
    /// whose settle changes neither the selection nor the position (it only starts the spring) still reaches it at
    /// once (w381). The tabs themselves draw `progress`, never this.
    @Published private(set) var shownSelection: Int

    // MARK: Tracking (two fingers, or a dragged pill)

    /// A gesture takes hold: from the presented position, interrupting any settle.
    func grab(at time: Double) {
        if phase == .resting { motionOrigin = selection }
        provisionalTarget = nil
        raw = unrubber(progress)
        origin = selection
        samples = [(time, raw)]
        velocity = 0
        setPhase(.tracking)
    }

    /// The fingers moved by `delta` tabs.
    func drag(by delta: Double, at time: Double) {
        if phase != .tracking { grab(at: time) }
        raw += delta
        record(time)
    }

    /// The fingers are at `position` (in tabs): a dragged pill.
    func drag(to position: Double, at time: Double) {
        if phase != .tracking { grab(at: time) }
        raw = position
        record(time)
    }

    /// The fingers lifted: settle on the tab at the presented position plus the projected velocity. `oneStep` limits a
    /// trackpad flick to the neighbouring tab; a dragged pill may land on any tab.
    func release(at time: Double, oneStep: Bool = true) {
        guard phase == .tracking else { return }
        let v = measuredVelocity(at: time)
        var target = Int((progress + v * Self.projection).rounded())
        if oneStep { target = min(max(target, origin - 1), origin + 1) }
        target = min(max(target, 0), lastIndex)
        settle(to: target, velocity: v, at: time)
    }

    // MARK: Selection (click, keyboard, outside)

    /// The user picked tab `index`: the spring runs from the presented position, carrying the present velocity.
    func select(_ index: Int, at time: Double) {
        let index = min(max(index, 0), lastIndex)
        let v = phase == .tracking ? measuredVelocity(at: time) : velocity
        settle(to: index, velocity: v, at: time)
    }

    /// Something else changed the selection (a menu item, the app's state). Animated only while frames are drawn.
    func follow(_ index: Int, at time: Double = CACurrentMediaTime()) {
        let index = min(max(index, 0), lastIndex)
        // The app has this selection now, whatever happens next: recorded before the guard, so a request for the tab
        // already being settled to (which must not restart the spring) still counts (CodeRabbit C1).
        committed = index
        guard index != selection else { return }
        if isLive() {
            settle(to: index, velocity: velocity, at: time)
        } else {
            jump(to: index)
        }
    }

    /// Land on `index` at once.
    func jump(to index: Int) {
        let index = min(max(index, 0), lastIndex)
        provisionalTarget = nil
        if selection != index { selection = index }
        progress = Double(index)
        velocity = 0
        samples = []
        setPhase(.resting)
    }

    /// A press on tab `index` (or, while it is dragged before the spring has caught up, at `position` in tabs): the spring
    /// heads there, and nothing is selected until the click or release commits it (`select`, `release`) or the press is
    /// let go elsewhere (`cancelPreview`). No rubber band: the target stays on the bar.
    func preview(position: Double, at time: Double) {
        let target = min(max(position, 0), Double(lastIndex))
        if phase == .resting { motionOrigin = selection }
        if phase == .tracking { velocity = 0 }
        samples = []
        provisionalTarget = target
        if !isLive() {
            progress = target
            velocity = 0
            setPhase(.resting)
            return
        }
        if phase != .settling { lastTick = time }
        setPhase(.settling)
    }

    /// The press that set a provisional target let go without committing: the spring heads back to the selection.
    func cancelPreview(at time: Double) {
        guard provisionalTarget != nil else { return }
        provisionalTarget = nil
        settle(to: selection, velocity: velocity, at: time)
    }

    /// Renders only: draw the pager at `position` without changing the selection.
    func present(_ position: Double) {
        progress = position
        velocity = 0
        setPhase(.resting)
    }

    // MARK: The clock

    /// One frame: advance the spring to `time`.
    func tick(at time: Double) {
        guard phase == .settling else { return }
        // A clock that is behind the input (or a frame after a long stall) never runs the spring backwards or leaps.
        let dt = min(max(time - lastTick, 0), 0.1)
        lastTick = max(lastTick, time)
        let target = springTarget
        let next = spring.advance(offset: progress - target, velocity: velocity, by: dt)
        if abs(next.offset) < Self.restDistance, abs(next.velocity) < Self.restSpeed {
            progress = target
            velocity = 0
            // A provisional target is held, not rested on: resting is where a selection is handed to the app.
            if provisionalTarget == nil { setPhase(.resting) }
        } else {
            progress = target + next.offset
            velocity = next.velocity
            commitOnArrival()
        }
    }

    // MARK: Private

    /// With a `commitDistance`: the settling pill has arrived (within it of the target), so the app gets the selection
    /// now; the rest in `setPhase` then finds it already committed.
    private func commitOnArrival() {
        // Not while the spring pursues a press's provisional target: that press has committed nothing yet.
        guard let commitDistance, provisionalTarget == nil, selection != committed,
              abs(progress - Double(selection)) < commitDistance else { return }
        committed = selection
        onSelect?(selection)
    }

    private func settle(to index: Int, velocity v: Double, at time: Double) {
        if phase == .resting { motionOrigin = selection }
        provisionalTarget = nil
        samples = []
        velocity = reduceMotion ? 0 : min(max(v, -Self.maximumSpeed), Self.maximumSpeed)
        // At the first and last tab there is nothing past the target to show: carried-in velocity toward it is capped
        // at ω·|offset|, the most a critically damped spring can take without crossing the target.
        if index == 0 || index == lastIndex {
            let offset = progress - Double(index)
            let limit = spring.omega * abs(offset)
            if offset != 0, velocity * offset < 0, abs(velocity) > limit { velocity = -limit * offset.sign.unit }
        }
        lastTick = time
        if selection != index { selection = index }
        if progress == Double(index), velocity == 0 {
            setPhase(.resting)
        } else if isLive() {
            setPhase(.settling)
        } else {
            jump(to: index)
        }
    }

    private func record(_ time: Double) {
        let shown = rubber(raw)
        if shown != progress { progress = shown }
        updateShownSelection()
        // Two inputs at one instant (a take-hold and its first step) are one sample: the later position.
        if let last = samples.last, last.time == time { samples.removeLast() }
        samples.append((time, raw))
        samples.removeAll { time - $0.time > Self.velocityWindow }
    }

    /// The least-squares slope of the recent samples (tabs per second); none when the fingers paused before lifting.
    private func measuredVelocity(at time: Double) -> Double {
        let recent = samples.filter { time - $0.time <= Self.velocityWindow }
        guard recent.count >= 2, let first = recent.first, let last = recent.last, last.time - first.time > 0.004 else { return 0 }
        let n = Double(recent.count)
        let meanT = recent.reduce(0) { $0 + $1.time } / n
        let meanX = recent.reduce(0) { $0 + $1.raw } / n
        var covariance = 0.0, variance = 0.0
        for sample in recent {
            covariance += (sample.time - meanT) * (sample.raw - meanX)
            variance += (sample.time - meanT) * (sample.time - meanT)
        }
        return variance > 0 ? covariance / variance : 0
    }

    private func setPhase(_ next: Phase) {
        let before = needsFrames
        let rests = next == .resting && phase != .resting
        let moves = next != .resting && phase == .resting
        phase = next
        if moves || rests { motion.send(moves) }
        updateShownSelection()
        if needsFrames != before { onNeedsFrames?(needsFrames) }
        if moves { onMove?() }
        if next == .resting, selection != committed {
            committed = selection
            onSelect?(selection)
        }
        if rests { onRest?() }
    }

    /// `shownSelection` for the present position and phase. While tracking, the nearest tab, reached at the halfway
    /// point going away from where the swipe started and `returnHysteresis` further on the way back.
    private func updateShownSelection() {
        var shown = selection
        if phase == .tracking {
            shown = shownSelection
            let nearest = min(max(Int(progress.rounded()), 0), lastIndex)
            if nearest != shown {
                let back = abs(nearest - origin) < abs(shown - origin)
                let needed = 0.5 + (back ? Self.returnHysteresis : 0)
                if abs(progress - Double(shown)) >= needed - 1e-9 { shown = nearest }
            }
        }
        if shown != shownSelection { shownSelection = shown }
    }

    /// Past an end the presented position moves less the further the fingers go.
    private func rubber(_ x: Double) -> Double {
        let top = Double(lastIndex)
        if reduceMotion { return min(max(x, 0), top) }
        func band(_ over: Double) -> Double { 1 - 1 / (over * Self.rubberBand + 1) }
        if x < 0 { return -band(-x) }
        if x > top { return top + band(x - top) }
        return x
    }

    private func unrubber(_ shown: Double) -> Double {
        let top = Double(lastIndex)
        func inverse(_ f: Double) -> Double { (1 / (1 - min(f, 0.999)) - 1) / Self.rubberBand }
        if shown < 0 { return -inverse(-shown) }
        if shown > top { return top + inverse(shown - top) }
        return shown
    }
}

private extension FloatingPointSign {
    var unit: Double { self == .minus ? -1 : 1 }
}

// MARK: - The tab bar

/// One tab: its title, an optional count drawn in a small pill after it, what VoiceOver says, and an optional SF Symbol
/// drawn above the title (VoiceBar 2.4.8's Settings row; the system's tab bar draws the pair in the segment's image slot).
struct GlassTab: Equatable {
    var title: String
    var count = 0
    var spokenLabel: String
    var symbol: String?
}

/// The bar's measurements. Every slot's width is its title (one weight for all labels) plus its count, so a selection
/// never changes a width (spec 4).
struct GlassTabMetrics: Equatable {
    var fontSize: CGFloat = 13
    var countFontSize: CGFloat = 11
    var padding: CGFloat = 14
    var height: CGFloat = 28
    /// The pill's inset from the track.
    var inset: CGFloat = 2
    var countGap: CGFloat = 6

    /// One weight for every label, selected or not: the pill splits labels on colour only, never mid-word on weight.
    var titleFont: NSFont { .systemFont(ofSize: fontSize, weight: .medium) }
    var countFont: NSFont { .monospacedDigitSystemFont(ofSize: countFontSize, weight: .semibold) }

    func countWidth(_ count: Int) -> CGFloat {
        guard count >= 1 else { return 0 }
        let numeral = NSAttributedString(string: String(count), attributes: [.font: countFont]).size().width
        return max(16, ceil(numeral) + 8)
    }

    /// The label's natural width, count included, before rounding its slot up to a whole point.
    func intrinsicLabelWidth(_ tab: GlassTab) -> CGFloat {
        let title = NSAttributedString(string: tab.title, attributes: [.font: titleFont]).size().width
        return title + (tab.count >= 1 ? countGap + countWidth(tab.count) : 0)
    }

    func labelWidth(_ tab: GlassTab) -> CGFloat { ceil(intrinsicLabelWidth(tab)) }

    func slotWidths(_ tabs: [GlassTab]) -> [CGFloat] { tabs.map { labelWidth($0) + 2 * padding } }

    /// Each slot's frame along the bar (x from the bar's leading edge).
    func slotFrames(_ tabs: [GlassTab]) -> [CGRect] {
        var x: CGFloat = 0
        return slotWidths(tabs).map { width in
            defer { x += width }
            return CGRect(x: x, y: 0, width: width, height: height)
        }
    }

    /// The pill at `progress`: between neighbouring slots, x and width interpolate; past an end it stays on that end.
    func pillFrame(_ tabs: [GlassTab], progress: Double) -> CGRect {
        let frames = slotFrames(tabs)
        guard !frames.isEmpty else { return .zero }
        let p = min(max(progress, 0), Double(frames.count - 1))
        let lower = Int(p.rounded(.down))
        let upper = min(lower + 1, frames.count - 1)
        let t = CGFloat(p - Double(lower))
        let a = frames[lower], b = frames[upper]
        let x = a.minX + (b.minX - a.minX) * t
        let width = a.width + (b.width - a.width) * t
        return CGRect(x: x, y: 0, width: width, height: height).insetBy(dx: inset, dy: inset)
    }

    /// The position (in tabs) whose pill centre is at `x`, for a dragged pill.
    func progress(forPillCentre x: CGFloat, _ tabs: [GlassTab]) -> Double {
        let centres = slotFrames(tabs).map(\.midX)
        guard let first = centres.first, let last = centres.last else { return 0 }
        if x <= first { return Double((x - first) / max(slotWidths(tabs).first ?? 1, 1)) }
        if x >= last { return Double(centres.count - 1) + Double((x - last) / max(slotWidths(tabs).last ?? 1, 1)) }
        for i in 0..<(centres.count - 1) where x <= centres[i + 1] {
            return Double(i) + Double((x - centres[i]) / (centres[i + 1] - centres[i]))
        }
        return Double(centres.count - 1)
    }

    /// The slot under `x`, if any.
    func slot(at x: CGFloat, _ tabs: [GlassTab]) -> Int? {
        slotFrames(tabs).firstIndex { x >= $0.minX && x < $0.maxX }
    }
}

/// Colours the bar draws with; the host passes its own.
struct GlassTabColors {
    var text: Color = .secondary
    var selectedText: Color = .primary
    var track: Color = Color.primary.opacity(0.06)
    /// The pill's fill: the solid pill before macOS 26, and the tint inside the glass on 26 (so the selection reads
    /// clearly in dark and light, not only as refraction).
    var pill: Color = Color(nsColor: .controlBackgroundColor)
    /// A hairline around the pill, so its edge holds against the track in both appearances.
    var pillRim: Color = Color.primary.opacity(0.12)
    var countFill: Color = Color.primary.opacity(0.12)
    var countText: Color = .primary
}

/// The bar: fixed slots, a glass pill overlay at the pager's progress, and the selected colour drawn only inside the
/// pill (two label layers at one weight, split by the pill's shape), so a moving selection never changes a label's
/// weight or place. Click, press-and-drag of the pill, keyboard arrows and VoiceOver all go through the pager.
/// Press feedback: the pressed pill swells to 1.03 and settles back on the same spring; a pressed tab's label dims.
struct GlassTabBar: View {
    struct Layout {
        let slots: [CGRect]
        let container: CGRect
        let selection: CGRect

        // The full track is painted first. The selected surface is painted above it.
        var backgroundFrames: [CGRect] { [container, selection] }

        static func capsuleRadius(_ frame: CGRect) -> CGFloat {
            min(frame.width, frame.height) / 2
        }
    }

    @ObservedObject var pager: GlassTabPager
    let tabs: [GlassTab]
    var accessibilityLabel: String
    var metrics = GlassTabMetrics()
    var colors = GlassTabColors()
    /// Time source for clicks and drags (tests replace it).
    var now: () -> Double = CACurrentMediaTime

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.glassTabSolidPill) private var solidPill
    @State private var livePress: GlassTabPress?
    /// True while the press gesture runs; SwiftUI resets it on the gesture's end AND on its cancellation (which never
    /// calls `onEnded`).
    @GestureState private var gestureActive = false
    @Environment(\.glassTabPreviewPress) private var previewPress
    /// The press drawn: the pointer's, or a render's stand-in.
    private var press: GlassTabPress? { livePress ?? previewPress }

    var layout: Layout {
        let slots = metrics.slotFrames(tabs)
        return Layout(slots: slots,
                      container: CGRect(x: 0, y: 0, width: slots.last?.maxX ?? 0, height: metrics.height),
                      selection: metrics.pillFrame(tabs, progress: pager.progress))
    }

    var body: some View {
        let geometry = layout
        let frames = geometry.slots
        let pill = geometry.selection
        ZStack(alignment: .topLeading) {
            Capsule().fill(colors.track)
            glassPill(pill)
            labels(selected: false, frames: frames)
                .compositingGroup()
                .mask { PillCutout(pill: pill, inverted: true) }
            labels(selected: true, frames: frames)
                .compositingGroup()
                .mask { PillCutout(pill: pill, inverted: false) }
        }
        .frame(width: geometry.container.width, height: geometry.container.height)
        .contentShape(Capsule())
        .gesture(pressGesture(frames: frames))
        .onChange(of: gestureActive) { _, active in
            guard !active else { return }
            // On the next turn, after any `onEnded`: a press still held then was cancelled.
            Task { @MainActor in GlassTabPress.gestureDidReset(&livePress, pager: pager, time: now()) }
        }
        .focusable(interactions: .activate)  // keyboard focus only with keyboard navigation on, like the system control
        .onMoveCommand { direction in
            switch direction {
            case .left: pager.select(pager.selection - 1, at: now())
            case .right: pager.select(pager.selection + 1, at: now())
            default: break
            }
        }
        .onAppear { pager.reduceMotion = reduceMotion }
        .onChange(of: reduceMotion) { _, value in pager.reduceMotion = value }
        .accessibilityRepresentation {
            Picker(accessibilityLabel, selection: accessibilitySelection) {
                ForEach(tabs.indices, id: \.self) { i in Text(tabs[i].spokenLabel).tag(i) }
            }
            .pickerStyle(.segmented)
        }
    }

    /// What VoiceOver's picker reads and sets: the pager's selection; a pick goes through `select`, like a click.
    var accessibilitySelection: Binding<Int> {
        Binding(get: { pager.selection }, set: { pager.select($0, at: now()) })
    }

    @ViewBuilder private func glassPill(_ pill: CGRect) -> some View {
        let shape = Capsule()
        Group {
            if #available(macOS 26.0, *), !solidPill {
                // Not `.interactive()`: the pill never takes a hit (the bar's gesture does), so the press response is
                // ours, below.
                // The rim is a sibling below nothing interactive (the whole pill takes no hits), not an overlay.
                ZStack {
                    GlassEffectContainer {
                        shape.fill(.clear)
                            .frame(width: pill.width, height: pill.height)
                            .glassEffect(.regular.tint(colors.pill), in: .capsule)
                    }
                    shape.strokeBorder(colors.pillRim, lineWidth: 0.5).frame(width: pill.width, height: pill.height)
                }
            } else {
                ZStack {
                    shape.fill(colors.pill)
                        .shadow(color: .black.opacity(0.12), radius: 1, y: 0.5)
                    shape.strokeBorder(colors.pillRim, lineWidth: 0.5)
                }
                .frame(width: pill.width, height: pill.height)
            }
        }
        .scaleEffect(press?.onPill == true && !reduceMotion ? GlassTabPress.pillScale : 1)
        // Only the press animates here (the offset below follows the pager frame by frame, unanimated).
        .animation(GlassTabPress.pressSpring, value: press?.onPill == true)
        .offset(x: pill.minX, y: pill.minY)
        .allowsHitTesting(false)
    }

    private func labels(selected: Bool, frames: [CGRect]) -> some View {
        ZStack(alignment: .topLeading) {
            ForEach(tabs.indices, id: \.self) { i in
                label(tabs[i], selected: selected)
                    .frame(width: frames[i].width, height: metrics.height)
                    .opacity(press?.slot == i ? GlassTabPress.pressedLabelOpacity : 1)
                    .offset(x: frames[i].minX)
            }
        }
        .frame(width: frames.last?.maxX ?? 0, height: metrics.height, alignment: .topLeading)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func label(_ tab: GlassTab, selected: Bool) -> some View {
        HStack(spacing: metrics.countGap) {
            Text(tab.title)
                .font(Font(metrics.titleFont))
                .foregroundStyle(selected ? colors.selectedText : colors.text)
                .lineLimit(1)
                .fixedSize()
            if tab.count >= 1 {
                Text(String(tab.count))
                    .font(Font(metrics.countFont))
                    .foregroundStyle(colors.countText)
                    .frame(width: metrics.countWidth(tab.count), height: 16)
                    .background(Capsule().fill(colors.countFill))
            }
        }
    }

    /// Click: the slot under the pointer on release (`GlassTabPress`). Press on the pill and move: the pill follows the
    /// pointer, and the release settles it like a trackpad release (any tab may be the target).
    private func pressGesture(frames: [CGRect]) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .updating($gestureActive) { _, active, _ in active = true }
            .onChanged { value in
                if livePress == nil {
                    livePress = GlassTabPress.begin(at: value.startLocation, pager: pager, tabs: tabs, metrics: metrics, time: now())
                }
                livePress?.move(translation: value.translation.width, pager: pager, tabs: tabs, metrics: metrics, time: now())
            }
            .onEnded { value in
                livePress?.end(at: value.location, pager: pager, tabs: tabs, metrics: metrics, time: now())
                livePress = nil
            }
    }
}

/// What a pointer press on the bar does to the pager (drawing aside), so tests drive it without a window.
struct GlassTabPress: Equatable {
    static let dragThreshold: CGFloat = 3
    static let pillScale: CGFloat = 1.03
    static let pressedLabelOpacity: Double = 0.6
    /// The pager's spring, for the press swell and its release.
    static let pressSpring = Animation.spring(response: GlassTabSpring.standard.response, dampingFraction: 1.0)

    /// Pressed on the pill: the pill is held where it is drawn (a settle under it stops there) and moving drags it.
    var onPill: Bool
    /// The tab under a press that is not on the pill: its label dims until release; the click commits on release.
    var slot: Int?
    /// The held pill's centre, the origin of a drag.
    var pillCentre: CGFloat
    var dragging = false

    @MainActor static func begin(at location: CGPoint, pager: GlassTabPager, tabs: [GlassTab], metrics: GlassTabMetrics,
                                 time: Double) -> GlassTabPress {
        let pill = metrics.pillFrame(tabs, progress: pager.progress)
        let onPill = pill.insetBy(dx: -metrics.inset, dy: -metrics.inset).contains(location)
        // Hold the pill at its presented position now, so a drag that starts after a pause moves from where it is drawn.
        if onPill { pager.grab(at: time) }
        return GlassTabPress(onPill: onPill, slot: onPill ? nil : metrics.slot(at: location.x, tabs), pillCentre: pill.midX)
    }

    @MainActor mutating func move(translation: CGFloat, pager: GlassTabPager, tabs: [GlassTab], metrics: GlassTabMetrics,
                                  time: Double) {
        guard onPill, dragging || abs(translation) >= Self.dragThreshold else { return }
        dragging = true
        pager.drag(to: metrics.progress(forPillCentre: pillCentre + translation, tabs), at: time)
    }

    /// The press ended without a mouse-up (SwiftUI cancelled the gesture, so `end` never ran): let go of a held pill,
    /// which settles on the nearest tab, and select nothing. After a normal mouse-up `end` has already cleared `live`.
    @MainActor static func gestureDidReset(_ live: inout GlassTabPress?, pager: GlassTabPager, time: Double) {
        guard let press = live else { return }
        live = nil
        if press.onPill { pager.release(at: time, oneStep: false) }
    }

    @MainActor func end(at location: CGPoint, pager: GlassTabPager, tabs: [GlassTab], metrics: GlassTabMetrics, time: Double) {
        if dragging {
            pager.release(at: time, oneStep: false)
            return
        }
        if let index = metrics.slot(at: location.x, tabs), location.y >= -8, location.y <= metrics.height + 8 {
            pager.select(index, at: time)
        } else if onPill {
            // A held pill let go away from the bar settles on the nearest tab.
            pager.release(at: time, oneStep: false)
        }
    }
}

extension EnvironmentValues {
    /// Draw the pill as a solid capsule instead of Liquid Glass. Offscreen renders only: `cacheDisplay` cannot capture
    /// glass, which the window server composites on screen.
    @Entry var glassTabSolidPill = false
    /// Renders only: draw the bar as if this press were held.
    @Entry var glassTabPreviewPress: GlassTabPress?
}

/// The pill's shape as a mask: inside only, or everything but the inside.
private struct PillCutout: View {
    let pill: CGRect
    let inverted: Bool
    var body: some View {
        Canvas { context, size in
            var path = Path(roundedRect: pill, cornerRadius: pill.height / 2, style: .continuous)
            if inverted {
                var all = Path(CGRect(origin: .zero, size: size))
                all.addPath(path)
                path = all
                context.fill(path, with: .color(.black), style: FillStyle(eoFill: true))
            } else {
                context.fill(path, with: .color(.black))
            }
        }
    }
}

// MARK: - The system's tab bar

/// Where the system's tab bar gets its glass capsule.
enum GlassTabCapsule: Equatable {
    /// The toolbar's (macOS 26 and later); off a toolbar, the system's own segmented look (BrainBar's window, unchanged).
    case system
    /// The toolbar's where there is one; anywhere else the bar hosts its own `NSGlassEffectView` capsule, so it is glass
    /// at rest with no dividers and no stroke (VoiceBar's notch drawers). Before macOS 26: the system's own look.
    case automatic
}

/// The pager's tabs on the system's segmented control, with one selection that follows the fingers (Etan, 30 Nov 2026,
/// on 1.6.17: "BrainBar tabs do not update until the next page locks in"). In the toolbar, AppKit draws the glass capsule
/// around the tabs and the labels in the system font, with keyboard focus. The segments size to their labels (`.fit`),
/// so the space before the first label equals the space after the last, and the control's width never changes.
///
/// The control cannot draw a selection between two tabs: AppKit and SwiftUI have no fractional selection. So it keeps
/// no selection of its own (`selectedSegment` stays -1), and one selection sits behind its labels instead:
/// - Frame: interpolated between its rest frames by `GlassTabPager.progress`, on every change. It has no animation of
///   its own: the pager's spring moves it, the same spring that moves the pages.
/// - Rest frames: on glass, centred on each label's ink as the window draws it, with the system's padding (8.5 pt in the
///   36 pt capsule) and 4.5 pt from the capsule at the ends; off glass, each segment inset 1/8 of the height. Segment
///   rects come from the control's own accessibility elements, pinned to its bezel.
/// - Material: inside the toolbar's glass capsule (macOS 26 and later), the system's glass (`NSGlassEffectView`, in its
///   own container so it stays a crisp capsule there). Anywhere else (macOS 14 and 15, an app linked before macOS 26, a
///   bar outside a toolbar) the system's own selected segment (a one-segment control) at the moving frame.
/// - Labels: on glass, AppKit draws the control itself (its own label layers, in their own places; it does not call
///   the cell there, and draws no separators with no selection). Off glass, `GlassTabDrawingCell` draws it where AppKit
///   lays that cell out as its own (so a press dims its label); otherwise `GlassTabSegmentedCell`. Off glass the
///   system's separators still cross the moving selection (no cell code can remove them; w391 round 2).
///   One ink whatever the selection, so nothing changes at the halfway point.
/// - Press: the selection grows into clear glass above the capsule and springs back on release. Off glass the selection
///   keeps the system segment's slight outset and the pressed tab's label dims.
///
/// Pointer (`GlassTabSegmentPress`): a press on another tab sends the selection there on the spring, and a press on the
/// selection holds it; moving then drags it 1:1, and the release settles like a trackpad release, landing on any tab.
/// Under 3 pt of travel the release is a click. Keyboard focus and Space are the control's. VoiceOver reads a picker over
/// `selection`, which changes when the user commits to a tab, never on each frame.
struct GlassTabSegments: View {
    @ObservedObject var pager: GlassTabPager
    let tabs: [GlassTab]
    var accessibilityLabel: String
    /// Where the glass capsule comes from. `.system` (the default): the toolbar's, and off a toolbar the system's own
    /// segmented look. `.automatic`: the toolbar's where there is one, otherwise the bar hosts its own (VoiceBar's notch
    /// drawers, which have no toolbar).
    var capsule: GlassTabCapsule = .system
    /// The control's size. nil: the environment's (a toolbar asks for large); a bar hosting its own capsule is large,
    /// the toolbar's size, unless this says otherwise.
    var size: ControlSize?
    /// The height of a capsule the bar hosts itself. nil: the toolbar's capsule for the size (36 pt at large). Taller
    /// keeps the same 1/8 inset, so the selection stays concentric (VoiceBar's notch rows: 38 pt, 2.4.8's capsule).
    var capsuleHeight: CGFloat?
    /// Time source for clicks (tests replace it).
    var now: () -> Double = CACurrentMediaTime

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// A segment's label: the title, then the count when there is one ("Backups 2").
    static func label(_ tab: GlassTab) -> String { tab.count >= 1 ? "\(tab.title) \(tab.count)" : tab.title }

    var body: some View {
        Segments(labels: tabs.map(Self.label), symbols: tabs.map(\.symbol), pager: pager,
                 accessibilityLabel: accessibilityLabel, capsule: capsule, size: size, capsuleHeight: capsuleHeight,
                 now: now)
            .fixedSize()
            .onAppear { pager.reduceMotion = reduceMotion }
            .onChange(of: reduceMotion) { _, value in pager.reduceMotion = value }
            .accessibilityRepresentation {
                Picker(accessibilityLabel, selection: accessibilitySelection) {
                    ForEach(tabs.indices, id: \.self) { i in Text(tabs[i].spokenLabel).tag(i) }
                }
                .pickerStyle(.segmented)
            }
    }

    /// What VoiceOver's picker reads and sets: the selected tab, which changes when a release, click or key commits to
    /// it (never at each frame of a swipe). A pick goes through `select`, like a click.
    var accessibilitySelection: Binding<Int> {
        Binding(get: { pager.selection }, set: { pager.select($0, at: now()) })
    }

    /// The control and its indicator. The indicator follows the pager directly (not through SwiftUI updates), so a frame
    /// of the pager is a frame of the indicator, during a pointer drag too.
    struct Segments: NSViewRepresentable {
        let labels: [String]
        var symbols: [String?] = []
        let pager: GlassTabPager
        let accessibilityLabel: String
        var capsule: GlassTabCapsule = .system
        var size: ControlSize?
        var capsuleHeight: CGFloat?
        let now: () -> Double

        func makeNSView(context: Context) -> GlassTabSegmentsView {
            let view = GlassTabSegmentsView()
            update(view, context: context)
            return view
        }

        func updateNSView(_ view: GlassTabSegmentsView, context: Context) { update(view, context: context) }

        private func update(_ view: GlassTabSegmentsView, context: Context) {
            // In a toolbar the system asks for its large size (macOS 26: a 36 pt capsule). SwiftUI hands that size to a
            // control it hosts directly, but not to one inside a container, so it is passed on here.
            let controlSize = size.map(Self.controlSize)
                ?? (capsule == .system ? Self.controlSize(context.environment.controlSize) : .large)
            view.configure(labels: labels, accessibilityLabel: accessibilityLabel, controlSize: controlSize,
                           symbols: symbols, capsule: capsule, capsuleHeight: capsuleHeight)
            view.attach(pager, now: now)
        }

        static func controlSize(_ size: ControlSize) -> NSControl.ControlSize {
            switch size {
            case .mini: return .mini
            case .small: return .small
            case .large: return .large
            case .extraLarge:
                if #available(macOS 26.0, *) { return .extraLarge }
                return .large
            default: return .regular
            }
        }
    }
}

/// Where the selection sits, from the control's own layout. Pure, so tests check it without a window.
struct GlassTabSegmentGeometry: Equatable {
    /// Each segment's rect in the control (its hit area, from the control's accessibility elements), in order.
    var segments: [CGRect]
    /// The selection's frame at rest on each tab. Default: the segment inset by `inset` on every side. From the
    /// control's own drawing (`restFrames(labelInk:in:)`): centred on the label's ink with the system's padding.
    var rests: [CGRect]

    /// A fixed inset (the bar's own capsule: the toolbar's 4.5 pt at any capsule height); nil: 1/8 of the height.
    var fixedInset: CGFloat?

    init(segments: [CGRect], rests: [CGRect]? = nil, fixedInset: CGFloat? = nil) {
        self.segments = segments
        self.fixedInset = fixedInset
        let inset = fixedInset ?? (segments.first?.height ?? 0) / 8
        self.rests = rests ?? segments.map { $0.isEmpty ? $0 : $0.insetBy(dx: inset, dy: inset) }
    }

    /// The selection's inset from the capsule, equal on every side. AppKit draws its own selected segment one-eighth of
    /// the control's height inside the capsule (4.5 pt in macOS 26's 36 pt toolbar capsule, measured on macOS 27), so
    /// the corners stay concentric with the capsule.
    var inset: CGFloat { fixedInset ?? (segments.first?.height ?? 0) / 8 }

    /// The system's padding around a selected label's ink: 8.5 pt in the 36 pt capsule, scaled with the height
    /// (measured on macOS 27's own selection: Overview runs 4.5…77 pt around ink at 12.5…68).
    var labelPadding: CGFloat { (segments.first?.height ?? 0) * 8.5 / 36 }

    /// The rest frames from each label's ink span (x, in the control): the ink with `labelPadding` either side, inset
    /// vertically, and kept `inset` inside the bezel at the two ends.
    func restFrames(labelInk: [ClosedRange<CGFloat>], in bezel: CGRect) -> [CGRect] {
        guard labelInk.count == segments.count, let first = segments.first else { return rests }
        return labelInk.map { ink in
            var minX = ink.lowerBound - labelPadding, maxX = ink.upperBound + labelPadding
            if minX < bezel.minX + inset { maxX += bezel.minX + inset - minX; minX = bezel.minX + inset }
            if maxX > bezel.maxX - inset { minX -= maxX - (bezel.maxX - inset); maxX = bezel.maxX - inset }
            return CGRect(x: minX, y: first.minY + inset, width: maxX - minX, height: first.height - 2 * inset)
        }
    }

    private static func lerp(_ frames: [CGRect], _ progress: Double) -> CGRect {
        guard !frames.isEmpty else { return .zero }
        let p = min(max(progress.isFinite ? progress : 0, 0), Double(frames.count - 1))
        let lower = Int(p.rounded(.down))
        let upper = min(lower + 1, frames.count - 1)
        let t = CGFloat(p - Double(lower))
        let a = frames[lower], b = frames[upper]
        return CGRect(x: a.minX + (b.minX - a.minX) * t, y: a.minY + (b.minY - a.minY) * t,
                      width: a.width + (b.width - a.width) * t, height: a.height + (b.height - a.height) * t)
    }

    /// The segment frame at `progress` (where the system's own selected segment is drawn off glass): x and width
    /// interpolate between neighbouring segments; past an end it stays on that end.
    func segmentFrame(progress: Double) -> CGRect { Self.lerp(segments, progress) }

    /// The selection at `progress`: between neighbouring rest frames, x and width interpolate; past an end it stays on
    /// that end (the pager's rubber band moves the pages, the selection stays on the bar).
    func indicatorFrame(progress: Double) -> CGRect { Self.lerp(rests, progress) }

    /// The selection's centre at `progress`, continued past the ends by the end tab's width (the inverse of
    /// `progress(forCentre:)`), so a drag that starts in an overscroll keeps it.
    func centre(forProgress p: Double) -> CGFloat {
        // In the direction of increasing tabs (right to left, segment 0 is the rightmost): x is mirrored, so one rule
        // serves both directions.
        let s = direction
        let centres = rests.map { $0.midX * s }
        guard let first = centres.first, let last = centres.last else { return 0 }
        if p <= 0 { return (first + CGFloat(p) * max(segments[0].width, 1)) * s }
        let top = Double(centres.count - 1)
        if p >= top { return (last + CGFloat(p - top) * max(segments[segments.count - 1].width, 1)) * s }
        let i = Int(p.rounded(.down)), t = CGFloat(p - Double(i))
        return (centres[i] + (centres[i + 1] - centres[i]) * t) * s
    }

    /// 1 when the tabs run left to right, -1 right to left (segment 0 to the right of the last).
    var direction: CGFloat {
        guard let first = segments.first, let last = segments.last, segments.count > 1 else { return 1 }
        return first.midX > last.midX ? -1 : 1
    }

    /// The position (in tabs) whose selection centre is at `x`: piecewise linear between rest centres, and past an end
    /// by that end's width, so a drag maps 1:1 onto the pager (whose rubber band takes over past an end).
    func progress(forCentre x: CGFloat) -> Double {
        let s = direction, x = x * s
        let centres = rests.map { $0.midX * s }
        guard let first = centres.first, let last = centres.last else { return 0 }
        if x <= first { return Double((x - first) / max(segments[0].width, 1)) }
        if x >= last { return Double(centres.count - 1) + Double((x - last) / max(segments[segments.count - 1].width, 1)) }
        for i in 0..<(centres.count - 1) where x <= centres[i + 1] {
            return Double(i) + Double((x - centres[i]) / max(centres[i + 1] - centres[i], 1))
        }
        return Double(centres.count - 1)
    }

    /// The segment under `x`, if any.
    func segment(at x: CGFloat) -> Int? { segments.firstIndex { x >= $0.minX && x < $0.maxX } }
}

/// What a pointer press on the system's tabs does to the pager (drawing aside), so tests drive it without a window.
/// - Press on the selection: it is held where it is drawn (a settle under it stops there), and moving drags it.
/// - Press on another tab: the spring heads for that tab (as the system's lens goes to a pressed segment), but nothing
///   is selected yet. Moving retargets the spring to the pointer's place, so the selection approaches the pointer
///   continuously; once it has caught up (`catchUp`) the drag holds the pager 1:1.
/// - The drag follows the pointer 1:1 from the pager's own raw position (an overscroll is kept); when the segments change
///   size mid-press the anchor moves to where the pager is now, so the drag never reverses.
/// - Release: under `clickSlop` of travel on the bar, a click on the segment under it (selected now); after a drag, the
///   swipe's release rule; a press on another tab let go elsewhere without a drag goes back to the selection.
struct GlassTabSegmentPress: Equatable {
    static let clickSlop: CGFloat = 3
    static let pressedLabelAlpha: CGFloat = 0.6
    /// How far the pressed selection swells, each side (pt): the glass answers the press, on the pager's spring.
    static let pressedOutset: CGFloat = 1.5
    /// How close (in tabs) the spring must be to the pointer's place before the drag holds the pager 1:1.
    static let catchUp = 0.02

    /// The segment under the press.
    var segment: Int?
    /// A press on another tab: the tab the spring was sent to, until the drag catches up and holds the pager.
    var chasedTab: Int?
    /// The pager's raw position and the pointer's x where the drag is measured from, and the layout they were taken in.
    var anchorPosition: Double?
    var anchorX: CGFloat
    var anchorGeometry: GlassTabSegmentGeometry
    /// The pointer's last x.
    var lastX: CGFloat
    /// The pointer's x at the press, and the farthest it has moved from there.
    var startX: CGFloat
    var travelled: CGFloat = 0

    @MainActor static func begin(at x: CGFloat, geometry: GlassTabSegmentGeometry, pager: GlassTabPager,
                                 time: Double) -> GlassTabSegmentPress {
        let segment = geometry.segment(at: x)
        // Hit-tested where the selection is drawn (under Reduce Motion a settle draws its target at once).
        let indicator = geometry.indicatorFrame(progress: pager.displayedPosition)
        let onSelection = x >= indicator.minX - geometry.inset && x <= indicator.maxX + geometry.inset
        var press = GlassTabSegmentPress(segment: segment, chasedTab: nil, anchorPosition: nil, anchorX: x,
                                         anchorGeometry: geometry, lastX: x, startX: x)
        if !onSelection, let segment {
            press.chasedTab = segment
            pager.preview(position: Double(segment), at: time)
        } else {
            if pager.phase == .settling { pager.grab(at: time) }
            press.anchorPosition = pager.trackingPosition
        }
        return press
    }

    /// Where the pointer puts the selection while a press on another tab is still being caught up with.
    func chasedPosition(at x: CGFloat, geometry: GlassTabSegmentGeometry) -> Double? {
        guard let chasedTab else { return nil }
        return geometry.progress(forCentre: geometry.centre(forProgress: Double(chasedTab)) + (x - startX))
    }

    @MainActor mutating func move(to x: CGFloat, geometry: GlassTabSegmentGeometry, pager: GlassTabPager, time: Double) {
        travelled = max(travelled, abs(x - startX))
        defer { lastX = x }
        if let target = chasedPosition(at: x, geometry: geometry) {
            // Only a drag (horizontal travel past `clickSlop`) takes hold: moving straight off the bar is still a press
            // that the release may undo.
            // Caught up with where the spring can go (the bar's ends clamp it); then the pointer's own place, past an
            // end too, is where the drag takes hold, so the pager's rubber band and release rule take over.
            let reachable = min(max(target, 0), Double(pager.lastIndex))
            guard travelled >= Self.clickSlop, abs(pager.progress - reachable) <= Self.catchUp else {
                pager.preview(position: target, at: time)
                return
            }
            // Caught up: the drag holds the pager, the selection under the pointer.
            pager.grab(at: time)
            pager.drag(to: target, at: time)
            chasedTab = nil
            anchorPosition = target
            anchorX = x
            anchorGeometry = geometry
            return
        }
        if anchorPosition == nil || geometry != anchorGeometry || pager.phase != .tracking {
            // Take hold where the pager is now (a layout that changed under the press, or a settle), from the pointer's
            // last point: the next point moves it by exactly the pointer's movement.
            guard x != lastX || anchorPosition != nil else { return }
            if pager.phase != .tracking { pager.grab(at: time) }
            anchorPosition = pager.trackingPosition
            anchorX = lastX
            anchorGeometry = geometry
        }
        guard let anchorPosition else { return }
        let target = geometry.progress(forCentre: geometry.centre(forProgress: anchorPosition) + (x - anchorX))
        pager.drag(to: target, at: time)
    }

    @MainActor func end(at point: CGPoint, bounds: CGRect, geometry: GlassTabSegmentGeometry, pager: GlassTabPager,
                        time: Double) {
        let onBar = point.y >= bounds.minY - 8 && point.y <= bounds.maxY + 8
        if travelled < Self.clickSlop, onBar, let index = geometry.segment(at: point.x) {
            pager.select(index, at: time)
        } else if travelled < Self.clickSlop, !onBar, pager.provisionalTarget != nil {
            // Let go off the bar without a drag: nothing the press did is kept.
            pager.cancelPreview(at: time)
        } else if let target = chasedPosition(at: point.x, geometry: geometry) {
            if travelled >= Self.clickSlop {
                pager.select(Int(target.rounded()), at: time)
            } else {
                pager.cancelPreview(at: time)
            }
        } else if pager.phase == .tracking {
            pager.release(at: time, oneStep: false)
        }
    }

    /// The press ended without a mouse-up (the window closed, the view left it): nothing is selected that the press had
    /// not committed; a held drag settles like a release.
    @MainActor func cancel(pager: GlassTabPager, time: Double) {
        if chasedTab != nil {
            pager.cancelPreview(at: time)
        } else if pager.phase == .tracking {
            pager.release(at: time, oneStep: false)
        }
    }
}

/// The segmented control the tabs draw with: no selection of its own (`selectedSegment` stays -1). The pointer is the
/// host's (`GlassTabSegmentsView`); keyboard focus and Space are AppKit's. Its cell is swapped by `useDrawingCell`.
final class GlassTabSegmentedControl: NSSegmentedControl {
    override class var cellClass: AnyClass? {
        get { GlassTabSegmentedCell.self }
        set {}
    }

    var segmentCell: GlassTabSegmentedCell? { cell as? GlassTabSegmentedCell }

    /// Swaps in `GlassTabDrawingCell` (the cell draws the control: no separators, the press dim) or back to
    /// `GlassTabSegmentedCell` (AppKit draws the control: on glass, its own label layers in their own places),
    /// keeping every segment, the size, the style, the target and the action.
    func useDrawingCell(_ drawing: Bool) {
        useCell(drawing ? GlassTabDrawingCell.self : GlassTabSegmentedCell.self)
    }

    /// Swaps in a cell of `kind` (`GlassTabCapsuleCell` in the bar's own capsule: labels only, no bezel, no dividers).
    func useCell(_ kind: GlassTabSegmentedCell.Type) {
        guard let old = segmentCell, type(of: old) != kind else { return }
        let new: GlassTabSegmentedCell
        if kind == GlassTabCapsuleCell.self {
            new = GlassTabCapsuleCell()
        } else if kind == GlassTabDrawingCell.self {
            new = GlassTabDrawingCell()
        } else {
            new = GlassTabSegmentedCell()
        }
        new.trackingMode = old.trackingMode
        new.segmentCount = old.segmentCount
        for i in 0..<old.segmentCount {
            new.setLabel(old.label(forSegment: i) ?? "", forSegment: i)
            new.setImage(old.image(forSegment: i), forSegment: i)
            new.setImageScaling(old.imageScaling(forSegment: i), forSegment: i)
            new.setWidth(old.width(forSegment: i), forSegment: i)
            new.setToolTip(old.toolTip(forSegment: i), forSegment: i)
        }
        new.segmentStyle = old.segmentStyle
        new.controlSize = old.controlSize
        new.font = old.font
        new.pressedSegment = old.pressedSegment
        new.segmentRects = old.segmentRects
        new.glass = old.glass
        new.suppressesHover = old.suppressesHover
        let target = self.target, action = self.action, label = accessibilityLabel(), distribution = segmentDistribution
        cell = new
        segmentDistribution = distribution
        self.target = target
        self.action = action
        setAccessibilityLabel(label)
        selectedSegment = -1
        invalidateIntrinsicContentSize()
        needsDisplay = true
        // The tracking areas belong to the cell that built them: rebuild them for the new one.
        updateTrackingAreas()
    }

    /// The host's pointer handling; false: not handled (no layout yet), so the system control takes the event.
    var onMouse: ((NSEvent) -> Bool)?
    /// Holds AppKit's segment hover back (true: a press is held or the pages move) or lets it run again (false, at rest):
    /// the cell's rollover gate answers AppKit's tracking rebuild. A no-op where the gate is not installed.
    func setHoverSuppressed(_ suppressed: Bool) {
        guard let cell = segmentCell, cell.suppressesHover != suppressed,
              GlassTabSegmentedCell.rolloverGateInstalled
        else { return }
        cell.suppressesHover = suppressed
        updateTrackingAreas()
    }

    override func mouseDown(with event: NSEvent) {
        if onMouse?(event) == true { return }
        super.mouseDown(with: event)
    }

    override func mouseDragged(with event: NSEvent) {
        if onMouse?(event) == true { return }
        super.mouseDragged(with: event)
    }

    override func mouseUp(with event: NSEvent) {
        if onMouse?(event) == true { return }
        super.mouseUp(with: event)
    }
}

/// The tabs' cell: where AppKit draws through it, the pressed segment's label dims. It overrides only `drawInterior`,
/// which keeps the control's own metrics in every look. macOS 26's own drawing of the control (the toolbar's glass
/// look) does not call it. The separators are the system's: no cell code removes them (off glass AppKit draws them
/// outside anything a cell can redraw; measured, w391 round 2).
class GlassTabSegmentedCell: NSSegmentedCell {
    /// The pressed segment: its label dims until release.
    var pressedSegment: Int?
    /// The segments' rects (control coordinates), which the separators sit between.
    var segmentRects: [CGRect] = []
    /// Whether the selection is the system's glass (inside the toolbar's capsule) rather than its own selected segment.
    var glass = false
    var suppressesHover = false

    /// AppKit rechecks the pointer and sets rollover when it rebuilds tracking after a toolbar geometry change.
    /// Gate that rebuild on our cell subclass. If the system hook is unavailable, AppKit keeps its normal hover.
    static let rolloverGateInstalled: Bool = {
        let selector = NSSelectorFromString("_needsRolloverTrackingWithPerSegmentTracking:")
        guard let method = class_getInstanceMethod(NSSegmentedCell.self, selector),
              let encoding = method_getTypeEncoding(method),
              String(cString: encoding) == "B24@0:8^B16"
        else { return false }
        typealias NeedsTracking = @convention(c) (AnyObject, Selector, UnsafeMutableRawPointer?) -> Bool
        let original = unsafeBitCast(method_getImplementation(method), to: NeedsTracking.self)
        let needsTracking: @convention(block) (GlassTabSegmentedCell, UnsafeMutableRawPointer?) -> Bool = { cell, perSegment in
            guard cell.suppressesHover else { return original(cell, selector, perSegment) }
            perSegment?.storeBytes(of: false, as: Bool.self)
            return false
        }
        let implementation = imp_implementationWithBlock(needsTracking)
        if class_addMethod(GlassTabSegmentedCell.self, selector, implementation, encoding) { return true }
        imp_removeBlock(implementation)
        return false
    }()

    override func drawInterior(withFrame frame: NSRect, in controlView: NSView) {
        guard let pressed = pressedSegment.flatMap({ segmentRects.indices.contains($0) ? segmentRects[$0] : nil }),
              let context = NSGraphicsContext.current?.cgContext
        else {
            super.drawInterior(withFrame: frame, in: controlView)
            return
        }
        context.saveGState()
        context.addRect(frame)
        context.addRect(pressed)
        context.clip(using: .evenOdd)
        super.drawInterior(withFrame: frame, in: controlView)
        context.restoreGState()
        context.saveGState()
        context.setAlpha(GlassTabSegmentPress.pressedLabelAlpha)
        context.clip(to: pressed)
        super.drawInterior(withFrame: frame, in: controlView)
        context.restoreGState()
    }
}

/// The cell that draws the whole control itself (macOS 26 otherwise draws it without its cell), so the press dim
/// draws. Used off glass only: on glass AppKit's own drawing places the labels 1 to 1.5 pt from where
/// this cell does (measured), and the gap test measures AppKit's. Used only where AppKit lays it out exactly as its own
/// cell: before macOS 26 a cell that overrides `draw(withFrame:in:)` gets legacy metrics (219 × 40 pt and no alignment
/// insets, against 183 × 30 pt with 5 pt).
final class GlassTabDrawingCell: GlassTabSegmentedCell {
    /// Whether this AppKit lays a control with this cell out as with its own: checked once, on two offscreen controls.
    @MainActor static let keepsSystemMetrics: Bool = {
        func control(_ cell: NSSegmentedCell?) -> NSSegmentedControl {
            let control = NSSegmentedControl(labels: ["Overview", "Backups"], trackingMode: .selectOne, target: nil, action: nil)
            if let cell {
                cell.segmentCount = 2
                cell.setLabel("Overview", forSegment: 0)
                cell.setLabel("Backups", forSegment: 1)
                cell.trackingMode = .selectOne
                control.cell = cell
            }
            control.segmentStyle = .automatic
            control.segmentDistribution = .fit
            return control
        }
        let system = control(nil), drawing = control(GlassTabDrawingCell())
        return system.intrinsicContentSize == drawing.intrinsicContentSize
            && system.alignmentRectInsets.left == drawing.alignmentRectInsets.left
    }()

    /// Overriding it is what makes macOS 26 draw the control through the cell, and so through `drawInterior`.
    override func draw(withFrame cellFrame: NSRect, in controlView: NSView) {
        super.draw(withFrame: cellFrame, in: controlView)
    }
}

/// The cell inside the bar's own glass capsule: it draws the labels (and icons) only, through `drawInterior`, so the
/// press dims a label as elsewhere. No bezel and no dividers: off a toolbar AppKit draws both even inside an
/// `NSGlassEffectView` (measured on macOS 27, w424), and the capsule is the glass's. Overriding `draw(withFrame:in:)` is
/// also what makes macOS 26 draw the control through its cell.
final class GlassTabCapsuleCell: GlassTabSegmentedCell {
    override func draw(withFrame cellFrame: NSRect, in controlView: NSView) {
        drawInterior(withFrame: cellFrame, in: controlView)
    }

    /// Each segment's own content (its icon and label) in its rect, and nothing between them: `drawInterior` would also
    /// draw the dividers. Until the segments' rects are known (the first layout) nothing is drawn. A press does not dim
    /// the label here: in the toolbar's capsule AppKit does not dim it either, and the swelling glass answers the press.
    override func drawInterior(withFrame frame: NSRect, in controlView: NSView) {
        guard segmentRects.count == segmentCount else { return }
        for (i, rect) in segmentRects.enumerated() { drawSegment(i, inFrame: rect, with: controlView) }
    }
}

/// The control with its selection behind it. Follows the pager directly: each change of `progress` moves the
/// selection, with no SwiftUI pass in between. Inside the system's glass capsule (a toolbar, macOS 26 and later) the
/// selection is the system's glass; anywhere else it is the system's own selected segment (a one-segment control).
final class GlassTabSegmentsView: NSView {
    let control = GlassTabSegmentedControl(labels: [], trackingMode: .selectOne, target: nil, action: nil)
    /// The glass selection (macOS 26 and later), shown only inside the system's glass.
    let glassIndicator: NSView?
    /// The clear press lens lives above the window's capsule, outside its glass compositing group.
    private(set) var pressLens: NSView?
    private var pressLabels: GlassTabPressLabels?
    /// The system's selected segment, shown anywhere else: one selected segment, sized to the selection's frame.
    let systemIndicator: NSSegmentedControl = {
        let control = NSSegmentedControl(labels: [""], trackingMode: .selectOne, target: nil, action: nil)
        control.segmentStyle = .automatic
        control.selectedSegment = 0
        control.refusesFirstResponder = true
        control.setAccessibilityElement(false)
        return control
    }()
    private weak var pager: GlassTabPager?
    private var now: () -> Double = CACurrentMediaTime
    private var watch: AnyCancellable?
    private var watchMotion: AnyCancellable?
    private var watchSelection: AnyCancellable?
    private var press: GlassTabSegmentPress?
    /// The layout the selection is drawn from.
    private(set) var geometry = GlassTabSegmentGeometry(segments: [])
    /// The selection's frame in the control, as drawn now (swollen while pressed).
    private(set) var indicatorFrame: CGRect = .zero
    /// The segments' rects need reading again (a layout or a change of labels or size since they were read).
    private var segmentsStale = true
    private var lastProgress: Double = 0
    private var inkPending = false
    /// Whether a pointer press is held. Trackpad swipes never set this.
    private(set) var isPressed = false
    private var bubbleAmount: Double = 0
    private var bubbleStart: (time: Double, amount: Double)?
    private var bubbleLink: CADisplayLink?

    override init(frame: NSRect) {
        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView()
            glass.tintColor = GlassTabSegmentsView.glassTint
            // Its own container: inside the toolbar's glass, a lone glass view melts into it (soft, no edge).
            let container = NSGlassEffectContainerView()
            container.spacing = 0
            container.contentView = glass
            container.isHidden = true
            container.setAccessibilityElement(false)
            glassIndicator = container
        } else {
            glassIndicator = nil
        }
        super.init(frame: frame)
        clipsToBounds = false
        addSubview(systemIndicator)
        if let glassIndicator { addSubview(glassIndicator) }
        control.segmentStyle = .automatic
        control.segmentDistribution = .fit
        control.selectedSegment = -1
        control.target = self
        control.action = #selector(picked(_:))
        control.setContentHuggingPriority(.required, for: .horizontal)
        control.setContentCompressionResistancePriority(.required, for: .horizontal)
        control.onMouse = { [weak self] event in self?.handle(event) ?? false }
        addSubview(control)
    }

    @available(*, unavailable, message: "built in code only")
    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    /// The glass's tint: enough for the selection to read in both appearances, not only as refraction. Light: black 0.14
    /// (at 0.07 the M1 measured Δ11–15 against the capsule, against Δ30 for the system's own selected segment).
    static let glassTint = NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor.white.withAlphaComponent(0.14)
            : NSColor.black.withAlphaComponent(0.14)
    }

    override var intrinsicContentSize: NSSize {
        let size = control.intrinsicContentSize
        guard hostedCapsule != nil else { return size }
        // The capsule is the bezel: the control's visible width, at the toolbar capsule's height (or taller).
        let insets = control.alignmentRectInsets
        let height = max(capsuleHeight ?? defaultCapsuleHeight, size.height - insets.top - insets.bottom, minimumCapsuleHeight)
        return NSSize(width: size.width - insets.left - insets.right, height: height)
    }

    override var alignmentRectInsets: NSEdgeInsets { hostedCapsule == nil ? control.alignmentRectInsets : NSEdgeInsets() }

    /// Whether the selection is glass: on macOS 26 and later, inside the system's own glass (the toolbar's capsule,
    /// an `NSGlassEffectView` around this view). Elsewhere (an app linked before macOS 26 draws no capsule; a bar
    /// outside a toolbar) the system's own selected segment matches the control the system draws there.
    var drawsGlass: Bool {
        guard #available(macOS 26.0, *), glassIndicator != nil else { return false }
        return hostedCapsule != nil || systemGlassAround
    }

    func configure(labels: [String], accessibilityLabel: String, controlSize: NSControl.ControlSize,
                   symbols: [String?] = [], capsule: GlassTabCapsule = .system, capsuleHeight: CGFloat? = nil) {
        var changed = false
        if control.controlSize != controlSize {
            control.controlSize = controlSize
            systemIndicator.controlSize = controlSize
            changed = true
        }
        if control.segmentCount != labels.count {
            control.segmentCount = labels.count
            changed = true
        }
        let symbols = labels.indices.map { symbols.indices.contains($0) ? symbols[$0] : nil }
        // The icons as resolved: an empty or unknown symbol name resolves to none, and that tab keeps its title.
        let icons = symbols.map { $0.flatMap { Self.symbolIcon($0, controlSize: controlSize) } }
        // A tab with an icon draws the icon ABOVE its title (VoiceBar 2.4.8's Settings row): the system lays a segment's
        // image beside its label, never above it, so the pair is one template image in the segment's own image slot
        // (AppKit sizes the segment to it and tints it with the label colour) and the label slot stays empty.
        for (i, label) in labels.enumerated() {
            let shown = icons[i] == nil ? label : ""
            guard control.label(forSegment: i) != shown else { continue }
            control.setLabel(shown, forSegment: i)
            changed = true
        }
        if self.symbols != symbols || titles != labels || changed {
            self.symbols = symbols
            titles = labels
            // One icon box for the row, the tallest symbol's height: each glyph is centred in it and every title starts
            // under it, so the titles share one baseline whatever their icons' heights (Narration's speaker is shorter).
            let iconBox = icons.compactMap { $0?.size.height }.max() ?? 0
            for (i, label) in labels.enumerated() {
                let image = icons[i].map { Self.stackedImage(icon: $0, iconBox: iconBox, title: label, controlSize: controlSize) }
                guard image != nil || control.image(forSegment: i) != nil else { continue }
                control.setImage(image, forSegment: i)
                control.setImageScaling(.scaleNone, forSegment: i)
                control.setToolTip(image == nil ? nil : label, forSegment: i)
            }
            changed = true
        }
        if control.accessibilityLabel() != accessibilityLabel { control.setAccessibilityLabel(accessibilityLabel) }
        if control.selectedSegment != -1 { control.selectedSegment = -1 }
        if self.capsule != capsule || self.capsuleHeight != capsuleHeight {
            self.capsule = capsule
            self.capsuleHeight = capsuleHeight
            changed = true
        }
        updateCapsuleHosting()
        applyCapsuleWidths()
        if changed {
            segmentsStale = true
            pressLabels?.needsDisplay = true
            invalidateIntrinsicContentSize()
            needsLayout = true
        }
    }

    // MARK: The bar's own capsule (`GlassTabCapsule.automatic`)

    /// The SF Symbols per segment, as last configured (an icon above the title; nil: title only).
    private(set) var symbols: [String?] = []
    private(set) var capsule: GlassTabCapsule = .system
    private(set) var capsuleHeight: CGFloat?
    /// The glass capsule this bar hosts itself, when it is `.automatic` and nothing around it is the system's glass. The
    /// selection and the control live in its content view, so AppKit draws them as it does inside the toolbar's capsule.
    private(set) var hostedCapsule: NSView?

    /// The titles as last configured (a tab with an icon draws its title inside its image).
    private(set) var titles: [String] = []

    /// The gap between an icon and the title under it (VoiceBar 2.4.8: 3 pt; 2 pt keeps 4 pt clear inside the selection).
    static let stackedGap: CGFloat = 2

    /// A tab's icon: the symbol at the label size, semibold (VoiceBar 2.4.8's Settings row).
    static func symbolIcon(_ name: String, controlSize: NSControl.ControlSize) -> NSImage? {
        guard !name.isEmpty else { return nil }
        let configuration = NSImage.SymbolConfiguration(pointSize: NSFont.systemFontSize(for: controlSize), weight: .semibold)
        return NSImage(systemSymbolName: name, accessibilityDescription: nil)?.withSymbolConfiguration(configuration)
    }

    /// A tab's icon above its title, centred on each other, as one template image (VoiceBar 2.4.8's Settings row: the
    /// title 3 pt smaller than the label size, medium; `stackedGap` between). The icon is centred in an `iconBox`-tall
    /// box shared by the row, so every title sits at the same height in its image and the row's titles share a
    /// baseline. The image's accessibility description is the title, so the segment keeps its name.
    static func stackedImage(icon: NSImage, iconBox: CGFloat, title: String, controlSize: NSControl.ControlSize) -> NSImage {
        let base = NSFont.systemFontSize(for: controlSize)
        let font = NSFont.systemFont(ofSize: max(base - 3, 9), weight: .medium)
        let text = NSAttributedString(string: title, attributes: [.font: font, .foregroundColor: NSColor.black])
        let textSize = text.size()
        let box = max(iconBox, icon.size.height)
        let size = NSSize(width: ceil(max(icon.size.width, textSize.width)), height: ceil(box + stackedGap + textSize.height))
        let image = NSImage(size: size, flipped: true) { rect in
            let iconRect = NSRect(x: (rect.width - icon.size.width) / 2, y: (box - icon.size.height) / 2,
                                  width: icon.size.width, height: icon.size.height)
            icon.draw(in: iconRect, from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
            text.draw(at: NSPoint(x: (rect.width - textSize.width) / 2, y: box + stackedGap))
            return true
        }
        image.isTemplate = true
        image.accessibilityDescription = title
        return image
    }

    /// The bar's own capsule when no height is given: the toolbar's for the size; with icons stacked over titles, 46 pt
    /// at large (VoiceBar 2.4.8's row height), scaled the same way: 2.4.8's icon, gap and title (28.5 pt of ink) then
    /// sit inside the 4.5 pt-inset selection with at least 4 pt to spare above and below.
    var defaultCapsuleHeight: CGFloat {
        let toolbar = Self.capsuleHeight(for: control.controlSize)
        let hasIcon = (0..<control.segmentCount).contains { control.image(forSegment: $0) != nil }
        return hasIcon ? toolbar * 46 / 36 : toolbar
    }

    /// The least height the bar's own capsule may take: its tallest content (an icon over a title, or a title) inside
    /// the selection's inset above and below, so an undersized `capsuleHeight` never clips it.
    var minimumCapsuleHeight: CGFloat {
        let font = control.font ?? NSFont.systemFont(ofSize: NSFont.systemFontSize(for: control.controlSize))
        let titles = NSAttributedString(string: "Hg", attributes: [.font: font]).size().height
        let images = (0..<control.segmentCount).compactMap { control.image(forSegment: $0)?.size.height }.max() ?? 0
        return ceil(max(titles, images) + 2 * Self.capsuleInset(for: control.controlSize))
    }

    /// The selection's inset in the bar's own capsule: the toolbar's 4.5 pt at large, scaled with the size.
    static func capsuleInset(for size: NSControl.ControlSize) -> CGFloat { capsuleHeight(for: size) / 8 }

    /// The system's padding between a selected label and its selection: 8.5 pt in the toolbar's 36 pt capsule.
    static func capsulePadding(for size: NSControl.ControlSize) -> CGFloat { capsuleHeight(for: size) * 8.5 / 36 }

    /// Whether the segments' widths are this bar's own (the bar's own capsule), so leaving it hands them back to AppKit.
    private var setsSegmentWidths = false

    /// In the bar's own capsule each segment is its content (title, or icon over title) plus the system's padding and
    /// the selection's inset on both sides, so the selection (the segment inset by `capsuleInset`) holds the content
    /// with the toolbar's 8.5 pt either side. Elsewhere AppKit sizes the segments to their labels, as before.
    private func applyCapsuleWidths() {
        guard hostedCapsule != nil else {
            if setsSegmentWidths {
                for i in 0..<control.segmentCount { control.setWidth(0, forSegment: i) }
                setsSegmentWidths = false
            }
            return
        }
        let size = control.controlSize
        let font = control.font ?? NSFont.systemFont(ofSize: NSFont.systemFontSize(for: size))
        let margin = Self.capsulePadding(for: size) + Self.capsuleInset(for: size)
        for i in 0..<control.segmentCount {
            let content = control.image(forSegment: i)?.size.width
                ?? NSAttributedString(string: control.label(forSegment: i) ?? "", attributes: [.font: font]).size().width
            let width = ceil(content + 2 * margin)
            if control.width(forSegment: i) != width { control.setWidth(width, forSegment: i) }
        }
        setsSegmentWidths = true
    }

    /// The toolbar's capsule height for a control size: 36 pt at large (macOS 26's toolbar), scaled down with it.
    static func capsuleHeight(for size: NSControl.ControlSize) -> CGFloat {
        switch size {
        case .mini: return 20
        case .small: return 24
        case .regular: return 30
        default: return 36
        }
    }

    /// The system's glass around this bar (a toolbar's capsule), not counting a capsule it hosts itself.
    private var systemGlassAround: Bool {
        sequence(first: superview, next: { $0?.superview }).contains { $0 is NSGlassEffectView }
    }

    /// Whether this bar hosts its own capsule now: `.automatic`, macOS 26 and later, and no system glass around it.
    var wantsHostedCapsule: Bool {
        guard #available(macOS 26.0, *), capsule == .automatic, glassIndicator != nil else { return false }
        return !systemGlassAround
    }

    /// Puts the selection and the control inside a capsule of the bar's own, or back directly in the bar.
    private func updateCapsuleHosting() {
        let wants = wantsHostedCapsule
        guard wants != (hostedCapsule != nil) else { return }
        let parts: [NSView] = [systemIndicator, hoverIndicator] + (glassIndicator.map { [$0] } ?? []) + [control]
        let responder = window?.firstResponder === control
        if wants, #available(macOS 26.0, *) {
            let glass = NSGlassEffectView()
            glass.setAccessibilityElement(false)
            let content = NSView()
            content.clipsToBounds = false
            glass.contentView = content
            for part in parts {
                part.removeFromSuperview()
                content.addSubview(part)
            }
            addSubview(glass)
            hostedCapsule = glass
        } else {
            // The hover fill is the bar's own capsule's: the toolbar's capsule draws AppKit's hover.
            for part in parts where part !== hoverIndicator {
                part.removeFromSuperview()
                addSubview(part)
            }
            hoverIndicator.removeFromSuperview()
            hostedCapsule?.removeFromSuperview()
            hostedCapsule = nil
        }
        if responder { window?.makeFirstResponder(control) }
        hoveredSegment = nil
        applyCapsuleWidths()
        updateHover()
        updateTrackingAreas()
        segmentsStale = true
        invalidateIntrinsicContentSize()
        needsLayout = true
    }

    // MARK: Hover in the bar's own capsule

    /// The hover fill (the bar's own capsule only): in the toolbar's capsule AppKit draws a soft fill on the tab under
    /// the pointer, but it tracks no hover off a toolbar, so the bar draws the same fill itself, at that tab's rest frame.
    let hoverIndicator: NSView = {
        let view = NSView()
        view.wantsLayer = true
        view.isHidden = true
        view.setAccessibilityElement(false)
        return view
    }()
    /// The segment under the pointer, while it is over the bar's own capsule.
    private(set) var hoveredSegment: Int?
    private var hoverArea: NSTrackingArea?

    /// The hover fill's colour: half the glass selection's own tint (`glassTint`, 0.14), below it in both appearances,
    /// so a hovered tab never reads as more selected than the selection (dark: white 0.05; light: black 0.035).
    static let hoverFill = NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor.white.withAlphaComponent(0.05)
            : NSColor.black.withAlphaComponent(0.035)
    }

    /// The pointer is at `x` (control coordinates; nil: it left the bar).
    func pointerHover(atControlX x: CGFloat?) {
        hoveredSegment = x.flatMap { geometry.segment(at: $0) }
        updateHover()
    }

    /// Shows the fill on the hovered tab: not on the selection, and not while a press is held or the pages move (as
    /// AppKit's hover is held back then).
    /// `selection`: the selection being set (`$selection` delivers it before the pager stores it).
    func updateHover(selection: Int? = nil) {
        guard hostedCapsule != nil, let index = hoveredSegment, geometry.rests.indices.contains(index), !isPressed,
              let pager, pager.phase == .resting, index != (selection ?? pager.selection)
        else {
            hoverIndicator.isHidden = true
            return
        }
        let frame = geometry.rests[index]
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        hoverIndicator.frame = (hoverIndicator.superview ?? self).convert(frame, from: control)
        hoverIndicator.layer?.cornerRadius = frame.height / 2
        effectiveAppearance.performAsCurrentDrawingAppearance {
            hoverIndicator.layer?.backgroundColor = Self.hoverFill.cgColor
        }
        hoverIndicator.isHidden = false
        CATransaction.commit()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateHover()
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let hoverArea { removeTrackingArea(hoverArea) }
        hoverArea = nil
        guard hostedCapsule != nil else { return }
        // `.activeAlways`: VoiceBar's notch drawer is a non-activating panel, so another app is usually active while the
        // pointer is over it (its own hover tracker uses `.activeAlways` too).
        let area = NSTrackingArea(rect: .zero, options: [.mouseEnteredAndExited, .mouseMoved, .activeAlways, .inVisibleRect],
                                  owner: self, userInfo: nil)
        addTrackingArea(area)
        hoverArea = area
    }

    override func mouseEntered(with event: NSEvent) {
        guard hostedCapsule != nil else {
            super.mouseEntered(with: event)
            return
        }
        pointerHover(atControlX: control.convert(event.locationInWindow, from: nil).x)
    }

    override func mouseMoved(with event: NSEvent) {
        guard hostedCapsule != nil else {
            super.mouseMoved(with: event)
            return
        }
        pointerHover(atControlX: control.convert(event.locationInWindow, from: nil).x)
    }

    override func mouseExited(with event: NSEvent) {
        guard hostedCapsule != nil else {
            super.mouseExited(with: event)
            return
        }
        pointerHover(atControlX: nil)
    }

    override func viewDidMoveToSuperview() {
        super.viewDidMoveToSuperview()
        updateCapsuleHosting()
    }

    func attach(_ pager: GlassTabPager, now: @escaping () -> Double) {
        self.now = now
        guard self.pager !== pager else { return }
        self.pager = pager
        // `$progress` delivers each new value as it is set (before the property stores it), so it is used, not read back.
        watch = pager.$progress.sink { [weak self] value in
            MainActor.assumeIsolated { self?.place(progress: value) }
        }
        watchMotion = pager.motionChanges.sink { [weak self] moving in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.control.setHoverSuppressed(self.isPressed || moving)
                self.updateHover()
            }
        }
        // A selection made at rest (a jump) has no motion to report: the hover fill leaves the newly selected tab here.
        watchSelection = pager.$selection.sink { [weak self] value in
            MainActor.assumeIsolated { self?.updateHover(selection: value) }
        }
    }

    private var closeObserver: NSObjectProtocol?

    override func viewWillMove(toWindow newWindow: NSWindow?) {
        super.viewWillMove(toWindow: newWindow)
        if newWindow !== window {
            cancelPress()
            finishBubble()
        }
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateCapsuleHosting()
        segmentsStale = true
        needsLayout = true
        if let closeObserver { NotificationCenter.default.removeObserver(closeObserver) }
        closeObserver = nil
        guard let window else { return }
        // A window closed mid-press sends no mouse-up: the press ends here (the dashboard's window is kept and reopened).
        closeObserver = NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: window,
                                                               queue: nil) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.cancelPress()
                self?.finishBubble()
            }
        }
    }

    /// Ends a press that got no mouse-up: the swell and the dim go, and the pager is left as `GlassTabSegmentPress.cancel`
    /// says.
    func cancelPress() {
        guard let press else { return }
        self.press = nil
        if let pager { press.cancel(pager: pager, time: now()) }
        setPressed(nil)
    }

    override func layout() {
        super.layout()
        if #available(macOS 26.0, *), let capsule = hostedCapsule as? NSGlassEffectView {
            // The capsule fills the bar; the control's bezel fills the capsule (its alignment margins reach past it), so
            // the selection's 1/8 inset is measured from the capsule, as in the toolbar.
            capsule.frame = bounds
            capsule.cornerRadius = bounds.height / 2
            capsule.contentView?.frame = capsule.bounds
            let insets = control.alignmentRectInsets
            control.frame = NSRect(x: -insets.left, y: -insets.bottom, width: bounds.width + insets.left + insets.right,
                                   height: bounds.height + insets.top + insets.bottom)
        } else {
            control.frame = bounds
        }
        let glass = drawsGlass
        // On glass AppKit draws the control itself (its labels in their own places, the ink the gap test measures);
        // off glass the cell draws it, so the separators stay off the moving selection and the press dims a label.
        if hostedCapsule != nil {
            control.useCell(GlassTabCapsuleCell.self)
        } else {
            control.useDrawingCell(!glass && GlassTabDrawingCell.keepsSystemMetrics)
        }
        if control.segmentCell?.glass != glass {
            control.segmentCell?.glass = glass
            control.needsDisplay = true
        }
        glassIndicator?.isHidden = !glass
        systemIndicator.isHidden = glass
        segmentsStale = true
        refreshSegments()
    }

    /// Reads the layout from the control itself and moves the selection onto it: each segment's rect from its
    /// accessibility elements (before macOS 26 they are known once the control has drawn), and, where the cell draws
    /// the labels, each label's ink from the control's own drawing, for the rest frames.
    func refreshSegments() {
        guard segmentsStale, let window = control.window else { return }
        func valid(_ rects: [CGRect]) -> Bool { rects.count == control.segmentCount && rects.allSatisfy { !$0.isEmpty } }
        var rects = Self.segmentRects(of: control, in: window)
        if !valid(rects) {
            control.display()
            rects = Self.segmentRects(of: control, in: window)
        }
        guard valid(rects) else { return }
        segmentsStale = false
        control.segmentCell?.segmentRects = rects
        pressLabels?.needsDisplay = true
        // An early draw can consume the invalidation before the capsule cell has its new rects.
        if hostedCapsule != nil { control.needsDisplay = true }
        // The bar's own capsule: each selection is its segment inset by the toolbar's 4.5 pt (the segments are sized to
        // their content plus the system's padding, and the cell draws the content centred in them), so the selection
        // encloses its icon and title, centred, on every tab. Elsewhere: the toolbar's measured rest frames (below).
        let next = GlassTabSegmentGeometry(segments: rects,
                                           fixedInset: hostedCapsule == nil ? nil : Self.capsuleInset(for: control.controlSize))
        if next.segments != geometry.segments || next.fixedInset != geometry.fixedInset {
            geometry = next
            // A press keeps going in the new layout from where the pager is (`GlassTabSegmentPress.move` rebases).
            place(progress: lastProgress)
            updateHover()
        }
        // On glass the rest frames come from the labels' ink, read once AppKit has placed its label layers for this
        // layout (drawn during `layout()` they still sit where the last layout put them).
        guard control.segmentCell?.glass == true, hostedCapsule == nil, !inkPending else { return }
        inkPending = true
        DispatchQueue.main.async { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.inkPending = false
                // The segments as they are now: a layout while this pass was pending replaced them, and it scheduled
                // nothing itself.
                let current = self.geometry.segments
                guard self.control.segmentCell?.glass == true, self.hostedCapsule == nil, !current.isEmpty,
                      let ink = self.labelInk(segments: current) else { return }
                var measured = self.geometry
                measured.rests = measured.restFrames(labelInk: ink, in: Self.bezel(of: self.control))
                guard measured != self.geometry else { return }
                self.geometry = measured
                self.place(progress: self.lastProgress)
            }
        }
    }

    /// The control's visible bezel (its alignment rect) in its own coordinates.
    static func bezel(of control: NSSegmentedControl) -> CGRect {
        let insets = control.alignmentRectInsets
        return CGRect(x: control.bounds.minX + insets.left,
                      y: control.bounds.minY + (control.isFlipped ? insets.top : insets.bottom),
                      width: control.bounds.width - insets.left - insets.right,
                      height: control.bounds.height - insets.top - insets.bottom)
    }

    /// Each segment's rect in `control`: where the system puts the boundaries between segments (its accessibility
    /// elements' frames, converted through the window), across the control's visible bezel. The elements' frames are
    /// hit areas, not ink: on macOS 27 they sit 1 pt off the drawing, and before macOS 26 the end ones reach into the
    /// control's alignment inset. So only the inner boundaries are taken from them.
    static func segmentRects(of control: NSSegmentedControl, in window: NSWindow) -> [CGRect] {
        func rects(_ element: Any) -> [CGRect] {
            let object = element as AnyObject
            if object.accessibilityRole?() == .radioButton, let screen = object.accessibilityFrame?() {
                return [control.convert(window.convertFromScreen(screen), from: nil)]
            }
            return (object.accessibilityChildren?() ?? []).flatMap { rects($0) }
        }
        // In segment order (the accessibility children's), each with its own frame: right to left AppKit mirrors the
        // segments, so a position order would hand one tab another's frame (w425).
        let hits = (control.accessibilityChildren() ?? []).flatMap { rects($0) }
        guard let minX = hits.map(\.minX).min(), let maxX = hits.map(\.maxX).max(), maxX > minX else { return [] }
        let bezel = Self.bezel(of: control)
        let scale = bezel.width / (maxX - minX)
        func x(_ hit: CGFloat) -> CGFloat { bezel.minX + (hit - minX) * scale }
        return hits.map { CGRect(x: x($0.minX), y: bezel.minY, width: x($0.maxX) - x($0.minX), height: bezel.height) }
    }

    /// Each label's ink span (x, control coordinates), read from the window's own drawing of the control (offscreen,
    /// with the selection hidden): the columns where a segment's label stands out from the capsule. AppKit's glass-era
    /// labels are plus-lighter layers that show only over the capsule, so the control is not drawn on its own.
    func labelInk(segments: [CGRect]) -> [ClosedRange<CGFloat>]? {
        guard let frameView = window?.contentView?.superview else { return nil }
        let rect = control.convert(control.bounds, to: frameView).integral
        guard rect.width > 0, rect.height > 0, let rep = frameView.bitmapImageRepForCachingDisplay(in: rect) else { return nil }
        let hidden = glassIndicator?.isHidden ?? true
        let lensHidden = pressLens?.isHidden ?? true
        let labelsHidden = pressLabels?.isHidden ?? true
        let controlAlpha = control.alphaValue
        glassIndicator?.isHidden = true
        pressLens?.isHidden = true
        pressLabels?.isHidden = true
        if controlAlpha != 1 { control.alphaValue = 1 }
        frameView.cacheDisplay(in: rect, to: rep)
        if controlAlpha != 1 { control.alphaValue = controlAlpha }
        pressLabels?.isHidden = labelsHidden
        glassIndicator?.isHidden = hidden
        pressLens?.isHidden = lensHidden
        let scale = CGFloat(rep.pixelsWide) / rect.width
        guard scale > 0 else { return nil }
        func luminance(_ x: Int, _ y: Int) -> CGFloat {
            guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return 0 }
            return (c.redComponent + c.greenComponent + c.blueComponent) / 3
        }
        // A label column differs from that row's capsule colour (sampled between the labels, at each segment's edge).
        let rows = Array(stride(from: Int(CGFloat(rep.pixelsHigh) * 0.3), to: Int(CGFloat(rep.pixelsHigh) * 0.7), by: 1))
        let origin = control.convert(rect.origin, from: frameView)
        func px(_ x: CGFloat) -> Int { Int(((x - origin.x) * scale).rounded()) }
        var spans: [ClosedRange<CGFloat>] = []
        for segment in segments {
            let lo = max(0, px(segment.minX) + Int(3 * scale)), hi = min(rep.pixelsWide - 1, px(segment.maxX) - Int(3 * scale))
            guard lo < hi else { return nil }
            let base = rows.map { y in (luminance(lo, y) + luminance(hi, y)) / 2 }
            let ink = (lo...hi).filter { x in rows.indices.contains { abs(luminance(x, rows[$0]) - base[$0]) > 0.12 } }
            guard let first = ink.first, let last = ink.last else { return nil }
            spans.append((origin.x + CGFloat(first) / scale)...(origin.x + CGFloat(last + 1) / scale))
        }
        return spans
    }

    /// Moves the selection to `progress`. Under Reduce Motion a settle shows its target at once (the pages cross-fade;
    /// the selection does not slide).
    func place(progress: Double) {
        lastProgress = progress
        guard !geometry.segments.isEmpty, let cell = control.segmentCell else { return }
        var shown = progress
        if let pager, pager.reduceMotion, pager.phase == .settling { shown = pager.displayedPosition }
        let rest = geometry.indicatorFrame(progress: shown)
        let outset = isPressed ? GlassTabSegmentPress.pressedOutset : 0
        let frame: CGRect
        if cell.glass {
            let capsuleHeight = hostedCapsule?.bounds.height ?? Self.bezel(of: control).height
            // The 1.6.17 reference shows at least 84 px of lens over a 72 px capsule (the crop cuts off the lens).
            let rise = max(0, (capsuleHeight * 1.20 - rest.height) / 2)
            frame = rest.insetBy(dx: -rise * bubbleAmount, dy: -rise * bubbleAmount)
        } else {
            frame = rest.insetBy(dx: -outset, dy: -outset)
        }
        indicatorFrame = frame
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if let glassIndicator, cell.glass {
            glassIndicator.frame = (glassIndicator.superview ?? self).convert(frame, from: control)
            if #available(macOS 26.0, *), let container = glassIndicator as? NSGlassEffectContainerView {
                container.contentView?.frame = container.bounds
                (container.contentView as? NSGlassEffectView)?.cornerRadius = frame.height / 2
                placePressLens(frame, restingIndicator: container)
            }
        } else {
            removePressOverlay()
            glassIndicator?.alphaValue = 1
            // The system draws its selected segment inside the segment's own frame: the one segment is as wide as the
            // frame less the control's own ends (measured at a known width).
            let segment = geometry.segmentFrame(progress: shown).insetBy(dx: -outset, dy: 0)
            if systemIndicator.width(forSegment: 0) == 0 { systemIndicator.setWidth(10, forSegment: 0) }
            let ends = systemIndicator.intrinsicContentSize.width - systemIndicator.width(forSegment: 0)
            systemIndicator.setWidth(max(segment.width - ends, 1), forSegment: 0)
            let host = systemIndicator.superview ?? self
            systemIndicator.frame = systemIndicator.frame(forAlignmentRect: host.convert(segment, from: control))
        }
        CATransaction.commit()
    }

    @available(macOS 26, *)
    private func placePressLens(_ frame: CGRect, restingIndicator: NSGlassEffectContainerView) {
        let amount = min(max(bubbleAmount, 0), 1)
        guard amount > 0, let host = window?.contentView?.superview else {
            removePressOverlay()
            restingIndicator.alphaValue = 1
            return
        }

        // The window-frame host lets the lens clear the bezel. Draw the labels in front of it so their ink
        // never enters its refracted backdrop, even when the lens crosses between tabs.
        let lens = (pressLens as? GlassTabPressLens) ?? GlassTabPressLens(frame: .zero)
        pressLens = lens
        let labels = pressLabels ?? GlassTabPressLabels(control: control)
        pressLabels = labels
        if lens.superview !== host {
            host.addSubview(lens, positioned: .above, relativeTo: nil)
            host.addSubview(labels, positioned: .above, relativeTo: lens)
            labels.needsDisplay = true
            control.alphaValue = 0
        }
        lens.frame = host.convert(frame, from: control)
        labels.frame = host.convert(control.bounds, from: control)
        let labelFrames = geometry.rests
        if labels.toolbarLabelFrames != labelFrames {
            labels.toolbarLabelFrames = labelFrames
            labels.needsDisplay = true
        }
        lens.glass.frame = lens.bounds
        lens.glass.cornerRadius = frame.height / 2
        // Clear glass draws its own highlight. Composite it more softly over the capsule.
        lens.alphaValue = amount * 0.55
        restingIndicator.alphaValue = 1 - amount
    }

    private func removePressOverlay() {
        guard pressLens?.superview != nil else { return }
        pressLens?.removeFromSuperview()
        pressLabels?.removeFromSuperview()
        control.alphaValue = 1
    }

    /// `indicatorFrame` for a caller that cannot name this type (tests that also run against builds without it).
    @objc var indicatorFrameValue: NSValue { NSValue(rect: indicatorFrame) }

    // MARK: Pointer and keyboard

    /// Returns whether the event was handled. A press before the segments are known (before macOS 26 their rects can
    /// still be missing after the first layout) retries the read first; if they are still unknown, the system control
    /// handles the click itself, and its action reaches the pager through `picked`.
    private func handle(_ event: NSEvent) -> Bool {
        guard let pager else { return false }
        if geometry.segments.isEmpty, event.type == .leftMouseDown {
            segmentsStale = true
            refreshSegments()
        }
        guard !geometry.segments.isEmpty, event.type == .leftMouseDown || press != nil else { return false }
        let point = control.convert(event.locationInWindow, from: nil)
        let time = event.timestamp > 0 ? event.timestamp : now()
        switch event.type {
        case .leftMouseDown:
            press = GlassTabSegmentPress.begin(at: point.x, geometry: geometry, pager: pager, time: time)
            setPressed(press?.segment)
        case .leftMouseDragged:
            press?.move(to: point.x, geometry: geometry, pager: pager, time: time)
        case .leftMouseUp:
            press?.end(at: point, bounds: control.bounds, geometry: geometry, pager: pager, time: time)
            press = nil
            if let capsule = hostedCapsule {
                let inside = capsule.bounds.contains(capsule.convert(point, from: control))
                pointerHover(atControlX: inside ? point.x : nil)
            }
            setPressed(nil)
        default:
            break
        }
        return true
    }

    #if DEBUG
    /// Tests only: forget the segments' layout, as before macOS 26 when their rects are not known yet after a layout.
    func forgetSegmentsForTesting() {
        geometry = GlassTabSegmentGeometry(segments: [])
        segmentsStale = true
    }
    #endif

    /// The press drives both size and the material transition. The pager owns the centre during the entire drag.
    private func setPressed(_ segment: Int?) {
        let wasPressed = isPressed
        isPressed = segment != nil
        if wasPressed != isPressed { animateBubble() }
        control.setHoverSuppressed(isPressed || (pager?.phase ?? .resting) != .resting)
        if control.segmentCell?.pressedSegment != segment {
            control.segmentCell?.pressedSegment = segment
            control.needsDisplay = true
        }
        place(progress: lastProgress)
        updateHover()
    }

    private func animateBubble() {
        guard drawsGlass, pager?.reduceMotion != true, window?.isVisible == true else {
            finishBubble()
            return
        }
        bubbleStart = (CACurrentMediaTime(), bubbleAmount)
        if bubbleLink == nil {
            let link = displayLink(target: self, selector: #selector(bubbleFrame(_:)))
            link.add(to: .main, forMode: .common)
            bubbleLink = link
        }
    }

    @objc private func bubbleFrame(_ link: CADisplayLink) {
        guard let start = bubbleStart, window?.isVisible == true, pager?.reduceMotion != true else {
            finishBubble()
            return
        }
        let target: Double = isPressed ? 1 : 0
        let spring = GlassTabSpring(response: isPressed ? 0.18 : 0.25)
        let step = spring.advance(offset: start.amount - target, velocity: 0, by: max(0, link.targetTimestamp - start.time))
        if abs(step.offset) < 0.002 {
            finishBubble()
        } else {
            bubbleAmount = target + step.offset
            place(progress: lastProgress)
        }
    }

    private func finishBubble() {
        bubbleLink?.invalidate()
        bubbleLink = nil
        bubbleStart = nil
        bubbleAmount = isPressed ? 1 : 0
        place(progress: lastProgress)
    }

    /// Keyboard (Space on the focused segment) and accessibility actions: the control's pick, handed to the pager's
    /// spring; the control keeps no selection.
    @objc private func picked(_ sender: NSSegmentedControl) {
        let index = sender.selectedSegment
        sender.selectedSegment = -1
        guard index >= 0 else { return }
        pager?.select(index, at: now())
    }

    override func hitTest(_ point: NSPoint) -> NSView? {
        let local = convert(point, from: superview)
        return bounds.contains(local) ? control : nil
    }
}

private final class GlassTabPressLabels: NSView {
    private weak var control: GlassTabSegmentedControl?
    var toolbarLabelFrames: [CGRect] = []

    init(control: GlassTabSegmentedControl) {
        self.control = control
        super.init(frame: .zero)
        setAccessibilityElement(false)
    }

    @available(*, unavailable, message: "built in code only")
    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    override var isFlipped: Bool { control?.isFlipped ?? false }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func draw(_ dirtyRect: NSRect) {
        guard let control, let cell = control.segmentCell, cell.segmentRects.count == cell.segmentCount else { return }
        if let capsuleCell = cell as? GlassTabCapsuleCell {
            capsuleCell.drawInterior(withFrame: bounds, in: control)
            return
        }
        // The native toolbar cell delegates labels to its glass layers. Reuse its strings and template
        // images here, centred on the same measured ink that positions the resting indicator.
        let frames = toolbarLabelFrames.count == cell.segmentCount ? toolbarLabelFrames : cell.segmentRects
        let font = control.font ?? NSFont.systemFont(ofSize: NSFont.systemFontSize(for: control.controlSize))
        for (i, frame) in frames.enumerated() {
            if let image = cell.image(forSegment: i) {
                let tinted = NSImage(size: image.size, flipped: false) { rect in
                    image.draw(in: rect)
                    NSColor.labelColor.setFill()
                    rect.fill(using: .sourceIn)
                    return true
                }
                tinted.draw(in: NSRect(x: frame.midX - image.size.width / 2, y: frame.midY - image.size.height / 2,
                                       width: image.size.width, height: image.size.height))
            } else {
                let title = NSAttributedString(string: cell.label(forSegment: i) ?? "",
                                               attributes: [.font: font, .foregroundColor: NSColor.labelColor])
                let size = title.size()
                title.draw(at: NSPoint(x: frame.midX - size.width / 2, y: frame.midY - size.height / 2))
            }
        }
    }
}

@available(macOS 26, *)
private final class GlassTabPressLens: NSGlassEffectContainerView {
    let glass = NSGlassEffectView()

    override init(frame: NSRect) {
        super.init(frame: frame)
        glass.style = .clear
        contentView = glass
        setAccessibilityElement(false)
    }

    @available(*, unavailable, message: "built in code only")
    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

// MARK: - The clock

/// Drives the pager's spring from the display's own frames while a settle runs, and tells the pager whether frames are
/// being drawn (a visible window). Put it once in the window, behind the content.
struct GlassTabPagerClock: NSViewRepresentable {
    let pager: GlassTabPager

    func makeNSView(context: Context) -> ClockView {
        let view = ClockView()
        view.attach(pager)
        return view
    }

    func updateNSView(_ view: ClockView, context: Context) { view.attach(pager) }

    static func dismantleNSView(_ view: ClockView, coordinator: ()) { view.stop() }

    final class ClockView: NSView {
        private weak var pager: GlassTabPager?
        private var link: CADisplayLink?

        override func hitTest(_ point: NSPoint) -> NSView? { nil }

        func attach(_ pager: GlassTabPager) {
            guard self.pager !== pager else { return }
            self.pager = pager
            pager.isLive = { [weak self] in
                guard let window = self?.window else { return false }
                return window.isVisible && window.occlusionState.contains(.visible)
            }
            pager.onNeedsFrames = { [weak self] needs in self?.run(needs) }
            run(pager.needsFrames)
        }

        private var closeObserver: NSObjectProtocol?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            link?.invalidate()
            link = nil
            if let closeObserver { NotificationCenter.default.removeObserver(closeObserver) }
            closeObserver = nil
            if let window {
                // A closed window draws no frames: a settle still running lands at once, so it never waits mid-way
                // (and nothing waiting for its rest, like a window height, waits with it).
                closeObserver = NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: window,
                                                                       queue: nil) { [weak self] _ in
                    MainActor.assumeIsolated {
                        guard let pager = self?.pager, pager.phase != .resting else { return }
                        pager.jump(to: pager.selection)
                    }
                }
            }
            run(pager?.needsFrames ?? false)
        }

        func stop() {
            link?.invalidate()
            link = nil
            if let closeObserver { NotificationCenter.default.removeObserver(closeObserver) }
            closeObserver = nil
        }

        private func run(_ needs: Bool) {
            if needs, link == nil, window != nil {
                let link = displayLink(target: self, selector: #selector(frame(_:)))
                link.add(to: .main, forMode: .common)
                self.link = link
            }
            link?.isPaused = !needs
        }

        @objc private func frame(_ link: CADisplayLink) {
            pager?.tick(at: link.targetTimestamp)
        }
    }
}
