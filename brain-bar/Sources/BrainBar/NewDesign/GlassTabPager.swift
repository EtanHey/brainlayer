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
        precondition(count > 0)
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
        if selection != index { selection = index }
        progress = Double(index)
        velocity = 0
        samples = []
        setPhase(.resting)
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
        let target = Double(selection)
        let next = spring.advance(offset: progress - target, velocity: velocity, by: dt)
        if abs(next.offset) < Self.restDistance, abs(next.velocity) < Self.restSpeed {
            progress = target
            velocity = 0
            setPhase(.resting)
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
        guard let commitDistance, selection != committed, abs(progress - Double(selection)) < commitDistance else { return }
        committed = selection
        onSelect?(selection)
    }

    private func settle(to index: Int, velocity v: Double, at time: Double) {
        if phase == .resting { motionOrigin = selection }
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

/// One tab: its title, an optional count drawn in a small pill after it, and what VoiceOver says.
struct GlassTab: Equatable {
    var title: String
    var count = 0
    var spokenLabel: String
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
        guard count > 0 else { return 0 }
        let numeral = NSAttributedString(string: String(count), attributes: [.font: countFont]).size().width
        return max(16, ceil(numeral) + 8)
    }

    /// The label's natural width, count included, before rounding its slot up to a whole point.
    func intrinsicLabelWidth(_ tab: GlassTab) -> CGFloat {
        let title = NSAttributedString(string: tab.title, attributes: [.font: titleFont]).size().width
        return title + (tab.count > 0 ? countGap + countWidth(tab.count) : 0)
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
            if tab.count > 0 {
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
        if dragging { return pager.release(at: time, oneStep: false) }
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
    @Entry var glassTabPreviewPress: GlassTabPress? = nil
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

/// The pager's tabs on the system's segmented control, with one selection that follows the fingers (Etan, 30 Nov 2026,
/// on 1.6.17: "BrainBar tabs do not update until the next page locks in"). In the toolbar, AppKit draws the glass capsule
/// around the tabs and the labels in the system font, with keyboard focus. The segments size to their labels (`.fit`),
/// so the space before the first label equals the space after the last, and the control's width never changes.
///
/// The control cannot draw a selection between two tabs: AppKit and SwiftUI have no fractional selection. So it draws
/// no selection of its own (`selectedSegment` stays -1, and its separators are not drawn). One indicator sits under its
/// labels instead:
/// - Frame: interpolated between the control's own segment rects by
///   `GlassTabPager.progress`, every frame. It has no animation of its own: the pager's spring moves it, the same spring
///   that moves the pages.
/// - Material: inside the toolbar's glass capsule (macOS 26 and later), the system's glass (`NSGlassEffectView`, in its
///   own container so it stays a crisp capsule there), behind the labels. Anywhere else (macOS 14 and 15, an app linked
///   before macOS 26, a bar outside a toolbar) the system's own selected segment (a one-segment control) at the moving
///   frame, behind the control.
/// - Inset: the system's (`GlassTabSegmentGeometry.inset`), equal on every side, so its corners are concentric with the
///   capsule.
/// - Labels: drawn by AppKit, in one ink whatever the selection, so nothing changes at the halfway point. The segment
///   rects come from the control's own accessibility elements, and the cell overrides only `drawInterior`, so the
///   control keeps the system's metrics in every look.
///
/// Pointer: a click on a segment goes through `select`. Press and drag anywhere on the tabs and the indicator and the
/// pages follow the pointer 1:1, from the first point it moves. The release settles like a trackpad release, and may
/// land on any tab. Keyboard focus and Space are the control's. VoiceOver reads a picker over `selection`, which changes
/// when the user commits to a tab, never on each frame.
struct GlassTabSegments: View {
    @ObservedObject var pager: GlassTabPager
    let tabs: [GlassTab]
    var accessibilityLabel: String
    /// Time source for clicks (tests replace it).
    var now: () -> Double = CACurrentMediaTime

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// A segment's label: the title, then the count when there is one ("Backups 2").
    static func label(_ tab: GlassTab) -> String { tab.count > 0 ? "\(tab.title) \(tab.count)" : tab.title }

    var body: some View {
        Segments(labels: tabs.map(Self.label), pager: pager, accessibilityLabel: accessibilityLabel, now: now)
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
        let pager: GlassTabPager
        let accessibilityLabel: String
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
            view.configure(labels: labels, accessibilityLabel: accessibilityLabel, controlSize: Self.controlSize(context.environment.controlSize))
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

/// Where the indicator sits, from the control's own segment rects. Pure, so tests check it without a window.
struct GlassTabSegmentGeometry: Equatable {
    /// Each segment's rect in the control (from its cell), in order.
    var segments: [CGRect]

    /// The indicator's inset from its segment, equal on every side. AppKit draws its own selected segment
    /// one-eighth of the control's height inside the capsule (4.5 pt in macOS 26's 36 pt toolbar capsule, measured on
    /// macOS 27), so the indicator rests where the system's selection rested and stays concentric with the capsule.
    var inset: CGFloat { (segments.first?.height ?? 0) / 8 }

    /// The segment frame at `progress`: x and width interpolate between neighbouring segments; past an end it stays on
    /// that end (the pager's rubber band moves the pages, not the indicator).
    func segmentFrame(progress: Double) -> CGRect {
        guard let first = segments.first else { return .zero }
        let p = min(max(progress.isFinite ? progress : 0, 0), Double(segments.count - 1))
        let lower = Int(p.rounded(.down))
        let upper = min(lower + 1, segments.count - 1)
        let t = CGFloat(p - Double(lower))
        let a = segments[lower], b = segments[upper]
        return CGRect(x: a.minX + (b.minX - a.minX) * t, y: first.minY, width: a.width + (b.width - a.width) * t,
                      height: first.height)
    }

    /// The indicator at `progress`: the segment frame, inset on every side.
    func indicatorFrame(progress: Double) -> CGRect {
        let frame = segmentFrame(progress: progress)
        return frame.isEmpty ? frame : frame.insetBy(dx: inset, dy: inset)
    }

    /// The position (in tabs) whose indicator centre is at `x`: piecewise linear between segment centres, and past an
    /// end by that end's width, so a drag maps 1:1 onto the pager (whose rubber band takes over past an end).
    func progress(forCentre x: CGFloat) -> Double {
        let centres = segments.map(\.midX)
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
/// Press and move: the indicator, and the pages with it, follow the pointer from the first point it moves (no dead zone,
/// and no jump: the drag starts from where the indicator is drawn). A press that moves less than `clickSlop` and lets go
/// on a segment is a click on that segment, even if the pages moved by that much.
struct GlassTabSegmentPress: Equatable {
    static let clickSlop: CGFloat = 3
    static let pressedLabelAlpha: CGFloat = 0.6

    /// The segment under the press (its label dims until release).
    var segment: Int?
    /// The indicator's centre when the press began, and the pointer's x then.
    var startCentre: CGFloat
    var startX: CGFloat
    /// The farthest the pointer has moved from `startX`.
    var travelled: CGFloat = 0

    @MainActor static func begin(at x: CGFloat, geometry: GlassTabSegmentGeometry, pager: GlassTabPager,
                                 time: Double) -> GlassTabSegmentPress {
        // A press during a settle holds the indicator and the pages where they are drawn (as a touch stops a scroll),
        // so a drag moves from there with no jump, and a click retargets from there.
        if pager.phase == .settling { pager.grab(at: time) }
        let indicator = geometry.indicatorFrame(progress: pager.progress)
        return GlassTabSegmentPress(segment: geometry.segment(at: x), startCentre: indicator.midX, startX: x)
    }

    @MainActor mutating func move(to x: CGFloat, geometry: GlassTabSegmentGeometry, pager: GlassTabPager, time: Double) {
        let dx = x - startX
        travelled = max(travelled, abs(dx))
        guard dx != 0 || pager.phase == .tracking else { return }
        pager.drag(to: geometry.progress(forCentre: startCentre + dx), at: time)
    }

    @MainActor func end(at point: CGPoint, bounds: CGRect, geometry: GlassTabSegmentGeometry, pager: GlassTabPager,
                        time: Double) {
        let onBar = point.y >= bounds.minY - 8 && point.y <= bounds.maxY + 8
        if travelled < Self.clickSlop, onBar, let index = geometry.segment(at: point.x) {
            pager.select(index, at: time)
        } else if pager.phase == .tracking {
            pager.release(at: time, oneStep: false)
        }
    }
}

/// The segmented control the tabs draw with: no selection of its own (`selectedSegment` stays -1). The pointer is the
/// host's (`GlassTabSegmentsView`); keyboard focus and Space are AppKit's.
final class GlassTabSegmentedControl: NSSegmentedControl {
    override class var cellClass: AnyClass? {
        get { GlassTabSegmentedCell.self }
        set {}
    }

    var segmentCell: GlassTabSegmentedCell? { cell as? GlassTabSegmentedCell }

    var onMouse: ((NSEvent) -> Void)?

    override func mouseDown(with event: NSEvent) {
        guard let onMouse else { return super.mouseDown(with: event) }
        onMouse(event)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let onMouse else { return super.mouseDragged(with: event) }
        onMouse(event)
    }

    override func mouseUp(with event: NSEvent) {
        guard let onMouse else { return super.mouseUp(with: event) }
        onMouse(event)
    }
}

/// The tabs' cell. It overrides only `drawInterior`, so AppKit keeps the control's own metrics in every look (a cell
/// that overrides `draw(withFrame:in:)` or `drawSegment(_:inFrame:with:)` is laid out with legacy metrics before macOS
/// 26: 219 × 40 pt and no alignment insets, against the system's 183 × 30 pt with 5 pt insets, measured).
final class GlassTabSegmentedCell: NSSegmentedCell {
    /// The pressed segment: its label dims until release.
    var pressedSegment: Int?
    /// Whether the selection is the system's glass behind the control (`GlassTabSegmentsView`, inside the toolbar's
    /// glass capsule): then the separators between segments are left out.
    var glass = false
    /// The segments' rects, which the interior is drawn around (glass: the separators between them are left out).
    var segmentRects: [CGRect] = []
    /// Called after each draw, when the segments' rects can be read (`GlassTabSegmentsView.refreshSegments`).
    var didDraw: (() -> Void)?

    override func drawInterior(withFrame frame: NSRect, in controlView: NSView) {
        // The labels, as the system draws them. On glass the separators between segments are left out: they would cut
        // across the moving selection. A pressed segment's label dims.
        let pressed = pressedSegment.flatMap { segmentRects.indices.contains($0) ? segmentRects[$0] : nil }
        drawLabels(frame, in: controlView, excluding: pressed)
        if let pressed, let context = NSGraphicsContext.current?.cgContext {
            context.saveGState()
            context.setAlpha(GlassTabSegmentPress.pressedLabelAlpha)
            context.clip(to: pressed)
            drawLabels(frame, in: controlView, excluding: nil)
            context.restoreGState()
        }
        didDraw?()
    }

    private func drawLabels(_ frame: NSRect, in controlView: NSView, excluding hole: CGRect?) {
        NSGraphicsContext.saveGraphicsState()
        let clip = NSBezierPath(rect: frame)
        if glass {
            for (a, b) in zip(segmentRects, segmentRects.dropFirst()) {
                let x = (a.maxX + b.minX) / 2
                clip.append(NSBezierPath(rect: CGRect(x: x - 1.5, y: frame.minY, width: 3, height: frame.height)))
            }
        }
        if let hole { clip.append(NSBezierPath(rect: hole)) }
        clip.windingRule = .evenOdd
        clip.addClip()
        super.drawInterior(withFrame: frame, in: controlView)
        NSGraphicsContext.restoreGraphicsState()
    }
}

/// The control with its selection behind it. Follows the pager directly: each change of `progress` moves the
/// selection, with no SwiftUI pass in between. Inside the system's glass capsule (a toolbar, macOS 26 and later) the
/// selection is the system's glass; anywhere else it is the system's own selected segment (a one-segment control).
final class GlassTabSegmentsView: NSView {
    let control = GlassTabSegmentedControl(labels: [], trackingMode: .selectOne, target: nil, action: nil)
    /// The glass selection (macOS 26 and later), shown only inside the system's glass.
    let glassIndicator: NSView?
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
    private var press: GlassTabSegmentPress?
    /// The layout the selection is drawn from: the control's segment rects.
    private(set) var geometry = GlassTabSegmentGeometry(segments: [])
    /// The selection's frame in the control, as drawn now.
    private(set) var indicatorFrame: CGRect = .zero
    /// The segments' rects need reading again (a layout or a change of labels or size since they were read).
    private var segmentsStale = true
    private var refreshing = false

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
        addSubview(systemIndicator)
        if let glassIndicator { addSubview(glassIndicator) }
        control.segmentStyle = .automatic
        control.segmentDistribution = .fit
        control.selectedSegment = -1
        control.target = self
        control.action = #selector(picked(_:))
        control.setContentHuggingPriority(.required, for: .horizontal)
        control.setContentCompressionResistancePriority(.required, for: .horizontal)
        control.onMouse = { [weak self] event in self?.handle(event) }
        control.segmentCell?.didDraw = { [weak self] in
            guard let self, self.segmentsStale else { return }
            self.refreshSegments()
        }
        addSubview(control)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    /// The glass's tint: enough for the selection to read in both appearances, not only as refraction.
    static let glassTint = NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor.white.withAlphaComponent(0.14)
            : NSColor.black.withAlphaComponent(0.07)
    }

    override var intrinsicContentSize: NSSize { control.intrinsicContentSize }
    override var alignmentRectInsets: NSEdgeInsets { control.alignmentRectInsets }

    /// Whether the selection is glass: on macOS 26 and later, inside the system's own glass (the toolbar's capsule,
    /// an `NSGlassEffectView` around this view). Elsewhere (an app linked before macOS 26 draws no capsule; a bar
    /// outside a toolbar) the system's own selected segment matches the control the system draws there.
    var drawsGlass: Bool {
        guard #available(macOS 26.0, *), glassIndicator != nil else { return false }
        return sequence(first: superview, next: { $0?.superview }).contains { $0 is NSGlassEffectView }
    }

    func configure(labels: [String], accessibilityLabel: String, controlSize: NSControl.ControlSize) {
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
        for (i, label) in labels.enumerated() where control.label(forSegment: i) != label {
            control.setLabel(label, forSegment: i)
            changed = true
        }
        if control.accessibilityLabel() != accessibilityLabel { control.setAccessibilityLabel(accessibilityLabel) }
        if control.selectedSegment != -1 { control.selectedSegment = -1 }
        if changed {
            segmentsStale = true
            invalidateIntrinsicContentSize()
            needsLayout = true
        }
    }

    func attach(_ pager: GlassTabPager, now: @escaping () -> Double) {
        self.now = now
        guard self.pager !== pager else { return }
        self.pager = pager
        // `$progress` delivers each new value as it is set (before the property stores it), so it is used, not read back.
        watch = pager.$progress.sink { [weak self] value in
            MainActor.assumeIsolated { self?.place(progress: value) }
        }
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        needsLayout = true
    }

    override func layout() {
        super.layout()
        control.frame = bounds
        let glass = drawsGlass
        if control.segmentCell?.glass != glass {
            control.segmentCell?.glass = glass
            control.needsDisplay = true
        }
        glassIndicator?.isHidden = !glass
        systemIndicator.isHidden = glass
        segmentsStale = true
        refreshSegments()
    }

    /// Reads the segments' rects from the control's own accessibility elements (each segment's frame, as the system
    /// lays it out; before macOS 26 they are known once the control has drawn), and moves the selection onto them.
    func refreshSegments() {
        guard !refreshing else { return }
        refreshing = true
        defer { refreshing = false }
        func valid(_ rects: [CGRect]) -> Bool { rects.count == control.segmentCount && rects.allSatisfy { !$0.isEmpty } }
        var rects = Self.segmentRects(of: control)
        if !valid(rects), control.window != nil {
            // Before macOS 26 the elements know their frames once the control has drawn.
            control.display()
            rects = Self.segmentRects(of: control)
        }
        guard valid(rects) else { return }
        segmentsStale = false
        guard rects != geometry.segments else { return }
        geometry = GlassTabSegmentGeometry(segments: rects)
        control.segmentCell?.segmentRects = rects
        place(progress: pager?.progress ?? 0)
    }

    /// Each segment's rect in `control`: where the system puts the boundaries between segments (its accessibility
    /// elements' frames, converted through the window), across the control's visible bezel (its alignment rect). The
    /// elements' frames are hit areas, not ink: on macOS 27 they sit 1 pt off the drawing, and before macOS 26 the end
    /// ones reach into the control's alignment inset. So only the inner boundaries are taken from them.
    static func segmentRects(of control: NSSegmentedControl) -> [CGRect] {
        guard let window = control.window else { return [] }
        func rects(_ element: Any) -> [CGRect] {
            let object = element as AnyObject
            if object.accessibilityRole?() == .radioButton, let screen = object.accessibilityFrame?() {
                return [control.convert(window.convertFromScreen(screen), from: nil)]
            }
            return (object.accessibilityChildren?() ?? []).flatMap { rects($0) }
        }
        let hits = (control.accessibilityChildren() ?? []).flatMap { rects($0) }.sorted { $0.minX < $1.minX }
        guard let first = hits.first, let last = hits.last, last.maxX > first.minX else { return [] }
        let insets = control.alignmentRectInsets
        let bezel = CGRect(x: control.bounds.minX + insets.left,
                           y: control.bounds.minY + (control.isFlipped ? insets.top : insets.bottom),
                           width: control.bounds.width - insets.left - insets.right,
                           height: control.bounds.height - insets.top - insets.bottom)
        let scale = bezel.width / (last.maxX - first.minX)
        func x(_ hit: CGFloat) -> CGFloat { bezel.minX + (hit - first.minX) * scale }
        return hits.map { CGRect(x: x($0.minX), y: bezel.minY, width: x($0.maxX) - x($0.minX), height: bezel.height) }
    }

    /// Moves the selection to `progress`.
    func place(progress: Double) {
        guard !geometry.segments.isEmpty, let cell = control.segmentCell else { return }
        let frame = geometry.indicatorFrame(progress: progress)
        indicatorFrame = frame
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if let glassIndicator, cell.glass {
            glassIndicator.frame = convert(frame, from: control)
            if #available(macOS 26.0, *), let container = glassIndicator as? NSGlassEffectContainerView {
                container.contentView?.frame = container.bounds
                (container.contentView as? NSGlassEffectView)?.cornerRadius = frame.height / 2
            }
        } else {
            // The system draws its selected segment inside the segment's own frame: the one segment is as wide as the
            // frame less the control's own ends (measured at a known width).
            let segment = geometry.segmentFrame(progress: progress)
            if systemIndicator.width(forSegment: 0) == 0 { systemIndicator.setWidth(10, forSegment: 0) }
            let ends = systemIndicator.intrinsicContentSize.width - systemIndicator.width(forSegment: 0)
            systemIndicator.setWidth(max(segment.width - ends, 1), forSegment: 0)
            systemIndicator.frame = systemIndicator.frame(forAlignmentRect: convert(segment, from: control))
        }
        CATransaction.commit()
    }

    /// `indicatorFrame` for a caller that cannot name this type (tests that also run against builds without it).
    @objc var indicatorFrameValue: NSValue { NSValue(rect: indicatorFrame) }

    // MARK: Pointer and keyboard

    private func handle(_ event: NSEvent) {
        guard let pager, !geometry.segments.isEmpty else { return }
        let point = control.convert(event.locationInWindow, from: nil)
        let time = event.timestamp > 0 ? event.timestamp : now()
        switch event.type {
        case .leftMouseDown:
            press = GlassTabSegmentPress.begin(at: point.x, geometry: geometry, pager: pager, time: time)
            setPressed(press?.segment)
        case .leftMouseDragged:
            press?.move(to: point.x, geometry: geometry, pager: pager, time: time)
            // A drag is not a press on one tab: its label stops dimming.
            if let press, press.travelled >= GlassTabSegmentPress.clickSlop { setPressed(nil) }
        case .leftMouseUp:
            press?.end(at: point, bounds: control.bounds, geometry: geometry, pager: pager, time: time)
            press = nil
            setPressed(nil)
        default:
            break
        }
    }

    private func setPressed(_ segment: Int?) {
        guard control.segmentCell?.pressedSegment != segment else { return }
        control.segmentCell?.pressedSegment = segment
        control.needsDisplay = true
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
