import AppKit
import Combine
import QuartzCore
import SwiftUI

// A tab bar whose pages follow the fingers (tab-swipe spec, agreed by BrainBar and VoiceBar, 27 Nov 2026).
// Self-contained on purpose: no app types, so this one file can be handed to VoiceBar as it is.
//
// The page tabs and range switch share the system's segmented control. The pager moves the page tabs' lens
// while a swipe or settle is in flight. AppKit draws the rest of the control and the resting selection.
//
// 1. Live tracking: the pages and lens follow the fingers. The nearest reachable page takes hits and accessibility,
//    with a wider threshold when the fingers reverse direction.
// 2. Release: one spring settles the pages on the tab picked by position + projected velocity.
// 3. Click: the same spring, from the presented position.
// 4. No layout shift: the segments size to their labels (`.fit`); a selection never re-lays out a label.
// 5. Interruptible: a new gesture or click retargets from the presented position, carrying velocity.
// 6. Reduce Motion: the content cross-fades.
// 7. Dragging on the control: AppKit tracks and releases; the page jumps to the released tab.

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
    /// Sent after the pager has finished updating a frame, including phase changes with no change in progress.
    private let presentation = PassthroughSubject<Void, Never>()
    var presentationChanges: AnyPublisher<Void, Never> { presentation.eraseToAnyPublisher() }
    /// Tabs per second.
    private(set) var velocity: Double = 0

    /// Reduce Motion: no velocity is carried into a settle (so the pill never overshoots), and no rubber band.
    var reduceMotion = false {
        didSet { if reduceMotion != oldValue { presentation.send() } }
    }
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
    /// while the fingers hold the pages, the nearest reachable one, so it moves at halfway (with `returnHysteresis`
    /// on the way back); otherwise the selection, which a release, click or key already picked, so it lands there at
    /// once while the pages still settle. Published, and recomputed on every change of position or phase: a release
    /// whose settle changes neither the selection nor the position (it only starts the spring) still reaches it at
    /// once (w381).
    @Published private(set) var shownSelection: Int

    // MARK: Tracking (two fingers)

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

    /// A trackpad swipe moves by `delta` tabs, stopping at the neighbours of the gesture's origin.
    /// A settle interrupted outside that range comes back into range with the fingers.
    func drag(by delta: Double, at time: Double) {
        if phase != .tracking { grab(at: time) }
        let lower = Double(max(0, origin - 1))
        let upper = Double(min(lastIndex, origin + 1))
        // An interrupted settle can start outside these bounds. Let its position come back into range with the fingers.
        raw = min(max(raw + delta, min(raw, lower)), max(raw, upper))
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
        var v = measuredVelocity(at: time)
        var target = Int((progress + v * Self.projection).rounded())
        if oneStep { target = min(max(target, origin - 1), origin + 1) }
        target = min(max(target, 0), lastIndex)
        if oneStep {
            // A critically damped spring moves monotonically to its target when its initial speed toward it is
            // between zero and ω·|distance|. Keep velocity projection for the pick and apply that bound to the settle.
            let distance = Double(target) - progress
            let direction = distance.sign.unit
            v = direction * min(max(0, v * direction), spring.omega * abs(distance))
        }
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
            presentation.send()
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
        presentation.send()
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
        presentation.send()
        if needsFrames != before { onNeedsFrames?(needsFrames) }
        if moves { onMove?() }
        if next == .resting, selection != committed {
            committed = selection
            onSelect?(selection)
        }
        if rests { onRest?() }
    }

    /// `shownSelection` for the present position and phase. While tracking, the nearest reachable tab at the halfway
    /// point going away from where the swipe started and `returnHysteresis` further on the way back.
    private func updateShownSelection() {
        var shown = selection
        if phase == .tracking {
            shown = shownSelection
            // A re-grab can start outside the release's range while an earlier click is still settling.
            let lower = max(0, origin - 1)
            let upper = min(lastIndex, origin + 1)
            shown = min(max(shown, lower), upper)
            let nearest = min(max(Int(progress.rounded()), lower), upper)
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

// MARK: - Tabs

/// One tab: its title, an optional count drawn in a small pill after it, what VoiceOver says, and an optional SF Symbol
/// drawn above the title (VoiceBar 2.4.8's Settings row; the system's tab bar draws the pair in the segment's image slot).
struct GlassTab: Equatable {
    var title: String
    var count = 0
    var spokenLabel: String
    var symbol: String?
}

// MARK: - The system's tab bar

/// Where the tabs' capsule comes from.
enum GlassTabCapsule: Equatable {
    /// Inside the system's glass (a toolbar's capsule, macOS 26 and later) the system's own; anywhere else the control
    /// draws its own capsule (`hosted`). BrainBar's page tabs and its range switch both use this, so they are one look.
    case automatic
    /// The system's plain segmented look wherever it is, with no capsule of its own.
    case system
    /// The control's own capsule, even inside a glass surface: `borderShape` capsule (macOS 26), the tabs role (macOS 27:
    /// no dividers, a neutral selection concentric inside the capsule), and before 27 the neutral selection colour.
    case hosted
}

/// Shared native segmented control. Only page tabs supply a pager and draw a traveling lens.
struct GlassTabControl: View {
    let labels: [String]
    /// An SF Symbol per tab, drawn above its title (VoiceBar's Settings row); nil: the title only.
    var symbols: [String?] = []
    let selected: Int
    let accessibilityLabel: String
    var capsule: GlassTabCapsule = .automatic
    /// nil: the environment's (a toolbar asks for large).
    var size: ControlSize?
    var pager: GlassTabPager?
    let pick: (Int) -> Void

    var body: some View {
        // SwiftUI hands its environment's control size to a hosted AppKit control over one set on it, so a given size
        // goes through the environment.
        if let size {
            Control(labels: labels, symbols: symbols, selected: selected, accessibilityLabel: accessibilityLabel,
                    capsule: capsule, pager: pager, pick: pick)
                .controlSize(size)
        } else {
            Control(labels: labels, symbols: symbols, selected: selected, accessibilityLabel: accessibilityLabel,
                    capsule: capsule, pager: pager, pick: pick)
        }
    }

    struct Control: NSViewRepresentable {
        let labels: [String]
        let symbols: [String?]
        let selected: Int
        let accessibilityLabel: String
        let capsule: GlassTabCapsule
        let pager: GlassTabPager?
        let pick: (Int) -> Void

        func makeNSView(context: Context) -> GlassTabSegmentedControl {
            let control = GlassTabSegmentedControl(labels: labels)
            update(control, context: context)
            return control
        }

        func updateNSView(_ control: GlassTabSegmentedControl, context: Context) { update(control, context: context) }

        /// The control's own size, whatever is proposed: its segments are sized to their labels (`.fit`).
        /// Read only: sizing runs inside a layout pass, so nothing here may configure or lay out the control.
        func sizeThatFits(_ proposal: ProposedViewSize, nsView control: GlassTabSegmentedControl, context: Context) -> CGSize? {
            let size = control.intrinsicContentSize
            return size.width > 0 && size.height > 0 ? size : nil
        }

        private func update(_ control: GlassTabSegmentedControl, context: Context) {
            control.attach(pager)
            control.configure(labels: labels, selected: selected, accessibilityLabel: accessibilityLabel,
                              controlSize: Self.controlSize(context.environment.controlSize), capsule: capsule,
                              symbols: symbols)
            control.pick = pick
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

/// Page tabs share the pager's presented position. AppKit still handles presses, keyboard focus and picks.
/// VoiceOver reads the committed target through a picker, so a held swipe does not announce a tentative page.
struct GlassTabSegments: View {
    let pager: GlassTabPager
    let tabs: [GlassTab]
    var accessibilityLabel: String
    var capsule: GlassTabCapsule = .automatic
    var size: ControlSize?
    /// Time source for clicks (tests replace it).
    var now: () -> Double = CACurrentMediaTime

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pickerSelection: Int?

    /// A segment's label: the title, then the count when there is one ("Backups 2").
    static func label(_ tab: GlassTab) -> String { tab.count >= 1 ? "\(tab.title) \(tab.count)" : tab.title }

    var body: some View {
        GlassTabControl(labels: tabs.map(Self.label), symbols: tabs.map(\.symbol), selected: pager.shownSelection,
                        accessibilityLabel: accessibilityLabel, capsule: capsule, size: size, pager: pager,
                        pick: { [pager, now] in pager.select($0, at: now()) })
            .fixedSize()
            .onReceive(pager.$selection.removeDuplicates()) { pickerSelection = $0 }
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
        Binding(get: { pickerSelection ?? pager.selection }, set: { pager.select($0, at: now()) })
    }
}

/// AppKit owns hit testing, labels, focus and the capsule. The pager supplies the lens only while moving.
final class GlassTabSegmentedControl: NSSegmentedControl {
    override class var cellClass: AnyClass? {
        get { GlassTabTrackingCell.self }
        set {}
    }

    /// What a click, keyboard or accessibility pick does.
    var pick: ((Int) -> Void)?
    private weak var pager: GlassTabPager?
    private var pointerDown = false
    fileprivate var pointerDragged = false
    private var clickSelection: Int?
    private var presentation: AnyCancellable?
    private var lens: NSView?
    private var lensEndpoints: [CGRect] = []
    private var lensGeometryNeedsLayout = true
    private(set) var capsule: GlassTabCapsule = .automatic
    /// Whether the control draws its own capsule now (`GlassTabCapsule.hosted`'s look).
    private(set) var drawsOwnCapsule = false
    /// The titles and symbols as last configured (a tab with an icon draws its title inside its image).
    private(set) var titles: [String] = []
    private(set) var symbols: [String?] = []
    /// The width and height this control reports, measured on `sizer` (see `remeasure`).
    private var measured: NSSize?
    /// An identical control that is never drawn, laid out to measure this one. AppKit re-measures a segmented control only
    /// when it lays itself out, and laying the shown control out before the system does makes it draw its selected
    /// segment as a blank pill with no label (w436 look round 2: "1 h" vanished). So the shown control is never laid
    /// out here; its twin is.
    private lazy var sizer: NSSegmentedControl = {
        let twin = NSSegmentedControl(labels: [], trackingMode: .selectOne, target: nil, action: nil)
        twin.segmentStyle = .automatic
        twin.segmentDistribution = .fit
        return twin
    }()

    /// `NSSegmentedControl.Role.tabs`. The release build's SDK (Xcode 26) has no `role`, so it is set by name where the
    /// running AppKit has it; with a macOS 27 SDK this becomes `if #available(macOS 27, *) { role = .tabs }`.
    static let tabsRole = 1
    static let automaticRole = 0

    /// Built with its labels: a control built empty measures 0 × 0 until it is laid out (see `configure`).
    convenience init(labels: [String]) {
        self.init(labels: labels, trackingMode: .selectOne, target: nil, action: nil)
        target = self
        action = #selector(picked(_:))
        segmentStyle = .automatic
        segmentDistribution = .fit
        setContentHuggingPriority(.required, for: .horizontal)
        setContentCompressionResistancePriority(.required, for: .horizontal)
    }

    func configure(labels: [String], selected: Int, accessibilityLabel: String,
                   controlSize: NSControl.ControlSize, capsule: GlassTabCapsule, symbols: [String?] = []) {
        var changed = false
        if self.controlSize != controlSize {
            self.controlSize = controlSize
            changed = true
        }
        let font = NSFont.systemFont(ofSize: NSFont.systemFontSize(for: controlSize))
        if self.font != font { self.font = font }
        if segmentCount != labels.count {
            segmentCount = labels.count
            changed = true
        }
        let symbols = labels.indices.map { symbols.indices.contains($0) ? symbols[$0] : nil }
        let labelsChanged = changed || titles != labels || self.symbols != symbols
        if labelsChanged {
            titles = labels
            self.symbols = symbols
            Self.applyLabels(titles, symbols: symbols, controlSize: controlSize, to: self)
        }
        if self.accessibilityLabel() != accessibilityLabel { setAccessibilityLabel(accessibilityLabel) }
        if self.capsule != capsule { self.capsule = capsule }
        // The look before the measure below: a capsule's padding changes the control's width.
        if applyLook() { changed = true }
        if changed || labelsChanged || measured == nil {
            remeasure()
            invalidateLensGeometry()
        }
        if pager != nil {
            updateLens()
        } else {
            showNativeSelection(selected)
        }
    }

    func attach(_ pager: GlassTabPager?) {
        guard self.pager !== pager else { return }
        self.pager = pager
        presentation = pager?.presentationChanges.sink { [weak self] in self?.updateLens() }
        // AppKit draws an unselected tab's rollover as a second filled capsule. Page tabs
        // use one capsule for selection. Standalone controls keep their usual rollover.
        if let cell = cell as? GlassTabTrackingCell, GlassTabTrackingCell.rolloverGateInstalled {
            cell.suppressesRollover = pager != nil
            updateTrackingAreas()
        }
        if pager == nil {
            lens?.isHidden = true
        } else {
            invalidateLensGeometry()
        }
    }

    private func invalidateLensGeometry() {
        guard pager != nil else { return }
        lensGeometryNeedsLayout = true
        needsLayout = true
    }

    override func layout() {
        super.layout()
        // Moving the lens subview also requests a layout. Refresh only when the native geometry changes.
        guard pager != nil, lensGeometryNeedsLayout else { return }
        lensGeometryNeedsLayout = false
        lensEndpoints = readLensEndpoints()
        updateLens()
    }

    override func setFrameSize(_ newSize: NSSize) {
        let changed = frame.size != newSize
        super.setFrameSize(newSize)
        if changed { invalidateLensGeometry() }
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        invalidateLensGeometry()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        updateLensColor()
        invalidateLensGeometry()
    }

    /// The cell's laid-out accessibility children expose the actual .fit widths (width(forSegment:) is zero).
    /// The hit frames include the padding between the native pills. The extra-large toolbar style has a 4 pt
    /// vertical inset and wider outer padding than the large style (measured from both appearances).
    private func readLensEndpoints() -> [CGRect] {
        let frames = segmentFrames()
        guard !frames.isEmpty else { return [] }
        let rtl = frames.count > 1 && frames[0].midX > frames[1].midX
        let extraLarge: Bool
        if #available(macOS 26.0, *) { extraLarge = controlSize == .extraLarge } else { extraLarge = false }
        let vertical: CGFloat = extraLarge ? 4 : 2
        let endpoints = frames.enumerated().map { index, frame in
            let leading: CGFloat = index == 0 ? (extraLarge ? 3 : 1) : 2
            let trailing: CGFloat = extraLarge && index == frames.count - 1 ? 5 : 3
            return CGRect(x: frame.minX + (rtl ? trailing : leading), y: frame.minY + vertical + (isFlipped ? -1 : 1),
                          width: frame.width - leading - trailing, height: frame.height - 2 * vertical)
        }
        return endpoints.allSatisfy { !$0.isEmpty } ? endpoints : []
    }

    private func updateLens() {
        guard let pager, !pointerDown else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }

        guard pager.phase != .resting, !lensEndpoints.isEmpty else {
            showNativeSelection(pager.shownSelection)
            lens?.isHidden = true
            return
        }

        let position = min(max(pager.displayedPosition, 0), Double(lensEndpoints.count - 1))
        let index = Int(position)
        let first = lensEndpoints[index]
        let next = lensEndpoints[min(index + 1, lensEndpoints.count - 1)]
        let fraction = position - Double(index)
        let frame = CGRect(x: first.minX + (next.minX - first.minX) * fraction, y: first.minY,
                           width: first.width + (next.width - first.width) * fraction, height: first.height)
        let lens: NSView
        if let existing = self.lens {
            lens = existing
        } else {
            lens = GlassTabMotionLens(frame: frame)
            lens.identifier = NSUserInterfaceItemIdentifier("GlassTabMotionLens")
            lens.wantsLayer = true
            lens.layer?.cornerCurve = .continuous
            addSubview(lens, positioned: .below, relativeTo: nil)
            self.lens = lens
            updateLensColor()
        }
        lens.frame = frame
        lens.layer?.cornerRadius = frame.height / 2
        // In the neutral toolbar both native label states have the same ink. Keeping AppKit's labels above the
        // moving fill avoids a second text renderer and keeps their color stable during a reversal.
        if selectedSegment >= 0 { selectedSegment = -1 }
        lens.isHidden = false
    }

    private func updateLensColor() {
        guard let layer = lens?.layer else { return }
        let dark = effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        layer.backgroundColor = dark ? NSColor.white.withAlphaComponent(0.112).cgColor
                                     : NSColor.black.withAlphaComponent(0.08).cgColor
    }

    private func showNativeSelection(_ selected: Int) {
        guard segmentCount > 0 else { return }
        let shown = min(max(selected, 0), segmentCount - 1)
        if selectedSegment != shown { selectedSegment = shown }
    }

    override var intrinsicContentSize: NSSize { measured ?? super.intrinsicContentSize }

    #if DEBUG
    /// AppKit's own measurement of this control after layout, independent of the measuring twin.
    var laidOutIntrinsicWidthForTesting: CGFloat { super.intrinsicContentSize.width }
    #endif

    /// Measures the current labels, size and look on `sizer`, then tells SwiftUI the size changed. Until a segmented
    /// control lays itself out its intrinsic size is the one from its old labels and size (measured, w436: 63.5 pt for
    /// "1 h / 3 h / 24 h" set on three empty segments, 115.5 pt after a layout).
    private func remeasure() {
        let twin = sizer
        twin.controlSize = controlSize
        twin.font = font
        if twin.segmentCount != segmentCount { twin.segmentCount = segmentCount }
        Self.applyLabels(titles, symbols: symbols, controlSize: controlSize, to: twin)
        Self.setLook(drawsOwnCapsule, on: twin)
        twin.needsLayout = true
        twin.layoutSubtreeIfNeeded()
        measured = twin.intrinsicContentSize
        invalidateIntrinsicContentSize()
    }

    /// Each tab's title, or its icon above its title as one template image in the segment's image slot (the system lays
    /// an image beside a label, never above it). An empty or unknown symbol name resolves to none: that tab keeps its title.
    private static func applyLabels(_ titles: [String], symbols: [String?], controlSize: NSControl.ControlSize,
                                    to control: NSSegmentedControl) {
        let icons = symbols.map { $0.flatMap { Self.symbolIcon($0, controlSize: controlSize) } }
        // One icon box for the row, the tallest symbol's height, so the titles under the icons share one baseline.
        let iconBox = icons.compactMap { $0?.size.height }.max() ?? 0
        for (i, title) in titles.enumerated() {
            let image = icons[i].map { stackedImage(icon: $0, iconBox: iconBox, title: title, controlSize: controlSize) }
            let shown = image == nil ? title : ""
            if control.label(forSegment: i) != shown { control.setLabel(shown, forSegment: i) }
            guard image != nil || control.image(forSegment: i) != nil else { continue }
            control.setImage(image, forSegment: i)
            // Never clipped by the control's height: a taller image is scaled down to fit it.
            control.setImageScaling(.scaleProportionallyDown, forSegment: i)
            control.setToolTip(image == nil ? nil : title, forSegment: i)
        }
    }

    override func viewDidMoveToSuperview() {
        super.viewDidMoveToSuperview()
        updateLook()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateLook()
        invalidateLensGeometry()
        updateLens()
    }

    /// The system's glass around the control (a toolbar's capsule on macOS 26 and later).
    var insideSystemGlass: Bool {
        guard #available(macOS 26.0, *) else { return false }
        return sequence(first: superview, next: { $0?.superview }).contains { $0 is NSGlassEffectView }
    }

    /// Gives the control its own capsule, or hands the look back to the system, as `capsule` and its place ask, and
    /// re-measures it when that changed its look (moved into or out of a toolbar's glass).
    func updateLook() {
        guard applyLook() else { return }
        remeasure()
        invalidateLensGeometry()
    }

    /// Sets the look `capsule` and the control's place ask for; returns whether it changed.
    @discardableResult private func applyLook() -> Bool {
        let wants: Bool
        switch capsule {
        case .system: wants = false
        case .hosted: wants = true
        case .automatic: wants = !insideSystemGlass
        }
        guard wants != drawsOwnCapsule else { return false }
        drawsOwnCapsule = wants
        Self.setLook(wants, on: self)
        needsDisplay = true
        return true
    }

    /// The capsule look (`wants`) or the system's, on `control`.
    private static func setLook(_ wants: Bool, on control: NSSegmentedControl) {
        if #available(macOS 26.0, *) { control.borderShape = wants ? .capsule : .automatic }
        if control.responds(to: NSSelectorFromString("setRole:")) {
            control.setValue(wants ? tabsRole : automaticRole, forKey: "role")
        } else {
            control.selectedSegmentBezelColor = wants ? .unemphasizedSelectedContentBackgroundColor : nil
        }
    }

    override func mouseDown(with event: NSEvent) {
        guard let pager, isEnabled else { super.mouseDown(with: event); return }
        // AppKit tracks synchronously, including its mouse-up action. Hold off SwiftUI/layout updates
        // that could put the pager's old selection (or its swipe lens) back during the native press.
        pointerDown = true
        pointerDragged = false
        clickSelection = nil
        if selectedSegment < 0 { showNativeSelection(pager.shownSelection) }
        lens?.isHidden = true
        defer {
            pointerDown = false
            updateLens()
        }
        super.mouseDown(with: event)
        guard self.pager === pager else { return }
        if pointerDragged {
            guard window?.currentEvent?.type == .leftMouseUp, selectedSegment >= 0 else { return }
            pager.jump(to: selectedSegment)
        } else if let clickSelection {
            pick?(clickSelection)
        }
    }

    fileprivate func resolvePointerRelease() {
        guard pointerDown, pointerDragged, let up = window?.currentEvent, up.type == .leftMouseUp else { return }
        let x = convert(up.locationInWindow, from: nil).x
        // AppKit can keep its last tracked segment when mouse-up is outside or comes before its next drag sample.
        // Resolve the release while the native cell still owns the gesture, before it sends its pick action.
        if let index = segment(nearest: x) { showNativeSelection(index) }
    }

    private func segmentFrames() -> [CGRect] {
        guard let window, let segments = cell?.accessibilityChildren() as? [NSAccessibilityElement],
              segments.count == segmentCount else { return [] }
        let frames = segments.map { convert(window.convertFromScreen($0.accessibilityFrame()), from: nil) }
        return frames.allSatisfy { !$0.isEmpty } ? frames : []
    }

    private func segment(nearest x: CGFloat) -> Int? {
        let frames = segmentFrames()
        if let hit = frames.firstIndex(where: { x >= $0.minX && x < $0.maxX }) { return hit }
        func distance(_ frame: CGRect) -> CGFloat { max(frame.minX - x, x - frame.maxX, 0) }
        return frames.indices.min { distance(frames[$0]) < distance(frames[$1]) }
    }

    @objc private func picked(_ sender: NSSegmentedControl) {
        guard selectedSegment >= 0 else { return }
        if pointerDown {
            clickSelection = selectedSegment
        } else {
            pick?(selectedSegment)
        }
    }

    /// The gap between an icon and the title under it (VoiceBar 2.4.8: 3 pt).
    static let stackedGap: CGFloat = 2

    /// A tab's icon: the symbol at the label size, semibold (VoiceBar 2.4.8's Settings row).
    static func symbolIcon(_ name: String, controlSize: NSControl.ControlSize) -> NSImage? {
        guard !name.isEmpty else { return nil }
        let configuration = NSImage.SymbolConfiguration(pointSize: NSFont.systemFontSize(for: controlSize), weight: .semibold)
        return NSImage(systemSymbolName: name, accessibilityDescription: nil)?.withSymbolConfiguration(configuration)
    }

    /// A tab's icon above its title, centred on each other, as one template image (the title 3 pt smaller than the label
    /// size, medium; `stackedGap` between). The icon is centred in an `iconBox`-tall box shared by the row. The image's
    /// accessibility description is the title, so the segment keeps its name.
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
}

/// Resolve releases inside AppKit's tracking loop, with AppKit still drawing and tracking the cell.
private final class GlassTabTrackingCell: NSSegmentedCell {
    var suppressesRollover = false

    /// AppKit can rearm rollover during a tracking-area rebuild. Use the guarded cell-only
    /// hook from #1924. If the selector or signature changes, AppKit keeps its system rollover.
    static let rolloverGateInstalled: Bool = {
        let selector = NSSelectorFromString("_needsRolloverTrackingWithPerSegmentTracking:")
        guard let method = class_getInstanceMethod(NSSegmentedCell.self, selector),
              let encoding = method_getTypeEncoding(method),
              String(cString: encoding) == "B24@0:8^B16"
        else { return false }
        typealias NeedsTracking = @convention(c) (AnyObject, Selector, UnsafeMutableRawPointer?) -> Bool
        let original = unsafeBitCast(method_getImplementation(method), to: NeedsTracking.self)
        let needsTracking: @convention(block) (GlassTabTrackingCell, UnsafeMutableRawPointer?) -> Bool = { cell, perSegment in
            guard cell.suppressesRollover else { return original(cell, selector, perSegment) }
            perSegment?.storeBytes(of: false, as: Bool.self)
            return false
        }
        let implementation = imp_implementationWithBlock(needsTracking)
        if class_addMethod(GlassTabTrackingCell.self, selector, implementation, encoding) { return true }
        imp_removeBlock(implementation)
        return false
    }()

    override func continueTracking(last: NSPoint, current: NSPoint, in controlView: NSView) -> Bool {
        if NSApp.currentEvent?.type == .leftMouseDragged {
            (controlView as? GlassTabSegmentedControl)?.pointerDragged = true
        }
        return super.continueTracking(last: last, current: current, in: controlView)
    }

    override func stopTracking(last: NSPoint, current: NSPoint, in controlView: NSView, mouseIsUp: Bool) {
        super.stopTracking(last: last, current: current, in: controlView, mouseIsUp: mouseIsUp)
        if mouseIsUp { (controlView as? GlassTabSegmentedControl)?.resolvePointerRelease() }
    }
}

/// Plays no part in the control's input or accessibility tree.
private final class GlassTabMotionLens: NSView {
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
    override func isAccessibilityElement() -> Bool { false }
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
