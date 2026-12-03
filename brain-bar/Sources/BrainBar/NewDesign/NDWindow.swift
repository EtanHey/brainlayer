import AppKit
import SwiftUI

private typealias Say = BrainBarMenuPresenter.SurfaceSay

/// The window (DESIGN-SPEC-R1 § 2.3 to 2.6): a unified 52 pt title bar holding only the centred tabs, the pages, and a
/// 28 pt footer that says when it was checked. The height is the tallest page's for every tab (`NDWindowSizing`; L17's
/// per-page heights are one flag away). The pages and the tabs' glass pill
/// follow a two-finger swipe live and settle on one spring after it or after a click (the shared tab-swipe spec,
/// `GlassTabPager`); under Reduce Motion the pages cross-fade in place.
struct NDWindowRoot: View {
    @ObservedObject var store: NDStore
    /// Headless renders have no toolbar, so they draw the same row themselves, with stand-in traffic lights.
    var drawsTrafficLights = false
    /// R1.10.3: the page the window draws, handed in by the window controller as the root view's own value when it swaps
    /// the page (nil: the store's `shownPage`, for renders and tests that host the root themselves).
    var page: NDPage?

    var body: some View {
        let r1 = store.r1
        VStack(spacing: 0) {
            if drawsTrafficLights {
                NDTitleBar(store: store, drawsTrafficLights: true)
            } else {
                ND.bar.frame(height: NDGrid.titleBar).overlay(alignment: .bottom) { ND.hair.frame(height: 0.5) }
            }
            BrainBarUpdateRow(updates: store.updates, header: true, showDetails: { NDSettingsWindowController.show(store: store) })
            // The pages sit side by side and move with the tabs' pill (`GlassTabPager`): a swipe drags them 1:1, a
            // release or a click settles them on one spring. At rest only the selected page exists.
            NDPageStrip(store: store, pager: store.tabs, shown: page ?? store.shownPage, drawn: drawn)
            NDFooter(left: r1.footerLeft, right: r1.footerRight)
        }
        .ignoresSafeArea(.container, edges: .top)
        // A two-finger sideways swipe moves the pages and the pill with the fingers; the release settles on a tab.
        .background(NDPageSwipeMonitor { drive, time, width in store.drivePages(drive, at: time, width: width) })
        // The settle's frames come from the display itself, only while a settle runs.
        .background(GlassTabPagerClock(pager: store.tabs))
        .background(ND.bg)
        .foregroundStyle(ND.t1)
        .environment(\.ndPalette, .window)
    }

    /// The page this root last drew (D1's test reads it; nothing else does).
    func drawn(_ page: NDPage) {
#if DEBUG
        store.drawnPageForTesting = page
#endif
    }
}



/// "Checked 1 min ago" · "Next check in 4 min" (finding 8); stale: "Last checked 2 h ago" alone.
struct NDFooter: View {
    let left: String
    let right: String?
    var body: some View {
        HStack {
            Text(left)
            Spacer()
            if let right { Text(right) }
        }
        .font(NDType.captionNumber)
        .foregroundStyle(ND.t3)
        .padding(.horizontal, NDGrid.pageSide)
        .frame(height: NDGrid.footer)
        .background(ND.bar)
        .overlay(alignment: .top) { ND.hair.frame(height: 0.5) }
    }
}

/// The window's unified toolbar: only the centred tabs (the memory count moved into the Memory hub, § 2.3).
@MainActor final class NDToolbar: NSObject, NSToolbarDelegate {
    static let pages = NSToolbarItem.Identifier("brainbar.nd.pages")
    let toolbar: NSToolbar
    private let store: NDStore

    init(store: NDStore) {
        self.store = store
        toolbar = NSToolbar(identifier: "brainbar.nd.toolbar")
        super.init()
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        toolbar.allowsUserCustomization = false
        toolbar.centeredItemIdentifiers = [Self.pages]
    }

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, Self.pages, .flexibleSpace]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(_ toolbar: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
                 willBeInsertedIntoToolbar flag: Bool) -> NSToolbarItem? {
        guard id == Self.pages else { return nil }
        let item = NSToolbarItem(itemIdentifier: id)
        item.view = NSHostingView(rootView: NDPageTabs(store: store).fixedSize().environment(\.ndPalette, .window))
        item.label = "Pages"
        return item
    }
}

// MARK: - Title bar (headless renders only)

struct NDTitleBar: View {
    @ObservedObject var store: NDStore
    var drawsTrafficLights = false

    var body: some View {
        ZStack {
            HStack {
                if drawsTrafficLights {
                    HStack(spacing: 8) {
                        Circle().fill(Color(nsColor: NDColor.rgb(0xFF5F57))).frame(width: 12, height: 12)
                        Circle().fill(Color(nsColor: NDColor.rgb(0xFEBC2E))).frame(width: 12, height: 12)
                        Circle().fill(Color(nsColor: NDColor.rgb(0x28C840))).frame(width: 12, height: 12)
                    }
                    .padding(.leading, 20)
                }
                Spacer()
            }
            NDPageTabs(store: store).fixedSize()
        }
        .frame(height: NDGrid.titleBar)
        .background(ND.bar)
        .overlay(alignment: .bottom) { ND.hair.frame(height: 0.5) }
    }
}

/// The window's page tabs: Overview, Backups, Jobs, each with its count of problems, on the system's segmented control
/// (`GlassTabSegments`): in the toolbar AppKit draws it as one glass capsule sized to its labels, and one glass
/// selection under the labels follows the pages, frame by frame (Etan, 30 Nov 2026). R1.12 (§ D): a count is plain text
/// in the label ("Backups 2"), never a red mark; it still says where the problem lives.
struct NDPageTabs: View {
    @ObservedObject var store: NDStore
    var body: some View { bar }

    var bar: GlassTabSegments {
        GlassTabSegments(pager: store.tabs, tabs: Self.tabs(store.r1), accessibilityLabel: "Pages")
    }

    static func tabs(_ r1: NDR1) -> [GlassTab] {
        NDPage.allCases.map { page in
            let count = [NDPage.backups: r1.backupsBadge, .jobs: r1.jobsBadge][page] ?? 0
            return GlassTab(title: page.title, count: count, spokenLabel: spokenLabel(page.title, count: count))
        }
    }

    /// "Backups, 2 things need you": what VoiceOver says for a tab with a count.
    static func spokenLabel(_ title: String, count: Int) -> String {
        count >= 1
            ? "\(title), \(count == 1 ? BrainBarMenuPresenter.Say.countOne.text : BrainBarMenuPresenter.SurfaceSay.thingsNeedYou(count))"
            : title
    }
}

/// The pages side by side, each in its own vertical scroll, offset by the pager's progress and clipped to the window: a
/// swipe or a settle moves them exactly as far as the pill moves between its slots. All three pages stay built and laid
/// out at all times (M1 recording r1: building a page when a swipe reached it, or when a click committed, held the main
/// thread for 45-120 ms, so the first frames of the motion were never drawn); only the page of the tab the control
/// shows takes hits and is read by VoiceOver, and each keeps its scroll position. Reduce Motion: they stay in place and cross-fade by the
/// same progress.
struct NDPageStrip: View {
    let store: NDStore
    @ObservedObject var pager: GlassTabPager
    /// The page the window is sized for (`NDStore.shownPage`, or the one the controller handed the root).
    let shown: NDPage
    let drawn: (NDPage) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GeometryReader { geometry in
            let width = geometry.size.width
            let progress = pager.progress
            // The page that takes clicks and is read by VoiceOver: `shownSelection`, the nearest page while the fingers
            // hold the pages and the pick once a release or click is made. So the page a release leaves stops taking
            // clicks at once, and exactly one page is live even at the halfway point (w383).
            ZStack(alignment: .topLeading) {
                ForEach(NDPage.allCases, id: \.self) { page in
                    let index = NDPage.allCases.firstIndex(of: page) ?? 0
                    let distance = Double(index) - progress
                    pageScroll(page)
                        .frame(width: width, height: geometry.size.height)
                        .offset(x: reduceMotion ? 0 : CGFloat(distance) * width)
                        // A page a whole width or more away draws nothing: with "Show scroll bars: Always" its legacy
                        // scroller knob otherwise showed a 5.5 pt sliver at the window's edge at rest (w380). It stays
                        // built and laid out (only its opacity changes), so a swipe never builds a page.
                        .opacity(reduceMotion
                            ? Self.reduceMotionOpacity(index, progress: progress, phase: pager.phase,
                                                       origin: pager.motionOrigin, target: pager.springTarget)
                            : (abs(distance) < 1 ? 1 : 0))
                        .allowsHitTesting(Self.isLive(index, shown: pager.shownSelection))
                        .accessibilityHidden(!Self.isLive(index, shown: pager.shownSelection))
                }
            }
        }
        .clipped()
        // D1: the page the window is sized for is the one it shows at rest.
        .onAppear { drawn(shown) }
        .onChange(of: shown) { _, page in drawn(page) }
        // R1.10.3: the root says which page it now holds and how it got it, in the update pass itself (the one signal a
        // window that is never shown gives synchronously; page bodies are built on a display pass).
        .transaction(value: shown) { t in
            let animated = t.animation != nil
            MainActor.assumeIsolated { NDLaidOutPagesProbe.swap?(shown, animated) }
        }
    }

    /// Reduce Motion: a settle dissolves straight from the page it started on to its target (a click Overview → Jobs
    /// never shows Backups); while the fingers hold the pages, the neighbours cross-fade by distance.
    static func reduceMotionOpacity(_ index: Int, progress: Double, phase: GlassTabPager.Phase, origin: Int,
                                    target: Double) -> Double {
        guard phase == .settling, Double(origin) != target else { return max(0, 1 - abs(Double(index) - progress)) }
        // A target that resolves to the page the settle started on is that one page, not two fade ends.
        if Int(target.rounded()) == origin { return index == origin ? 1 : 0 }
        let f = min(max((progress - Double(origin)) / (target - Double(origin)), 0), 1)
        if Double(index) == target.rounded() { return f }
        if index == origin { return 1 - f }
        return 0
    }

    /// The one rule for both: the page at `index` takes clicks and is read by VoiceOver only when it is the pager's
    /// `shownSelection`. Never by position alone (before w383, `abs(distance) < 0.5`: a page the release had already left
    /// stayed live while it settled away, and at exactly halfway no page was).
    static func isLive(_ index: Int, shown: Int) -> Bool { index == shown }

    private func pageScroll(_ page: NDPage) -> some View {
        ScrollView(.vertical) {
            Group {
                switch page {
                case .overview: NDOverviewPage(store: store)
                case .backups: NDBackupsPage(store: store)
                case .jobs: NDJobsPage(store: store)
                }
            }
            .onAppear { NDPageStripProbe.built?(page) }
            .padding(.horizontal, NDGrid.pageSide)
            .padding(.top, NDGrid.pageTop)
            .padding(.bottom, 20)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .scrollIndicators(.automatic)
        // A page longer than its view scrolls under a 28 pt fade with the system scroller (two or more faults).
        .overlay(alignment: .bottom) {
            LinearGradient(colors: [ND.bg.opacity(0), ND.bg], startPoint: .top, endPoint: .bottom)
                .frame(height: 28)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
    }
}

// MARK: - Overview

struct NDOverviewPage: View {
    @ObservedObject var store: NDStore
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// R1.2 (H6) changes 1 to 3: the headline, then the Activity and Pipeline blocks, each a heading above one filled,
    /// rounded surface. No dividers, no shadows. (The Problems surface, changes 4 to 7, waits for revision 1.3.)
    var body: some View {
        let r1 = store.r1
        VStack(alignment: .leading, spacing: 0) {
            NDHeadline(store: store, r1: r1)
            // R1.10 (L48): one very short row per red problem, 12 pt under the headline, 20 pt above Activity.
            // R1.12 change 4: 14 pt from the headline to the problem rows and 24 pt to the Activity label; change B: 32 pt
            // from the Activity card to the Pipeline label, the room the top-lane panels open into.
            if !r1.problemRows.isEmpty { NDProblemRows(store: store, rows: r1.problemRows).padding(.top, NDGrid.headlineToRows) }
            NDActivitySection(store: store).padding(.top, NDGrid.toActivity)
            NDBlockHeading(title: Say.pipeline).padding(.top, NDGrid.activityToPipeline)
            NDCard(padding: EdgeInsets(top: NDPipelineLayout.verticalPadding, leading: 16,
                                      bottom: NDPipelineLayout.verticalPadding, trailing: 16)) {
                VStack(alignment: .trailing, spacing: 4) {
                    NDPipelineChart(state: r1.pipeline, memories: store.model.memories, items: r1.stationItems,
                                    waiting: NDDriveWaiting.shows(store.inputs, for: nil), perform: { store.perform($0) },
                                    popover: { station in AnyView(NDStationPopover(store: store, station: station)) },
                                    backupProgress: store.inputs.backupProgress)
                    if let sentence = r1.pipeline.backupWaitingSentence {
                        Text(sentence).font(NDType.body).foregroundStyle(ND.orangeText)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.bottom, 4)
                            .accessibilityHidden(true) // The Google Drive station speaks this sentence.
                    }
                }
            }
            .animation(reduceMotion ? nil : NDMotion.breakAppears, value: r1.pipeline)
        }
        .animation(reduceMotion ? .easeOut(duration: 0.15) : NDMotion.needsBand, value: r1.items.map(\.id))
    }
}

/// R1.10 (L48, comp 55): the problems surface: one 36 pt row per red problem in a card, a 14 pt red mark, its few words
/// (13 Semibold, one line) and its action on the right (the same action as its station's panel and its dropdown block),
/// a 0.5 pt line between rows. The headline counts; the rows name; nothing longer than the words lives here.
struct NDProblemRows: View {
    @ObservedObject var store: NDStore
    let rows: [NDR1.ProblemRow]
    static let rowHeight: CGFloat = 36

    var body: some View {
        NDCard(padding: EdgeInsets()) {
            VStack(spacing: 0) {
                ForEach(Array(rows.enumerated()), id: \.element.id) { index, row in
                    if index > 0 { ND.cardLine.frame(height: 0.5) }
                    HStack(spacing: 10) {
                        // R1.12 (§ D): the row's one mark is its station's own symbol in red, 16 pt, which ties it to the
                        // station (the cloud, the moon); the headline has none.
                        NDStationGlyph(station: row.station, color: ND.red, size: 16).accessibilityHidden(true)
                        Text(row.words).font(NDType.bodyStrong).foregroundStyle(ND.t1).lineLimit(1)
                        Spacer(minLength: 12)
                        if let action = row.action { button(action) }
                    }
                    .padding(.horizontal, 14)
                    .frame(height: Self.rowHeight)
                    .accessibilityElement(children: .contain)
                }
            }
        }
    }

    @ViewBuilder private func button(_ action: BrainBarMenuPresentation.Action) -> some View {
        if NDDriveWaiting.shows(store.inputs, for: action) {
            // R1.10.1: after Reconnect, the row shows the approved waiting words (a spinner first), not the button.
            HStack(spacing: 6) {
                ProgressView().progressViewStyle(.circular).controlSize(.mini).frame(width: 12, height: 12)
                Text(Say.waitingForBrowser).font(NDType.body).foregroundStyle(ND.t2).lineLimit(1)
            }
        } else if action.kind == .copyReport {
            NDCopyReportButton(label: NDPipelineChart.shortLabel(action), spoken: action.label) { store.perform(action.kind) }
        } else {
            NDButton(label: NDPipelineChart.shortLabel(action), filled: NDButtonPolicy.filled(action), small: true,
                     accessibility: action.label) { store.perform(action.kind) }
        }
    }
}

/// R1.12 (§ D): a station's symbol at a size and colour: the drawn glyphs for the Mac and the two jobs, an SF Symbol for
/// the rest; the red exclamation mark for a problem with no station.
struct NDStationGlyph: View {
    let station: NDStation?
    let color: Color
    var size: CGFloat = 16

    var body: some View {
        switch station {
        case let .some(s) where s == .mac || s == .jobs || s == .weekly:
            Canvas { ctx, box in
                let p = CGPoint(x: box.width / 2, y: box.height / 2)
                if s == .mac { NDPipelineChart.macWithArrow(ctx, at: p, color: color) } else { NDPipelineChart.jobGlyph(ctx, s, at: p, size: size, color: color) }
            }
            .frame(width: size + 2, height: size + 2)
        case let .some(s):
            Image(systemName: s == .memory ? "brain" : (NDPipelineLayout.symbols[s] ?? "circle")).font(.system(size: size)).foregroundStyle(color)
        case .none:
            Image(systemName: "exclamationmark.circle.fill").font(.system(size: size)).foregroundStyle(color)
        }
    }
}

/// A block's heading above its surface: 13 Semibold `t2`, 2 pt inset, a 22 pt row, 8 pt to the surface (R1.2 change 1, R1.12 change 2).
struct NDBlockHeading<Trailing: View>: View {
    let title: String
    @ViewBuilder var trailing: Trailing
    var body: some View {
        HStack {
            Text(title).font(NDType.section).foregroundStyle(ND.t2).accessibilityAddTraits(.isHeader)  // R1.12 change 2
            Spacer()
            trailing
        }
        .frame(height: 22)
        .padding(.horizontal, 2)
        .padding(.bottom, 8)
    }
}

extension NDBlockHeading where Trailing == EmptyView {
    init(title: String) {
        self.title = title
        self.trailing = EmptyView()
    }
}

/// The one surface treatment (R1.2 change 2): `card` fill, a 0.5 pt `card-line` inside, radius 12, no shadow.
struct NDCard<Content: View>: View {
    var padding = EdgeInsets(top: 14, leading: 16, bottom: 16, trailing: 16)
    @ViewBuilder var content: Content
    var body: some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(ND.card))
            .ndDecoration(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(ND.cardLine, lineWidth: 0.5))
            .environment(\.ndPlane, ND.card)
    }
}

extension View {
    /// R1.13.2 hygiene: decorative strokes ignore hits so the underlying controls own their hit areas.
    /// The cause of the missed centre clicks remains unknown; this change does not establish a fix.
    func ndDecoration<Decoration: View>(_ decoration: Decoration) -> some View {
        overlay(decoration.allowsHitTesting(false))
    }
}

private struct NDPlaneKey: EnvironmentKey { static let defaultValue = ND.bg }
extension EnvironmentValues {
    /// The colour under a drawing (the plane, or a card): masks behind words set in lines use it.
    var ndPlane: Color {
        get { self[NDPlaneKey.self] }
        set { self[NDPlaneKey.self] = newValue }
    }
}

/// A page's first line on Backups and Jobs: the title (17 Semibold) and its detail (13, t2).
struct NDPageTop: View {
    let title: String
    var detail: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            // R1.12 change 1: the page titles take the window's headline.
            Text(title).font(NDType.windowHeadline).tracking(NDType.headlineTracking).foregroundStyle(ND.t1).frame(height: NDType.headlineLine)
            if let detail { Text(detail).font(NDType.body).foregroundStyle(ND.t2) }
        }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }
}

/// The Overview's first lines (§ 2.3): "All good" alone; one fault: symbol and title, the action right-aligned on the
/// title line, the detail under it; two or more: "N things need you" and one 24 pt line per fault. Not confirmed: the
/// question mark in t2 and its detail, no button. The symbol sits inside the text column.
struct NDHeadline: View {
    @ObservedObject var store: NDStore
    let r1: NDR1

    /// L27: one line. The mark and "2 things need you", or the single fault's own sentence; each problem is carried by
    /// its station (its treatment, its popover, its action at rest). Amber and not confirmed keep their line under the
    /// title (R1.2 change 8, L24).
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .center, spacing: 8) {
                if let symbol = r1.headlineSymbol {
                    Image(systemName: symbol).font(.system(size: 15, weight: .regular)).foregroundStyle(tone(r1.headlineTone))
                        .frame(width: 16, height: 22)
                }
                Text(r1.headline).font(NDType.windowHeadline).tracking(NDType.headlineTracking).foregroundStyle(ND.t1)
                Spacer(minLength: 0)
            }
            .frame(minHeight: NDType.headlineLine)  // R1.12 change 1
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isHeader)
            if let detail = r1.headlineDetail, !detail.isEmpty {
                Text(keepingUnits(detail)).font(NDType.body).foregroundStyle(ND.t2).padding(.leading, 24).padding(.top, 2)
            }
        }
    }

    private func tone(_ t: NDModel.Tone) -> Color {
        switch t {
        case .fault: ND.red
        case .warn: ND.orange
        case .fine: ND.t2
        }
    }
}

// MARK: - Activity (§ 3.1)

struct NDActivitySection: View {
    @ObservedObject var store: NDStore
    @State private var hover: Int?
    /// The plot's frame in the section, reported as laid out (D8.1's test).
    var reportPlotFrame: ((CGRect) -> Void)?
    /// R1.6 item 9: the readout's frame in the section, reported as laid out.
    var reportReadoutFrame: ((CGRect) -> Void)?

    init(store: NDStore, hover: Int? = nil, reportPlotFrame: ((CGRect) -> Void)? = nil,
         reportReadoutFrame: ((CGRect) -> Void)? = nil) {
        self.store = store
        _hover = State(initialValue: hover)
        self.reportPlotFrame = reportPlotFrame
        self.reportReadoutFrame = reportReadoutFrame
    }
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.ndPreviewHover) private var previewHover

    /// w435: the gutter holds each chart's scale on one unbroken line; the widest real one, "1,511/24 min" at 11 pt, is
    /// 70.8 pt, so 78 pt leaves it 6 pt clear of the plot.
    static let gutter: CGFloat = 78
    /// R1.2: the chart is 820 wide inside its surface: (w435) a 78 pt gutter and a 742 pt plot.
    static let plotWidth: CGFloat = 742
    static let plotHeight: CGFloat = 112
    static let headerHeight: CGFloat = 22

    var body: some View {
        // w357: one range for everything the chart draws (plot, totals, scale, axis, readout): the store's `chartRange`,
        // which waits for the picked range's wave. The switch alone shows the pick.
        let range = store.chartRange
        let wave = store.inputs.heroWaves[range]
        let cut = Self.noDataFraction(store, wave: wave, minutes: range.minutes)
        // R1.6 item 6: not confirmed, the totals say "—".
        let known = wave?.readable == true && cut == nil
        let waiting = store.chartWaiting
        VStack(alignment: .leading, spacing: 0) {
            NDBlockHeading(title: Say.activity) { NDRangeControl(store: store) }
            NDCard {
                chart(range: range, wave: wave, known: known, cut: cut, waiting: waiting)
                    // w357: while the picked range is read, the previous range's chart stays, dimmed, so the switch never
                    // sits over another range's chart unmarked. A read that answers within the grace never dims.
                    .opacity(waiting ? Self.waitingOpacity : 1)
                    .animation(waiting ? NDMotion.chartWaits : NDMotion.rangeOut, value: waiting)
            }
        }
    }

    /// w357: the waiting chart's opacity: still legible, plainly not current.
    static let waitingOpacity: Double = 0.4

    /// R1.6 item 6: where the last confirmed check falls on the range, 0 to 1 from the left; nil while the state is
    /// confirmed.
    static func noDataFraction(_ store: NDStore, wave: NDWave?, minutes: Int? = nil) -> CGFloat? {
        guard store.r1.unconfirmedSince != nil, let at = store.inputs.capture.verdict?.evaluatedAt else { return nil }
        let span = Double((minutes ?? store.range.minutes) * 60)
        let end = wave?.endsAt ?? store.inputs.capture.now
        return CGFloat(min(1, max(0, (at.timeIntervalSince(end) + span) / span)))
    }

    /// R1.6 item 6: a column can be hovered only before the last confirmed check (past it nothing is known).
    static func hoverable(_ index: Int, count: Int, cut: CGFloat?) -> Bool {
        guard let cut else { return true }
        let pitch = plotWidth / CGFloat(max(count, 1))
        return CGFloat(index + 1) * pitch <= NDWaveform.noDataX(cut, width: plotWidth)
    }

    /// The hero canvas the waveform draws on (the plot and the 8 pt under it for the now tick).
    static let canvas = CGSize(width: plotWidth, height: plotHeight + 8)

    @ViewBuilder private func chart(range: NDRange, wave: NDWave?, known: Bool, cut: CGFloat?, waiting: Bool) -> some View {
        let unit = Self.scaleUnit(wave, minutes: range.minutes)
        VStack(alignment: .leading, spacing: 0) {
            // w435: the three series and their totals. Each chart's own gutter names its full-height count and span, so the
            // legend no longer repeats "up to N/min".
            HStack(spacing: 6) {
                legend(color: ND.saved, value: known ? wave.map { NDFormat.integer($0.savesTotal) } : nil,
                       words: Say.savedByAgents)
                legend(color: ND.read, value: known ? wave.map { NDFormat.integer($0.readsTotal) } : nil,
                       words: Say.readFromConversations)
                legend(color: ND.agentRead, value: known ? wave?.agentReads.map { NDFormat.integer($0.reduce(0, +)) } : nil,
                       words: Say.readsByAgents)
            }
            .lineLimit(1)
            .frame(height: Self.headerHeight)
            .accessibilityElement(children: .combine)
            ZStack(alignment: .topLeading) {
                // w435: each chart's gutter is two lines at the chart's own top: its scale, count and span unbroken
                // ("3/min", "1,511/24 min"), level with its dashed line; then its name in the series' text colour (H1).
                // Grouped, the gap between the charts also separates their labels, so "105" never reads as the upper
                // chart's.
                ForEach(Chart.allCases, id: \.self) { chart in
                    Self.chartName(chart).font(NDType.captionMedium).lineLimit(1)
                        .frame(width: Self.gutter, alignment: .leading)
                        .position(x: Self.gutter / 2, y: Self.nameY(chart))
                }
                // w315/w435: each chart's full-height count and its span on one line, so a height reads without hovering.
                // Teal when reads by agents set the upper scale.
                ForEach(Self.scaleTicks(wave, known: known), id: \.chart) { tick in
                    Text(Self.scaleLabel(tick.count, unit: unit)).font(NDType.captionNumber)
                        .foregroundStyle(tick.setByAgentReads ? ND.agentRead : ND.t3)
                        .lineLimit(1).minimumScaleFactor(0.8)
                        .frame(width: Self.gutter - 6, alignment: .leading)
                        .position(x: (Self.gutter - 6) / 2, y: tick.y)
                }
                .transaction { $0.animation = nil }
                // Council r2a finding 3: the hover reads the pointer in the plot's own coordinates, the same origin the
                // rule is drawn from (before, an offset moved the drawing but not the hit area, 52 pt apart).
                NDWaveform(wave: wave, size: .hero, nowTick: true, hover: shown(wave, cut: cut, waiting: waiting), noDataFrom: cut)
                    .frame(width: Self.plotWidth, height: Self.plotHeight + 8)
                    // w315 R1 (N5): the reads-by-agents line sits under the bars, so a save bar is never crossed by it.
                    .background {
                        ZStack {
                            scaleGuides(wave, known: known)
                            agentReadPlot(wave, cut: cut)
                        }
                        .allowsHitTesting(false)
                    }
                    .contentShape(Rectangle())
                    .onContinuousHover(coordinateSpace: .local) { phase in
                        switch phase {
                        // R1.8 item 2: while the pointer is inside the chart its data waits at the store.
                        case let .active(p):
                            store.holdChart(true)
                            hover = Self.bucket(at: p.x, count: wave?.count ?? 0)
                        case .ended:
                            hover = nil
                            store.holdChart(false)
                        }
                    }
                    .background(GeometryReader { g in
                        Color.clear.onAppear { reportPlotFrame?(g.frame(in: .named("activity"))) }
                    })
                    .onDisappear { store.holdChart(false) }
                    // w357: keyed by the chart's range, so the swap runs when the new range's wave is here, not when
                    // the pill arrives.
                    .padding(.leading, Self.gutter)
                    .id(range)
                    .transition(reduceMotion ? .identity : .asymmetric(insertion: .opacity.animation(NDMotion.rangeIn),
                                                                        removal: .opacity.animation(NDMotion.rangeOut)))
            }
            .frame(width: Self.gutter + Self.plotWidth, height: Self.plotHeight + 8, alignment: .topLeading)
            // R1.6 item 6: the hatch's words, centred in it.
            .overlay(alignment: .topLeading) {
                if let cut, let at = store.inputs.capture.verdict?.evaluatedAt {
                    let x0 = NDWaveform.noDataX(cut, width: Self.plotWidth)
                    Text(Say.noDataSince(NDR1.hhmm(at, store.inputs.capture)))
                        .font(NDType.caption).foregroundStyle(ND.t2)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(RoundedRectangle(cornerRadius: 4, style: .continuous).fill(ND.card))
                        .fixedSize()
                        .frame(width: max(0, Self.plotWidth - x0), height: Self.plotHeight)
                        .offset(x: Self.gutter + x0)
                        .accessibilityHidden(true)
                }
            }
            // D8.1: the readout is an overlay: it takes no layout space, so the plot never moves when it appears.
            // R1.6 item 9: placed by a layout that measures it (no alignment guides), beside its column.
            .overlay(alignment: .topLeading) {
                if let index = shown(wave, cut: cut, waiting: waiting), let wave {
                    let c = Self.center(index, count: wave.count)
                    NDReadoutPlacement(column: Self.gutter + c,
                                       barTop: NDWaveform.columnTop(wave, index: index, canvas: Self.canvas, nowTick: true, size: .hero),
                                       flips: Self.readoutFlips(index, count: wave.count)) {
                        NDActivityReadout(wave: wave, index: index, minutes: range.minutes, now: store.inputs.capture.now,
                                          zone: store.inputs.capture.timeZone)
                            .fixedSize()
                            .background(GeometryReader { g in
                                Color.clear.onAppear { reportReadoutFrame?(g.frame(in: .named("activity"))) }
                            })
                    }
                    .allowsHitTesting(false)
                }
            }
            .padding(.top, 14)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel((waiting ? Say.rangeLoading(store.range.label) + " " : "")
                + NDModel.waveAccessibility(wave, minutes: range.minutes) + " "
                + Say.agentReadsAccessibility(wave?.agentReads.map { $0.reduce(0, +) })
                + Self.scaleAccessibility(wave, known: known, minutes: range.minutes))
            let axis = range.axis
            ZStack {
                HStack {
                    Text(axis.0)
                    Spacer()
                    Text(axis.2)
                }
                Text(axis.1)
            }
            .padding(.leading, Self.gutter)
            .font(NDType.captionNumber)
            .foregroundStyle(ND.t3)
            .frame(height: 14)
            .padding(.top, 4)
            // R2A item 4: the axis words swap at once, never crossfading two texts.
            .transaction { $0.animation = nil }
            .accessibilityHidden(true)
        }
        .coordinateSpace(name: "activity")
    }

    /// The hovered column, when it is readable and before any unconfirmed stretch (the harness can preset one). None while
    /// the chart waits for the picked range (w357): its columns are about to be replaced.
    private func shown(_ wave: NDWave?, cut: CGFloat?, waiting: Bool = false) -> Int? {
        guard !waiting, let index = hover ?? previewHover, let wave, wave.readable, index >= 0, index < wave.count,
              Self.hoverable(index, count: wave.count, cut: cut) else { return nil }
        return index
    }

    /// R2A item 2 and R1.6 item 9: the readout flips to the column's left in the chart's right third.
    static func readoutFlips(_ index: Int, count: Int) -> Bool { center(index, count: count) >= plotWidth * 2 / 3 }

    static func center(_ index: Int, count: Int) -> CGFloat {
        let pitch = plotWidth / CGFloat(max(count, 1))
        return CGFloat(index) * pitch + pitch / 2
    }

    /// The bucket under a pointer given in the chart row's coordinates (the gutter, then the plot): what the hover
    /// selects, through the same origin the rule is drawn from.
    static func hoverIndex(atChartX x: CGFloat, count: Int) -> Int? { bucket(at: x - gutter, count: count) }

    /// The bucket under the pointer: the pair whose pitch holds it; outside the plot, none.
    static func bucket(at x: CGFloat, count: Int) -> Int? {
        guard count >= 1, x >= 0, x < plotWidth else { return nil }
        return min(count - 1, Int(x / (plotWidth / CGFloat(count))))
    }

    /// w435: the span each chart's count is per, under its number: "/min", "/3 min", "/24 min" (the bucket's real width).
    static func scaleUnit(_ wave: NDWave?, minutes: Int) -> String {
        Say.perSpan(minutes: max(1, minutes / max(wave?.count ?? 1, 1)))
    }

    /// w435: a chart's scale, count and span on one unbroken line: "3/min", "36/3 min", "1,511/24 min".
    static func scaleLabel(_ count: Int, unit: String) -> String { NDFormat.integer(count) + unit }

    /// w435 round 2 (QA BB-4, "the top label names the series it belongs to"): a chart's name, word by word, each word in
    /// its series' colour. The upper chart's scale is shared by saves and reads by agents, so its name is both,
    /// "saved · read", in every range: the name never changes meaning when reads by agents set the number (24 h, 3 h)
    /// or saves do (1 h). The number keeps the colour of the series that set it.
    enum NameInk: Equatable { case saved, agentRead, separator, lines }
    static func chartNameWords(_ chart: Chart) -> [(word: String, ink: NameInk)] {
        chart == .top
            ? [(Say.saved, .saved), (Say.chartNameSeparator, .separator), (Say.readWord, .agentRead)]
            : [(Say.sessionLinesWord, .lines)]
    }

    static func chartName(_ chart: Chart) -> Text {
        chartNameWords(chart).reduce(Text("")) { name, part in
            let color: Color = switch part.ink {
            case .saved: ND.savedText
            case .agentRead: ND.agentRead
            case .separator: ND.t3
            case .lines: ND.readText
            }
            return name + Text(part.word).foregroundStyle(color)
        }
    }

    /// w435: the gutter's two lines (scale, name) stand 13 pt apart, inside their chart.
    static let lineDrop: CGFloat = 13

    /// w435: the y of a chart's name in the gutter: under its scale, at a fixed place whether or not the chart has a
    /// count, so nothing moves when counts arrive.
    static func nameY(_ chart: Chart, canvas: CGSize = NDActivitySection.canvas) -> CGFloat {
        (chart == .top ? NDWaveform.savesTop(canvas, nowTick: true) : NDWaveform.linesTop(canvas, nowTick: true)) + lineDrop
    }

    /// A reads-by-agents point's y: on the upper chart's shared scale (`peak` is `NDWaveform.savesScale`), through the
    /// same count-to-height rule as the bars, so one read stands exactly as high as one save.
    static func agentReadY(count: Int, peak: Int, canvas: CGSize) -> CGFloat {
        let axis = NDWaveform.charts(canvas, nowTick: true, size: .hero).baselines[0].midY
        return axis - NDWaveform.scaledHeight(count, peak: peak, extent: NDWaveform.extents(.hero).saves,
                                              minVisible: NDWaveform.minVisible(.hero))
    }

    /// w435: the window's two charts: the upper (saved and read by agents) and the lower (session lines ingested).
    enum Chart: CaseIterable, Equatable { case top, bottom }

    /// w315: a chart's scale cue: the count its full height stands for, and the y of that height in the canvas.
    struct ScaleTick: Equatable {
        let chart: Chart
        let count: Int
        let y: CGFloat
        /// The upper chart's peak came from reads by agents (more than any bucket's saves), so its number is theirs.
        var setByAgentReads = false
    }

    /// w315/w435: one tick per chart that has anything in it, at the top of that chart's tallest possible bar: the upper
    /// chart's (saves and reads by agents, one scale), then the lower chart's (session lines, scaled apart). None while
    /// the counts are not known; none for an empty chart.
    static func scaleTicks(_ wave: NDWave?, known: Bool = true, canvas: CGSize = NDActivitySection.canvas) -> [ScaleTick] {
        guard known, let wave, wave.readable else { return [] }
        var ticks: [ScaleTick] = []
        let saves = NDWaveform.savesScale(wave), lines = NDWaveform.linesScale(wave)
        if saves > 0 {
            ticks.append(ScaleTick(chart: .top, count: saves, y: NDWaveform.savesTop(canvas, nowTick: true),
                                   setByAgentReads: saves > wave.savesPeak))
        }
        if lines > 0 { ticks.append(ScaleTick(chart: .bottom, count: lines, y: NDWaveform.linesTop(canvas, nowTick: true))) }
        return ticks
    }

    static func scaleAccessibility(_ wave: NDWave?, known: Bool, minutes: Int = 60) -> String {
        let ticks = scaleTicks(wave, known: known)
        guard !ticks.isEmpty, let wave else { return "" }
        let top = ticks.first { $0.chart == .top }
        return " " + Say.activityScaleAccessibility(top: top.map { NDFormat.integer($0.count) },
                                                     bottom: ticks.first { $0.chart == .bottom }.map { NDFormat.integer($0.count) },
                                                     topSetByAgentReads: top?.setByAgentReads ?? false,
                                                     minutes: max(1, minutes / max(wave.count, 1)))
    }

    /// w315: a 1 pt dashed line at each chart's full height, the line its gutter number names. Not confirmed (`known`
    /// false, as whenever the plot is hatched), there are no numbers and no lines.
    private func scaleGuides(_ wave: NDWave?, known: Bool) -> some View {
        Canvas { context, size in
            for tick in Self.scaleTicks(wave, known: known, canvas: size) {
                var path = Path()
                path.move(to: CGPoint(x: 0, y: tick.y))
                path.addLine(to: CGPoint(x: size.width, y: tick.y))
                context.stroke(path, with: .color(ND.hair2), style: StrokeStyle(lineWidth: 1, dash: [2, 3]))
            }
        }
    }

    /// Reads by agents are a line, so they cannot be mistaken for ingested session lines; they share the saves' chart and
    /// scale.
    private func agentReadPlot(_ wave: NDWave?, cut: CGFloat?) -> some View {
        Canvas { context, size in
            guard let wave, wave.readable, let counts = wave.agentReads, !counts.isEmpty else { return }
            let peak = NDWaveform.savesScale(wave)
            let pitch = size.width / CGFloat(counts.count)
            var path = Path()
            for (index, count) in counts.enumerated() {
                if let cut, !Self.hoverable(index, count: counts.count, cut: cut) { break }
                let point = CGPoint(x: (CGFloat(index) + 0.5) * pitch,
                                    y: Self.agentReadY(count: count, peak: peak, canvas: size))
                if index == 0 { path.move(to: point) } else { path.addLine(to: point) }
            }
            context.stroke(path, with: .color(ND.agentRead), style: StrokeStyle(lineWidth: 1.5, lineJoin: .round))
        }
    }

    private func legend(color: Color, value: String?, words: String) -> some View {
        // Keep all three series on the 22 pt header row.
        HStack(alignment: .firstTextBaseline, spacing: 3) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 8, height: 8).alignmentGuide(.firstTextBaseline) { d in d.height }
            Text(value ?? NDModel.Number.unknown.value).font(NDType.numberStrong).foregroundStyle(ND.t1)
            Text(words).font(NDType.caption).foregroundStyle(ND.t2)
        }
        .fixedSize(horizontal: true, vertical: false)
    }
}

/// The hover readout (H2): the bucket's time range, then each series' count and words. An overlay, not a tooltip, so it
/// appears with no delay and moves in place.
struct NDActivityReadout: View {
    let wave: NDWave
    let index: Int
    let minutes: Int
    let now: Date
    let zone: TimeZone

    /// The hovered column's minutes ("08:07 to 08:08").
    static func span(_ wave: NDWave, index: Int, minutes: Int, now: Date, zone: TimeZone) -> String {
        let width = Double(minutes * 60) / Double(max(wave.count, 1))
        let end = (wave.endsAt ?? now).addingTimeInterval(-Double(wave.count - 1 - index) * width)
        let start = end.addingTimeInterval(-width)
        return clock(start, zone) + " to " + clock(end, zone)
    }

    var body: some View {
        // R1.6 item 9: its lines describe the hovered column only.
        VStack(alignment: .leading, spacing: 0) {
            Text(Self.span(wave, index: index, minutes: minutes, now: now, zone: zone)).font(NDType.captionNumber).foregroundStyle(ND.t2)
                .padding(.bottom, 3)
            row(ND.saved, index < wave.saves.count ? wave.saves[index] : 0, Say.savedByAgents)
            row(ND.read, index < wave.reads.count ? wave.reads[index] : 0, Say.readFromConversations)
            row(ND.agentRead, wave.agentReads.flatMap { index < $0.count ? $0[index] : nil }, Say.readsByAgents)
        }
        .padding(.horizontal, 9).padding(.vertical, 6)
        .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(ND.pop)
            .shadow(color: .black.opacity(0.28), radius: 9, y: 6))
        .ndDecoration(RoundedRectangle(cornerRadius: 6, style: .continuous).stroke(ND.hair2, lineWidth: 0.5))
    }

    private func row(_ color: Color, _ value: Int?, _ words: String) -> some View {
        HStack(spacing: 6) {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 8, height: 8)
            Text(value.map(NDFormat.integer) ?? "—").font(NDType.numberStrong).foregroundStyle(ND.t1)
            Text(words).font(NDType.body).foregroundStyle(ND.t2)
        }
        .frame(height: 18)
    }

    static func clock(_ date: Date, _ zone: TimeZone) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = zone
        f.dateFormat = "HH:mm"
        return f.string(from: date)
    }
}

/// R1.6 item 9: places the hover readout by measuring it: beside the hovered column, 12 pt right of it (left of it in
/// the chart's right third), its bottom 8 pt above the column's tallest bar. A tall column would lift it into the totals
/// row, so its top stops at the row's foot; beside the column it still never covers it. Coordinates: the chart row's
/// (the gutter, then the plot; y 0 at the plot's top).
struct NDReadoutPlacement: Layout {
    let column: CGFloat
    let barTop: CGFloat
    let flips: Bool
    static let gap: CGFloat = 12
    static let lift: CGFloat = 8
    /// The totals row's foot, above the plot's top (the row's 14 pt padding).
    static let ceiling: CGFloat = -14

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let readout = subviews.first else { return }
        let size = readout.sizeThatFits(.unspecified)
        let origin = Self.origin(column: column, barTop: barTop, flips: flips, size: size)
        readout.place(at: CGPoint(x: bounds.minX + origin.x, y: bounds.minY + origin.y), anchor: .topLeading,
                      proposal: ProposedViewSize(size))
    }

    static func origin(column: CGFloat, barTop: CGFloat, flips: Bool, size: CGSize) -> CGPoint {
        CGPoint(x: flips ? column - gap - size.width : column + gap, y: max(ceiling, barTop - lift - size.height))
    }
}

/// The range switch (1 h, 3 h, 24 h): the system's segmented control at its small size (Etan, 30 Nov: BrainBar uses
/// Apple's native glass controls, not hand-drawn pills). AppKit draws the capsule, the selection, the press, the focus
/// ring and the arrow keys, and VoiceOver reads a radio group named "Range". The segments size to their labels (`.fit`),
/// so the room before "1 h" is the room after "24 h", and the control's width never changes with the selection.
/// A pick sets `store.range` as it lands in the control; the chart keeps the previous range, dimmed, until the picked
/// range's wave is here (`NDStore.chartRange`). Anything else that sets `store.range` moves the selection.
///
/// Its look matches the page tabs' (the same control in the toolbar): in window content AppKit's default is an accent
/// selection flush with a rounded track, a second selection style beside the tabs' neutral one (w382 spike, macOS 27).
/// So: a capsule (`borderShape`, macOS 26), and the tabs role, which draws the neutral selection concentric inside it
/// (macOS 27). Before 27 the selected segment takes the neutral selection colour instead, flush with the capsule.
struct NDRangeControl: View {
    @ObservedObject var store: NDStore

    var body: some View {
        Segments(selected: NDRange.allCases.firstIndex(of: store.range) ?? 0) { index in
            let range = NDRange.allCases[index]
            if store.range != range { store.range = range }
        }
        // SwiftUI hands its own control size to a hosted AppKit control, over the one set in `makeNSView`.
        .controlSize(.small)
        .fixedSize()
    }

    static let labels = NDRange.allCases.map(\.label)
    static let accessibilityLabel = "Range"
    /// Small: 11 pt labels inside the heading's 22 pt row, the size of the switch it replaces.
    static let controlSize = NSControl.ControlSize.small

    /// `NSSegmentedControl.Role.tabs`. The release build's SDK (Xcode 26) has no `role`, so it is set by name where the
    /// running AppKit has it; with a macOS 27 SDK this becomes `if #available(macOS 27, *) { control.role = .tabs }`.
    static let tabsRole = 1

    /// The page tabs' look in window content: see the type's comment.
    @MainActor static func matchThePageTabs(_ control: NSSegmentedControl) {
        if #available(macOS 26.0, *) { control.borderShape = .capsule }
        if control.responds(to: NSSelectorFromString("setRole:")) {
            control.setValue(tabsRole, forKey: "role")
        } else {
            control.selectedSegmentBezelColor = .unemphasizedSelectedContentBackgroundColor
        }
    }

    /// The `NSSegmentedControl` itself; written only when the shown range changes.
    struct Segments: NSViewRepresentable {
        let selected: Int
        let pick: (Int) -> Void

        func makeCoordinator() -> Coordinator { Coordinator(pick: pick) }

        func makeNSView(context: Context) -> NSSegmentedControl {
            let control = NSSegmentedControl(labels: NDRangeControl.labels, trackingMode: .selectOne,
                                             target: context.coordinator, action: #selector(Coordinator.picked(_:)))
            control.segmentStyle = .automatic
            control.segmentDistribution = .fit
            control.controlSize = NDRangeControl.controlSize
            control.font = .systemFont(ofSize: NSFont.systemFontSize(for: NDRangeControl.controlSize))
            control.setAccessibilityLabel(NDRangeControl.accessibilityLabel)
            control.setContentHuggingPriority(.required, for: .horizontal)
            control.setContentCompressionResistancePriority(.required, for: .horizontal)
            NDRangeControl.matchThePageTabs(control)
            control.selectedSegment = selected
            return control
        }

        func updateNSView(_ control: NSSegmentedControl, context: Context) {
            context.coordinator.pick = pick
            if control.selectedSegment != selected { control.selectedSegment = selected }
        }

        final class Coordinator: NSObject {
            var pick: (Int) -> Void
            init(pick: @escaping (Int) -> Void) { self.pick = pick }
            @MainActor @objc func picked(_ control: NSSegmentedControl) {
                guard control.selectedSegment >= 0 else { return }
                pick(control.selectedSegment)
            }
        }
    }
}

// MARK: - Buttons (§ 3.3)

/// The filled button (Reconnect only, R1.1 change 23) or a bordered one: 24 pt (22 small), 6 pt corners; hover and press
/// tints, never a scale (change 22).
struct NDButton: View {
    let label: String
    var filled = false
    var small = false
    /// R1.3 change 16: the action under a station (20 pt high, 10 pt sides, 13 pt).
    var compact = false
    /// The spoken name when the visible one leans on what stands beside it ("Reconnect" under Google Drive).
    var accessibility: String?
    /// R1.8 item 3: in the dropdown the menu's own row highlight is the keyboard's position, so the button takes no focus
    /// (it opened with a focus halo drawn on it).
    var takesFocus = true
    let action: () -> Void

    var body: some View {
        // R1.8 item 4: one keyboard stop per button: the button itself is not a stop, the focusable wrapper is (it draws
        // the system ring). Before, Full Keyboard Access made both stops, and one of them showed nothing.
        let button = Button(action: action) { Text(label) }
            .buttonStyle(NDButtonStyle(filled: filled, small: small, compact: compact))
            .focusable(false)
        if takesFocus {
            button.ndKeyboardFocus(action: action).accessibilityLabel(Text(accessibility ?? label))
        } else {
            button.focusEffectDisabled().accessibilityLabel(Text(accessibility ?? label))
        }
    }
}

struct NDButtonStyle: ButtonStyle {
    var filled = false
    var small = false
    var compact = false
    /// w303: 2 lets the label wrap onto a second line, centred, the button taking the width it is given. Only a panel
    /// too narrow for its one-line label asks for it (the Nightly check-up's panel, 160 pt beside its station).
    var lines = 1

    func makeBody(configuration: Configuration) -> some View {
        NDButtonBody(configuration: configuration, filled: filled, small: small, compact: compact, lines: lines)
    }

    /// R1.13.1 hygiene: the padded button label has a rectangular hit area, including its corners.
    /// Neither this nor decoration hit-testing explains the missed centre clicks; their cause remains unknown.
    struct HitShape: Shape {
        func path(in rect: CGRect) -> Path { Path(rect) }
    }

    private struct NDButtonBody: View {
        let configuration: Configuration
        let filled: Bool
        let small: Bool
        var compact = false
        var lines = 1
        @State private var hovering = false
        /// D8.2: while the button leaves for the waiting line it keeps its pressed look: no rest frame after the press.
        @Environment(\.ndHeldPressed) private var held

        var body: some View {
            let pressed = configuration.isPressed || held
            let fill: Color = filled ? (pressed ? ND.accentPressed : hovering ? ND.accentHover : ND.accent)
                : (pressed ? ND.buttonPressed : hovering ? ND.buttonHover : ND.button)
            let height: CGFloat = compact ? 20 : small ? 22 : 24
            configuration.label
                .font(NDType.bodyMedium)
                .foregroundStyle(filled ? Color.white : ND.t1)
                .lineLimit(lines)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: lines > 1)
                .padding(.horizontal, small || compact ? 10 : 12)
                .padding(.vertical, lines > 1 ? 3 : 0)
                .frame(maxWidth: lines > 1 ? .infinity : nil)
                .frame(minHeight: height, maxHeight: lines > 1 ? nil : height)
                .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(fill))
                // R1.1 change 22: hover adds a 0.5 pt inner highlight (filled) or a 0.5 pt t3 inner stroke (bordered);
                // nothing scales, the size never changes.
                .ndDecoration(RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(filled ? Color.white.opacity(hovering ? 0.25 : 0) : (hovering ? ND.t3 : ND.hair2), lineWidth: 0.5))
                .contentShape(HitShape())
                .onHover { hovering = $0 }
        }
    }
}

// MARK: - Page height (L17, switchable)

/// How the window's height is chosen.
///
/// - `perPageHeights == false` (ACTIVE, orc ruling 27 Nov 2026, 22:18, a two-way door): one fixed height for all three
///   tabs, the tallest page's, clamped to the visible screen (L57); a shorter page sits at the top with room below. A
///   tab switch or a swipe never resizes the window; it changes only when the tallest page's content height changes.
///   Why: with pages that follow the fingers side by side, a per-page height either resizes mid-swipe or after the
///   rest, and the owner saw that after-swap resize as a layout shift (QA r2, 1.6.13).
/// - `perPageHeights == true` (L17 as ratified): each page takes its own height; the resize waits for the tabs to
///   rest (tab-swipe spec 4). Switching back is this one line.
@MainActor enum NDWindowSizing {
    static var perPageHeights = false
}

/// L57: measure the current page and cap its content area at the visible screen minus AppKit chrome.
@MainActor enum NDPageHeight {
    /// Title bar 52, page padding 20 top and 20 bottom (R1.2 change 2), footer 28.
    static let chrome: CGFloat = NDGrid.titleBar + NDGrid.pageTop + 20 + NDGrid.footer

    /// The page's content height at the page width (852 pt), as SwiftUI lays it out.
    static func content(_ store: NDStore, page: NDPage) -> CGFloat {
        let width = NDGrid.windowWidth - 2 * NDGrid.pageSide
        let view: AnyView = switch page {
        case .overview: AnyView(NDOverviewPage(store: store))
        case .backups: AnyView(NDBackupsPage(store: store))
        case .jobs: AnyView(NDJobsPage(store: store))
        }
        let hosting = NSHostingController(rootView: view.frame(width: width).environment(\.ndPalette, .window))
        return ceil(hosting.sizeThatFits(in: CGSize(width: width, height: CGFloat.greatestFiniteMagnitude)).height)
    }

    /// The window's height for `page` under `NDWindowSizing`: the page's own (L17), or the tallest page's (fixed).
    static func fitted(_ store: NDStore, page: NDPage, screen: CGFloat?, titleBarHeight: CGFloat = 0) -> CGFloat {
        guard !NDWindowSizing.perPageHeights else { return window(store, page: page, screen: screen, titleBarHeight: titleBarHeight) }
        return NDPage.allCases.map { window(store, page: $0, screen: screen, titleBarHeight: titleBarHeight) }.max() ?? 0
    }

    /// L57 replaces the fixed 40 pt allowance with the actual AppKit title-bar height.
    static func window(_ store: NDStore, page: NDPage, screen: CGFloat?, titleBarHeight: CGFloat = 0) -> CGFloat {
        let needed = ceil(content(store, page: page) + chrome)
        return fittedHeight(needed: needed, visibleHeight: screen, titleBarHeight: titleBarHeight)
    }

    static func fittedHeight(needed: CGFloat, visibleHeight: CGFloat?, titleBarHeight: CGFloat) -> CGFloat {
        guard let visibleHeight, visibleHeight > 0 else { return needed }
        return min(needed, max(1, visibleHeight - titleBarHeight))
    }

    /// Keep the top-left unless the new size would leave the visible screen; then move only enough to fit.
    static func frame(size: NSSize, keeping current: NSRect, visibleFrame: NSRect?) -> NSRect {
        var target = NSRect(x: current.minX, y: current.maxY - size.height, width: size.width, height: size.height)
        if let visibleFrame {
            target.origin.x = max(visibleFrame.minX, min(target.minX, visibleFrame.maxX - size.width))
            target.origin.y = max(visibleFrame.minY, min(target.minY, visibleFrame.maxY - size.height))
        }
        return target
    }

    /// What decides the page's height: the page and the headline's lines.
    static func key(_ store: NDStore) -> String {
        let r1 = store.r1
        let parts: [String] = [store.page.rawValue, r1.headline, r1.unconfirmedDetail ?? ""] + r1.items.map(\.id)
        return parts.joined(separator: "|")
    }
}

private struct NDPreviewHoverKey: EnvironmentKey { static let defaultValue: Int? = nil }
extension EnvironmentValues {
    /// Render harness only: the Activity chart's hovered column (R1.6 item 9: the readout drawn as the window draws it).
    var ndPreviewHover: Int? {
        get { self[NDPreviewHoverKey.self] }
        set { self[NDPreviewHoverKey.self] = newValue }
    }
}

/// Tests only: each page body the page strip builds (its `onAppear`); after the first layout there must be none.
@MainActor enum NDPageStripProbe {
    static var built: ((NDPage) -> Void)?
}

/// Tests only: each page the window's root takes, and whether it arrived animated (R1.10.1, R1.10.3).
@MainActor enum NDLaidOutPagesProbe {
    static var swap: ((NDPage, Bool) -> Void)?
}
