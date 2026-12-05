import AppKit
import SwiftUI

/// Visible native static text supplies the four labels Canvas cannot put in the accessibility tree.
struct NDPipelineLabels: NSViewRepresentable {
    func makeNSView(context: Context) -> NDPipelineLabelView { NDPipelineLabelView() }
    func updateNSView(_ view: NDPipelineLabelView, context: Context) {}
}

final class NDPipelineLabelView: NSView {
    override var isFlipped: Bool { true }

    init() {
        super.init(frame: NSRect(origin: .zero, size: NDPipelineLayout.size))
        var labels: [NSTextField] = []
        func add(_ words: String, rect: CGRect, caption: Bool) {
            let field = NSTextField(labelWithString: words)
            field.font = caption ? NDPipelineLayout.laneLabelFont : .systemFont(ofSize: 11, weight: .regular)
            field.textColor = NDColor.t2
            field.alignment = .center
            field.frame = rect
            if caption { Self.centre(field, on: CGPoint(x: rect.midX, y: rect.midY)) }
            field.drawsBackground = false
            field.setAccessibilityElement(true)
            field.setAccessibilityRole(.staticText)
            field.setAccessibilityLabel(words)
            addSubview(field)
            labels.append(field)
        }
        for (words, rect) in NDPipelineLayout.laneLabelRects() { add(words, rect: rect, caption: true) }
        for station: NDStation in [.jobs, .weekly] {
            if let words = NDPipelineLayout.purpose(station), let rect = NDPipelineLayout.purposeRect(station) {
                add(words, rect: rect, caption: false)
            }
        }
        setAccessibilityElement(false)
        setAccessibilityChildren(labels)
    }

    /// A caption sits ON its line (the chart draws the card-coloured knock-out under it,
    /// `NDPipelineLayout.laneLabelKnockout`): the field takes its fitted size, so its text has equal padding on each side,
    /// and is placed by its own baseline so the middle of its capitals is on the line.
    static func centre(_ field: NSTextField, on p: CGPoint) {
        field.sizeToFit()
        let size = field.frame.size
        let capMiddle = field.firstBaselineOffsetFromTop - (field.font?.capHeight ?? 0) / 2
        field.frame = CGRect(x: p.x - size.width / 2, y: p.y - capMiddle, width: size.width, height: size.height)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }
}

// MARK: - The chart

/// The pipeline as a loop (R1.3): the agents' group, six stations and the Memory hub, every fault in one language, each
/// fault's action at rest beside its station, and a popover per station on hover or click.
struct NDPipelineChart: View {
    typealias Say = BrainBarMenuPresenter.SurfaceSay
    let state: NDPipelineState
    /// The memory count in the hub ("297,412").
    let memories: String?
    /// Each station's red or amber item, for its action and its popover.
    var items: [NDStation: NDR1.Item] = [:]
    /// Google Drive's reconnect has started: its button gives way to the waiting line.
    var waiting = false
    var perform: (BrainBarMenuPresentation.ActionKind) -> Void = { _ in }
    var interactive = true
    var popover: (NDStation) -> AnyView? = { _ in nil }
    /// Render harness only: one station drawn hovered, its popover drawn where AppKit would open it.
    var previewHover: NDStation?
    var backupProgress: BrainBarBackupProgress?
    @State private var hovered: NDStation?
    @StateObject private var panels = NDPanelPresenter()

    /// Tab order (change 16): each station, then its action, then the next station.
    static let order: [NDStation] = [.agents, .read, .queue, .memory, .jobs, .weekly, .search, .mac, .drive]

    struct Control: Equatable, Identifiable {
        var station: NDStation
        var action: BrainBarMenuPresentation.Action?
        var id: String { action == nil ? station.rawValue : station.rawValue + ".action" }
    }

    /// The controls in the key loop, in order: the stations only. R1.5 (L40): no action is on the chart at rest; each
    /// fault's action is in its station's panel (Return or Space opens it with focus on the action) and in the dropdown.
    static func controls(_ items: [NDStation: NDR1.Item]) -> [Control] {
        order.map { Control(station: $0, action: nil) }
    }

    struct LineHover {
        var title: String
        var line: String
        var rects: [CGRect]
        var edge: Edge
    }

    /// The rail, the return line and the Kept-safe frame, each with its title and line (L38).
    static let lineHovers: [LineHover] = [
        LineHover(title: Say.railTitle, line: Say.railLine, rects: NDPipelineLayout.hoverStrips(.rail), edge: .top),
        LineHover(title: Say.answersTitle, line: Say.answersLine, rects: NDPipelineLayout.hoverStrips(.answers), edge: .bottom),
        LineHover(title: Say.keptSafe, line: Say.keptSafeLine, rects: [NDPipelineLayout.keptSafe], edge: .top),
    ]

    /// R1.5: the Kept-safe frame no longer grows (no actions on the chart).
    var keptGrown: Bool { false }

    static func actionStations(_ items: [NDStation: NDR1.Item]) -> Set<NDStation> {
        Set(items.filter { $0.value.action != nil }.keys)
    }

    /// L32: inside the window an action has one short name, at the station and in its popover.
    static func shortLabel(_ action: BrainBarMenuPresentation.Action) -> String {
        switch action.kind {
        case .reconnectDrive, .connectDrive: Say.reconnectShort
        case .copyReport: action.label  // R1.12 (§ C): "Copy a report for your agent" on every surface, then "Copied"
        default: action.label
        }
    }

    static func actionWidth(_ action: BrainBarMenuPresentation.Action) -> CGFloat {
        let w = NSAttributedString(string: shortLabel(action), attributes: [.font: NSFont.systemFont(ofSize: 13, weight: .medium)]).size().width
        return ceil(w) + 20
    }

    var body: some View {
        let shownHover = previewHover ?? hovered
        ZStack(alignment: .topLeading) {
            Canvas { ctx, _ in
                let drawn = Self.drawingState(state, progress: backupProgress)
                Self.draw(ctx, state: drawn, memories: memories, hovered: shownHover, keptGrown: keptGrown)
            }
                .frame(width: NDPipelineLayout.drawWidth, height: NDPipelineLayout.size.height)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            NDPipelineLabels().frame(width: NDPipelineLayout.size.width, height: NDPipelineLayout.size.height)
                .allowsHitTesting(false)
            // R1.4 changes 5, 8 and 9: the words that left the chart, on the things they name.
            ForEach(Self.lineHovers, id: \.title) { hover in
                ForEach(Array(hover.rects.enumerated()), id: \.offset) { _, rect in
                    NDHoverRegion(title: hover.title, line: hover.line, interactive: interactive, edge: hover.edge)
                        .frame(width: rect.width, height: rect.height)
                        .position(x: rect.midX, y: rect.midY)
                }
            }
            ForEach(Self.controls(items)) { control in station(control.station) }
            // The upload's words are Drive's own status line (drawn above); its bar sits in the station's own space.
            if let backupProgress, Self.showsProgress(state, progress: backupProgress) {
                let frame = Self.progressFrame(state)
                BrainBarBackupProgressView(progress: backupProgress, compact: true, muted: state.status[.drive]?.severity != nil)
                    .frame(width: frame.width, height: frame.height)
                    .offset(x: frame.minX, y: frame.minY)
                    .allowsHitTesting(false)
            }
            // One pointer target for the whole column; provider names remain available to VoiceOver.
            ForEach(NDPipelineLayout.agentRows, id: \.0.rawValue) { family, _ in
                let c = Self.drawnIconCentre(family, state: state)
                Color.clear.frame(width: 22, height: 22)
                    .accessibilityElement()
                    .accessibilityLabel(Self.providerLabel(family, state: state))
                    .allowsHitTesting(false)
                    .position(c)
            }
            if let previewHover { preview(previewHover) }
        }
        .frame(width: NDPipelineLayout.size.width, height: NDPipelineLayout.size.height, alignment: .topLeading)
        // The panels are placed from this view's own coordinates: the same space the stations are drawn in.
        .background(alignment: .topLeading) {
            NDChartAnchor(presenter: panels).frame(width: NDPipelineLayout.size.width, height: NDPipelineLayout.size.height)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Say.pipeline)
    }

    static func showsProgress(_ state: NDPipelineState, progress: BrainBarBackupProgress?) -> Bool {
        state.backupWaitingSentence == nil && progress != nil
    }

    /// The bar: 96 × 3, 3 pt under Google Drive's status line box (y 93…96, whole points) and 5.5 pt clear of the
    /// Kept-safe border, so it belongs to its words rather than resting on the border. One place in every state: calm
    /// (the line says what the upload is doing) and faulted (the line keeps the fault's words, the bar turns grey).
    /// Nothing hangs below it, so it never reaches the Memory-to-Search lane.
    static func progressFrame(_ state: NDPipelineState) -> CGRect {
        let p = NDPipelineLayout.point(.drive)
        let lineBottom = NDPipelineLayout.statusTop(.drive) + NDPipelineLayout.statusHeight
        return CGRect(x: p.x - 48, y: lineBottom + 3, width: 96, height: 3)
    }

    /// A calm Drive's status line becomes the upload's line ("Uploading 45%", "Checking copy", "Stalled at 06:26");
    /// a fault keeps its own words.
    static func drawingState(_ state: NDPipelineState, progress: BrainBarBackupProgress?) -> NDPipelineState {
        var drawn = state
        if state.backupWaitingSentence != nil, state.status[.drive]?.severity != .red {
            drawn.status[.drive] = .init(text: "Backup waiting", severity: .orange)
        } else if showsProgress(state, progress: progress), let progress, state.status[.drive]?.severity == nil {
            drawn.status[.drive] = .init(text: progress.stationLine())
        }
        return drawn
    }

    /// Words currently drawn on the chart: Drive's line as drawn (the upload's words or its fault's) and the bar under it.
    var displayedPanelWords: [NDStation: [CGRect]] {
        guard Self.showsProgress(state, progress: backupProgress) else { return [:] }
        let drawn = Self.drawingState(state, progress: backupProgress)
        return [.drive: NDPipelineLayout.labelRects(.drive, drawn) + [Self.progressFrame(state)]]
    }

    /// Measure each candidate at its own width before choosing an edge (L58b).
    func panel(_ s: NDStation, content: AnyView) -> NDPipelineLayout.Panel {
        let drawn = Self.drawingState(state, progress: backupProgress)
        let measure: (CGFloat) -> CGFloat = { NDStationPopover.measure(content, width: $0).height }
        return NDPipelineLayout.measuredPanel(s, state: drawn, displayedWords: displayedPanelWords,
                                              heightAtWidth: measure)
    }

    static func stationTarget(_ s: NDStation, state: NDPipelineState) -> (frame: CGRect, shape: NDStationHitShape) {
        let hit = NDPipelineLayout.hitShape(s, state)
        let frame = hit.label.map { hit.circle.union($0) } ?? hit.circle
        return (frame, NDStationHitShape(circle: hit.circle.offsetBy(dx: -frame.minX, dy: -frame.minY),
                                        label: hit.label?.offsetBy(dx: -frame.minX, dy: -frame.minY), rectangular: s == .agents))
    }

    static func stationSpokenLabel(_ station: NDStation, state: NDPipelineState) -> String {
        let name = NDPipelineLayout.name(station)
        guard station == .drive else { return name }
        let status = state.status[.drive]
        let fault = status?.severity == .red ? status?.text : nil
        return [name, fault, state.backupWaitingSentence].compactMap { $0 }.joined(separator: ". ")
    }

    @ViewBuilder private func station(_ s: NDStation) -> some View {
        let target = Self.stationTarget(s, state: state)
        let frame = target.frame
        NDStationButton(station: s, interactive: interactive, hovered: $hovered, presenter: panels,
                        shape: target.shape,
                        spoken: Self.stationSpokenLabel(s, state: state),
                        content: { popover(s) }, layout: { content in panel(s, content: content) })
            .frame(width: frame.width, height: frame.height)
            .position(x: frame.midX, y: frame.midY)
    }

    /// The render harness's hover: the same panel chrome the window shows, at the frame the layout gives it.
    @ViewBuilder private func preview(_ s: NDStation) -> some View {
        if let content = popover(s) {
            let layout = panel(s, content: content)
            NDPanelChrome(layout: layout, content: content)
                .frame(width: layout.outer.width, height: layout.outer.height)
                .offset(x: layout.outer.minX, y: layout.outer.minY)
        }
    }

    // MARK: drawing

    static func stroke(for pipe: NDPipe, in state: NDPipelineState) -> NDPipeStroke {
        state.look(pipe) == .dashed ? .unconfirmed : .flowing
    }

    static func text(_ s: String, size: CGFloat, color: Color, weight: Font.Weight = .regular, mono: Bool = false) -> Text {
        let font = mono ? Font.system(size: size, weight: weight).monospacedDigit() : Font.system(size: size, weight: weight)
        return Text(s).font(font).foregroundColor(color)
    }

    enum Anchor { case start, middle, end }

    /// Text placed by its baseline, as the comp's SVG places it.
    static func put(_ ctx: GraphicsContext, _ t: Text, x: CGFloat, baseline: CGFloat, size: CGFloat, anchor: Anchor) {
        let y = baseline - size * 0.36
        let unit: UnitPoint = switch anchor {
        case .start: .leading
        case .middle: .center
        case .end: .trailing
        }
        ctx.draw(t, at: CGPoint(x: x, y: y), anchor: unit)
    }

    /// R1.10 (comp 58): the nightly check-up is a crescent moon with a small check at its top right; the weekly clean a
    /// broom (SF Symbols has none, so it is drawn): a handle to the lower left and a fanned head with three bristles.
    static func jobGlyph(_ ctx: GraphicsContext, _ station: NDStation, at p: CGPoint, size: CGFloat, color: Color) {
        let u = size / 14
        if station == .jobs {
            symbol(ctx, "moon", at: CGPoint(x: p.x - 1.5 * u, y: p.y + 1.2 * u), size: 11.5 * u, color: color)
            symbol(ctx, "checkmark", at: CGPoint(x: p.x + 4.4 * u, y: p.y - 4.6 * u), size: 7.5 * u, color: color)
            return
        }
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: p.x + (x - 7) * u, y: p.y + (y - 7) * u) }
        var handle = Path()
        handle.move(to: pt(12.5, 1.5)); handle.addLine(to: pt(7.6, 6.4))
        var head = Path()
        head.move(to: pt(6.2, 5.0)); head.addLine(to: pt(9.0, 7.8)); head.addLine(to: pt(5.6, 12.4))
        head.addLine(to: pt(1.6, 8.4)); head.closeSubpath()
        var bristles = Path()
        bristles.move(to: pt(3.2, 10.0)); bristles.addLine(to: pt(1.8, 12.2))
        bristles.move(to: pt(4.6, 11.4)); bristles.addLine(to: pt(3.6, 13.2))
        let style = StrokeStyle(lineWidth: 1.3 * u, lineCap: .round, lineJoin: .round)
        ctx.stroke(handle, with: .color(color), style: style)
        ctx.stroke(head, with: .color(color), style: style)
        ctx.stroke(bristles, with: .color(color), style: style)
    }

    static func symbol(_ ctx: GraphicsContext, _ name: String, at p: CGPoint, size: CGFloat, color: Color) {
        var resolved = ctx.resolve(Image(systemName: name))
        resolved.shading = .color(color)
        ctx.draw(resolved, in: CGRect(x: p.x - size / 2, y: p.y - size / 2, width: size, height: size))
    }

    /// A 5 pt open chevron, its tip 1.5 pt before the line's end, along the last segment.
    static func arrowhead(_ ctx: GraphicsContext, end: CGPoint, before: CGPoint, shading: GraphicsContext.Shading) {
        let l = NDPolyline.seg(before, end)
        guard l > 0 else { return }
        let dx = (end.x - before.x) / l, dy = (end.y - before.y) / l
        let tip = CGPoint(x: end.x - dx * 1.5, y: end.y - dy * 1.5)
        let back = CGPoint(x: tip.x - dx * 5, y: tip.y - dy * 5)
        var head = Path()
        head.move(to: CGPoint(x: back.x - dy * 4, y: back.y + dx * 4))
        head.addLine(to: tip)
        head.addLine(to: CGPoint(x: back.x + dy * 4, y: back.y - dx * 4))
        ctx.stroke(head, with: shading, style: StrokeStyle(lineWidth: 1.6, lineCap: .round, lineJoin: .round))
    }

    /// Words set in a line on a plane mask.
    static func inLine(_ ctx: GraphicsContext, _ words: String, at p: CGPoint, color: Color) {
        let width = ceil(NSAttributedString(string: words, attributes: [.font: NSFont.systemFont(ofSize: 11)]).size().width) + 12
        ctx.fill(Path(CGRect(x: p.x - width / 2, y: p.y - 8, width: width, height: 16)), with: .color(ND.card))
        ctx.draw(text(words, size: 11, color: color), at: p, anchor: .center)
    }

    /// A caption set in a frame's top border, on a mask.
    static func caption(_ ctx: GraphicsContext, _ words: String, frame: CGRect, inset: CGFloat) {
        let w = ceil(NSAttributedString(string: words, attributes: [.font: NSFont.systemFont(ofSize: 11, weight: .medium)]).size().width)
        ctx.fill(Path(CGRect(x: frame.minX + inset - 6, y: frame.minY - 8, width: w + 12, height: 16)), with: .color(ND.card))
        put(ctx, text(words, size: 11, color: ND.t3, weight: .medium), x: frame.minX + inset, baseline: frame.minY + 4, size: 11, anchor: .start)
    }

    static func draw(_ ctx: GraphicsContext, state: NDPipelineState, memories: String?, hovered: NDStation? = nil, keptGrown: Bool = false) {
        drawPipes(ctx, state: state, keptGrown: keptGrown)
        drawAgents(ctx, state: state, hovered: hovered)
        drawHub(ctx, state: state, memories: memories, hovered: hovered)
        drawStations(ctx, state: state, hovered: hovered)
        if state.allUnconfirmed {
            let words = state.lastKnownAt.map(Say.valuesLastKnownAt) ?? Say.everyPipeNotConfirmed
            // CodeRabbit: the last-known caption masks the rail just like the other on-line captions; like them, it sits
            // centred on the rail, which runs into its knock-out and stops.
            let rect = NDPipelineLayout.unconfirmedCaptionRect(words)
            ctx.fill(Path(NDPipelineLayout.laneLabelKnockout(rect)), with: .color(ND.card))
            ctx.draw(text(words, size: 11, color: ND.t2, weight: .medium), at: CGPoint(x: rect.maxX, y: rect.midY), anchor: .trailing)
        }
    }

    /// R1.4 changes 16 and 17: every pipe whole, from line end to line end; the pipe after a faulty stage at 28 %; no
    /// stub, no gap, no switch; the arrow tip on the line's end point.
    static func drawPipes(_ ctx: GraphicsContext, state: NDPipelineState, keptGrown: Bool = false) {
        typealias L = NDPipelineLayout
        let dash: [CGFloat] = state.allUnconfirmed ? [2, 2] : []
        ctx.stroke(Path(roundedRect: L.keptFrame(grown: keptGrown), cornerRadius: 12, style: .continuous), with: .color(ND.hair2),
                   style: StrokeStyle(lineWidth: 1, dash: dash))
        for c in L.connections {
            let s: NDPipeStroke = switch state.look(c.pipe) {
            case .dashed: .unconfirmed
            case .faint: .downstream
            case .flowing: .flowing
            }
            ctx.stroke(c.line.path(radius: c.corner), with: s.shading, style: s.style)
            let pts = c.line.points
            if pts.count > 1 {
                arrowhead(ctx, end: pts[pts.count - 1], before: pts[pts.count - 2], shading: s.shading)
                if c.bothWays { arrowhead(ctx, end: pts[0], before: pts[1], shading: s.shading) }
            }
        }
        // Each caption's knock-out: the line runs into it and out of it; the native caption is drawn on top, centred.
        for (_, rect) in L.laneLabelRects() {
            ctx.fill(Path(L.laneLabelKnockout(rect)), with: .color(ND.card))
        }
    }

    /// w307: an icon's colour. A fault wins (red or amber); otherwise a harness with running agents takes its own colour,
    /// and an idle or unmeasured one stays in the label colour.
    enum AgentTone: Equatable { case fault(NDSeverity), harness, neutral }

    static func agentTone(_ family: AgentFamily, state: NDPipelineState) -> AgentTone {
        if !state.allUnconfirmed, let sev = state.agentFaults[family] { return .fault(sev) }
        return (state.columnRunning[family] ?? 0) > 0 ? .harness : .neutral
    }

    static func agentIconColor(_ family: AgentFamily, state: NDPipelineState) -> Color {
        switch agentTone(family, state: state) {
        case let .fault(sev): sev == .red ? ND.red : ND.orange
        case .harness: ND.harness(family)
        case .neutral: ND.t2
        }
    }

    /// The owner's call (29 Nov): a running Antigravity wears its real logo, not a flat tint. The logo
    /// (T3 Code harnesses/antigravity.svg) is blurred Google-colour lobes inside the arch: blue across the lower half,
    /// green down the left leg, red down the right, yellow-orange at the peak. Drawn here as a blue base under three
    /// soft radial lobes at those places (24-unit viewBox coordinates), clipped to the arch. Idle, unmeasured and
    /// faulted states keep their single colour.
    static func drawAntigravityColours(_ ctx: GraphicsContext, shape: Path, in rect: CGRect) {
        let unit = rect.width / 24
        func at(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * unit, y: rect.minY + y * unit) }
        func hex(_ v: UInt32) -> Color {
            Color(.sRGB, red: Double((v >> 16) & 255) / 255, green: Double((v >> 8) & 255) / 255, blue: Double(v & 255) / 255)
        }
        var c = ctx
        c.clip(to: shape)
        c.fill(Path(rect), with: .linearGradient(Gradient(colors: [hex(0x5A9BFF), hex(0x3186FF)]),
                                                  startPoint: at(12, 8), endPoint: at(12, 23)))
        for (colour, x, y, r) in [(hex(0x00B95C), 3.5, 11.0, 8.5), (hex(0xFC413D), 20.5, 9.0, 8.5), (hex(0xFBBC04), 11.0, 1.5, 7.5)] {
            c.fill(Path(rect), with: .radialGradient(Gradient(colors: [colour, colour.opacity(0)]),
                                                      center: at(x, y), startRadius: 0, endRadius: r * unit))
        }
    }

    /// w307: the count drawn beside an icon: only for a measured harness with running agents.
    static func agentCount(_ family: AgentFamily, state: NDPipelineState) -> Int? {
        guard let n = state.columnRunning[family], n > 0 else { return nil }
        return n
    }

    /// w417: where a provider's icon is drawn: centred with its count as one group when it has one (ring and badge with
    /// it), on the column's centre line when it has none. The drawing and the VoiceOver frame both read this.
    static func drawnIconCentre(_ family: AgentFamily, state: NDPipelineState) -> CGPoint {
        let faulted = !state.allUnconfirmed && state.agentFaults[family] != nil
        return NDPipelineLayout.iconCentre(family, count: agentCount(family, state: state), faulted: faulted)
    }

    /// w307: what VoiceOver reads for a provider ("Claude, 7 agents running").
    static func providerLabel(_ family: AgentFamily, state: NDPipelineState) -> String {
        Say.agentsRunning(NDProvider.name(family), state.columnRunning[family])
    }

    /// The figures beside an icon, on their plate, their ink in `rect` (baseline on its bottom edge).
    static func drawCount(_ ctx: GraphicsContext, _ count: Int, family: AgentFamily, faulted: Bool) {
        typealias L = NDPipelineLayout
        let rect = L.countRect(family, count: count, faulted: faulted)
        if let plate = L.countPlate(family, count: count, faulted: faulted) { ctx.fill(Path(plate), with: .color(ND.card)) }
        let resolved = ctx.resolve(text(L.countText(count), size: L.countFontSize, color: ND.harness(family), weight: .semibold, mono: true))
        let size = resolved.measure(in: CGSize(width: 200, height: 40))
        let baseline = resolved.firstBaseline(in: size)
        ctx.draw(resolved, in: CGRect(x: rect.minX, y: rect.maxY - baseline, width: size.width, height: size.height))
    }

    /// The agents (R1.4 changes 1 to 3): four provider icons in one column, in the label colour; a provider a check names
    /// takes the fault treatment at icon scale (red icon, 1.5 pt ring at r 12, the badge on its top-right). w307: a harness
    /// with running agents is drawn in its colour with its count beside it; w417: the icon and count centre as one group.
    static func drawAgents(_ ctx: GraphicsContext, state: NDPipelineState, hovered: NDStation?) {
        typealias L = NDPipelineLayout
        let unconf = state.allUnconfirmed
        let group = Path(roundedRect: L.agentsFrame, cornerRadius: 12, style: .continuous)
        ctx.fill(group, with: .color(ND.card))
        ctx.stroke(group, with: .color(ND.hair2), style: StrokeStyle(lineWidth: 1, dash: unconf ? [2, 2] : []))
        if hovered == .agents {
            ctx.stroke(Path(roundedRect: L.agentsFrame.insetBy(dx: -3.5, dy: -3.5), cornerRadius: 15, style: .continuous),
                       with: .color(ND.t2), lineWidth: 1)
        }
        for (family, _) in L.agentRows {
            let c = drawnIconCentre(family, state: state)
            let sev = unconf ? nil : state.agentFaults[family]
            let color = agentIconColor(family, state: state)
            let icon = NDProvider.icon(family)
            let rect = CGRect(x: c.x - L.iconSize / 2, y: c.y - L.iconSize / 2, width: L.iconSize, height: L.iconSize)
            let shape = icon.shape(in: rect)
            if family == .gemini, agentTone(family, state: state) == .harness {
                drawAntigravityColours(ctx, shape: shape, in: rect)
            } else {
                ctx.fill(shape, with: .color(color), style: FillStyle(eoFill: icon.evenOdd))
            }
            if let count = agentCount(family, state: state) { drawCount(ctx, count, family: family, faulted: sev != nil) }
            if let sev {
                let ring = sev == .red ? ND.red : ND.orange
                ctx.stroke(Path(ellipseIn: CGRect(x: c.x - 12, y: c.y - 12, width: 24, height: 24)), with: .color(ring), lineWidth: 1.5)
                let b = CGPoint(x: c.x + 8.5, y: c.y - 8.5)
                ctx.fill(Path(ellipseIn: CGRect(x: b.x - 7.2, y: b.y - 7.2, width: 14.4, height: 14.4)), with: .color(ND.card))
                symbol(ctx, sev == .red ? "exclamationmark.circle.fill" : "exclamationmark.triangle.fill", at: b, size: 12, color: ring)
            }
        }
    }

    /// Memory: an outline with its count.
    static func drawHub(_ ctx: GraphicsContext, state: NDPipelineState, memories: String?, hovered: NDStation?) {
        let hub = NDPipelineLayout.hub
        let path = Path(roundedRect: hub, cornerRadius: 12, style: .continuous)
        ctx.fill(path, with: .color(ND.card))
        ctx.stroke(path, with: .color(ND.hair2), style: StrokeStyle(lineWidth: 1, dash: state.allUnconfirmed ? [2, 2] : []))
        if hovered == .memory {
            ctx.stroke(Path(roundedRect: hub.insetBy(dx: -3.5, dy: -3.5), cornerRadius: 15, style: .continuous), with: .color(ND.t2), lineWidth: 1)
        }
        symbol(ctx, "brain", at: CGPoint(x: hub.midX, y: hub.minY + 16), size: 16, color: ND.t2)
        put(ctx, text(Say.stageMemory, size: 13, color: ND.t1, weight: .semibold), x: hub.midX, baseline: hub.minY + 39, size: 13, anchor: .middle)
        // R2A item 8: the count carries its unit ("297,412 memories"), on two lines when one would crowd the box.
        let count = memories ?? NDModel.Number.unknown.value
        let words = Say.memoriesCount(count)
        let tint = state.allUnconfirmed ? ND.t3 : ND.t2  // R1.12 (E2): the Memory count follows the last-known rule
        if NDPipelineLayout.textWidth(words, size: 11) <= hub.width - 16 {
            put(ctx, text(words, size: 11, color: tint, mono: true), x: hub.midX, baseline: hub.minY + 60, size: 11, anchor: .middle)
        } else {
            put(ctx, text(count, size: 11, color: tint, mono: true), x: hub.midX, baseline: hub.minY + 54, size: 11, anchor: .middle)
            put(ctx, text(Say.memoriesWord, size: 11, color: tint), x: hub.midX, baseline: hub.minY + 68, size: 11, anchor: .middle)
        }
    }

    /// R1.4 change 18 (b): a Mac with an arrow down into its screen, drawn on a 16 pt grid at 14 pt, as comp 41 draws it.
    static func macWithArrow(_ ctx: GraphicsContext, at p: CGPoint, color: Color) {
        let k: CGFloat = 14 / 16
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: p.x + (x - 8) * k, y: p.y + (y - 8) * k) }
        let screen = Path(roundedRect: CGRect(origin: pt(2.6, 2.6), size: CGSize(width: 10.8 * k, height: 7.8 * k)), cornerRadius: 1.3 * k)
        var base = Path()
        base.move(to: pt(1, 12.9)); base.addLine(to: pt(15, 12.9))
        var arrow = Path()
        arrow.move(to: pt(8, 4.4)); arrow.addLine(to: pt(8, 8.2))
        arrow.move(to: pt(6.3, 6.6)); arrow.addLine(to: pt(8, 8.3)); arrow.addLine(to: pt(9.7, 6.6))
        let style = StrokeStyle(lineWidth: 1.3, lineCap: .round, lineJoin: .round)
        ctx.stroke(screen, with: .color(color), style: style)
        ctx.stroke(base, with: .color(color), style: style)
        ctx.stroke(arrow, with: .color(color), style: StrokeStyle(lineWidth: 1.15, lineCap: .round, lineJoin: .round))
    }

    /// The badge's centre: on the ring at the station's top-right, at 45° (R1.4 change 16).
    static func badgeCentre(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x + 11, y: p.y - 11) }

    /// What a station draws for its treatment (one predicate; the chart, the rows and the icon all follow it).
    struct Marks: Equatable {
        var ring: Color?
        var ringDashed = false
        var badge: String?
        var nameRed = false
        var statusTone: NDModel.Tone = .fine
    }

    static func marks(_ t: NDPipelineState.Treatment) -> Marks {
        switch t {
        // R2 item 10: the name keeps its normal colour and weight; only the short secondary line is red.
        case .fault: Marks(ring: ND.red, badge: "exclamationmark.circle.fill", nameRed: false, statusTone: .fault)
        case .notice: Marks(ring: ND.orange, badge: "exclamationmark.triangle.fill", statusTone: .warn)
        case .notConfirmed: Marks(ring: ND.t3, ringDashed: true)
        case .calm: Marks()
        }
    }

    static func drawStations(_ ctx: GraphicsContext, state: NDPipelineState, hovered: NDStation?) {
        for station in NDStation.allCases where NDPipelineLayout.stations[station] != nil {
            let t = state.treatment(station)
            let m = marks(t)
            drawStationMark(ctx, station, treatment: t, marks: m, hovered: hovered)
            drawStationWords(ctx, station, state: state, marks: m)
        }
    }

    /// A station's circle: its fault ring, the hover ring, the node, its glyph and its badge.
    static func drawStationMark(_ ctx: GraphicsContext, _ station: NDStation, treatment t: NDPipelineState.Treatment, marks m: Marks,
                                hovered: NDStation?) {
        typealias L = NDPipelineLayout
        let p = L.point(station)
        if let ring = m.ring {
            let r = NDPipelineLayout.ringRadius
            let rect = CGRect(x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r)
            ctx.stroke(Path(ellipseIn: rect), with: .color(ring), style: StrokeStyle(lineWidth: m.ringDashed ? 1 : 1.5, dash: m.ringDashed ? [2, 2] : []))
        }
        if hovered == station {
            let rr: CGFloat = t == .fault || t == .notice ? 18.5 : 15.5
            ctx.stroke(Path(ellipseIn: CGRect(x: p.x - rr, y: p.y - rr, width: 2 * rr, height: 2 * rr)), with: .color(ND.t2), lineWidth: 1)
        }
        let node = Path(ellipseIn: CGRect(x: p.x - 13, y: p.y - 13, width: 26, height: 26))
        ctx.fill(node, with: .color(hovered == station ? ND.raised : ND.node))
        ctx.stroke(node, with: .color(ND.hair2), lineWidth: 1)
        drawStationGlyph(ctx, station, at: p, color: m.nameRed ? ND.red : ND.t2)
        if let badge = m.badge {
            let b = badgeCentre(p)
            ctx.fill(Path(ellipseIn: CGRect(x: b.x - 7.6, y: b.y - 7.6, width: 15.2, height: 15.2)), with: .color(ND.card))
            symbol(ctx, badge, at: b, size: 12, color: m.ring ?? ND.red)
        }
    }

    /// The glyph inside a station's node.
    static func drawStationGlyph(_ ctx: GraphicsContext, _ station: NDStation, at p: CGPoint, color: Color) {
        switch station {
        case .mac: macWithArrow(ctx, at: p, color: color)
        case .jobs, .weekly: jobGlyph(ctx, station, at: p, size: 14, color: color)
        default: symbol(ctx, NDPipelineLayout.symbols[station] ?? "circle", at: p, size: 14, color: color)
        }
    }

    /// A station's name and its status line.
    static func drawStationWords(_ ctx: GraphicsContext, _ station: NDStation, state: NDPipelineState, marks m: Marks) {
        typealias L = NDPipelineLayout
        let p = L.point(station)
        put(ctx, text(L.name(station), size: 13, color: m.nameRed ? ND.redText : ND.t1, weight: m.nameRed ? .semibold : .regular),
            x: p.x, baseline: p.y + 29, size: 13, anchor: .middle)
        if let status = state.status[station] {
            // A status can carry its own severity on a calm station: Read's "Grok Build not read" (R1.4 change 3).
            let tone = statusTone(status, state: state, marks: m)
            put(ctx, text(status.text, size: 11, color: statusColor(tone, state: state), weight: tone == .fine ? .regular : .semibold, mono: true),
                x: p.x, baseline: L.statusTop(station) + 10, size: 11, anchor: .middle)
        }
    }

    /// A status line's tone: the station's own treatment, or the status's own severity on a calm station.
    static func statusTone(_ status: NDPipelineState.Status, state: NDPipelineState, marks m: Marks) -> NDModel.Tone {
        guard m.statusTone == .fine else { return m.statusTone }
        if state.allUnconfirmed { return .fine }
        switch status.severity {
        case .red: return .fault
        case .orange: return .warn
        default: return .fine
        }
    }

    /// R1.12 (E2): not confirmed, the stations keep their last-known values in `t3`, as clock times.
    static func statusColor(_ tone: NDModel.Tone, state: NDPipelineState) -> Color {
        if state.allUnconfirmed { return ND.t3 }
        switch tone {
        case .fault: return ND.redText
        case .warn: return ND.orangeText
        default: return ND.t2
        }
    }
}

// MARK: - A station's hit area

/// The ring and the name, as one shape: what a pointer lands on, exactly where the station is drawn.
struct NDStationHitShape: Shape {
    let circle: CGRect
    let label: CGRect?
    /// A station's ring is a circle; the agents' group and the Memory box are rounded rectangles.
    var round: Bool?
    var rectangular = false
    func path(in rect: CGRect) -> Path {
        if rectangular { return Path(circle) }
        var p = Path()
        if round ?? (label != nil) { p.addEllipse(in: circle) } else { p.addRoundedRect(in: circle, cornerSize: CGSize(width: 12, height: 12)) }
        if let label { p.addRect(label) }
        return p
    }
}

/// Pointer over the ring or the name: one 1 pt `t2` ring (drawn by the chart), and after a short pause the station's
/// panel; moving into the panel keeps it open. A click pins it; Esc or a click elsewhere closes it (change 17). Keyboard
/// focus is the system's ring, and Space or Return pins the panel as a click does.
struct NDStationButton: View {
    let station: NDStation
    var interactive = true
    @Binding var hovered: NDStation?
    @ObservedObject var presenter: NDPanelPresenter
    let shape: NDStationHitShape
    /// The spoken name, when it is not the station's (a failing provider's icon names the provider).
    var spoken: String?
    var content: () -> AnyView?
    var layout: (AnyView) -> NDPipelineLayout.Panel
    @State private var overStation = false
    @FocusState private var focused: Bool

    var body: some View {
        // R1.8 item 4: one keyboard stop per station. It was a Button inside a focusable wrapper: with Full Keyboard
        // Access the inner button was a second stop that drew no ring (every other Tab looked like nothing happened).
        Color.clear
            .contentShape(shape)
            .onTapGesture { open(pinned: true, focusAction: false) }
        // R1.5 change 4: Tab reaches every station; a 3 pt ring in the system focus colour shows where focus is.
        .focusable(interactions: .activate)
        .focused($focused)
        .focusEffectDisabled()
        .ndDecoration(Group {
            if focused {
                NDStationHitShape(circle: shape.circle.insetBy(dx: -4.5, dy: -4.5), label: nil, round: shape.label != nil)
                    .stroke(Color(nsColor: .keyboardFocusIndicatorColor), lineWidth: 3)
            }
        })
        .onKeyPress(keys: [.return, .space, .escape]) { press in
            Self.handle(press.key, station: station, presenter: presenter) { open(pinned: true, focusAction: true) } ? .handled : .ignored
        }
        .onContinuousHover(coordinateSpace: .local) { phase in
            guard interactive else { return }
            switch phase {
            case .active: if !overStation { overStation = true; changed() }
            case .ended: if overStation { overStation = false; changed() }
            }
        }
        .accessibilityLabel(spoken ?? NDPipelineLayout.name(station))
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { open(pinned: true, focusAction: false) }
    }

    /// R1.5 change 4, the station's own key handling: Return or Space opens the panel with focus on its action; Escape
    /// closes it and leaves focus on the station.
    @discardableResult
    static func handle(_ key: KeyEquivalent, station: NDStation, presenter: NDPanelPresenter, open: () -> Void) -> Bool {
        switch key {
        case .return, .space:
            open()
            return true
        case .escape:
            guard presenter.shown == station else { return false }
            presenter.escape()
            return true
        default:
            return false
        }
    }

    private func changed() {
        hovered = overStation ? station : (hovered == station ? nil : hovered)
        presenter.pointer(station, over: overStation) { pinned in open(pinned: pinned, focusAction: false) }
    }

    private func open(pinned: Bool, focusAction: Bool) {
        guard interactive || focusAction, let view = content() else { return }
        presenter.show(station, layout: layout(view), content: view, pinned: pinned, focusAction: focusAction)
    }
}

/// Places the chart's hover panels: one at a time, a borderless child window of the chart's own, positioned from the
/// chart's coordinates so the arrow lands on the station's circle (the lead's 1.4 rule). NSPopover centres its body on
/// the arrow; this panel lets the body slide along its edge while the arrow stays on the station.
@MainActor final class NDPanelPresenter: ObservableObject {
    weak var anchorView: NSView?
    private var panel: NSPanel?
    @Published private(set) var shown: NDStation?
    /// R1.5 change 4: where keyboard focus belongs: the open panel's action, or back on the station after Escape.
    enum FocusTarget: Equatable { case action(NDStation), station(NDStation) }
    @Published private(set) var focusTarget: FocusTarget?
    private var pinned = false
    private var overStation = false
    private var overPanel = false
    private var monitors: [Any] = []
    private var pending: Task<Void, Never>?

    /// The pointer arrived at or left a station: open after 300 ms.
    /// R1.6 item 1 (R2 decision 1): a panel closes the moment the pointer leaves (no delay; a 100 ms fade, called off if the pointer
    /// reaches the panel within it), and never stays up while another station is highlighted.
    static let closeDelay: Double = 0
    static let closeFade: Double = 0.1

    func pointer(_ station: NDStation, over: Bool, open: @escaping (Bool) -> Void) {
        overStation = over
        pending?.cancel()
        if over, let shown, shown != station { hide() }  // another station is highlighted: the old panel goes at once
        if over {
            if panel?.alphaValue ?? 1 < 1 { panel?.animator().alphaValue = 1 }
            pending = Task { @MainActor [weak self] in
                try? await Task.sleep(for: .milliseconds(300))
                guard let self, !Task.isCancelled, self.overStation, self.shown != station else { return }
                open(false)
            }
        } else {
            leave()
        }
    }

    /// The pointer left the station or the panel: fade out at once; if it came back over either, stay.
    private func leave() {
        guard !overStation, !overPanel, !pinned, shown != nil else { return }
        guard let panel else { hide(); return }
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = Self.closeFade
            panel.animator().alphaValue = 0
        }, completionHandler: { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.panel === panel else { return }
                if self.overStation || self.overPanel || self.pinned { panel.animator().alphaValue = 1 } else { self.hide() }
            }
        })
    }

    func show(_ station: NDStation, layout: NDPipelineLayout.Panel, content: AnyView, pinned: Bool, focusAction: Bool = false) {
        hide()
        shown = station
        self.pinned = pinned
        focusTarget = focusAction ? .action(station) : nil
        guard let view = anchorView, let window = view.window else { return }
        // L39: inside the screen's visible frame (the window's own edge may be passed).
        var layout = layout
        if let visible = (window.screen ?? NSScreen.main)?.visibleFrame {
            let limit = view.convert(window.convertFromScreen(visible), from: nil)
            layout = NDPipelineLayout.fitted(layout, within: limit)
        }
        let rect = window.convertToScreen(view.convert(layout.outer, to: nil))
        let p = NDKeyPanel(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = true
        p.isReleasedWhenClosed = false
        p.becomesKeyOnlyIfNeeded = !focusAction
        p.appearance = window.effectiveAppearance
        let root = NDPanelChrome(layout: layout, content: content)
            .environment(\.ndPanelFocusAction, focusAction)
            .onHover { [weak self] inside in
                guard let self else { return }
                self.overPanel = inside
                if inside { self.panel?.animator().alphaValue = 1 } else { self.leave() }
            }
        p.contentView = NSHostingView(rootView: root)
        window.addChildWindow(p, ordered: .above)
        if focusAction { p.makeKey() }
        panel = p
        // Esc closes it; a click outside a pinned panel closes it. (The monitors run on the main thread.)
        monitors.append(NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            let isEscape = event.keyCode == 53
            let handled = MainActor.assumeIsolated { () -> Bool in
                guard isEscape, let self, self.panel != nil else { return false }
                self.escape()
                return true
            }
            return handled ? nil : event
        } as Any)
        monitors.append(NSEvent.addLocalMonitorForEvents(matching: .leftMouseDown) { [weak self] event in
            let number = event.windowNumber
            MainActor.assumeIsolated {
                if let self, let panel = self.panel, number != panel.windowNumber, self.pinned { self.hide() }
            }
            return event
        } as Any)
    }

    /// Escape: the panel closes and keyboard focus goes back to its station (the chart's window becomes key again).
    func escape() {
        let station = shown
        let parent = panel?.parent
        hide()
        if let station { focusTarget = .station(station) }
        parent?.makeKey()
    }

    func hide() {
        pending?.cancel()
        for m in monitors { NSEvent.removeMonitor(m) }
        monitors = []
        if let panel {
            panel.parent?.removeChildWindow(panel)
            panel.orderOut(nil)
        }
        panel = nil
        shown = nil
        focusTarget = nil
        pinned = false
        overPanel = false
    }
}

/// A borderless panel that can take keyboard focus when it is opened from the keyboard (R1.5 change 4).
final class NDKeyPanel: NSPanel {
    override var canBecomeKey: Bool { true }
}

private struct NDPanelFocusActionKey: EnvironmentKey { static let defaultValue = false }
extension EnvironmentValues {
    /// The panel was opened from the keyboard: its action takes focus.
    var ndPanelFocusAction: Bool {
        get { self[NDPanelFocusActionKey.self] }
        set { self[NDPanelFocusActionKey.self] = newValue }
    }
}

/// The chart's own NSView, in the drawing's coordinates (top-left origin), for placing panels.
struct NDChartAnchor: NSViewRepresentable {
    let presenter: NDPanelPresenter
    final class Flipped: NSView { override var isFlipped: Bool { true } }
    func makeNSView(context: Context) -> NSView {
        let view = Flipped()
        presenter.anchorView = view
        return view
    }
    func updateNSView(_ nsView: NSView, context: Context) { presenter.anchorView = nsView }
}

/// A hover panel's body and its arrow, the arrow at the layout's tip.
struct NDPanelChrome: View {
    let layout: NDPipelineLayout.Panel
    let content: AnyView

    var body: some View {
        let o = layout.outer
        let body = layout.body.offsetBy(dx: -o.minX, dy: -o.minY)
        let tip = CGPoint(x: layout.tip.x - o.minX, y: layout.tip.y - o.minY)
        ZStack(alignment: .topLeading) {
            NDPanelShape(body: body, tip: tip, edge: layout.edge)
                .fill(ND.pop)
            NDPanelShape(body: body, tip: tip, edge: layout.edge)
                .stroke(ND.hair2, lineWidth: 0.5)
            // R2 item 2: exactly its content; it scrolls only when the screen made it shorter (L39).
            Group {
                if layout.scrolls {
                    ScrollView(.vertical) { content }.scrollIndicators(.automatic)
                } else {
                    content
                }
            }
            .frame(width: body.width, height: body.height, alignment: .topLeading)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .circular))
            .offset(x: body.minX, y: body.minY)
        }
        .frame(width: o.width, height: o.height, alignment: .topLeading)
    }
}

struct NDPanelShape: Shape {
    let body: CGRect
    let tip: CGPoint
    let edge: Edge

    func path(in rect: CGRect) -> Path {
        var p = Path()
        let r = min(8, body.width / 2, body.height / 2)
        let w = NDPipelineLayout.arrowHalfWidth
        p.move(to: CGPoint(x: body.minX + r, y: body.minY))
        if edge == .bottom {
            p.addLine(to: CGPoint(x: tip.x - w, y: body.minY))
            p.addLine(to: tip)
            p.addLine(to: CGPoint(x: tip.x + w, y: body.minY))
        }
        p.addLine(to: CGPoint(x: body.maxX - r, y: body.minY))
        p.addArc(tangent1End: CGPoint(x: body.maxX, y: body.minY), tangent2End: CGPoint(x: body.maxX, y: body.minY + r), radius: r)
        if edge == .leading {
            p.addLine(to: CGPoint(x: body.maxX, y: tip.y - w))
            p.addLine(to: tip)
            p.addLine(to: CGPoint(x: body.maxX, y: tip.y + w))
        }
        p.addLine(to: CGPoint(x: body.maxX, y: body.maxY - r))
        p.addArc(tangent1End: CGPoint(x: body.maxX, y: body.maxY), tangent2End: CGPoint(x: body.maxX - r, y: body.maxY), radius: r)
        if edge == .top {
            p.addLine(to: CGPoint(x: tip.x + w, y: body.maxY))
            p.addLine(to: tip)
            p.addLine(to: CGPoint(x: tip.x - w, y: body.maxY))
        }
        p.addLine(to: CGPoint(x: body.minX + r, y: body.maxY))
        p.addArc(tangent1End: CGPoint(x: body.minX, y: body.maxY), tangent2End: CGPoint(x: body.minX, y: body.maxY - r), radius: r)
        if edge == .trailing {
            p.addLine(to: CGPoint(x: body.minX, y: tip.y + w))
            p.addLine(to: tip)
            p.addLine(to: CGPoint(x: body.minX, y: tip.y - w))
        }
        p.addLine(to: CGPoint(x: body.minX, y: body.minY + r))
        p.addArc(tangent1End: CGPoint(x: body.minX, y: body.minY), tangent2End: CGPoint(x: body.minX + r, y: body.minY), radius: r)
        p.closeSubpath()
        return p
    }
}

// MARK: - A line's or a frame's hover (R1.4 changes 5, 8, 9)

/// The words a line or a frame used to carry at rest: its title and one line, in a popover after a short pause.
struct NDHoverRegion: View {
    let title: String
    let line: String
    var interactive = true
    var edge: Edge = .top
    @State private var open = false
    @State private var over = false

    var body: some View {
        Color.clear.contentShape(Rectangle())
            .onHover { inside in
                guard interactive else { return }
                over = inside
                Task { @MainActor in
                    try? await Task.sleep(for: .milliseconds(inside ? 300 : 200))
                    if over != open { open = over }
                }
            }
            .popover(isPresented: $open, arrowEdge: edge) { Self.card(title: title, line: line) }
            .accessibilityElement()
            .accessibilityLabel(title)
            .accessibilityHint(line)
    }

    static func card(title: String, line: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(NDType.bodyStrong).foregroundStyle(ND.t1)
            Text(line).font(NDType.body).foregroundStyle(ND.t2).fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 14).padding(.vertical, 12)
        .frame(width: 250, alignment: .leading)
    }
}

// MARK: - Agents on every Mac (w356)

extension NDPipelineState {
    /// w356: what the agents column shows: with T3 Code as the source, the running agents summed over every Mac T3 could
    /// count, so a busy M1 lights Codex on the M4's chart; otherwise (or with no Mac counted) this Mac's `agentsRunning`.
    var columnRunning: [AgentFamily: Int] {
        guard agentsSource == .t3, let sums = Self.runningSums(macs) else { return agentsRunning }
        return sums
    }

    /// w356: this Mac first, then the others in T3's order.
    static func orderedMacs(_ macs: [MacAgents]) -> [MacAgents] {
        macs.filter(\.isThisMac) + macs.filter { !$0.isThisMac }
    }

    /// w356: running agents per harness summed over the Macs T3 could count; nil when it could count none.
    static func runningSums(_ macs: [MacAgents]) -> [AgentFamily: Int]? {
        let counted = macs.compactMap(\.running)
        guard !counted.isEmpty else { return nil }
        return Dictionary(uniqueKeysWithValues: AgentFamily.allCases.map { family in
            (family, counted.reduce(0) { $0 + max(0, $1[family] ?? 0) })
        })
    }
}

// MARK: - The station popover (§ F explanations; change 17 faults; L33 conditions)

struct NDStationPopover: View {
    typealias Say = BrainBarMenuPresenter.SurfaceSay
    @ObservedObject var store: NDStore
    let station: NDStation

    struct Line: Identifiable, Equatable {
        var id: String { provider?.rawValue ?? label }
        var label: String
        var value: String
        var tone: NDModel.Tone = .fine
        /// #1899 R1 (N1): a value that reports nothing going on ("none running", "not known") reads as body text, so the
        /// running harnesses carry the weight.
        var quiet = false
        var provider: AgentFamily? = nil
    }

    /// What a panel says (R1.5 change 2): its mark, title, lines (the first in `t1` under a fault), rows and action.
    struct Model: Equatable {
        enum Mark: Equatable { case fault, notice, symbol(String) }
        var mark: Mark
        var title: String
        var lines: [String]
        var firstLineStrong: Bool
        var rows: [Line]
        var action: BrainBarMenuPresentation.Action?
        /// w356: the agents panel's Macs, when T3 Code is the source (empty otherwise).
        var macs: [Mac] = []
    }

    /// w356: one Mac in the agents panel: its T3 name, "this Mac" on this one, then the four harnesses with their running
    /// counts, or nil when T3 could not reach it ("not reachable", one quiet line).
    struct Mac: Identifiable, Equatable {
        struct Count: Identifiable, Equatable {
            var id: AgentFamily { provider }
            let provider: AgentFamily
            var label: String
            var running: Int
        }
        var id: String
        var name: String
        var isThisMac: Bool
        var counts: [Count]?
        var spoken: String
    }

    /// w356: the panel's Macs, in the column's harness order; empty unless T3 is the source.
    static func macs(_ station: NDStation, _ p: NDPipelineState) -> [Mac] {
        guard station == .agents, p.agentsSource == .t3 else { return [] }
        return NDPipelineState.orderedMacs(p.macs).map { mac in
            let fallback = mac.isThisMac ? Say.thisMacName : Say.otherMacName
            let name = mac.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? fallback : mac.name
            let counts = mac.running.map { running in
                NDPipelineLayout.agentRows.map { family, _ in
                    Mac.Count(provider: family, label: NDProvider.name(family), running: max(0, running[family] ?? 0))
                }
            }
            return Mac(id: mac.id, name: name, isThisMac: mac.isThisMac, counts: counts,
                       spoken: Say.agentsRunning(mac: name, isThisMac: mac.isThisMac, mac.running))
        }
    }

    var body: some View {
        NDStationPanelBody(model: Self.model(station, item: store.r1.stationItems[station], store.inputs, store.model, store.r1.pipeline),
                           waiting: NDDriveWaiting.shows(store.inputs, for: store.r1.stationItems[station]?.action),
                           compactRows: station == .search,  // w303 review: Drive keeps its 8 pt above the rows while uploading
                           compactAction: station == .search,
                           allowsWideLayout: station == .read) { store.perform($0) }  // w303: not the copies
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    static func model(_ station: NDStation, item: NDR1.Item?, _ i: NDInputs, _ m: NDModel, _ p: NDPipelineState) -> Model {
        let symbol = station == .memory ? "brain" : (NDPipelineLayout.symbols[station] ?? "circle")
        let ownMacs = macs(station, p)
        let ownLines = lines(station, i, p)
        let ownRows = ownMacs.isEmpty ? rows(station, i, m) : []
        guard let item else {
            return Model(mark: .symbol(symbol), title: title(station), lines: ownLines, firstLineStrong: false, rows: ownRows, action: nil,
                         macs: ownMacs)
        }
        let fault = faultLines(station, item: item, i, p)
        // A notice the station says in its own words (backup-late): its title, then what the station is and does.
        // R1.12 (5e): Drive's fault panel is its title, the two rows and Reconnect, so it fits the room above it.
        let showOwn = fault.isEmpty && !(station == .drive && item.id == "drive")
        return Model(mark: item.severity == .red ? .fault : .notice, title: faultTitle(station, item, i),
                     lines: showOwn ? ownLines : fault, firstLineStrong: !showOwn,
                     rows: showOwn || station == .drive ? ownRows : [], action: item.action, macs: showOwn ? ownMacs : [])
    }

    /// R2 item 11: the jobs fault panel's title, short (the station is named above it). R1.10 keeps it short: comp 59's
    /// two-line "Nightly check-up failed 3 nights in a row" makes the panel too tall for the room under Save queue.
    /// R1.12 (§ C): one wording per fault: the panel's title is the item's, the same sentence as its row, its page and its
    /// dropdown block ("Nightly check-up failed 3 nights").
    static func faultTitle(_ station: NDStation, _ item: NDR1.Item, _ i: NDInputs) -> String { item.title }

    static func title(_ station: NDStation) -> String { NDPipelineLayout.name(station) }  // R1.10: each job its own panel

    /// A station's own lines: its explanation (§ F), the providers for the agents, the copies' truth for the Mac (L42),
    /// what the jobs do for Jobs.
    static func lines(_ station: NDStation, _ i: NDInputs, _ p: NDPipelineState) -> [String] {
        let checks = i.capture.verdict?.checks ?? []
        switch station {
        // w307: the four providers are the panel's rows now, each with its running count, under one line.
        // w356: with T3 as the source the Macs say it all (two busy Macs need the whole room under Save queue); without T3,
        // this Mac's own processes and one quiet line about the other Mac.
        case .agents:
            switch p.agentsSource {
            case .t3 where !p.macs.isEmpty: return []
            case .processesOnly: return [Say.agentsPanelThisMacLine, Say.agentsOtherMacNeedsT3]
            default: return [Say.agentsPanelLine]
            }
        // R1.12 (I 12): shorter, the same facts as L45.
        case .mac: return [Say.localCopyPanel(Say.countWord(NDBackupFacts.keepNewest))]
        // R1.12 (E3, I 11): with the local copy late, nothing new was made to upload.
        case .drive where checks.contains(where: { $0.name == "backup_local" && $0.state == .amber }):
            return [Say.nothingNewToUpload]
        // R1.12 (F, I 10): the second sentence only while the search check is green.
        case .search:
            let worked = checks.contains { $0.name == "search" && $0.state == .green }
            return [Say.searchFinds + (worked ? " " + Say.searchLastWorked : "")]
        default: return [explanation(station)]
        }
    }

    /// "Claude, Codex and Antigravity".
    static func list(_ names: [String]) -> String {
        guard names.count > 1, let last = names.last else { return names.first ?? "" }
        return names.dropLast().joined(separator: ", ") + " and " + last
    }

    /// The eight station explanations, as written in CHANGES-R1.3 § F.
    static func explanation(_ station: NDStation) -> String {
        switch station {
        case .agents: Say.explainAgents
        case .read: Say.explainRead
        case .queue: Say.explainQueue
        case .memory: Say.explainMemory
        case .search: Say.explainSearch
        case .mac: Say.explainMac
        case .drive: Say.explainDrive
        case .jobs: Say.explainNightly  // R1.10 (L51)
        case .weekly: Say.explainWeekly
        }
    }

    /// A fault's lines under its title (change 17), each only under its condition (L33); otherwise the item's own detail.
    static func faultLines(_ station: NDStation, item: NDR1.Item?, _ i: NDInputs, _ p: NDPipelineState? = nil) -> [String] {
        guard let item else { return [] }
        let checks = i.capture.verdict?.checks ?? []
        func green(_ name: String) -> Bool { checks.first { $0.name == name }?.state == .green }
        switch (station, item.id) {
        case (.jobs, "nightly"):
            var out: [String] = []
            if let at = NDR1.lastNightly(i) {
                out.append(Say.lastGoodRun(NDR1.weekday(at, i.capture), NDR1.hhmm(at, i.capture)))
            }
            out.append(green("stores") && green("search") ? Say.memoryStillSaves : Say.notCheckedOrTidiedSince)
            return out
        case (.agents, "agent"):
            // L45: "{others} are still read": the providers no check names; left out when there are none.
            let named = Set((p ?? NDPipelineState.make(i)).agentFaults.keys)
            let others = NDPipelineLayout.agentRows.map(\.0).filter { !named.contains($0) }.map(NDProvider.name)
            return others.isEmpty ? [Say.agentNotReadDetail] : [Say.othersStillRead(list(others))]
        case (.drive, "drive"):
            return []  // R1.12 (5e): the title, the two rows (Database, Sessions) and Reconnect
        default:
            return [item.detail].compactMap { $0 }.filter { !$0.isEmpty }
        }
    }

    /// The rows under an explanation (R1.4 changes 13 and 14): Save queue "Waiting: none" when it is measured empty;
    /// Search "Last check: working" when the search check is green, and the word index that has no check yet.
    static func rows(_ station: NDStation, _ i: NDInputs, _ m: NDModel) -> [Line] {
        switch station {
        case .agents:
            // w307: each harness and how many of its agents run now ("none running" at 0), in the column's order.
            return NDPipelineLayout.agentRows.map { family, _ in
                let running = i.agents.agents.first { $0.family == family }?.running
                return Line(label: NDProvider.name(family), value: Say.runningCount(running), quiet: (running ?? 0) == 0, provider: family)
            }
        case .queue:
            return i.savesWaiting == 0 ? [Line(label: Say.waitingRow, value: Say.noneWord)] : []
        case .drive:
            // R2 item 4: the two uploads Drive receives, each its own age (the station shows the database copy's).
            let checks = i.capture.verdict?.checks ?? []
            func age(_ name: String) -> String? {
                checks.first { $0.name == name }?.ageS.flatMap { $0.isFinite && $0 >= 0 ? Say.ago(NDFormat.ageText($0)) : nil }
            }
            // The panel is a short strip above the station with no room for another row: a running upload's start and its
            // last checkpoint are on the Backups page; Drive's line says when it stopped moving ("Stalled at 06:26").
            return [age("backup_offsite").map { Line(label: Say.databaseCopy, value: $0) },
                    age("transcripts").map { Line(label: Say.conversationsCopy, value: $0) }].compactMap { $0 }
        case .mac:
            // R1.5 change 8: Kept (the copies actually found) and Newest.
            var out: [Line] = []
            if let kept = i.localCopiesKept { out.append(Line(label: Say.keptRow, value: "\(kept)")) }
            // R1.10 (L50): the newest copy as a clock time on its day.
            if let at = i.newestLocalCopyAt { out.append(Line(label: Say.newestRow, value: NDR1.dayAt(at, i.capture))) }
            return out
        case .weekly:
            return []  // R1.12 (5h): its rows go; its status shows the last run and the Jobs page the next
        case .jobs:
            // R1.10 (comp 59): the job's own last and next run, from what the Jobs page reads.
            let job: BrainLayerLaunchdJob = station == .jobs ? .maintenanceNightly : .maintenanceWeekly
            let input = i.jobs?.first { $0.job == job }
            let ran: NDRun = station == .jobs ? i.nightlyLastRun : i.weeklyLastRun
            let now = i.capture.now
            var last: Date?
            if case let .ran(at) = ran { last = at } else { last = input?.lastRun }
            let lastValue = last.map { Say.ago(NDFormat.ageText(max(0, now.timeIntervalSince($0)))) } ?? NDModel.Number.unknown.value
            let nextValue = input?.nextRun.map { Say.inAge(NDFormat.ageText(max(60, $0.timeIntervalSince(now)))) } ?? NDModel.Number.unknown.value
            return [Line(label: Say.lastRun, value: lastValue), Line(label: Say.nextRunHead, value: nextValue)]
        case .search:
            // R1.12 (F; Fable 11): the row the station and the dropdown say, "By meaning 99% searchable"; no row for the
            // word index under "All good".
            return i.searchable.map { [Line(label: Say.stageMeaning, value: Say.searchablePercent(Int(($0 * 100).rounded(.down))))] } ?? []
        default:
            return []
        }
    }

    /// The popover's size at its width, as SwiftUI lays it out (the render harness and the overlap test use it).
    @MainActor static func measure(_ view: AnyView, width: CGFloat) -> CGSize {
        let hosting = NSHostingController(rootView: view.frame(width: width))
        return hosting.sizeThatFits(in: CGSize(width: width, height: CGFloat.greatestFiniteMagnitude))
    }
}
