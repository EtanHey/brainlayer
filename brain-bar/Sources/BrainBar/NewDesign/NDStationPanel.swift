import AppKit
import SwiftUI

/// The panel card's contents (R1.5 change 2): the title row with its mark, the lines, the rows, and the action under a
/// full-width hairline. Opened from the keyboard, the action takes focus (change 4).
struct NDStationPanelBody: View {
    typealias Say = BrainBarMenuPresenter.SurfaceSay
    let model: NDStationPopover.Model
    var waiting = false
    var compactRows = false
    var compactAction = false
    var allowsWideLayout = false
    var perform: (BrainBarMenuPresentation.ActionKind) -> Void = { _ in }
    @Environment(\.ndPanelFocusAction) private var focusAction
    @FocusState private var actionFocused: Bool

    var body: some View {
        ViewThatFits(in: .horizontal) {
            if allowsWideLayout { wideBody }
            stackedBody
        }
        .onAppear { if focusAction, model.action != nil { actionFocused = true } }
    }

    private var heading: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            mark
            Text(model.title).font(NDType.bodyStrong).foregroundStyle(ND.t1).fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Widening also reflows the readouts; a vertical stack has a minimum height even at the widest width.
    /// w303: only Read's panel may still take it. Local copy and Google Drive open upward over the Activity card as
    /// ordinary 320 pt popovers (NDPipelineLayout.copyPanels), so they never need the one-row strip.
    private var wideBody: some View {
        HStack(alignment: .top, spacing: 12) {
            heading.frame(width: 220, alignment: .topLeading)
            if !model.lines.isEmpty {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(Array(Self.paragraphs(model.lines).enumerated()), id: \.offset) { _, line in
                        Text(keepingUnits(line)).font(NDType.panelBody).foregroundStyle(ND.t2)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .topLeading)
            } else {
                Spacer(minLength: 0)
            }
            if !model.rows.isEmpty { readoutRows.frame(width: model.action == nil ? 180 : 140) }
            if let action = model.action {
                ND.hair2.frame(width: 0.5, height: 36)
                actionButton(action).frame(width: max(220, NDPipelineChart.actionWidth(action)))
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 5.5)
        .frame(minWidth: 760, idealWidth: 760, maxWidth: .infinity)
    }

    private var stackedBody: some View {
        VStack(alignment: .leading, spacing: 0) {
            heading.padding(.bottom, 6)
            ForEach(Array(Self.paragraphs(model.lines).enumerated()), id: \.offset) { index, line in
                // R1.7 item 10: body 12 pt in the secondary colour, at most two lines a paragraph.
                // R1.12 (§ B): 2 pt between paragraphs, so the top-lane panels fit the room above their stations.
                Text(keepingUnits(line)).font(NDType.panelBody).foregroundStyle(ND.t2)
                    .fixedSize(horizontal: false, vertical: true).padding(.top, index == 0 ? 0 : 2)
            }
            if !model.macs.isEmpty {
                macBlocks.padding(.top, model.lines.isEmpty ? 0 : 8)
            }
            if !model.rows.isEmpty {
                readoutRows
                .padding(.top, compactRows ? 2 : 8)
            }
            if let action = model.action {
                // R1.12 (§ B): 10 and 8 pt around the hairline, so a fault panel fits the room above its station.
                ND.hair2.frame(height: 0.5).padding(.horizontal, -14).padding(.top, compactAction ? 4 : 10)
                actionButton(action)
                    .padding(.top, compactAction ? 5 : 8)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)  // R1.12 (§ B)
    }

    private var readoutRows: some View {
        VStack(spacing: 0) {
            ForEach(model.rows) { line in
                HStack {
                    readoutLabel(line.label, provider: line.provider)
                    Spacer(minLength: line.value.isEmpty ? 0 : 12)
                    if !line.value.isEmpty {
                        Text(line.value).font(line.quiet ? NDType.panelBody : NDType.panelValue)
                            .foregroundStyle(line.tone == .fault ? ND.redText : line.tone == .warn ? ND.orangeText
                                             : line.quiet ? ND.t2 : ND.t1)
                    }
                }
                .frame(minHeight: Self.rowHeight)
            }
        }
    }

    @ViewBuilder private func readoutLabel(_ label: String, provider: AgentFamily?) -> some View {
        let text = Text(label).font(NDType.panelBody).foregroundStyle(ND.t2).fixedSize(horizontal: false, vertical: true)
        if let provider {
            let icon = NDProvider.icon(provider)
            HStack(spacing: 4) {
                Canvas { context, size in
                    let shape = icon.shape(in: CGRect(origin: .zero, size: size))
                    context.fill(shape, with: .color(ND.t2), style: FillStyle(eoFill: icon.evenOdd))
                }
                .frame(width: 12, height: 12)
                .accessibilityHidden(true)
                text
            }
        } else {
            text
        }
    }

    /// w356: each Mac T3 knows, this Mac first: its name (with "this Mac" after it, quiet), then the four harnesses two to a
    /// row, each with its running count beside it ("Claude 2", "Grok Build 0"); one quiet "not reachable" line when T3 could not
    /// reach it. The two-by-two grid is what makes two busy Macs fit the room under Save queue (about 200 by 180 pt) with no
    /// scroll; a stack of four rows per Mac was 50 pt too tall. VoiceOver reads one sentence per Mac.
    private var macBlocks: some View {
        VStack(alignment: .leading, spacing: Self.macGap) {
            ForEach(model.macs) { mac in
                VStack(alignment: .leading, spacing: 0) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(mac.name).font(NDType.panelValue).foregroundStyle(ND.t1).lineLimit(1).truncationMode(.middle)
                        if mac.isThisMac { Text(Say.thisMac).font(NDType.panelBody).foregroundStyle(ND.t2).fixedSize() }
                    }
                    .frame(minHeight: Self.rowHeight, alignment: .leading)
                    if let counts = mac.counts {
                        ForEach(Array(stride(from: 0, to: counts.count, by: 2)), id: \.self) { start in
                            HStack(spacing: Self.macColumnGap) {
                                ForEach(counts[start..<min(start + 2, counts.count)]) { count in
                                    HStack(spacing: 0) {
                                        readoutLabel(count.label, provider: count.provider).lineLimit(1)
                                        Spacer(minLength: 6)
                                        Text("\(count.running)").font(count.running > 0 ? NDType.panelValue : NDType.panelBody.monospacedDigit())
                                            .foregroundStyle(count.running > 0 ? ND.t1 : ND.t2)
                                    }
                                    .frame(maxWidth: .infinity)
                                }
                            }
                            .frame(minHeight: Self.rowHeight)
                        }
                    } else {
                        Text(Say.notReachable).font(NDType.panelBody).foregroundStyle(ND.t2).frame(minHeight: Self.rowHeight)
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(mac.spoken)
            }
        }
    }

    /// w356: between one Mac and the next, and between a row's two harnesses.
    static let macGap: CGFloat = 8
    static let macColumnGap: CGFloat = 16

    /// w303 review: a label set on two lines, broken at the space that makes the longer line shortest (13 pt Medium), so
    /// "Copy a report for your agent" reads "Copy a report / for your agent" rather than leaving "your agent" alone.
    static func twoLines(_ label: String) -> String {
        let words = label.split(separator: " ").map(String.init)
        guard words.count > 1 else { return label }
        func width(_ s: String) -> CGFloat { NDPipelineLayout.textWidth(s, size: 13, weight: .medium) }
        let best = (1..<words.count).min { a, b in
            max(width(words[..<a].joined(separator: " ")), width(words[a...].joined(separator: " ")))
                < max(width(words[..<b].joined(separator: " ")), width(words[b...].joined(separator: " ")))
        }!
        return words[..<best].joined(separator: " ") + "\n" + words[best...].joined(separator: " ")
    }

    /// R1.7 item 10: a row at 12 pt is 18 pt high.
    static let rowHeight: CGFloat = 18

    /// R1.7 item 10: one paragraph per sentence, so a paragraph runs to at most two lines (the words are the deck's).
    static func paragraphs(_ lines: [String]) -> [String] {
        lines.flatMap { line in
            line.split(separator: ". ", omittingEmptySubsequences: true).enumerated().map { index, part in
                let parts = line.components(separatedBy: ". ").count
                return index < parts - 1 ? String(part) + "." : String(part)
            }
        }
    }

    /// R1.8 item 6: the line that replaces Reconnect while the browser asks: a 12 pt spinner, then the words.
    static var waitingLine: some View {
        HStack(alignment: .center, spacing: 6) {
            ProgressView().progressViewStyle(.circular).controlSize(.mini).frame(width: 12, height: 12)
            Text(Say.waitingForBrowser).font(NDType.body).foregroundStyle(ND.t2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private var mark: some View {
        switch model.mark {
        case .fault: Image(systemName: "exclamationmark.circle.fill").font(.system(size: 13)).foregroundStyle(ND.red)
        case .notice: Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 13)).foregroundStyle(ND.orange)
        // R1.10: the two job stations' glyphs are drawn (no SF Symbol is a broom), the same drawing as on the chart.
        case let .symbol(name) where name == "moon" || name == "broom":
            Canvas { ctx, size in
                NDPipelineChart.jobGlyph(ctx, name == "moon" ? .jobs : .weekly, at: CGPoint(x: size.width / 2, y: size.height / 2),
                                         size: 13, color: ND.t2)
            }
            .frame(width: 14, height: 14)
            .alignmentGuide(.firstTextBaseline) { d in d.height * 0.8 }
        case let .symbol(name): Image(systemName: name).font(.system(size: 13)).foregroundStyle(ND.t2)
        }
    }

    @ViewBuilder private func actionButton(_ action: BrainBarMenuPresentation.Action) -> some View {
        if action.kind == .copyReport {
            // w303: "Copy a report for your agent" is never cut short. Where the panel is too narrow for it on one line
            // (the Nightly check-up's, 160 pt beside its station, boxed in by Memory, Save queue and Weekly clean's words),
            // the button takes the panel's width and its label takes two centred lines, broken between its phrases
            // ("Copy a report / for your agent"); the spoken label stays whole.
            ViewThatFits(in: .horizontal) {
                HStack {
                    Spacer()
                    NDCopyReportButton(label: NDPipelineChart.shortLabel(action), spoken: action.label) { perform(action.kind) }
                        .focused($actionFocused)
                }
                NDCopyReportButton(label: Self.twoLines(NDPipelineChart.shortLabel(action)), spoken: action.label, lines: 2) {
                    perform(action.kind)
                }
                .focused($actionFocused)
            }
        } else {
            // R1.8 item 6: the waiting line takes the whole footer, left-aligned, 13 pt secondary, a small spinner first;
            // one line where it fits (it wrapped into two right-aligned lines in the button's corner).
            NDWaitingSwap(waiting: waiting, alignment: .leading) {
                HStack {
                    Spacer()
                    NDButton(label: NDPipelineChart.shortLabel(action), filled: NDButtonPolicy.filled(action), small: true,
                             accessibility: action.label) { perform(action.kind) }
                        .focused($actionFocused)
                }
            } line: {
                Self.waitingLine
            }
        }
    }
}

private struct NDPreviewCopiedKey: EnvironmentKey { static let defaultValue = false }
extension EnvironmentValues {
    /// Render harness only: draw Copy report in its "Copied" state.
    var ndPreviewCopied: Bool {
        get { self[NDPreviewCopiedKey.self] }
        set { self[NDPreviewCopiedKey.self] = newValue }
    }
}

/// R1.5 change 3: Copy report, which shows a tick and "Copied" for 1.5 s after a click, at the same size, with a 120 ms
/// change of its label and no other motion.
/// R1.13.1: the change is two halves, never a cross-fade: the old face fades out (60 ms), the face swaps with no
/// animation, the new face fades in (60 ms), so no frame shows both labels (the M1 capture caught one that did). Under
/// Reduce Motion the face swaps at once.
struct NDCopyReportButton: View {
    typealias Say = BrainBarMenuPresenter.SurfaceSay
    let label: String
    let spoken: String
    /// w303: 2 where the panel is too narrow for the label on one line.
    var lines = 1
    let action: () -> Void
    @State private var copied = false
    @State private var faceOpacity: Double = 1
    @Environment(\.ndPreviewCopied) private var previewCopied
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    static let copiedFor: Duration = .milliseconds(1500)
    static let half = Animation.easeInOut(duration: 0.06)

    /// The steps of one change of face: fade out, swap, fade in; or the swap alone under Reduce Motion.
    enum Step: Equatable { case fadeOut, swap, fadeIn }
    static func steps(reduceMotion: Bool) -> [Step] { reduceMotion ? [.swap] : [.fadeOut, .swap, .fadeIn] }

    private func show(copied value: Bool) {
        guard !reduceMotion else { copied = value; return }
        withAnimation(Self.half) { faceOpacity = 0 } completion: {
            var swap = Transaction()
            swap.disablesAnimations = true
            withTransaction(swap) { copied = value }
            withAnimation(Self.half) { faceOpacity = 1 }
        }
    }

    /// What the button reads: its label at rest, "Copied" with a tick for 1.5 s after a click.
    static func face(copied: Bool, label: String) -> (text: String, tick: Bool) {
        copied ? (Say.copiedLabel, true) : (label, false)
    }

    var body: some View {
        let face = Self.face(copied: copied || previewCopied, label: label)
        Button {
            action()
            show(copied: true)
            Task { @MainActor in
                try? await Task.sleep(for: Self.copiedFor)
                show(copied: false)
            }
        } label: {
            ZStack {
                // The wider of the two faces reserves the width, so the button keeps its size.
                HStack(spacing: 4) { Image(systemName: "checkmark").font(.system(size: 12, weight: .semibold)); Text(Say.copiedLabel) }
                    .hidden()
                Text(label).hidden()
                HStack(spacing: 4) {
                    if face.tick { Image(systemName: "checkmark").font(.system(size: 12, weight: .semibold)) }
                    Text(face.text)
                }
                .opacity(faceOpacity)
            }
        }
        .buttonStyle(NDButtonStyle(small: true, lines: lines))
        .focusable(false)  // R1.8 item 4: one stop, the wrapper's
        .ndKeyboardFocus { action() }
        .accessibilityLabel(Text(copied ? Say.copiedLabel : spoken))
    }
}
