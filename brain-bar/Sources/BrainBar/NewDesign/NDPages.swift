import SwiftUI

private typealias Say = BrainBarMenuPresenter.SurfaceSay

/// The rails' axis (§ 2.4, § 2.5): tick labels centred on their time inside the rail, then the column heads.
struct NDRailAxis: View {
    let ticks: [(label: String, hours: Double)]
    let past: Double
    let ahead: Double
    let leading: CGFloat
    let heads: [(String, CGFloat)]

    var body: some View {
        HStack(spacing: 0) {
            Spacer().frame(width: leading)
            GeometryReader { geo in
                let width = geo.size.width
                ZStack(alignment: .bottomLeading) {
                    ForEach(Array(ticks.enumerated()), id: \.offset) { _, tick in
                        let x = CGFloat((tick.hours + past) / (past + ahead)) * width
                        Text(tick.label).font(NDType.captionNumber).foregroundStyle(ND.t3).fixedSize()
                            .alignmentGuide(.leading) { d in
                                let left = min(max(x - d.width / 2, 0), width - d.width)
                                return -left
                            }
                    }
                    if ticks.contains(where: { tick in tick.hours == 0 }) {
                        let x = CGFloat(past / (past + ahead)) * width
                        ND.t3.opacity(0.55).frame(width: 1, height: 4)
                            .offset(x: x - 0.5, y: 4)
                    }
                }
                .frame(width: width, height: 18, alignment: .bottomLeading)
            }
            ForEach(Array(heads.enumerated()), id: \.offset) { _, head in
                Text(head.0).font(NDType.caption).foregroundStyle(ND.t3).frame(width: head.1, alignment: .trailing)
            }
        }
        .frame(height: 18, alignment: .bottom)
        .accessibilityHidden(true)
    }
}

/// A legend item: its mark, then its words (caption, t2).
struct NDLegendItem<Mark: View>: View {
    let words: String
    @ViewBuilder let mark: Mark
    var body: some View {
        HStack(spacing: 6) {
            mark
            Text(words).font(NDType.caption).foregroundStyle(ND.t2)
        }
    }
}

/// The page's fault headline under its title (Backups, Jobs): symbol, title and detail; the action right-aligned.
struct NDPageFault: View {
    @ObservedObject var store: NDStore
    let item: NDR1.Item

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: item.severity == .red ? "exclamationmark.circle.fill" : "exclamationmark.triangle.fill")
                .font(.system(size: 15)).foregroundStyle(item.severity == .red ? ND.red : ND.orange).frame(width: 16, height: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text(item.title).font(NDType.title).tracking(-0.25).foregroundStyle(ND.t1).frame(minHeight: 22)
                if let detail = item.detail, !detail.isEmpty {
                    Text(keepingUnits(detail)).font(NDType.body).foregroundStyle(ND.t2)
                }
            }
            Spacer(minLength: 16)
            if let action = item.action {
                NDWaitingSwap(waiting: NDDriveWaiting.shows(store.inputs, for: action)) {
                    NDButton(label: action.label, filled: NDButtonPolicy.filled(action)) { store.perform(action.kind) }
                } line: {
                    Text(Say.waitingForBrowser).font(NDType.body).foregroundStyle(ND.t2)
                }
            }
        }
    }
}

/// One filled button per surface: the action that only the owner can take (Reconnect / Connect). A copied report is
/// always the bordered, secondary button (lead heads-up for revision 1.1, point 5; comp 16).
enum NDButtonPolicy {
    static func filled(_ action: BrainBarMenuPresentation.Action) -> Bool {
        [.reconnectDrive, .connectDrive].contains(action.kind)
    }
}

// MARK: - Backups (§ 2.4)

struct NDBackupsPage: View {
    @ObservedObject var store: NDStore
    static let past: Double = 144
    static let ahead: Double = 24
    /// R1.7 item 4: the "late after" line is the check's own amber threshold (health_verdict.py), the same one that
    /// makes the copy on this Mac amber.
    static let limit: Double = -NDBackupFacts.lateAfterHours
    static let symbolColumn: CGFloat = 24
    static let nameColumn: CGFloat = 196
    static let valueColumn: CGFloat = 84
    static let symbols: [String: String] = ["backup_local": "laptopcomputer", "backup_offsite": "icloud",
                                            "transcripts": "text.bubble", "integrity": "checkmark.shield"]
    static let pageChecks: Set<String> = ["drive_auth", "backup_local", "backup_offsite", "transcripts", "integrity", "disk"]

    var body: some View {
        pageBody
    }

    static func headerItem(_ items: [NDR1.Item]) -> NDR1.Item? {
        let checks = items.filter { !$0.concerns.isDisjoint(with: pageChecks) }
        return checks.first { $0.severity == .red } ?? checks.first
    }

    @ViewBuilder private var pageBody: some View {
        let m = store.model
        let r1 = store.r1
        let lanes = lanes(m)
        let fault = Self.headerItem(r1.items)
        let legend = Self.legend(lanes)
        let failed = legend.contains(Say.failed)
        let stalled = legend.contains(Say.notUploadingSince)
        VStack(alignment: .leading, spacing: 0) {
            NDPageTop(title: Say.backups, detail: fault == nil ? Say.backupsDetail : nil)
            if let fault { NDPageFault(store: store, item: fault).padding(.top, 14) }
            NDCard {
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 20) {
                        NDLegendItem(words: Say.copied) { Circle().fill(ND.t1).frame(width: 7, height: 7) }
                        NDLegendItem(words: Say.nextRun) { Circle().stroke(ND.t2, lineWidth: 1.5).frame(width: 6, height: 6) }
                        NDLegendItem(words: Say.lateIfLeftOfLine) { ND.t3.frame(width: 1, height: 12) }
                        if failed { NDLegendItem(words: Say.failed) { Circle().fill(ND.red).frame(width: 7, height: 7) } }
                        if legend.contains(Say.failedThenRetried) {
                            NDLegendItem(words: Say.failedThenRetried) { Circle().stroke(ND.red, lineWidth: 1.4).frame(width: 6.4, height: 6.4) }
                        }
                        if stalled {
                            NDLegendItem(words: Say.notUploadingSince) {
                                Canvas { ctx, size in
                                    var p = Path(); p.move(to: CGPoint(x: 0, y: size.height / 2)); p.addLine(to: CGPoint(x: size.width, y: size.height / 2))
                                    ctx.stroke(p, with: .color(ND.red), style: StrokeStyle(lineWidth: 1.5, dash: [3, 3]))
                                }
                                .frame(width: 14, height: 6)
                            }
                        }
                    }
                    .frame(height: 18)
                    if legend.contains(Say.unreadRecord) {
                        NDLegendItem(words: Say.unreadRecord) {
                            Canvas { ctx, size in
                                var p = Path(); p.move(to: CGPoint(x: 0, y: size.height / 2)); p.addLine(to: CGPoint(x: size.width, y: size.height / 2))
                                ctx.stroke(p, with: .color(ND.t2), style: StrokeStyle(lineWidth: 1.5, dash: [3, 3]))
                            }.frame(width: 14, height: 6)
                        }.padding(.top, 6)
                    }
                    
                    NDRailAxis(ticks: [(Say.daysAgoAxis(6), -144), (Say.daysAgoAxis(3), -72), (Say.lateAfter(NDFormat.ageText(NDBackupFacts.lateAfterHours * 3600)), Self.limit), (Say.now, 0),
                                       (Say.inHoursAxis(24), 24)],
                               past: Self.past, ahead: Self.ahead, leading: Self.symbolColumn + Self.nameColumn,
                               heads: [(Say.newest, Self.valueColumn), (Say.next, Self.valueColumn)])
                        .padding(.top, 12)
                    VStack(spacing: 0) {
                        ForEach(lanes) { lane in
                            VStack(alignment: .leading, spacing: 0) {
                                if let lane = Self.displayedLane(lane, progress: store.inputs.backupProgress) {
                                    NDBackupLaneView(lane: lane, waiting: lane.id == "backup_offsite" && store.inputs.backupWaiting != nil)
                                }
                                if let schedule = editor(for: lane.id) {
                                    NDScheduleRowDetails(model: store.schedule, row: schedule)
                                        .padding(.leading, Self.symbolColumn)
                                        .background(schedule.error == nil ? Color.clear : ND.card)
                                }
                                if lane.id == "backup_offsite" {
                                    if let sentence = store.inputs.backupWaitingSentence {
                                        Text(sentence).font(NDType.body).foregroundStyle(ND.orangeText)
                                            .fixedSize(horizontal: false, vertical: true)
                                            .padding(.leading, Self.symbolColumn + Self.nameColumn).padding(.vertical, 4)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(ND.card)
                                            .accessibilityHidden(true)
                                    } else if let progress = store.inputs.backupProgress {
                                        BrainBarBackupProgressView(progress: progress)
                                            .padding(.leading, Self.symbolColumn + Self.nameColumn).padding(.vertical, 4)
                                    }
                                }
                            }
                        }
                    }
                    .padding(.top, 4)
                    .background(alignment: .topLeading) { limitLine }

                    NDScheduleStatus(model: store.schedule, capture: store.inputs.capture)
                }
            }
            .padding(.top, fault == nil ? 20 : 18)
            details(m).padding(.top, 14).padding(.horizontal, 2)
        }
    }

    private func editor(for lane: String) -> BrainBarScheduleModel.Row? {
        switch lane {
        case "backup_local": store.schedule.row(id: .backupDaily)
        case "transcripts": store.schedule.row(id: .jsonlBackup)
        default: nil
        }
    }

    /// The legend's words: always copied, next run and the late line; "failed" whenever a red dot is drawn (so a past
    /// failure under "All good" is said in words), and "not uploading since" whenever a red dashed line is.
    static func legend(_ lanes: [Lane]) -> [String] {
        var words = [Say.copied, Say.nextRun, Say.lateIfLeftOfLine]
        if lanes.contains(where: { $0.events.contains { $0.kind == .fail } }) { words.append(Say.failed) }
        if lanes.contains(where: { $0.events.contains { $0.kind == .retried } }) { words.append(Say.failedThenRetried) }
        if lanes.contains(where: { $0.stalledFrom != nil }) { words.append(Say.notUploadingSince) }
        if lanes.contains(where: { $0.unknown }) { words.append(Say.unreadRecord) }
        return words
    }

    /// A lane whose log could not be read: the legend gains its own row for it.
    static func hasUnreadRecord(_ history: NDBackupHistory) -> Bool {
        guard case let .read(lanes) = history else { return true }
        return [lanes.local, lanes.drive, lanes.conversations, lanes.integrity].contains { $0 == nil }
    }

    /// "a copy older than this line is late": one line through every lane, at the amber threshold.
    private var limitLine: some View {
        GeometryReader { geo in
            let railWidth = geo.size.width - Self.symbolColumn - Self.nameColumn - 2 * Self.valueColumn
            let x = Self.symbolColumn + Self.nameColumn + CGFloat((Self.limit + Self.past) / (Self.past + Self.ahead)) * railWidth
            ND.t3.opacity(0.55).frame(width: 1, height: geo.size.height).offset(x: x)
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    /// Google Drive / Newest copy on this Mac / Room for backups, below a hairline.
    @ViewBuilder private func details(_ m: NDModel) -> some View {
        let rows = m.areas.flatMap(\.rows)
        let auth = rows.first { $0.id == "drive_auth" }
        let signedOut = auth?.number.tone == .fault
        let account = signedOut ? Say.signedOutValue : auth?.number.value == "—" || auth == nil ? NDModel.Number.unknown.value : Say.signedIn
        let disk = rows.first { $0.id == "disk" }
        let room: String = switch disk?.number.tone {
        case .fault?: Say.full
        case .warn?: Say.tight
        case .fine?: disk?.number.value == "—" ? NDModel.Number.unknown.value : Say.enough
        case nil: NDModel.Number.unknown.value
        }
        VStack(spacing: 0) {
            detail(Say.stageDrive, account, tone: signedOut ? .fault : .fine)
            detail(Say.newestCopyOnMac, newestCopyFact(m)) {
                if store.inputs.canRevealLocalCopy {
                    NDButton(label: Say.showInFinder, small: true) { store.revealLocalCopy() }
                }
            }
            detail(Say.roomForBackups, room, tone: disk?.number.tone ?? .fine)
        }
    }

    private func detail(_ label: String, _ value: String, tone: NDModel.Tone = .fine) -> some View {
        detail(label, value, tone: tone) { EmptyView() }
    }

    private func detail<A: View>(_ label: String, _ value: String, tone: NDModel.Tone = .fine, @ViewBuilder action: () -> A) -> some View {
        HStack(spacing: 0) {
            Text(label).font(NDType.body).foregroundStyle(ND.t2).frame(width: Self.symbolColumn + Self.nameColumn, alignment: .leading)
            Text(value).font(tone == .fault ? NDType.bodyStrong : NDType.body)
                .foregroundStyle(tone == .fault ? ND.redText : tone == .warn ? ND.orangeText : ND.t1)
            Spacer()
            action()
        }
        .frame(height: NDGrid.row)
    }

    struct Lane: Identifiable {
        var id: String
        var name: String
        var events: [NDRail.Event]
        var unknown: Bool
        var stalledFrom: Double?
        /// Review N1: set when the newest cell is unknown; the rail claims no confirmed copy.
        var unconfirmedFrom: Double? = nil
        /// R1.2 change 13: the retried ring's help tag ("Upload failed at 03:16; the 04:02 retry succeeded.").
        var help: String? = nil
        var number: NDModel.Number
        var strong: Bool
        var accessibility: String
        var scheduledNextText: String?
    }

    static func displayedLane(_ lane: Lane, progress: BrainBarBackupProgress?) -> Lane? {
        lane
    }

    func lanes(_ m: NDModel) -> [Lane] {
        let now = store.inputs.capture.now
        let rows = m.areas.first { $0.thing == .safe }?.rows ?? []
        let lanes: NDBackupLanes? = if case let .read(l) = store.inputs.backupHistory { l } else { nil }
        let jobs = store.inputs.jobs ?? []
        let databaseSchedule = store.scheduleForLane(.backupDaily)
        let conversationsSchedule = store.scheduleForLane(.jsonlBackup)
        let observedDatabaseNext = jobs.first { $0.job == .backupDaily }?.nextRun ?? store.inputs.capture.backupDailyNextRunAt
        let databaseNext = store.schedule.readsSchedules ? nil : observedDatabaseNext
        let conversationsNext = store.schedule.readsSchedules ? nil : jobs.first { $0.job == .jsonlBackup }?.nextRun
        let waitingOnLateCopy = store.r1.pipeline.backupWaitingOnLateCopy
        let driveDown = m.faults.contains { $0.concerns.contains("drive_auth") }
        func lane(_ id: String, _ name: String, _ attempts: [NDAttempt]?, fallbackNext: Date?,
                  schedule: BrainBarScheduleModel.Row?, stalls: Bool) -> Lane {
            let row = rows.first { $0.id == id }
            let history = Self.attemptEvents(attempts, capture: store.inputs.capture)
            var events = history.events
            let waiting = id == "backup_offsite" && store.inputs.backupWaiting != nil
            let waitingLate = waiting && waitingOnLateCopy
            let strong = row?.strong == true && !waitingLate
            let stalled = stalls && (driveDown || (id == "backup_offsite" && strong && store.inputs.backupProgress?.isStalled == true))
            let (next, scheduleDetail, scheduledNextText) = Self.scheduleTerms(
                schedule, fallbackNext: fallbackNext, capture: store.inputs.capture
            )
            if let next, !stalled {
                events.append(.init(hours: next.timeIntervalSince(now) / 3600, kind: .next,
                                    help: Say.nextRunAt(NDR1.hhmm(next, store.inputs.capture))))
            }
            var number = strong ? faultNumber(row?.number) : row?.number ?? .unknown
            if waitingLate, number.value != NDModel.Number.unknown.value { number.tone = .warn }
            // Review N1: when the newest cell is unknown, the attempts keep their places (the log is the app's own read,
            // L2) but none of them is drawn as a confirmed copy, and the line from the first one to now is dashed.
            let unconfirmed = number.value == NDModel.Number.unknown.value
            var unconfirmedFrom: Double? = nil
            if unconfirmed {
                events = events.map { $0.kind == .next ? $0 : NDRail.Event(hours: $0.hours, kind: .unconfirmed) }
                unconfirmedFrom = events.filter { $0.kind != .next }.map(\.hours).min()
            }
            let waitingDetail = waiting ? store.inputs.backupWaitingSentence : nil
            // A stalled lane draws no next-run marker, so neither its Next cell nor VoiceOver names a time; Off stays Off.
            let hidesNext = stalled && next != nil
            let accessibility = Self.laneAccessibility(name, attempts: attempts, row: row,
                                                       scheduleDetail: hidesNext ? nil : scheduleDetail,
                                                       waitingDetail: waitingDetail)
            return Lane(id: id, name: name, events: events, unknown: attempts == nil,
                        stalledFrom: stalled ? (history.lastRunHours ?? -Self.past) : nil, unconfirmedFrom: unconfirmedFrom,
                        help: history.retryHelp,
                        number: number, strong: strong, accessibility: accessibility,
                        scheduledNextText: hidesNext ? nil : scheduledNextText)
        }
        // R1.12 (§ C, E1): one name per thing, from the deck: the Drive copies by what they hold, and the check by what it
        // checks (the local copy, not memory itself: its help tag says which is which).
        var check = lane("integrity", Say.laneCheck, lanes?.integrity, fallbackNext: databaseNext,
                         schedule: databaseSchedule, stalls: false)
        check.help = [Say.laneCheckHelp, check.help].compactMap { $0 }.joined(separator: " ")
        return [
            lane("backup_local", NDPipelineLayout.name(.mac), lanes?.local, fallbackNext: databaseNext,
                 schedule: databaseSchedule, stalls: false),
            lane("backup_offsite", Say.laneDrive, lanes?.drive, fallbackNext: databaseNext,
                 schedule: databaseSchedule, stalls: true),
            lane("transcripts", Say.laneConversations, lanes?.conversations, fallbackNext: conversationsNext,
                 schedule: conversationsSchedule, stalls: true),
            check,
        ]
    }

    private static func attemptEvents(
        _ attempts: [NDAttempt]?, capture: BrainBarMenuCapture
    ) -> (events: [NDRail.Event], lastRunHours: Double?, retryHelp: String?) {
        let now = capture.now
        // R1.2 change 13: a failed attempt followed by a success within the same night (12 h) is one hollow red
        // ring ("failed, then copied on retry"); a failure with no later success that night stays a filled red dot.
        let sorted = (attempts ?? []).sorted { $0.at < $1.at }
        let lastRunHours = sorted.lazy.filter { !$0.isErrorEvent }
            .map { $0.at.timeIntervalSince(now) / 3600 }.filter { $0 >= -Self.past }.max()
        var events: [NDRail.Event] = []
        var retryHelp: [String] = []
        var skip: Set<Int> = []
        for (index, attempt) in sorted.enumerated() where !skip.contains(index) {
            let hours = attempt.at.timeIntervalSince(now) / 3600
            if !attempt.ok, !attempt.isErrorEvent, let retry = sorted.indices.first(where: { $0 > index && sorted[$0].ok
                    && sorted[$0].at.timeIntervalSince(attempt.at) <= 12 * 3600 }) {
                skip.insert(retry)
                events.append(.init(hours: hours, kind: .retried))
                retryHelp.append(Say.uploadFailedRetried(NDR1.hhmm(attempt.at, capture),
                                                         NDR1.hhmm(sorted[retry].at, capture)))
            } else {
                events.append(.init(hours: hours, kind: attempt.ok ? .ok : .fail))
            }
        }
        events = events.filter { $0.hours >= -Self.past }
        return (events, lastRunHours, retryHelp.isEmpty ? nil : retryHelp.joined(separator: " "))
    }

    private static func laneAccessibility(
        _ name: String, attempts: [NDAttempt]?, row: NDModel.Row?, scheduleDetail: String?, waitingDetail: String?
    ) -> String {
        let runs = attempts?.filter { !$0.isErrorEvent } ?? []
        let count = runs.count, failed = runs.filter { !$0.ok }.count
        let retentionErrors = attempts?.filter(\.isErrorEvent).count ?? 0
        let errors = retentionErrors > 0 ? ", \(retentionErrors) retention \(retentionErrors == 1 ? "error" : "errors")" : ""
        let spoken = attempts == nil ? "\(name): the record could not be read"
            : "\(name): \(count) \(count == 1 ? "attempt" : "attempts") this week, \(failed) failed" + errors
        let newest = row.map { ", newest " + ($0.number.value == "—" ? "not known" : $0.number.text) } ?? ""
        return [spoken + newest, scheduleDetail, waitingDetail].compactMap { $0 }.joined(separator: ". ")
    }

    private static func scheduleTerms(
        _ schedule: BrainBarScheduleModel.Row?, fallbackNext: Date?, capture: BrainBarMenuCapture
    ) -> (next: Date?, detail: String?, nextText: String?) {
        guard let schedule else { return (fallbackNext, nil, nil) }
        let next = schedule.nextRun
        let detail = schedule.isSaving ? nil : schedule.job.enabled == false ? Say.off : next.map { date in
            Say.nextRunAt(NDR1.hhmm(date, capture))
        }
        return (next, detail, NDScheduleText.nextRun(schedule, now: capture.now, timeZone: capture.timeZone))
    }

    /// On this page a concerned copy's age is the fault itself (comp 12): Fault Semibold.
    private func faultNumber(_ n: NDModel.Number?) -> NDModel.Number {
        guard var n else { return .unknown }
        n.tone = .fault
        n.strong = true
        return n
    }


    /// B3: "Newest copy" follows the "Copy on this Mac" lane: one reading, one staleness rule. When the lane's age is
    /// unknown (a stale or missing check), the time is unknown too.
    func newestCopyFact(_ m: NDModel) -> String {
        let lane = lanes(m).first { $0.id == "backup_local" }
        guard let at = store.inputs.newestLocalCopyAt, let lane, lane.number.value != NDModel.Number.unknown.value else { return NDModel.Number.unknown.value }
        return NDFormat.day(at, now: store.inputs.capture.now, zone: store.inputs.capture.timeZone).capitalizedFirst
    }

}

/// One copy at 24 pt: `24 symbol | 196 name | rail | 84 Newest | 84 Next`.
struct NDBackupLaneView: View {
    let lane: NDBackupsPage.Lane
    var waiting = false

    var body: some View {
        let next = lane.events.first { $0.kind == .next }
        let nextText = lane.scheduledNextText ?? next.map { Say.inAge(NDFormat.ageText($0.hours * 3600)) }
            ?? NDModel.Number.unknown.value
        let newest: String = {
            if lane.number.value == NDModel.Number.unknown.value || lane.number.unit.isEmpty { return lane.number.value }
            return Say.ago(lane.number.text)
        }()
        HStack(spacing: 0) {
            Image(systemName: NDBackupsPage.symbols[lane.id] ?? "circle").font(.system(size: 13))
                .foregroundStyle(lane.strong ? ND.red : ND.t2).frame(width: NDBackupsPage.symbolColumn, alignment: .leading)
            Text(lane.name).font(lane.strong ? NDType.bodyStrong : NDType.body).foregroundStyle(ND.t1)
                .frame(width: NDBackupsPage.nameColumn, alignment: .leading)
            NDRail(past: NDBackupsPage.past, ahead: NDBackupsPage.ahead, events: lane.events, unknown: lane.unknown,
                   stalledFrom: lane.stalledFrom, unconfirmedFrom: lane.unconfirmedFrom)
            Text(newest).font(lane.strong ? NDType.numberStrong : NDType.number)
                .foregroundStyle(lane.strong ? ND.redText : waiting && lane.number.tone == .warn ? ND.orangeText : ND.t2)
                .frame(width: NDBackupsPage.valueColumn, alignment: .trailing)
            Text(nextText).font(NDType.number)
                .foregroundStyle(ND.t2)
                .frame(width: NDBackupsPage.valueColumn, alignment: .trailing)
        }
        .frame(height: NDGrid.row)
        .help(lane.help ?? "")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(lane.accessibility + (lane.help.map { ". " + $0 } ?? ""))
    }
}

/// A link: Lumen text, dimmed while pressed; it takes keyboard focus with the system ring (fix 12).
struct NDLinkButtonStyle: PrimitiveButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        Button(action: configuration.trigger) { configuration.label }
            .buttonStyle(Pressable())
            .ndKeyboardFocus(action: configuration.trigger)
    }

    private struct Pressable: ButtonStyle {
        func makeBody(configuration: Configuration) -> some View {
            configuration.label.font(NDType.bodyMedium).foregroundStyle(ND.lumen)
                .opacity(configuration.isPressed ? 0.7 : 1)
                .contentShape(Rectangle())
        }
    }
}

extension View {
    /// Review fix 9 / brief fix 12: Tab reaches the window's buttons, range control and links with or without Full
    /// Keyboard Access, the system draws its focus ring, and Space or Return does what a click does.
    func ndKeyboardFocus(action: @escaping () -> Void) -> some View {
        focusable(interactions: .activate)
            .onKeyPress(.space) { action(); return .handled }
            .onKeyPress(.return) { action(); return .handled }
    }
}

// MARK: - Jobs (§ 2.5)

struct NDJobsPage: View {
    @ObservedObject var store: NDStore
    static let past: Double = 36
    static let ahead: Double = 12
    static let nameColumn: CGFloat = 220
    static let valueColumn: CGFloat = 84
    static let nextColumn: CGFloat = 102

    static func headerItem(_ items: [NDR1.Item]) -> NDR1.Item? {
        items.first { item in ["nightly", "weekly"].contains { item.id == $0 || item.concerns.contains($0) } }
    }

    var body: some View {
        let r1 = store.r1
        let fault = Self.headerItem(r1.items)
        let lanes = lanes(store.model)
        let heads = [(Say.lastRun, Self.valueColumn), (Say.nextRunHead, Self.nextColumn)]
        VStack(alignment: .leading, spacing: 0) {
            NDPageTop(title: Say.jobs, detail: fault == nil ? Say.jobsDetail : nil)
            if let fault { NDPageFault(store: store, item: fault).padding(.top, 14) }
            NDCard {
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 20) {
                        NDLegendItem(words: Say.ran) { Circle().fill(ND.t1).frame(width: 7, height: 7) }
                        NDLegendItem(words: Say.failed) { Circle().fill(ND.red).frame(width: 7, height: 7) }
                        NDLegendItem(words: Say.runsAllTheTime) { Capsule().fill(ND.t2).frame(width: 14, height: 3) }
                        NDLegendItem(words: Say.everyFewMinutes) {
                            HStack(spacing: 2) { ForEach(0..<3, id: \.self) { _ in Circle().fill(ND.t2).frame(width: 2.5, height: 2.5) } }
                        }
                        NDLegendItem(words: Say.nextRun) { Circle().stroke(ND.t2, lineWidth: 1.5).frame(width: 6, height: 6) }
                        NDLegendItem(words: Say.outsideTimeline) {
                            Text("6 d").font(NDType.caption).foregroundStyle(ND.t2)
                        }
                    }
                    .frame(height: 18)
                    NDRailAxis(ticks: [(Say.hoursAgoAxis(36), -36), (Say.hoursAgoAxis(24), -24), (Say.hoursAgoAxis(12), -12), (Say.now, 0),
                                       (Say.inHoursAxis(12), 12)],
                               past: Self.past, ahead: Self.ahead, leading: Self.nameColumn,
                               heads: heads)
                        .padding(.top, 12)
                    VStack(spacing: 0) {
                        ForEach(lanes) { NDJobLaneView(store: store, lane: $0) }
                    }
                    .padding(.top, 4)
                    NDScheduleStatus(model: store.schedule, capture: store.inputs.capture)
                }
            }
            .padding(.top, fault == nil ? 20 : 18)
        }
    }

    struct Lane: Identifiable {
        var id: String { job.rawValue }
        var job: BrainLayerLaunchdJob
        var name: String
        var enabled: Bool?
        var band: Bool
        var events: [NDRail.Event]
        var olderLabel: String?
        var unknown: Bool
        var number: NDModel.Number
        var streak: Int?
        var fault: Bool
        var accessibility: String
    }

    func lanes(_ m: NDModel) -> [Lane] {
        let now = store.inputs.capture.now
        let failing = store.inputs.capture.maintenanceNightFailures.flatMap { $0 >= 3 ? $0 : nil }
        let alerted = Set(m.faults.flatMap(\.jobs))
        guard let jobs = store.inputs.jobs else {
            return NDStore.jobOrder.map { job in
                let name = store.scheduleForLane(job)?.job.title ?? Say.jobNames[job.rawValue] ?? job.title
                return Lane(job: job, name: name, enabled: nil, band: false, events: [], olderLabel: nil,
                            unknown: true, number: .unknown, streak: nil, fault: false, accessibility: "\(name), not known")
            }
        }
        return jobs.map { j in
            let schedule = store.scheduleForLane(j.job)
            let observed = !store.schedule.readsSchedules
            let enabled = j.job.isContinuous || observed ? j.enabled : schedule?.job.enabled
            let nextRun = observed ? j.nextRun : schedule?.nextRun
            let name = schedule?.job.title ?? Say.jobNames[j.job.rawValue] ?? j.job.title
            let streak = j.job == .maintenanceNightly ? failing : nil
            let fault = streak != nil || alerted.contains(j.job)
            var events: [NDRail.Event] = []
            var older: String? = nil
            if !j.continuous, let last = j.lastRun {
                let h = last.timeIntervalSince(now) / 3600
                // A success dot only for a recorded success (F02); a failure or a counted fault is a Fault dot; anything
                // else (still running, deferred, no status, a damaged history) is the dashed unknown ring.
                let kind: NDRail.Event.Kind = fault || j.lastOutcome == .failed ? .fail : j.lastOutcome == .ok ? .ok : .unknown
                events.append(.init(hours: h, kind: kind))
                if h < -Self.past { older = "\(NDFormat.ago(-h * 3600))" }
                // A failing streak: the earlier failed nights, a day apart, at the lane's left end past the window as a red
                // chevron and "N more" (R1.1 change 25).
                if let streak, streak > 1 {
                    var outside = 0
                    for k in 1..<streak {
                        let earlier = h - Double(k) * 24
                        if earlier >= -Self.past { events.append(.init(hours: earlier, kind: .fail)) } else { outside += 1 }
                    }
                    if outside > 0 {
                        events.append(.init(hours: -Self.past - 1, kind: .fail))
                        older = BrainBarMenuPresenter.SurfaceSay.more(outside)
                    }
                }
            }
            if !j.continuous, let next = nextRun, enabled != false {
                events.append(.init(hours: next.timeIntervalSince(now) / 3600, kind: .next,
                                    help: Say.nextRunAt(NDR1.hhmm(next, store.inputs.capture))))
            }
            let number: NDModel.Number
            if let streak {
                number = NDModel.Number(value: String(streak), unit: "nights", tone: .fault, strong: true)  // comp 13
            } else if enabled == false {
                number = NDModel.Number(value: BrainBarMenuPresenter.SurfaceSay.off, secondary: true)  // fix 10: Ink 2
            } else if j.continuous {
                number = j.loaded == false ? .unknown : NDModel.Number(value: BrainBarMenuPresenter.SurfaceSay.running, secondary: true)
            } else if let schedule, schedule.job.isWeekly {
                number = NDModel.Number(value: NDScheduleText.nextRun(schedule, now: now, timeZone: store.inputs.capture.timeZone))
            } else if let next = nextRun, enabled != false {
                let a = NDFormat.age(max(0, next.timeIntervalSince(now)))
                number = NDModel.Number(value: "in " + a.value, unit: a.unit)
            } else {
                number = NDModel.Number(value: "")
            }
            let spoken = [name, enabled == false ? "off" : nil,
                          streak.map { BrainBarMenuPresenter.SurfaceSay.failedNights($0) },  // R1.12 (§ C): one wording
                          j.continuous ? (j.loaded == false ? "not running" : BrainBarMenuPresenter.SurfaceSay.running) : nil,
                          j.lastRun.map { "last ran \(NDFormat.age(now.timeIntervalSince($0)).spoken) ago" + Self.outcomeWords(j.lastOutcome) },
                          nextRun.map { at in
                              if let schedule {
                                  return "next run \(NDScheduleText.nextRun(schedule, now: now, timeZone: store.inputs.capture.timeZone))"
                              }
                              return "next run in \(NDFormat.age(max(0, at.timeIntervalSince(now))).spoken)"
                          }]
                .compactMap { $0 }.joined(separator: ", ")
            return Lane(job: j.job, name: name, enabled: enabled, band: j.continuous && j.loaded != false && enabled != false,
                        events: events, olderLabel: older, unknown: j.continuous && j.loaded == nil,
                        number: number, streak: streak, fault: fault, accessibility: spoken)
        }
    }
}

/// A job's timeline and its schedule controls when the CLI lists this job directly.
struct NDJobLaneView: View {
    @ObservedObject var store: NDStore
    let lane: NDJobsPage.Lane

    var body: some View {
        let schedule = store.scheduleForLane(lane.job)
        let input = store.inputs.jobs?.first { $0.job == lane.job }
        let capture = store.inputs.capture
        let now = capture.now
        let frequent = (lane.job.isContinuous || !store.schedule.readsSchedules) && input?.runsFrequently == true
        let last: (String, NDModel.Tone) = {
            if lane.streak != nil { return (Say.failed, .fault) }
            if lane.job.isContinuous, schedule?.job.isResident == true {
                switch input?.loaded {
                case true?: return (Say.running, .fine)
                case false?: return ("Stopped", .fine)
                case nil: return (NDScheduleText.unknown, .fine)
                }
            }
            if input?.continuous == true { return input?.loaded == false ? (NDScheduleText.unknown, .fine) : (Say.running, .fine) }
            if let at = input?.lastRun { return (Say.ago(NDFormat.ageText(max(0, now.timeIntervalSince(at)))), .fine) }
            return (NDScheduleText.unknown, .fine)
        }()
        let next: String = {
            if lane.job.isContinuous { return NDScheduleText.unknown }
            if let schedule { return NDScheduleText.nextRun(schedule, now: now, timeZone: capture.timeZone) }
            if lane.number.value == Say.off { return Say.off }
            guard !store.schedule.readsSchedules, input?.continuous != true,
                  let at = input?.nextRun, input?.enabled != false else { return NDScheduleText.unknown }
            return Say.inAge(NDFormat.ageText(max(0, at.timeIntervalSince(now))))
        }()
        let purpose = Say.jobHelp[lane.job.rawValue]
        VStack(alignment: .leading, spacing: 0) {
            timeline(frequent: frequent, last: last, next: next,
                     help: store.schedule.readsSchedules ? purpose ?? "" : Self.jobHelp(input, job: lane.job, capture: capture))
            if let schedule {
                NDScheduleRowDetails(model: store.schedule, row: schedule, purpose: purpose,
                                     safeguard: lane.job == .walCheckpoint ? store.schedule.safeguard : nil)
            } else if lane.job.isContinuous {
                Text(["Always running", purpose].compactMap { $0 }.joined(separator: " · "))
                    .font(NDType.caption).foregroundStyle(ND.t2)
                    .padding(.bottom, 6)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(lane.accessibility)
    }

    private func timeline(frequent: Bool, last: (String, NDModel.Tone), next: String,
                          help: String) -> some View {
        HStack(spacing: 0) {
            Text(lane.name).font(lane.fault ? NDType.bodyStrong : NDType.body).foregroundStyle(ND.t1)
                .frame(width: NDJobsPage.nameColumn, alignment: .leading)
                .help(help)
            NDRail(past: NDJobsPage.past, ahead: NDJobsPage.ahead, events: frequent ? [] : lane.events, band: lane.band,
                   dotted: frequent && lane.enabled != false, unknown: lane.unknown, olderLabel: lane.olderLabel)
            Text(last.0).font(last.1 == .fault ? NDType.numberStrong : NDType.number)
                .foregroundStyle(last.1 == .fault ? ND.redText : ND.t2)
                .frame(width: NDJobsPage.valueColumn, alignment: .trailing)
            Text(next).font(NDType.number).foregroundStyle(ND.t2)
                .frame(width: NDJobsPage.nextColumn, alignment: .trailing)
                .accessibilityLabel("Next run")
                .accessibilityValue(next)
        }
        .frame(height: NDGrid.row)
    }

    static func jobHelp(_ input: NDJobInput?, job: BrainLayerLaunchdJob, capture: BrainBarMenuCapture) -> String {
        let purpose = Say.jobHelp[job.rawValue] ?? ""
        guard job == .drain || job == .walCheckpoint else { return purpose }
        let cadence: String
        if input?.runsFrequently == true {
            cadence = Say.runsEveryFewMinutes
        } else if let calendar = input?.scheduleCalendar, calendar.hour != nil, calendar.month == nil, calendar.day == nil,
                  calendar.weekday == nil, let next = input?.nextRun {
            let clock = NDR1.hhmm(next, capture)
            cadence = Say.runsDailyAt(clock)
        } else if let interval = input?.scheduleInterval, interval > 0 {
            cadence = Say.runsEvery(NDFormat.ageText(interval))
        } else if input?.continuous == true {
            cadence = Say.runsContinuously
        } else {
            cadence = Say.scheduleNotKnown
        }
        return purpose + " " + cadence
    }


}

extension NDJobsPage {
    static func outcomeWords(_ o: NDRunOutcome) -> String {
        switch o {
        case .ok: ""
        case .failed: ", it failed"
        case .running: ", still running"
        case .unknown: ", its result not known"
        }
    }
}

extension NDFormat {
    /// "today at 03:58", "yesterday at 23:40", "Nov 9 at 23:40" (the words the presenter uses for a past time).
    static func day(_ date: Date, now: Date, zone: TimeZone) -> String {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = zone
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = zone
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "HH:mm"
        let time = f.string(from: date)
        if calendar.isDate(date, inSameDayAs: now) { return "today at " + time }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(date, inSameDayAs: yesterday) {
            return "yesterday at " + time
        }
        f.dateFormat = "MMM d"
        return f.string(from: date) + " at " + time
    }
}


extension String {
    /// "today at 03:16" → "Today at 03:16" (a value that starts its cell).
    var capitalizedFirst: String { prefix(1).uppercased() + dropFirst() }
}
