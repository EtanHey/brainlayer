import AppKit
import QuartzCore

/// Everything that decides a page's content height, and nothing else: two moments with equal facts lay out to the same
/// height, so the window is measured again only when they differ. A view that starts to add, drop or wrap a line for a
/// new reason must name that reason here (`BrainBarPageFactsTests` compares facts with real layouts).
///
/// Left out on purpose, since the views fix their height: the Activity chart and the Pipeline drawing, every 24 pt lane
/// and detail row (ages, times, next runs), the legends' words (one 18 pt row), the problem rows' words (36 pt, one line),
/// an upload's amount and times (one line each), and every colour, light or dark. The screen and the title bar cap the
/// window, not the page: they are applied to the kept height on every fit.
struct NDPageFacts: Equatable {
    /// `NDPageFault`: its title and detail wrap, in the room its action, or the waiting words, leave.
    struct Fault: Equatable {
        var title: String
        var detail: String?
        var action: String?
        var waiting: Bool

        @MainActor init?(_ item: NDR1.Item?, _ inputs: NDInputs) {
            guard let item else { return nil }
            title = item.title
            detail = item.detail
            action = item.action?.label
            waiting = item.action.map { NDDriveWaiting.shows(inputs, for: $0) } ?? false
        }
    }

    /// `NDScheduleRowDetails`: the saved words beside the controls, and a line per note.
    struct Schedule: Equatable {
        var id: String
        var saved: String
        var controls: Bool
        var weekday: Int?
        var time: BrainBarScheduleTime?
        var saving: Bool
        var note: String?
        var delayed: Bool

        @MainActor init(_ row: BrainBarScheduleModel.Row) {
            id = row.id
            saved = NDScheduleText.saved(row.job)
            controls = row.showsControls
            weekday = row.weekday
            time = row.time
            saving = row.isSaving
            note = row.error ?? row.readOnlyReason
            delayed = row.job.executionState == "delayed"
        }
    }

    /// An upload's lines on the Backups page: each is there or not.
    struct Upload: Equatable {
        var started: Bool
        var lastGood: Bool
    }

    /// What this Mac brings to any layout: the pixel grid, the text size, and the language and clock of dates and controls.
    struct Machine: Equatable {
        var scale: CGFloat
        var textSize: CGFloat
        var locale: Locale

        @MainActor static var current: Machine {
            Machine(scale: NSScreen.main?.backingScaleFactor ?? 1,
                    textSize: NSFont.preferredFont(forTextStyle: .body).pointSize, locale: .current)
        }
    }

    var page: NDPage
    var machine: Machine
    // Overview: the headline and its detail wrap; a row per red problem.
    var headline: String?
    var headlineMark = false
    var headlineDetail: String?
    var problemRows = 0
    // Overview and Backups: the sentence under the Pipeline, and under Google Drive's lane.
    var backupWaiting: String?
    // Backups.
    var upload: Upload?
    var unreadRecord = false
    // Jobs: a lane each, in order.
    var lanes: [BrainLayerLaunchdJob] = []
    var safeguardInterval: Int?
    // Backups and Jobs.
    var fault: Fault?
    var schedules: [Schedule] = []
    var scheduleError: String?
    var legacySchedules: [BrainBarLegacySchedule]?

    @MainActor init(_ store: NDStore, page: NDPage, r1: NDR1, machine: Machine = .current) {
        self.page = page
        self.machine = machine
        let inputs = store.inputs
        switch page {
        case .overview:
            headline = r1.headline
            headlineMark = r1.headlineSymbol != nil
            headlineDetail = r1.headlineDetail
            problemRows = r1.redCount
            backupWaiting = r1.pipeline.backupWaitingSentence
            return
        case .backups:
            fault = Fault(NDBackupsPage.headerItem(r1.items), inputs)
            backupWaiting = inputs.backupWaitingSentence
            if backupWaiting == nil {
                upload = inputs.backupProgress.map { Upload(started: $0.startedAt != nil, lastGood: $0.lastGoodAt != nil) }
            }
            unreadRecord = NDBackupsPage.hasUnreadRecord(inputs.backupHistory)
            schedules = [BrainBarScheduleID.backupDaily, .jsonlBackup].compactMap { store.schedule.row(id: $0).map { Schedule($0) } }
        case .jobs:
            fault = Fault(NDJobsPage.headerItem(r1.items), inputs)
            lanes = inputs.jobs?.map(\.job) ?? NDStore.jobOrder
            schedules = lanes.compactMap { store.scheduleForLane($0).map { Schedule($0) } }
            safeguardInterval = store.schedule.safeguard?.intervalSeconds
        }
        scheduleError = store.schedule.listError
        legacySchedules = store.schedule.legacy
    }
}

/// The pages' measured heights, each kept with the facts it was measured from. A measurement builds the page in a new
/// hosting view and lays it out, which costs many times what comparing the facts does.
@MainActor final class NDPageHeights {
    /// While changes arrive in a stream, at most one measurement per this long. It outlasts the window's 200 ms resize, so
    /// one height change comes to rest before the next can start.
    static let interval: TimeInterval = 0.25

    private var kept: [NDPage: (facts: NDPageFacts, height: CGFloat)] = [:]
    private var lastMeasured: TimeInterval?

    static func facts(_ store: NDStore, pages: [NDPage]) -> [NDPageFacts] {
        let r1 = store.r1, machine = NDPageFacts.Machine.current
        return pages.map { NDPageFacts(store, page: $0, r1: r1, machine: machine) }
    }

    /// How long a stream of changes must wait before `facts` may be measured; nil when nothing has to wait: nothing
    /// changed, the last measurement is long enough ago, or a page has no height yet.
    func wait(for facts: [NDPageFacts], now: TimeInterval = CACurrentMediaTime()) -> TimeInterval? {
        guard facts.contains(where: { kept[$0.page]?.facts != $0 }), facts.allSatisfy({ kept[$0.page] != nil }),
              let lastMeasured, now - lastMeasured < Self.interval else { return nil }
        return Self.interval - (now - lastMeasured)
    }

    /// The pages' content heights, measuring only those whose facts changed. `facts` are the store's, from this same turn.
    func contents(_ store: NDStore, facts: [NDPageFacts], nowForTesting: TimeInterval? = nil) -> [CGFloat] {
        facts.map { fact in
            if let known = kept[fact.page], known.facts == fact { return known.height }
            let height = NDPageHeight.content(store, page: fact.page)
            kept[fact.page] = (fact, height)
            lastMeasured = nowForTesting ?? CACurrentMediaTime()
            return height
        }
    }
}
