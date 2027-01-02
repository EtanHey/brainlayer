import XCTest
@testable import BrainBar

/// S5 (Etan, 2026-10-26: "I want to never see a .dot there unless something really horribly goes
/// wrong"): ONE status snapshot, projected to the menu-bar icon, the menu text, the Dashboard, Jobs
/// and Backups. Every case below feeds one fixture to every surface and asserts they agree.
@MainActor
final class BrainBarStatusSnapshotTests: XCTestCase {
    func testAbsoluteDateMatchesFreshFormatterAcrossSettingsAndThreads() {
        DispatchQueue.concurrentPerform(iterations: 48) { index in
            var calendar = Calendar(identifier: index.isMultiple(of: 2) ? .gregorian : .buddhist)
            calendar.locale = Locale(identifier: index.isMultiple(of: 3) ? "he_IL" : "en_US")
            calendar.timeZone = TimeZone(identifier: index.isMultiple(of: 4) ? "Asia/Jerusalem" : "America/New_York")!
            let fresh = DateFormatter()
            fresh.calendar = calendar
            fresh.timeZone = calendar.timeZone
            fresh.locale = Locale(identifier: "en_US_POSIX")
            fresh.dateFormat = "yyyy-MM-dd HH:mm z"
            let date = Self.now.addingTimeInterval(Double(index) * 86_400)
            XCTAssertEqual(BrainBarStatusSnapshot.absoluteDate(date, calendar: calendar), fresh.string(from: date))
        }
    }

    nonisolated static let now = ISO8601DateFormatter().date(from: "2026-10-26T14:10:00Z")!
    /// 03:15 local (UTC+2) tomorrow morning: the real calendar trigger.
    nonisolated static let nextRun = ISO8601DateFormatter().date(from: "2026-10-27T01:15:00Z")!
    nonisolated static var calendar: Calendar {
        var value = Calendar(identifier: .gregorian)
        value.timeZone = TimeZone(secondsFromGMT: 7200)!
        return value
    }

    nonisolated static func hoursAgo(_ hours: Double) -> Date { now.addingTimeInterval(-hours * 3600) }

    nonisolated static func backups(db: Date? = hoursAgo(6), transcripts: Date? = hoursAgo(12), error: String? = nil,
                        threshold: Double = 36) -> ObservabilityDocument.Backups {
        .init(state: "measured", reason: "", inputs: [], freshness: "fresh", thresholdHours: threshold,
              retentionInvariant: "PASS", survivingArchives30D: 27, errorType: error,
              lastVerifiedUpload: transcripts.map { .init(at: $0, ageHours: now.timeIntervalSince($0) / 3600, archiveId: "fixture", verified: true) },
              dbSnapshot: db.map { .init(lastAt: $0, destination: "fixture.db.zst", verified: true) },
              launchd: .init(label: "com.brainlayer.jsonl-backup", bootstrapped: true, disabledDirPresent: false))
    }

    nonisolated static func step(_ state: BrainLayerLaunchdLoadState = .loaded, code: Int32? = 0, at: Date? = hoursAgo(12),
                     next: Date? = nextRun, consecutiveFailures: Int = 0) -> BrainLayerLaunchdJobObservation {
        var value = BrainLayerLaunchdJobObservation(loadState: state, runs: nil, lastExitCode: code,
                                                    lastRunAt: at, nextRunAt: next, isContinuous: false)
        value.ownership = .supervisor
        value.calendarConsecutiveFailures = consecutiveFailures
        value.ownerNote = "com.brainlayer.maintenance · last result: " + (code == 0 ? "ok" : "failed")
        return value
    }

    nonisolated static func failed(_ job: BrainLayerLaunchdJob, code: Int32, at: Date = hoursAgo(12), consecutive: Int = 1,
                       next: Date? = nextRun) -> BrainLayerLaunchdJobObservation {
        var value = step(.failed("\(job.title): calendar result failed, exit \(code)"), code: code, at: at,
                         next: next, consecutiveFailures: consecutive)
        value.ownerNoteTone = .warning
        if job == .maintenanceNightly || job == .maintenanceWeekly {
            value.calendarNightOutcome = .init(scheduledDate: "2026-10-26", at: at, failed: true,
                                               abandoned: false, consecutiveFailures: consecutive)
        }
        return value
    }

    nonisolated static let connected = DriveAuthPresentation(line: "Connected", detail: nil, tone: .connected,
                                                 showsReconnect: false, reconnectEnabled: false, needsAttention: false)

    nonisolated static func healthy() -> BrainBarStatusInputs {
        var observations: [BrainLayerLaunchdJob: BrainLayerLaunchdJobObservation] = [:]
        for job in [BrainLayerLaunchdJob.index, .backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            observations[job] = step()
        }
        var watch = BrainLayerLaunchdJobObservation(loadState: .running, runs: 1, lastExitCode: nil,
                                                    lastRunAt: hoursAgo(1), nextRunAt: nil, isContinuous: true)
        watch.ownership = .supervisor
        observations[.watch] = watch
        let settings = Dictionary(uniqueKeysWithValues: BrainLayerLaunchdJob.allCases.map {
            ($0, BrainLayerLaunchdJobSetting(enabled: true, loadState: observations[$0]?.loadState ?? .loaded))
        })
        let heartbeat = now.addingTimeInterval(-30)
        return BrainBarStatusInputs(
            now: now, calendar: calendar,
            badge: .init(badgeOn: false, reason: "", activeCodes: []),
            jobAlerts: BrainBarJobAlerts(active: [:]),
            watcher: .running(heartbeatAt: heartbeat), watcherHeartbeatAt: heartbeat,
            settings: settings, observations: observations,
            backups: .measured(backups()), drive: connected,
            maintenance: .init(weeklyCompletion: .completed(now.addingTimeInterval(-2 * 86_400)), runRecords: [:])
        )
    }

    struct Surfaces: Sendable {
        let icon: Bool
        let menu: String
        let dashboard: BrainBarOnePageStatus
        let dashboardItems: [String]
        let jobs: [BrainLayerLaunchdJobGroup: BrainLayerLaunchdGroupStatus]
        let backups: BrainBarBackupsHealth
    }

    nonisolated static func surfaces(_ inputs: BrainBarStatusInputs) -> (BrainBarStatusSnapshot, Surfaces) {
        let snapshot = BrainBarStatusSnapshot.derive(inputs)
        var jobs: [BrainLayerLaunchdJobGroup: BrainLayerLaunchdGroupStatus] = [:]
        for group in BrainLayerLaunchdJobGroup.allCases {
            let raw = group.status(settings: inputs.settings, observations: inputs.observations ?? [:],
                                   formatDate: DashboardMetricFormatter.jobDateTimeString,
                                   watcher: inputs.watcher, maintenance: inputs.maintenance, now: inputs.now)
            jobs[group] = snapshot.project(raw, group: group)
        }
        let backupStatus: ObservabilityBackupStatus? = if case let .measured(value) = inputs.backups {
            ObservabilityPresentation.backupStatus(for: value, now: inputs.now)
        } else { nil }
        let backups = snapshot.project(BrainBarBackupsHealth.derive(job: jobs[.backups]!, drive: inputs.drive,
            status: backupStatus, statusUnavailableReason: "Backup status is unmeasurable."))
        return (snapshot, Surfaces(
            icon: snapshot.needsAttention,
            menu: BrainBarStatusPopoverController.statusLineTitle(for: snapshot.verdict),
            dashboard: snapshot.dashboardStatus,
            dashboardItems: snapshot.attention.map(\.text),
            jobs: jobs, backups: backups
        ))
    }

    /// Asserts the four surfaces agree on the dot; returns them for case-specific checks.
    @discardableResult
    nonisolated static func assertAgree(_ inputs: BrainBarStatusInputs, dot: Bool, _ name: String,
                            file: StaticString = #filePath, line: UInt = #line) -> (BrainBarStatusSnapshot, Surfaces) {
        let (snapshot, value) = surfaces(inputs)
        XCTAssertEqual(value.icon, dot, "\(name): icon dot", file: file, line: line)
        XCTAssertEqual(value.menu.hasPrefix("Needs attention:"), dot, "\(name): menu says \(value.menu)", file: file, line: line)
        XCTAssertEqual(value.dashboard.tone == .amber, dot, "\(name): dashboard \(value.dashboard)", file: file, line: line)
        XCTAssertEqual(!value.dashboardItems.isEmpty, dot, "\(name): dashboard items \(value.dashboardItems)", file: file, line: line)
        let unhealthyJobs = value.jobs.values.contains { $0.health == .unhealthy }
        let jobDot = snapshot.attention.contains { !$0.jobs.isEmpty || $0.component == .watcher }
        XCTAssertEqual(unhealthyJobs, jobDot, "\(name): jobs \(value.jobs.mapValues(\.health))", file: file, line: line)
        if !dot {
            XCTAssertFalse(unhealthyJobs, "\(name): no dot, but Jobs says Needs attention", file: file, line: line)
            XCTAssertNotEqual(value.backups.badge, .attention, "\(name): no dot, but Backups says \(value.backups)", file: file, line: line)
        }
        return (snapshot, value)
    }

    // MARK: no dot

    func testHealthyFixtureIsAllGoodEverywhere() {
        let (_, value) = Self.assertAgree(Self.healthy(), dot: false, "healthy")
        XCTAssertEqual(value.menu, "Nothing needs attention")
        XCTAssertEqual(value.dashboard.headline, "All good")
        XCTAssertEqual(value.dashboard.tone, .green)
        XCTAssertEqual(value.backups.badge, .healthy)
    }

    func testNothingReadYetIsCheckingAndNeverAllGoodNorADot() {
        let inputs = BrainBarStatusInputs(now: Self.now, calendar: Self.calendar)
        let (snapshot, value) = Self.assertAgree(inputs, dot: false, "unread")
        XCTAssertTrue(snapshot.isChecking)
        XCTAssertNotEqual(value.dashboard.headline, "All good")
        XCTAssertEqual(value.dashboard.tone, .neutral)
        XCTAssertEqual(value.menu, "Checking status…")
    }

    func testDeferredWeeklyMaintenanceWithNewerVerifiedCopyIsANeutralNoticeEverywhere() {
        var inputs = Self.healthy()
        // 02:00Z exit 76; the verified DB copy at 08:30Z is newer; next run 03:15 local is pending.
        inputs.observations?[.maintenanceWeekly] = Self.failed(.maintenanceWeekly, code: 76,
            at: ISO8601DateFormatter().date(from: "2026-10-26T02:00:16Z")!)
        inputs.backups = .measured(Self.backups(db: ISO8601DateFormatter().date(from: "2026-10-26T08:30:02Z")!))
        inputs.jobAlerts = BrainBarJobAlerts(active: ["maintenance-full":
            "BrainLayer full maintenance failed: tonight's local verified snapshot unavailable; VACUUM skipped."])
        let (snapshot, value) = Self.assertAgree(inputs, dot: false, "deferred weekly")
        let notice = snapshot.notices.first { $0.jobs.contains(.maintenanceWeekly) }
        XCTAssertEqual(notice?.text, "Scheduled maintenance failed at 2026-10-26 04:00 GMT+2 — next retry 2026-10-27 03:15 GMT+2")
        XCTAssertEqual(snapshot.notices.filter { $0.jobs.contains(.maintenanceWeekly) }.count, 1,
                       "the job alert and the calendar failure are ONE issue: \(snapshot.notices)")
        XCTAssertTrue(value.menu.hasPrefix("Info: Scheduled maintenance failed at 2026-10-26 04:00"), value.menu)
        XCTAssertNotEqual(value.dashboard.headline, "All good")
        XCTAssertEqual(value.dashboard.reason, "Scheduled maintenance failed at 2026-10-26 04:00 GMT+2 — next retry 2026-10-27 03:15 GMT+2")
        XCTAssertEqual(value.jobs[.maintenance]?.health, .notice)
        XCTAssertEqual(value.jobs[.maintenance]?.attentionReason, "Scheduled maintenance failed at 2026-10-26 04:00 GMT+2 — next retry 2026-10-27 03:15 GMT+2")
        XCTAssertEqual(value.backups.badge, .healthy, "a maintenance deferral is not a backup failure")
    }

    func testScheduleUnreadableWithHistoryIsNeutralNotAllGood() {
        var inputs = Self.healthy()
        for job in [BrainLayerLaunchdJob.index, .backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            var value = Self.step(next: nil)
            value.calendarScheduleUncertainty = "Maintenance calendar schedule unavailable"
            inputs.observations?[job] = value
        }
        let (_, value) = Self.assertAgree(inputs, dot: false, "schedule unreadable")
        XCTAssertNotEqual(value.dashboard.headline, "All good")
        XCTAssertTrue(value.menu.hasPrefix("Info:"), value.menu)
    }

    func testProbeErrorAndUnknownBadgeAreNeutralNeverADot() {
        var inputs = Self.healthy()
        inputs.observations?[.backupDaily] = .stateOnly(.probeError("Maintenance calendar status unavailable"))
        inputs.observations?[.maintenanceNightly] = .stateOnly(.probeError("Maintenance calendar status unavailable"))
        inputs.badge = .failVisible("Badge state is stale.")
        inputs.watcher = .unknown(reason: "Watcher is running, but its health file has not been read yet.")
        let (_, value) = Self.assertAgree(inputs, dot: false, "unknown")
        XCTAssertNotEqual(value.dashboard.headline, "All good")
        XCTAssertNotEqual(value.jobs[.backups]?.health, .unhealthy)
        XCTAssertNotEqual(value.jobs[.maintenance]?.health, .unhealthy)
    }

    func testIndexFailuresRemainVisibleWithoutADot() {
        var inputs = Self.healthy()
        inputs.observations?[.index] = Self.failed(.index, code: 1, consecutive: 1)
        Self.assertAgree(inputs, dot: false, "index failed once")
        inputs.observations?[.index] = Self.failed(.index, code: 1, consecutive: 2)
        let (snapshot, value) = Self.assertAgree(inputs, dot: false, "index failed twice")
        XCTAssertEqual(value.jobs[.ingest]?.health, .notice)
        XCTAssertTrue(snapshot.notices.first?.text.contains("2 consecutive") == true, "\(snapshot.attention)")
    }

    func testWarningOnlyBadgeIsInfoNotADot() {
        var inputs = Self.healthy()
        inputs.badge = .init(badgeOn: false, reason: "queue backed up", activeCodes: ["queue_backed_up"],
                             activeMessages: ["queue backed up"], activeSeverities: ["warning"])
        let (_, value) = Self.assertAgree(inputs, dot: false, "warning badge")
        XCTAssertEqual(value.menu, "Info: queue backed up")
    }

    func testDriveAuthProblemsAreNoticesUntilTheBackupAgeLimit() {
        var inputs = Self.healthy()
        inputs.drive = .init(line: "1 thing needs you: reconnect Drive by Oct 28", detail: nil, tone: .expiring,
                             showsReconnect: true, reconnectEnabled: true, needsAttention: true)
        let (_, expiringSurfaces) = Self.assertAgree(inputs, dot: false, "drive expiring")
        XCTAssertEqual(expiringSurfaces.backups.badge, .expiring)
        inputs.drive = .init(line: "Drive access expired or was revoked. Backups can't upload.", detail: nil,
                             tone: .attention, showsReconnect: true, reconnectEnabled: true, needsAttention: true)
        let (_, value) = Self.assertAgree(inputs, dot: false, "drive lost")
        XCTAssertEqual(value.backups.badge, .notice)
    }

    // MARK: dot

    func testStaleDatabaseCopyWithFreshTranscriptsIsADot() {
        var inputs = Self.healthy()
        inputs.backups = .measured(Self.backups(db: Self.hoursAgo(37)))
        let (_, value) = Self.assertAgree(inputs, dot: true, "stale DB copy")
        XCTAssertEqual(value.backups.badge, .attention)
    }

    /// 7-10 Dec 2026: 879 deferrals showed only as a quiet "Backup waiting" line. The escalated
    /// alarm (`backup_deferral_alarm`) is the one job alert that lights the dot everywhere.
    func testBackupDeferralAlarmIsADotWhileTheWaitingLineIsNot() {
        var inputs = Self.healthy()
        let waiting = "backup waiting behind the heavy-work gate since 2026-10-26T15:55:00+02:00: "
            + "heavy lock held by another lane (never cleared by backup)"
        inputs.jobAlerts = BrainBarJobAlerts(active: ["backup-snapshot": waiting])
        Self.assertAgree(inputs, dot: false, "quiet waiting line")

        let alarm = "Backup alarm: the database snapshot has deferred 72 times over 6.0 h behind the heavy-work "
            + "gate since 2026-10-26T09:55:00+02:00; last cause: heavy lock held by another lane (never cleared by backup)"
        inputs.jobAlerts = BrainBarJobAlerts(active: ["backup-snapshot": waiting, "backup-snapshot-deferral-alarm": alarm])
        let (snapshot, value) = Self.assertAgree(inputs, dot: true, "deferral alarm")
        XCTAssertEqual(value.dashboardItems, [alarm])
        XCTAssertEqual(value.backups.badge, .attention)
        let issue = try? XCTUnwrap(snapshot.issues.first { $0.alertKey == "backup-snapshot-deferral-alarm" })
        XCTAssertEqual(issue?.severity, .attention)
        XCTAssertTrue(BrainBarStatusSnapshot.isBackupDeferralAlarm(key: "backup-daily-deferral-alarm"))
        XCTAssertFalse(BrainBarStatusSnapshot.isBackupDeferralAlarm(key: "backup-missed-day"))
    }

    /// `backup_overdue`'s alarm: the last verified backup is over a day old. Its key shares the deferral
    /// alarm's suffix, so it is a red dot too, and it never ages into an "Earlier" line while it is live.
    func testBackupOverdueAlarmIsADot() {
        var inputs = Self.healthy()
        let alarm = "Backup overdue: the last verified backup is from 2026-10-25T12:55:00+02:00, more than 26 h ago. "
            + "The last try was held back: heavy lock held by another lane (never cleared by backup)"
        inputs.jobAlerts = BrainBarJobAlerts(active: ["backup-overdue-deferral-alarm": alarm],
                                             reportedAt: ["backup-overdue-deferral-alarm": Self.hoursAgo(30)])
        let (_, value) = Self.assertAgree(inputs, dot: true, "overdue alarm")
        XCTAssertEqual(value.dashboardItems, [alarm])
        XCTAssertEqual(value.backups.badge, .attention)
    }

    /// The installed case: a fresh producer verdict owns the dot and downgrades every legacy row, and
    /// it has no deferral check. A live deferral alarm still asks for action through that override.
    func testBackupDeferralAlarmOutranksAGreenHealthVerdict() {
        var inputs = Self.healthy()
        inputs.badge?.healthVerdict = .init(dot: .green, checks: BrainBarMenuPresenter.known.map {
            .init(name: $0, state: .green, note: "Measured check", blind: false)
        }, notes: [], evaluatedAt: inputs.now)
        let waiting = "backup waiting behind the heavy-work gate since 2026-10-26T15:55:00+02:00: heavy lock held"
        inputs.jobAlerts = BrainBarJobAlerts(active: ["backup-snapshot": waiting])
        let quiet = BrainBarStatusSnapshot.derive(inputs)
        XCTAssertNotNil(quiet.healthVerdict, "the verdict must be fresh for this case")
        XCTAssertEqual(quiet.verdict.dot, .green, "a waiting line alone stays green under a green verdict")
        XCTAssertFalse(quiet.needsAttention)

        let alarm = "Backup alarm: the database snapshot has deferred 144 times over 12.0 h behind the heavy-work "
            + "gate since 2026-10-26T03:55:00+02:00; last cause: heavy lock held"
        inputs.jobAlerts = BrainBarJobAlerts(active: ["backup-snapshot": waiting, "backup-snapshot-deferral-alarm": alarm])
        let snapshot = BrainBarStatusSnapshot.derive(inputs)
        XCTAssertEqual(snapshot.attention.map(\.text), [alarm], "the alarm keeps .attention through the verdict downgrade")
        XCTAssertEqual(snapshot.verdict.dot, .red, "a live deferral alarm lights the dot over a green verdict")
        XCTAssertEqual(snapshot.dashboardStatus.tone, .amber)
        XCTAssertEqual(snapshot.dashboardStatus.headline, "1 thing needs you")
        XCTAssertEqual(BrainBarStatusPopoverController.statusLineTitle(for: snapshot.verdict), "1 thing needs you")

        inputs.badge?.healthVerdict = .init(dot: .amber, checks: [], notes: [], evaluatedAt: inputs.now.addingTimeInterval(-7_200))
        let stale = BrainBarStatusSnapshot.derive(inputs)
        XCTAssertNotNil(stale.staleHealthVerdict, "a two-hour-old verdict is stale")
        XCTAssertEqual(stale.verdict.dot, .red, "a stale amber verdict does not hide the alarm either")
    }

    func testStaleTranscriptCopyWithFreshDatabaseIsADot() {
        var inputs = Self.healthy()
        inputs.backups = .measured(Self.backups(transcripts: Self.hoursAgo(37)))
        Self.assertAgree(inputs, dot: true, "stale transcripts")
        inputs.backups = .measured(Self.backups(transcripts: Self.hoursAgo(35)))
        Self.assertAgree(inputs, dot: false, "35 h is inside the 36 h threshold")
    }

    func testRecentBackupFailureIsANoticeAndNewerVerifiedCopyShowsRecovery() {
        var inputs = Self.healthy()
        inputs.observations?[.backupDaily] = Self.failed(.backupDaily, code: 1, at: Self.hoursAgo(4))
        inputs.backups = .measured(Self.backups(db: Self.hoursAgo(10)))
        Self.assertAgree(inputs, dot: false, "backup failed after the newest copy")
        inputs.backups = .measured(Self.backups(db: Self.hoursAgo(2)))
        Self.assertAgree(inputs, dot: false, "a newer verified copy exists")
    }

    /// S11 (R3-1): a historical failure streak never overrides a NEWER verified copy.
    func testBackupFailureStreakIsResolvedByANewerVerifiedCopyOnly() {
        for job in [BrainLayerLaunchdJob.backupDaily, .jsonlBackup] {
            func inputs(copy: Date?) -> BrainBarStatusInputs {
                var value = Self.healthy()
                value.observations?[job] = Self.failed(job, code: 1, at: Self.hoursAgo(4), consecutive: 2)
                value.backups = .measured(job == .backupDaily ? Self.backups(db: copy) : Self.backups(transcripts: copy))
                return value
            }
            let (recovered, _) = Self.assertAgree(inputs(copy: Self.hoursAgo(2)), dot: false, "\(job): streak 2 + newer copy")
            let notice = recovered.notices.first { $0.id == "job.\(job.rawValue)" }
            XCTAssertNotNil(notice, "\(job): \(recovered.issues)")
            XCTAssertTrue(notice?.text.contains("recovered through a newer verified copy") ?? false, "\(job): \(notice?.text ?? "")")
            XCTAssertFalse(notice?.text.contains("consecutive") ?? true, "\(job): \(notice?.text ?? "")")

            let (outstanding, _) = Self.assertAgree(inputs(copy: Self.hoursAgo(10)), dot: false, "\(job): streak 2 + older copy")
            XCTAssertTrue(outstanding.notices.contains { $0.id == "job.\(job.rawValue)" && $0.text.contains("2 consecutive") },
                          "\(job): \(outstanding.attention)")
            Self.assertAgree(inputs(copy: Self.hoursAgo(4)), dot: false, "\(job): streak 2 + equal copy")
            Self.assertAgree(inputs(copy: Self.now.addingTimeInterval(3600)), dot: true, "\(job): streak 2 + future copy")
        }
    }

    func testDeferredMaintenanceHistoryNeverSetsTheDot() {
        let failureAt = ISO8601DateFormatter().date(from: "2026-10-26T02:00:16Z")!
        let newerCopy = Self.backups(db: ISO8601DateFormatter().date(from: "2026-10-26T08:30:02Z")!)
        var base = Self.healthy()
        base.backups = .measured(newerCopy)
        base.observations?[.maintenanceWeekly] = Self.failed(.maintenanceWeekly, code: 76, at: failureAt)
        Self.assertAgree(base, dot: false, "single exit 76")

        // Plan 3d / S36: even repeated job failures are notes, not outcome checks.
        var second = base
        second.observations?[.maintenanceWeekly] = Self.failed(.maintenanceWeekly, code: 76, at: failureAt, consecutive: 2)
        Self.assertAgree(second, dot: false, "second consecutive exit 76 is history")

        var third = base
        third.observations?[.maintenanceWeekly] = Self.failed(.maintenanceWeekly, code: 76, at: failureAt, consecutive: 3)
        Self.assertAgree(third, dot: false, "third consecutive exit 76 is history")

        var nineDays = base
        nineDays.maintenance = .init(weeklyCompletion: .completed(Self.now.addingTimeInterval(-9 * 86_400)), runRecords: [:])
        Self.assertAgree(nineDays, dot: false, "9 days is inside the 14-day housekeeping window")

        var stale = base
        stale.maintenance = .init(weeklyCompletion: .completed(Self.now.addingTimeInterval(-15 * 86_400)), runRecords: [:])
        Self.assertAgree(stale, dot: false, "completion age alone does not give a dot")

        var noCopy = base
        noCopy.backups = .measured(Self.backups(db: Self.hoursAgo(14)))
        Self.assertAgree(noCopy, dot: false, "maintenance severity does not depend on a newer DB copy")

        var noNextRun = base
        noNextRun.observations?[.maintenanceWeekly] = Self.failed(.maintenanceWeekly, code: 76, at: failureAt, next: nil)
        Self.assertAgree(noNextRun, dot: false, "a missing next run is uncertainty, not an emergency")
    }

    func testMalformedMaintenancePlistIsANoticeAndDedupesWithTheHealthCheck() {
        var inputs = Self.healthy()
        let reason = "com.brainlayer.maintenance.plist is malformed: not a property-list dictionary"
        for job in [BrainLayerLaunchdJob.index, .backupDaily, .jsonlBackup, .maintenanceNightly, .maintenanceWeekly] {
            inputs.observations?[job]?.calendarScheduleProblem = reason
        }
        inputs.badge = .init(badgeOn: true,
            reason: "cannot inspect BrainLayer plist /Users/x/Library/LaunchAgents/com.brainlayer.maintenance.plist: Invalid file",
            activeCodes: ["job_scan_failed"],
            activeMessages: ["cannot inspect BrainLayer plist /Users/x/Library/LaunchAgents/com.brainlayer.maintenance.plist: Invalid file"],
            activeSeverities: ["critical"])
        let (snapshot, _) = Self.assertAgree(inputs, dot: false, "malformed plist")
        XCTAssertEqual(snapshot.notices.filter { $0.component == .configuration }.count, 1, "\(snapshot.attention)")
    }

    func testIssuesDedupeByIdentityNotSentence() {
        var inputs = Self.healthy()
        inputs.backups = .measured(Self.backups(db: Self.hoursAgo(40), transcripts: Self.hoursAgo(40)))
        let snapshot = BrainBarStatusSnapshot.derive(inputs)
        XCTAssertEqual(Set(snapshot.issues.map(\.id)).count, snapshot.issues.count)
        XCTAssertEqual(snapshot.attention.count, 2, "DB and transcripts are two issues: \(snapshot.attention)")
    }

    func testSameInputsGiveTheSameVerdictEveryTime() {
        var inputs = Self.healthy()
        inputs.backups = .measured(Self.backups(db: Self.hoursAgo(37)))
        XCTAssertEqual(BrainBarStatusSnapshot.derive(inputs), BrainBarStatusSnapshot.derive(inputs))
    }

    // MARK: real app surfaces

    func testRealOnePagePresentationUsesTheSnapshotHeadlineAndItems() {
        var inputs = Self.healthy()
        inputs.backups = .measured(Self.backups(db: Self.hoursAgo(37)))
        let snapshot = BrainBarStatusSnapshot.derive(inputs)
        let collector = BrainBarDashboardFixture.makeCollector(watcherHeartbeatAt: Self.now)
        let flow = DashboardFlowSummary.derive(daemon: collector.daemon, stats: collector.stats, now: Self.now)
        let hero = BrainBarHeroPresentation.derive(flow: flow, stats: collector.stats,
            backupTruth: .unavailable("fixture"), statusVerdict: snapshot.verdict)
        XCTAssertEqual(hero.healthVerdict, "Needs attention")
        XCTAssertEqual(hero.healthReason, snapshot.attention.first?.text)
        let page = BrainBarOnePagePresentation.derive(snapshotFreshness: .live(ageSeconds: 0), hero: hero,
            observability: .unreadable("fixture"), stats: collector.stats, agentActivity: collector.agentActivity,
            now: Self.now, statusVerdict: snapshot.verdict)
        XCTAssertEqual(page.attentionItems, snapshot.attention.map(\.text))
        XCTAssertEqual(page.status, snapshot.dashboardStatus)

        let calm = BrainBarStatusSnapshot.derive(Self.healthy())
        let calmHero = BrainBarHeroPresentation.derive(flow: flow, stats: collector.stats,
            backupTruth: .unavailable("fixture"), statusVerdict: calm.verdict)
        let calmPage = BrainBarOnePagePresentation.derive(snapshotFreshness: .live(ageSeconds: 0), hero: calmHero,
            observability: .unreadable("fixture"), stats: collector.stats, agentActivity: collector.agentActivity,
            now: Self.now, statusVerdict: calm.verdict)
        XCTAssertEqual(calmPage.attentionItems, [], "an unreadable observability file is not an action for Etan")
        XCTAssertNotEqual(calmPage.status.tone, .amber)
    }
}

extension ObservabilityDocument {
    /// The fixture document with these backups, generated at `generatedAt`.
    func replacingBackupsForStatusTests(_ backups: Backups, generatedAt: Date) -> Self {
        Self(schemaVersion: schemaVersion, generatedAt: generatedAt, dbPath: dbPath, windowHours: windowHours,
             stores: stores, emitters: emitters, authorUnknown: authorUnknown, backups: backups)
    }
}
