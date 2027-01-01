import AppKit
import XCTest
@testable import BrainBar

/// The card said "The conversations copy in Google Drive is late" while that copy was two hours old and checked: the check
/// was red because some session files were in no backup. And "last upload 39 h ago" never said which of Drive's two copies
/// it meant. These tests read the check as BrainLayer writes it (JSON) and expect the words themselves, not the names the
/// code gives them, so they run on the code before the change too, and fail there.
@MainActor final class BrainBarBackupWordsTests: XCTestCase {
    typealias Fixture = BrainBarDesignFixture
    typealias Check = BrainBarHealthVerdict.Check

    static let missingTitle = "Some conversations aren’t in the backup yet"
    static let lateTitle = "The conversations copy in Google Drive is late"
    static let unsureTitle = "BrainBar can’t confirm that every conversation is backed up"
    static let noneTitle = "No verified copy of your conversations on record"
    static let agent = "An agent needs to look at this."
    static let hour = 3600.0

    /// The `transcripts` check of badge-state.json, decoded as the badge reader decodes it.
    static func transcripts(ageHours: Double?, gap: String?, state: String = "red", more: String = "",
                            note: String = "some sessions are not backed up") throws -> Check {
        let age = ageHours.map { "\($0 * hour)" } ?? "null", words = gap.map { ",\"gap\":\($0)" } ?? ""
        let json = """
        {"name":"transcripts","state":"\(state)","age_s":\(age),"threshold_s":\(54 * hour),"since":null,
         "note":"\(note)","unknown_ticks":0,"blind":false\(words)\(more)}
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Check.self, from: Data(json.utf8))
    }

    static func inputs(_ transcripts: Check?, database: Check? = nil, drive: BrainBarHealthVerdict.State = .green,
                       failures: Int = 0) -> NDInputs {
        var i = Fixture.inputs(.calm), checks = Fixture.calmChecks()
        for check in [transcripts, database].compactMap({ $0 }) { checks = Fixture.replacing(checks, check) }
        checks = Fixture.replacing(checks, Fixture.check("drive_auth", drive))
        i.capture = Fixture.capture(checks, dot: checks.contains { $0.state == .red } ? .red : .green)
        i.capture.driveAuthModel = drive == .green ? .valid : .invalid
        i.capture.jsonlBackupFailures = failures
        return i
    }

    static let lateTwelve = #"{"late":true,"files":12,"tools":["Codex","Cursor"]}"#
    static let unknownThree = #"{"late":false,"files":3,"tools":["another tool"]}"#
    static let twelve = #"{"late":false,"files":12,"tools":["Codex","Cursor"]}"#
    /// The database copy of the owner's capture: 39 h old, past its amber line and far from its red one.
    static let database39 = Fixture.check("backup_offsite", .amber, age: 39 * hour, limit: 78 * hour)

    static let database90 = Fixture.check("backup_offsite", .red, age: 90 * hour, limit: 78 * hour)
    static let unknown = #"{"late":false,"files":null,"tools":[]}"#

    static func capture(_ name: String) throws -> NDInputs {
        switch name {
        case "late": inputs(try transcripts(ageHours: 60, gap: nil))
        case "missing": inputs(try transcripts(ageHours: 2, gap: twelve), database: database39)
        case "both": inputs(try transcripts(ageHours: 60, gap: lateTwelve))
        case "unconfirmed": inputs(try transcripts(ageHours: 2, gap: unknown))
        case "none": inputs(try transcripts(ageHours: nil, gap: nil, more: #","cause":"no_copy""#))
        case "nonemissing": inputs(try transcripts(ageHours: nil, gap: twelve, more: #","cause":"no_copy""#))
        case "signedout": inputs(try transcripts(ageHours: 2, gap: twelve), database: database39, drive: .red, failures: 2)
        case "bothlate": inputs(try transcripts(ageHours: 60, gap: lateTwelve), database: database90)
        case "unknown": inputs(try transcripts(ageHours: 2, gap: unknownThree))
        case "longest":
            inputs(try transcripts(ageHours: 60, gap: #"{"late":true,"files":9999999,"tools":["Antigravity","OpenCode","another tool"]}"#),
                   database: database90)
        case "database": inputs(nil, database: database39)
        default: inputs(nil)
        }
    }

    static func needs(_ i: NDInputs) -> [[String]] {
        BrainBarMenuPresenter.present(i.capture).rows.filter { $0.kind == .needsYou }.map(\.strings)
    }

    // MARK: the card

    func testFilesInNoBackupAreNotCalledALateCopy() throws {
        XCTAssertEqual(Self.needs(try Self.capture("missing")), [[Self.missingTitle, "12 files from Codex and Cursor.", Self.agent]])
        let words = BrainBarMenuPresenter.present(try Self.capture("missing").capture).rows
            .filter { $0.kind == .needsYou }.flatMap(\.strings).joined(separator: " ")
        XCTAssertFalse(words.contains("late"), words)
    }

    func testALateCopyKeepsItsSentence() throws {
        for gap in [nil, #"{"late":true,"files":12,"tools":["Codex"]}"#] {
            let row = try XCTUnwrap(Self.needs(Self.inputs(try Self.transcripts(ageHours: 60, gap: gap))).first)
            XCTAssertEqual(row.first, Self.lateTitle)
            XCTAssertTrue(row.dropFirst().first?.hasPrefix("The newest is from ") == true, "\(row)")
            XCTAssertEqual(row.contains("Not in any backup yet: 12 files from Codex."), gap != nil, "both: late first, the files not lost")
        }
    }

    /// An older BrainLayer sends no reason. With no date, or a date inside the limit, nothing proves that the copy is late.
    func testARedCopyIsLateOnlyWhenItsAgeProvesIt() throws {
        for (age, title) in [(nil, Self.unsureTitle), (2, Self.unsureTitle), (54, Self.unsureTitle), (55, Self.lateTitle)] as [(Double?, String)] {
            let row = try XCTUnwrap(Self.needs(Self.inputs(try Self.transcripts(ageHours: age, gap: nil))).first)
            XCTAssertEqual(row.first, title, "\(age.map { "\($0) h" } ?? "no date")")
        }
        let odd = Self.inputs(try Self.transcripts(ageHours: nil, gap: #"{"late":true,"files":null,"tools":[]}"#))
        XCTAssertEqual(Self.needs(odd).first?.first, Self.unsureTitle, "late without a date is no proof")
    }

    func testNoVerifiedCopyIsSaidAsWhatItIs() throws {
        XCTAssertEqual(Self.needs(try Self.capture("none")), [[Self.noneTitle, Self.agent]])
        XCTAssertEqual(Self.needs(try Self.capture("nonemissing")),
                       [[Self.noneTitle, "Not in any backup yet: 12 files from Codex and Cursor.", Self.agent]])
        XCTAssertEqual(NDPipelineState.make(try Self.capture("none")).status[.drive], .init(text: "no sessions copy", severity: .red))
        XCTAssertEqual(Self.dropdown(try Self.capture("none")), "no sessions copy")
    }

    func testACheckThatCouldNotLookEverywhereSaysThat() throws {
        XCTAssertEqual(Self.needs(try Self.capture("unconfirmed")), [[Self.unsureTitle, Self.agent]])
        let late = Self.inputs(try Self.transcripts(ageHours: 60, gap: #"{"late":true,"files":null,"tools":[]}"#))
        let row = try XCTUnwrap(Self.needs(late).first)
        XCTAssertEqual(row.first, Self.lateTitle)
        XCTAssertTrue(row.contains("BrainBar also can’t confirm that every conversation is backed up."), "\(row)")
    }

    /// Only public product names are said. Any other name, a folder's or a damaged path, is "another tool" and never shown.
    func testTheFilesAreCountedAndOnlyPublicToolsAreNamed() throws {
        let said = [
            (#""files":1,"tools":["Claude"]"#, "1 file from Claude."),
            (#""files":7,"tools":[]"#, "7 files."),
            (#""files":null,"tools":["Codex"]"#, "Some files from Codex."),
            (#""files":9,"tools":["Antigravity","Gemini","T3 Code"]"#, "9 files from Antigravity, Gemini and T3 Code."),
            (#""files":9,"tools":["Claude","Codex","Gemini","T3 Code","another tool"]"#, "9 files from Claude, Codex and 3 others."),
            (#""files":3,"tools":["another tool"]"#, "3 files from another tool."),
            (#""files":3,"tools":[".alice@example.test","/Notes/alice/file.jsonl","Codex"]"#, "3 files from Codex and another tool."),
            (#""files":2,"tools":["Salt. and, Pepper from X"]"#, "2 files from another tool."),
        ]
        for (gap, line) in said {
            let row = Self.needs(Self.inputs(try Self.transcripts(ageHours: 2, gap: "{\"late\":false,\(gap)}"))).first
            XCTAssertEqual(row, [Self.missingTitle, line, Self.agent])
        }
    }

    // MARK: badge-state.json as BrainBar reads it

    /// The file with this `transcripts` check, read back by the app's own reader.
    static func read(gap: String, note: String = "some sessions are not backed up", alert: String = "x", notes: String = "[]",
                     verdict: Bool = true) throws -> BadgeStatePresentation {
        let now = Date(timeIntervalSince1970: 1_800_000_000), at = ISO8601DateFormatter().string(from: now)
        let check = """
        {"name":"transcripts","state":"red","age_s":7200,"threshold_s":194400,"since":null,"note":"\(note)","gap":\(gap)}
        """
        let judged = """
        ,"verdict":{"dot":"red","evaluated_at":"\(at)","notes":\(notes),"checks":[\(check),
          {"name":"stores","state":"amber","age_s":60,"threshold_s":900,"since":null,"note":"slow"}]}
        """
        let json = """
        {"schema_version":1,"generated_at":"\(at)","alerts":{"state":"measured","reason":"","inputs":[],"badge_on":true,"suppressed":[],
         "active":[{"code":"\(verdict ? "outcome_transcripts" : "session_coverage_gap")","severity":"critical","message":"\(alert)"}]}\(verdict ? judged : "")}
        """
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("badge-state.json")
        try Data(json.utf8).write(to: url)
        return BadgeStateReader.read(url: url, now: now, cadence: .known(300))
    }

    /// Damage in these words costs only these words: every check still arrives, with the state it had.
    func testOddNumbersLeaveOnlyThisDetailUnconfirmed() throws {
        let odd = [
            #"{"late":false,"files":1e309,"tools":["Codex"]}"#, #"{"late":false,"files":18446744073709551616,"tools":["Codex"]}"#,
            #"{"late":false,"files":-4,"tools":["Codex"]}"#, #"{"late":false,"files":0,"tools":["Codex"]}"#,
            #"{"late":false,"files":1.5,"tools":["Codex"]}"#, #"{"late":false,"files":"4","tools":["Codex"]}"#,
            #"{"late":false,"files":10000001,"tools":["Codex"]}"#, #"{"late":false,"files":4,"tools":"Codex"}"#,
            #"{"late":false,"files":4,"tools":[4]}"#, #"{"late":false}"#, #"{"late":false,"tools":["Codex"]}"#,
            #"{"files":null,"tools":[]}"#, #"{"late":"no","files":null,"tools":[]}"#, "[]", #""x""#, "{}",
        ]
        for gap in odd {
            let badge = try Self.read(gap: gap)
            XCTAssertFalse(badge.healthVerdictUnreadable, gap)
            let verdict = try XCTUnwrap(badge.healthVerdict, gap)
            XCTAssertEqual(verdict.checks.map(\.state), [.red, .amber], gap)
            let row = Self.needs(Self.inputs(verdict.checks[0])).first
            XCTAssertEqual(row?.first, Self.unsureTitle, gap)
        }
        XCTAssertEqual(try Self.read(gap: Self.twelve).healthVerdict?.checks[0].gap?.files, 12)
    }

    /// An older BrainLayer still writes folder names into the check's note and the alerts. None of them is shown or copied.
    func testNoPrivateNameIsShownOrCopiedWhoeverWroteTheFile() throws {
        let text = "some sessions are not backed up; not in the backup: .alice@example.test 1, codex 4, /Notes/alice/x 2; alice’s own 3"
            + "; finished sessions in no archive: .alice; finished archives not sent yet: 1"
        let gap = #"{"late":false,"files":3,"tools":[".alice@example.test","alice","Codex"]}"#
        let (shown, report) = try Self.shown(gap: gap, note: text, listed: "could not be searched to the end: .alice")
        XCTAssertEqual(shown.filter { $0.lowercased().contains("alice") }, [])
        XCTAssertTrue(report.contains("3 files from Codex and another tool."), report)
        XCTAssertTrue(report.contains("transcripts: red — some sessions are not backed up\n"), "the list goes as a whole: " + report)
    }

    /// Everything the app shows or copies for a file with this check, the same text as an alert, and this note.
    static func shown(gap: String, note text: String, listed: String) throws -> (all: [String], report: String) {
        let badge = try Self.read(gap: gap, note: text, alert: "Transcript backup: " + text,
                                  notes: "[{\"code\":\"session_coverage\",\"message\":\"\(listed)\"}]")
        let verdict = try XCTUnwrap(badge.healthVerdict)
        var i = Self.inputs(verdict.checks[0])
        i.capture.verdict = BrainBarHealthVerdict(dot: .red, checks: i.capture.verdict!.checks, notes: verdict.notes, evaluatedAt: i.capture.now)
        let store = NDStore(fixture: i, page: .overview)
        let report = NDStore.reportText(store.model, verdict: i.capture.verdict, extras: [], version: "test", now: i.capture.now)
        let legacy = try Self.read(gap: gap, alert: text, verdict: false)
        // One step at a time: the compiler on GitHub gives up on one long sum.
        var all: [String] = [report, badge.reason, legacy.reason]
        all += badge.activeMessages
        all += legacy.activeMessages
        all += verdict.notes.map(\.message)
        all += NDDiagnosticsPresentation(i).lines
        for row in Self.needs(i) { all += row }
        for item in store.r1.items { all += [item.title, item.detail ?? ""] }
        return (all, report)
    }

    /// A folder's name can hold the separators of the list it stands in. Its first half can be a public name; its second half
    /// never comes out, whether the file has the newer reason beside the check (`gap`) or not.
    func testAFolderNameWithASeparatorInsideNeverLeavesItsSecondHalf() throws {
        let sure = "some sessions are not backed up"
        for separator in ["; ", ";", ", ", ",", ": ", ":", " and ", " 7 ", " 7, ", " 7; ", "\\n", "; Codex 7; "] {
            let name = "Codex" + separator + "Alice"
            for list in ["not in the backup: Cursor 4, \(name) 1", "not in the backup: \(name) 1; finished archives not sent yet: 1",
                         "finished sessions in no archive: \(name)", "left out tonight, cannot be read: \(name) 2"] {
                for gap in [Self.twelve, "null"] {
                    let (all, report) = try Self.shown(gap: gap, note: sure + "; " + list, listed: "could not be searched to the end: \(name)")
                    XCTAssertEqual(all.filter { $0.lowercased().contains("alice") }, [], list)
                    XCTAssertTrue(report.contains("transcripts: red — " + sure), report)
                }
            }
        }
    }

    func testFirstNightNoteTakesOnlyPublicNames() {
        let prefix = "new and in no backup, red tomorrow if it stays: "
        let note = prefix + "another tool 2"
        XCTAssertEqual(BrainBarPublicCoverage.words(note, listed: true), note)
        XCTAssertEqual(BrainBarPublicCoverage.words(prefix + ".alice 2", listed: true), BrainBarPublicCoverage.unconfirmed)
    }

    /// The lines of this BrainLayer stay as they are. A file without the newer reason is from one that wrote folder names: no list.
    func testAProvenListStaysAndAnOlderFilesListGoesAsAWhole() throws {
        let sure = "some sessions are not backed up"
        let line = sure + "; not in the backup: Codex 9, T3 Code 2, another tool 3; finished sessions in no archive: Cursor, Zed"
            + "; finished archives not sent yet: 1"
        let note = "files the next nights still have to look into: Claude 5; left out tonight, damaged, or not a database: another tool 1"
        let new = try Self.shown(gap: Self.twelve, note: line, listed: note)
        XCTAssertTrue(new.report.contains("transcripts: red — " + line + "\n"), new.report)
        XCTAssertTrue(new.all.contains(note), "\(new.all)")
        let old = try Self.shown(gap: "null", note: line, listed: note)
        XCTAssertTrue(old.report.contains("transcripts: red — " + sure + "\n"), old.report)
        XCTAssertEqual(old.all.filter { $0.contains("not in the backup:") }, [])
    }

    // MARK: signed out, and two copies in one row

    /// Drive signed out explains a late copy, not files that no backup holds: both rows show, and the generic one never does.
    func testDriveSignedOutDoesNotHideTheMissingFiles() throws {
        let rows = Self.needs(Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.twelve), drive: .red))
        XCTAssertEqual(rows.map(\.first), ["Google Drive is signed out", Self.missingTitle])
    }

    /// The same after two failed nights, which the reconnect row used to take for its own: the card, the report, the window
    /// and the dropdown keep the files, and reconnecting stays the first action.
    func testTwoFailedNightsWhileSignedOutDoNotHideTheMissingFiles() throws {
        let i = try Self.capture("signedout"), store = NDStore(fixture: i, page: .overview)
        let rows = BrainBarMenuPresenter.present(i.capture).rows
        XCTAssertEqual(rows.filter { $0.kind == .needsYou }.map(\.strings.first), ["Google Drive is signed out", Self.missingTitle])
        XCTAssertEqual(rows.compactMap(\.action?.kind).first, .reconnectDrive)
        XCTAssertEqual(store.r1.items.prefix(2).map(\.title), ["Google Drive is signed out", Self.missingTitle], "the window and the dropdown")
        XCTAssertEqual(store.r1.items.filter { $0.title == "Google Drive is signed out" }.count, 1)
        let missing = try XCTUnwrap(store.r1.items.first { $0.title == Self.missingTitle })
        XCTAssertEqual(missing.menuDetail ?? missing.detail, "12 files from Codex and Cursor. " + Self.agent)
        let report = NDStore.reportText(store.model, verdict: i.capture.verdict, extras: [], version: "test", now: i.capture.now)
        XCTAssertTrue(report.contains(Self.missingTitle + "\n12 files from Codex and Cursor."), report)
    }

    /// One action, one row: the second copy's fault is a detail of it, in the card, the dropdown and the report.
    func testTwoLateCopiesShareARowAndLoseNothing() throws {
        let i = try Self.capture("bothlate"), rows = Self.needs(i)
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows[0].first, "The Google Drive copy is late")
        XCTAssertEqual(Array(rows[0].suffix(3)), ["The conversations copy is late too.", "Not in any backup yet: 12 files from Codex and Cursor.", Self.agent])
        let item = try XCTUnwrap(NDStore(fixture: i, page: .overview).r1.items.first)
        XCTAssertTrue((item.menuDetail ?? item.detail)?.contains("Not in any backup yet: 12 files from Codex and Cursor.") == true, "\(item)")
        let unsure = Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.unknown), database: Self.database90)
        XCTAssertEqual(Self.needs(unsure).first?.suffix(2), ["BrainBar also can’t confirm that every conversation is backed up.", Self.agent])
        let none = Self.inputs(try Self.transcripts(ageHours: nil, gap: nil, more: #","cause":"no_copy""#), database: Self.database90)
        XCTAssertEqual(Self.needs(none).first?.suffix(2), ["There is also no verified copy of your conversations.", Self.agent])
    }

    /// Each situation in one line: the card, the report's own check line and the dropdown's Backups value. The check lines are
    /// the ones BrainLayer writes for these cases (tests/test_public_coverage.py holds their rules).
    func testEverySituationInOneTable() throws {
        let sure = "some sessions are not backed up", unsure = "it could not be confirmed that every session is backed up"
        let counted = sure + "; not in the backup: Codex 9, Cursor 3", hours = { NDFormat.ageText($0 * Self.hour) + " ago" }
        let none = #","cause":"no_copy""#, late = "newest verified copy 60.0 h old (amber after 30.0 h, red after 54.0 h)"
        let never = unsure + "; session coverage was never measured, though the transcript backup ran"
        let table: [(String, NDInputs, [[String]], String, String)] = [
            ("fresh gap", Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.twelve, note: counted), database: Self.database39),
             [[Self.missingTitle, "12 files from Codex and Cursor."]], counted, "not all sessions"),
            ("old gap", Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.unknown, note: unsure + "; session coverage was last measured 120 hours ago")),
             [[Self.unsureTitle]], unsure + "; session coverage was last measured 120 hours ago", "sessions unchecked"),
            ("no measurement", Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.unknown, note: never)),
             [[Self.unsureTitle]], never, "sessions unchecked"),
            ("no verified copy", Self.inputs(try Self.transcripts(ageHours: nil, gap: nil, more: none, note: "no verified copy on record")),
             [[Self.noneTitle]], "no verified copy on record", "no sessions copy"),
            ("late copy", Self.inputs(try Self.transcripts(ageHours: 60, gap: nil, note: late)),
             [[Self.lateTitle]], late, "sessions " + hours(60)),
            ("signed out, missing files",
             Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.twelve, note: counted), database: Self.database39, drive: .red, failures: 2),
             [["Google Drive is signed out"], [Self.missingTitle, "12 files from Codex and Cursor."]], counted, "database " + hours(39)),
            ("both copies late",
             Self.inputs(try Self.transcripts(ageHours: 60, gap: Self.lateTwelve, note: sure + "; " + late + "; not in the backup: Codex 9, Cursor 3"),
                         database: Self.database90),
             [["The Google Drive copy is late", "The conversations copy is late too.", "Not in any backup yet: 12 files from Codex and Cursor."]],
             sure + "; " + late + "; not in the backup: Codex 9, Cursor 3", "database " + hours(90)),
            ("unknown tool only",
             Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.unknownThree, note: sure + "; not in the backup: another tool 3")),
             [[Self.missingTitle, "3 files from another tool."]], sure + "; not in the backup: another tool 3", "not all sessions"),
        ]
        for (name, i, cards, line, value) in table {
            let rows = Self.needs(i), store = NDStore(fixture: i, page: .overview)
            XCTAssertEqual(rows.map(\.first), cards.map(\.first), name)
            for (row, card) in zip(rows, cards) { XCTAssertEqual(card.filter { !row.contains($0) }, [], name) }
            let report = NDStore.reportText(store.model, verdict: i.capture.verdict, extras: [], version: "test", now: i.capture.now)
            XCTAssertTrue(report.contains("transcripts: red — " + line + "\n"), name + report)
            XCTAssertEqual(Self.dropdown(i), value, name)
            let items = store.r1.items.map { [$0.title, $0.menuDetail ?? $0.detail].compactMap { $0 }.joined(separator: " / ") }
            print("SITUATION | \(name) | \(rows.map { $0.filter { $0 != Self.agent }.joined(separator: " / ") }.joined(separator: " + ")) | \(line) | \(Self.dropdown(i) ?? "-") | \(items.joined(separator: " + "))")
        }
    }

    static func dropdown(_ i: NDInputs) -> String? { NDStore(fixture: i, page: .overview).r1.menuRows.first { $0.kind == .backups }?.value }

    // MARK: the other places that say it

    func testTheWindowTheNotificationAndTheReportSayWhatTheCardSays() throws {
        let i = try Self.capture("missing"), store = NDStore(fixture: i, page: .overview)
        let item = try XCTUnwrap(store.r1.items.first { $0.concerns.contains("transcripts") })
        XCTAssertEqual([item.title, item.detail], [Self.missingTitle, "12 files from Codex and Cursor. " + Self.agent])
        XCTAssertEqual(item.menuTitle ?? item.title, Self.missingTitle, "the dropdown")
        XCTAssertEqual(BrainBarMenuPresenter.notificationFaults(i.capture).map(\.title), [Self.missingTitle])
        let report = NDStore.reportText(store.model, verdict: i.capture.verdict, extras: [], version: "test", now: i.capture.now)
        XCTAssertTrue(report.contains(Self.missingTitle + "\n12 files from Codex and Cursor."), report)
        XCTAssertFalse(report.contains(Self.lateTitle), report)
    }

    /// While the next database backup waits for room, the window gives the conversations their own row: the same words.
    func testTheRowBesideAWaitingBackupSaysTheSame() throws {
        var i = Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.twelve),
                            database: Fixture.check("backup_offsite", .red, age: 90 * Self.hour, limit: 78 * Self.hour))
        let waiting = "job_alert:backup waiting behind the heavy-work gate since 2026-11-30T03:44:36+02:00"
            + ": disk space needs 59.120 GiB, has 45.892 GiB (peak plus 40 GiB host floor)"
        i.backupWaiting = try XCTUnwrap(BrainBarBackupWaiting(waiting))
        let items = NDStore(fixture: i, page: .backups).r1.items
        let item = try XCTUnwrap(items.first { $0.concerns == ["transcripts"] })
        XCTAssertEqual([item.title, item.detail], [Self.missingTitle, "12 files from Codex and Cursor."])
    }

    // MARK: Google Drive's line

    /// The line names its copy, and in red it names the copy that is red: never the database's age for the conversations' fault.
    func testDrivesLineNamesTheCopyItMeans() throws {
        func line(_ i: NDInputs) -> NDPipelineState.Status? { NDPipelineState.make(i).status[.drive] }
        func ago(_ hours: Double) -> String { NDFormat.ageText(hours * Self.hour) + " ago" }
        XCTAssertEqual(line(try Self.capture("good"))?.text, "database " + ago(3))
        XCTAssertEqual(line(Self.inputs(nil, database: Self.database39)), .init(text: "database " + ago(39), severity: .orange))
        XCTAssertEqual(line(try Self.capture("missing")), .init(text: "not all sessions", severity: .red))
        XCTAssertEqual(line(try Self.capture("late")), .init(text: "sessions " + ago(60), severity: .red))
        XCTAssertEqual(line(try Self.capture("both")), .init(text: "sessions " + ago(60), severity: .red))
        XCTAssertEqual(line(try Self.capture("unconfirmed")), .init(text: "sessions unchecked", severity: .red))
        let amber = Self.inputs(try Self.transcripts(ageHours: 39, gap: nil, state: "amber"))
        XCTAssertEqual(line(amber), .init(text: "sessions " + ago(39), severity: .orange))
        let databaseRed = Self.inputs(try Self.transcripts(ageHours: 2, gap: Self.twelve),
                                      database: Fixture.check("backup_offsite", .red, age: 90 * Self.hour, limit: 78 * Self.hour))
        XCTAssertEqual(line(databaseRed), .init(text: "database " + ago(90), severity: .red))
        var stale = Fixture.inputs(.notConfirmed)
        XCTAssertTrue(line(stale)?.text.hasPrefix("database ") == true, line(stale)?.text ?? "nil")
        stale.capture = Self.inputs(nil, drive: .red).capture
        XCTAssertEqual(line(stale)?.text, "signed out", "Drive's own fault keeps its word")
    }

    /// The dropdown's Backups row says what Drive's line says: beside "aren’t in the backup yet" it read "Drive 39 h ago".
    func testTheDropdownNamesTheSameCopy() throws {
        XCTAssertEqual(Self.dropdown(try Self.capture("missing")), "not all sessions")
        XCTAssertEqual(Self.dropdown(try Self.capture("unconfirmed")), "sessions unchecked")
        XCTAssertEqual(Self.dropdown(try Self.capture("late")), "sessions " + NDFormat.ageText(60 * Self.hour) + " ago")
        XCTAssertEqual(Self.dropdown(Self.inputs(nil, database: Self.database39)), "database " + NDFormat.ageText(39 * Self.hour) + " ago",
                       "the database copy alone: Drive holds two, so the line names it")
        let out = NDStore(fixture: try Self.capture("signedout"), page: .overview).r1
        XCTAssertEqual(out.items.first?.menuDetail, "Last database upload " + NDFormat.ageText(39 * Self.hour) + " ago.", "one age, one copy, twice")
        XCTAssertEqual(Self.dropdown(try Self.capture("signedout")), "database " + NDFormat.ageText(39 * Self.hour) + " ago")
    }

    // MARK: pictures

    /// `BRAINBAR_BACKUP_WORDS_RENDER_DIR` names a directory: the card and the window, light and dark, for each state.
    func testRenderTheCardInEveryState() throws {
        guard let path = ProcessInfo.processInfo.environment["BRAINBAR_BACKUP_WORDS_RENDER_DIR"], !path.isEmpty else {
            throw XCTSkip("set BRAINBAR_BACKUP_WORDS_RENDER_DIR to render")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for (suffix, appearance) in NDRenderHarness.appearances {
            for name in ["late", "missing", "unconfirmed", "none", "signedout", "bothlate", "unknown", "longest", "database"] {
                let store = NDStore(fixture: try Self.capture(name), page: .overview)
                _ = try NDRenderHarness.menu(store, name: "card-\(name)-\(suffix)", appearance: appearance, in: directory)
                _ = try NDRenderHarness.window(store, name: "window-\(name)-\(suffix)", appearance: appearance, in: directory)
            }
        }
    }
}
