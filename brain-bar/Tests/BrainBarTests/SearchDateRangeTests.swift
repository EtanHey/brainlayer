import SQLite3
import XCTest
@testable import BrainBar

/// What a date in a search means, against the cases the Python helper is tested with too.
final class SearchDateRangeTests: XCTestCase {
    private struct Cases: Decodable {
        struct Ends: Decodable { let from, to, first, last: String? }
        struct Stored: Decodable { let value: String?; let inside: Bool }
        let zone: String
        let ends: [Ends]
        let wrong: [String]
        let day: String
        let stored: [Stored]
        struct Exact: Decodable { let from, to: String; let stored: [Stored] }
        let exact: [Exact]
    }

    private var cases: Cases!
    private var zone: TimeZone!
    private var path = ""
    private var db: BrainDatabase!
    private var previousTZ: String?

    override func setUpWithError() throws {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<4 { root.deleteLastPathComponent() }
        cases = try JSONDecoder().decode(
            Cases.self, from: Data(contentsOf: root.appendingPathComponent("tests/fixtures/date_range/cases.json"))
        )
        zone = try XCTUnwrap(TimeZone(identifier: cases.zone))
        // SQLite reads a stored local time with the C library's clock.
        previousTZ = ProcessInfo.processInfo.environment["TZ"]
        setenv("TZ", cases.zone, 1)
        tzset()
        path = brainBarTestTemporaryPath() + "date-range-\(UUID().uuidString).db"
        db = BrainDatabase(path: path)
    }

    override func tearDown() {
        if let previousTZ { setenv("TZ", previousTZ, 1) } else { unsetenv("TZ") }
        tzset()
        db.close()
        removeBrainBarTestDatabase(path)
    }

    func testEnds() throws {
        for ends in cases.ends {
            guard let last = ends.last else {
                XCTAssertThrowsError(try SearchDateRange(from: ends.from, to: ends.to, timeZone: zone)) {
                    XCTAssertTrue($0.localizedDescription.contains("is after date_to"), $0.localizedDescription)
                }
                continue
            }
            let range = try XCTUnwrap(SearchDateRange(from: ends.from, to: ends.to, timeZone: zone))
            XCTAssertEqual(range.first, ends.first, String(describing: ends))
            XCTAssertEqual(range.last, last, String(describing: ends))
            XCTAssertEqual(try SearchDateRange(from: range.first, to: range.last, timeZone: zone), range)
        }
        XCTAssertNil(try SearchDateRange(from: nil, to: nil))
    }

    func testAWrongDateIsNamed() {
        for text in cases.wrong {
            XCTAssertThrowsError(try SearchDateRange(from: text, to: nil, timeZone: zone), text) {
                XCTAssertTrue($0.localizedDescription.hasPrefix(
                    "date_from must be a day (2026-12-20) or a time (2026-12-20T14:30), not "
                ), $0.localizedDescription)
            }
            XCTAssertThrowsError(try SearchDateRange(from: nil, to: text, timeZone: zone), text) {
                XCTAssertTrue($0.localizedDescription.hasPrefix("date_to must be a day"), $0.localizedDescription)
            }
        }
    }

    /// One note for each way a time has been stored, around both ends of one day.
    private func addNotes(_ stored: [Cases.Stored]) throws -> Set<String> {
        for (index, note) in stored.enumerated() {
            try db.insertChunk(
                id: "note-\(index)", content: "synthetic words number\(index)", sessionId: "s", project: "p",
                contentType: "note", importance: 5
            )
            try db.withSQLiteHandleForTesting { (handle: OpaquePointer) in
                var stmt: OpaquePointer?
                XCTAssertEqual(
                    sqlite3_prepare_v2(handle, "UPDATE chunks SET created_at = ? WHERE id = ?", -1, &stmt, nil), SQLITE_OK
                )
                defer { sqlite3_finalize(stmt) }
                let copied = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
                if let value = note.value { sqlite3_bind_text(stmt, 1, value, -1, copied) }
                sqlite3_bind_text(stmt, 2, "note-\(index)", -1, copied)
                XCTAssertEqual(sqlite3_step(stmt), SQLITE_DONE)
            }
        }
        return Set(stored.indices.filter { stored[$0].inside }.map { "note-\($0)" })
    }

    private func found(_ query: String, _ range: SearchDateRange?, tag: String? = nil) throws -> Set<String> {
        Set(try db.search(query: query, limit: 50, tag: tag, created: range).compactMap { $0["chunk_id"] as? String })
    }

    func testBrainBarsOwnSearchKeepsExactlyTheNotesOfTheDay() throws {
        let inside = try addNotes(cases.stored)
        let day = try SearchDateRange(from: cases.day, to: cases.day, timeZone: zone)
        XCTAssertEqual(try found("synthetic", day), inside)
        XCTAssertEqual(try found("nthet", day), inside, "part of a word goes to the trigram index")
        XCTAssertEqual(try found("synthetic", nil).count, cases.stored.count)
        for (index, note) in cases.stored.enumerated() {
            XCTAssertEqual(try found("note-\(index)", day), note.inside ? ["note-\(index)"] : [], "\(note)")
        }
    }

    func testFractionsAndImpossibleDays() throws {
        for (number, exact) in cases.exact.enumerated() {
            db.close()
            removeBrainBarTestDatabase(path)
            path = brainBarTestTemporaryPath() + "date-range-\(number)-\(UUID().uuidString).db"
            db = BrainDatabase(path: path)
            let inside = try addNotes(exact.stored)
            let range = try SearchDateRange(from: exact.from, to: exact.to, timeZone: zone)
            XCTAssertEqual(try found("synthetic", range), inside, "\(exact.from) to \(exact.to)")
            for (index, note) in exact.stored.enumerated() {
                XCTAssertEqual(try found("note-\(index)", range), note.inside ? ["note-\(index)"] : [], "\(note)")
            }
        }
    }

    func testAnEndThatWasReadOnceIsNeverRefused() throws {
        for name in ["Asia/Jerusalem", "America/New_York", "Pacific/Kiritimati", "GMT"] {
            let zone = try XCTUnwrap(TimeZone(identifier: name))
            for (from, to) in [
                ("1900-01-01", "1900-01-01"), ("2999-12-31", "2999-12-31"), ("1900-01-01T00:00", "2999-12-31T23:59"),
            ] {
                let range = try XCTUnwrap(SearchDateRange(from: from, to: to, timeZone: zone))
                XCTAssertEqual(try SearchDateRange(from: range.first, to: range.last, timeZone: zone), range, name)
            }
        }
    }

    func testDateWorksTogetherWithTheOtherFilters() throws {
        for (id, tag, created) in [
            ("a", "wanted", "2026-12-20T09:00:00Z"), ("b", "wanted", "2026-12-01T09:00:00Z"),
            ("c", "other", "2026-12-20T09:00:00Z"),
        ] {
            try db.insertChunk(
                id: id, content: "synthetic words", sessionId: "s", project: "p", contentType: "note", importance: 5,
                tags: "[\"\(tag)\"]", createdAt: created
            )
        }
        let day = try SearchDateRange(from: cases.day, to: nil, timeZone: zone)
        let rows = try db.search(
            query: "synthetic", limit: 5, project: "p", source: nil, tag: "wanted", importanceMin: 5, created: day
        )
        XCTAssertEqual(rows.compactMap { $0["chunk_id"] as? String }, ["a"])
    }

    // MARK: brain_search

    private let helper = RecordingHybridSearchClient(response: HybridSearchResponse(
        text: "helper answer", metadata: ["structuredContent": ["total": 1, "results": [["chunk_id": "x"]]]]
    ))

    private func call(_ router: MCPRouter, _ arguments: [String: Any]) throws -> (text: String, isError: Bool) {
        let response = router.handle([
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": arguments] as [String: Any],
        ])
        let result = try XCTUnwrap(response["result"] as? [String: Any], String(describing: response))
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        return (content.first?["text"] as? String ?? "", result["isError"] as? Bool == true)
    }

    func testTheHelperGetsBothEndsAlreadyRead() throws {
        let router = MCPRouter(profile: "core", hybridSearchClient: helper)
        router.setDatabase(db)
        XCTAssertFalse(try call(router, ["query": "synthetic", "date_from": cases.day, "date_to": cases.day]).isError)
        let day = try XCTUnwrap(SearchDateRange(from: cases.day, to: cases.day))
        XCTAssertEqual(helper.requests.first?["date_from"] as? String, day.first)
        XCTAssertEqual(helper.requests.first?["date_to"] as? String, day.last)

        XCTAssertFalse(try call(router, ["query": "synthetic", "date_from": NSNull()]).isError)
        XCTAssertNil(helper.requests.last?["date_from"])
        XCTAssertNil(helper.requests.last?["date_to"])
    }

    private func route(_ router: MCPRouter, _ arguments: [String: Any]) throws -> (text: String, meta: [String: Any]) {
        let response = router.handle([
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": arguments] as [String: Any],
        ])
        let result = try XCTUnwrap(response["result"] as? [String: Any], String(describing: response))
        let text = (result["content"] as? [[String: Any]])?.first?["text"] as? String
        return (text ?? "", try XCTUnwrap(result["_meta"] as? [String: Any]))
    }

    /// An older helper drops the dates and, on some routes, the tag. It then answers with any note.
    func testALimitedAnswerIsTrustedOnlyWhenTheHelperConfirmsTheSameLimits() throws {
        for (id, created) in [("a", "2026-12-20T09:00:00Z"), ("b", "2026-11-01T09:00:00Z")] {
            try db.insertChunk(
                id: id, content: "synthetic words of \(id)note", sessionId: "s", project: "p", contentType: "note",
                importance: 5, tags: "[\"\(id)tag\"]", createdAt: created
            )
        }
        let day = try XCTUnwrap(SearchDateRange(from: cases.day, to: nil))
        let november = ["total": 1, "results": [["chunk_id": "b", "snippet": "helper november"]]] as [String: Any]
        let first: Any = day.first ?? "", none: Any = NSNull()
        let dated: [String: Any] = ["date_from": cases.day], tagged: [String: Any] = ["tag": "atag"]
        for (limit, limits, trusted) in [
            (dated, nil, false), (dated, [none, none, none], false), (dated, [none, first], false),
            (dated, [none, "2026-12-01T00:00:00Z", none], false), (dated, [none, first, first], false),
            (dated, [none, first, none], true),
            (tagged, nil, false), (tagged, [none, none, none], false), (tagged, ["btag", none, none], false),
            (tagged, ["atag", none, none], true),
            (dated.merging(tagged) { $1 }, ["atag", none, none], false),
            (dated.merging(tagged) { $1 }, ["atag", first, none], true),
        ] as [([String: Any], [Any]?, Bool)] {
            var metadata: [String: Any] = ["structuredContent": november]
            metadata["limits"] = limits
            let client = RecordingHybridSearchClient(response: HybridSearchResponse(text: "helper", metadata: metadata))
            let router = MCPRouter(profile: "core", hybridSearchClient: client)
            router.setDatabase(db)
            let answer = try route(router, limit.merging(["query": "synthetic"]) { $1 })
            XCTAssertEqual(client.requests.count, 1)
            XCTAssertEqual(answer.meta["s"] as? String, trusted ? "h" : "l", "\(limit) \(String(describing: limits))")
            XCTAssertEqual(answer.meta["why"] as? String, trusted ? nil : "helper_no_limits")
            XCTAssertEqual(answer.text.contains("anote"), !trusted, answer.text)
            XCTAssertEqual(answer.text.contains("november"), trusted, answer.text)
            XCTAssertFalse(answer.text.contains("bnote"), answer.text)
            // Without a date or a tag every helper is as good as before.
            XCTAssertEqual(try route(router, ["query": "synthetic"]).meta["s"] as? String, "h")
        }
    }

    func testHistoryNeedsSourceAndImportanceConfirmation() throws {
        let day = try XCTUnwrap(SearchDateRange(from: cases.day, to: cases.day))
        let old: [Any] = ["atag", try XCTUnwrap(day.first), try XCTUnwrap(day.last)]
        let all: [String: Any] = [
            "tag": "atag", "date_from": cases.day, "date_to": cases.day, "source": "whatsapp", "importance_min": 9,
        ]
        let casesToCheck: [([String: Any], [Any]?, Bool)] = [
            ([:], nil, true), (["source": "all"], nil, true),
            (["source": "whatsapp"], nil, false), (["importance_min": 9], nil, false),
            (all, old, false), (all, old + ["claude_code", 9.0], false),
            (all, old + ["whatsapp", 8.0], false), (all, old + ["whatsapp", 9.0], true),
        ]
        for (filters, limits, trusted) in casesToCheck {
            var metadata: [String: Any] = ["structuredContent": ["total": 1, "results": [["chunk_id": "b", "snippet": "helper"]]] as [String: Any]]
            metadata["limits"] = limits
            let client = RecordingHybridSearchClient(response: HybridSearchResponse(text: "helper", metadata: metadata))
            let router = MCPRouter(profile: "core", hybridSearchClient: client)
            router.setDatabase(db)
            let answer = try route(router, filters.merging(["query": "history of cobalt"]) { $1 })
            XCTAssertEqual(answer.meta["s"] as? String, trusted ? "h" : "l", "\(filters)")
            XCTAssertEqual(answer.meta["why"] as? String, trusted ? nil : "helper_no_limits")
        }
    }

    func testACutAnswerToADateSaysSo() throws {
        let day = try XCTUnwrap(SearchDateRange(from: cases.day, to: nil))
        for (cut, detail) in [(true, "compact"), (false, "compact"), (true, "full")] {
            var structured: [String: Any] = ["total": 1, "results": [["chunk_id": "x", "snippet": "found"]]]
            if cut { structured["fts_incomplete"] = true }
            let client = RecordingHybridSearchClient(response: HybridSearchResponse(
                text: "the helper's own text", metadata: [
                    "structuredContent": structured, "limits": [NSNull(), day.first ?? "", NSNull()] as [Any],
                ]
            ))
            let router = MCPRouter(profile: "core", hybridSearchClient: client)
            router.setDatabase(db)
            let answer = try route(router, ["query": "synthetic", "date_from": cases.day, "detail": detail])
            XCTAssertEqual(answer.meta as? [String: String], ["s": "h"])
            XCTAssertEqual(answer.text.contains("Word search stopped early. Results may be incomplete."), cut, answer.text)
        }
    }

    func testPartialTagSearchKeepsOneNoticeThroughReformattingAndLocalRetry() throws {
        let notice = "Results may be incomplete, so try a narrower tag or date range."
        try db.insertChunk(
            id: "local", content: "lemon from local store", sessionId: "s", project: "p", contentType: "note",
            importance: 5, tags: "[\"common\"]"
        )
        for detail in ["compact", "full"] {
            for empty in [false, true] {
                let rows = empty ? [] : [["chunk_id": "x", "snippet": "helper hit"]]
                let fields: [String: Any] = [
                    "total": rows.count, "results": rows, "search_mode": "hybrid",
                    "degraded": true, "degrade_reason": "incomplete_filter", "notice": notice,
                ]
                let client = RecordingHybridSearchClient(response: HybridSearchResponse(
                    text: (empty ? "No results found." : "helper hit") + "\n" + notice,
                    metadata: ["structuredContent": fields, "limits": ["common", NSNull(), NSNull()] as [Any]]
                ))
                let router = MCPRouter(profile: "core", hybridSearchClient: client)
                router.setDatabase(db)
                let args: [String: Any] = ["query": "citrus", "tag": "common", "detail": detail]
                let answer = try route(router, args)
                XCTAssertEqual(answer.meta["s"] as? String, empty ? "l" : "h")
                XCTAssertEqual(answer.text.contains("helper hit"), !empty, answer.text)
                XCTAssertTrue(answer.text.hasSuffix(notice), answer.text)
                XCTAssertEqual(answer.text.components(separatedBy: notice).count, 2)
                if empty {
                    let full = try route(router, ["query": "lemon", "tag": "common", "num_results": 1])
                    XCTAssertTrue(full.text.contains("lemon from local store"), full.text)
                    XCTAssertFalse(full.text.contains(notice), full.text)
                }
            }
        }
    }

    func testAWrongDateIsAnErrorBeforeAnySearch() throws {
        let router = MCPRouter(profile: "core", hybridSearchClient: helper)
        router.setDatabase(db)
        for (arguments, expected) in [
            (["date_from": "last week"], "date_from must be a day (2026-12-20)"),
            (["date_to": ""], "date_to must be a day (2026-12-20)"),
            (["date_from": "2026-12-21", "date_to": "2026-12-20"], "is after date_to"),
            (["date_from": 20_261_220], "date_from must be a string"),
            (["date_to": String(repeating: "2", count: 41)], "exceeds maxLength 40"),
        ] as [([String: Any], String)] {
            let answer = try call(router, arguments.merging(["query": "synthetic"]) { $1 })
            XCTAssertTrue(answer.isError && answer.text.contains(expected), answer.text)
        }
        XCTAssertTrue(helper.requests.isEmpty)
    }

    func testBrainBarsOwnAnswerAndAnUnreadSearchRespectTheDates() throws {
        for (id, created) in [("a", "2026-12-20T09:00:00Z"), ("b", "2026-12-01T09:00:00Z")] {
            try db.insertChunk(
                id: id, content: "synthetic words of \(id)note", sessionId: "s", project: "p", contentType: "note",
                importance: 5, createdAt: created
            )
        }
        _ = try db.upsertSubscription(agentID: "agent", tags: [])
        let router = MCPRouter(profile: "core")
        router.setDatabase(db)
        for extra in [[:], ["agent_id": "agent", "unread_only": true]] as [[String: Any]] {
            let answer = try call(
                router, extra.merging(["query": "synthetic", "date_from": "2026-12-10", "date_to": "2026-12-24"]) { $1 }
            )
            XCTAssertFalse(answer.isError, answer.text)
            XCTAssertTrue(answer.text.contains("anote") && !answer.text.contains("bnote"), answer.text)
        }
    }

    /// A default agent sees only this list, so it has to say how a date is read, inside the ratified budget
    /// that `testCoreToolsListStaysWithinBootBudget` keeps.
    func testTheDefaultToolListSaysHowADateIsRead() throws {
        for profile in ["core", "full"] {
            let response = MCPRouter(profile: profile).handle(["jsonrpc": "2.0", "id": 1, "method": "tools/list"])
            let tools = try XCTUnwrap((response["result"] as? [String: Any])?["tools"] as? [[String: Any]])
            let search = try XCTUnwrap(tools.first { $0["name"] as? String == "brain_search" })
            let schema = try XCTUnwrap(search["inputSchema"] as? [String: Any])
            let properties = try XCTUnwrap(schema["properties"] as? [String: [String: Any]])
            XCTAssertEqual(
                properties["date_from"]?["description"] as? String,
                "Day (2026-12-20) or time on this Mac's clock; both ends included"
            )
            XCTAssertEqual(properties["date_to"]?["type"] as? String, "string")
            XCTAssertEqual(schema["required"] as? [String], ["query"])
            if profile == "core" {
                let bytes = try JSONSerialization.data(withJSONObject: tools, options: [.sortedKeys]).count
                print("core tools/list bytes=\(bytes)")
            }
        }
    }
}
