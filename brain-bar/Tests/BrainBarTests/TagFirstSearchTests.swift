import SQLite3
import XCTest
@testable import BrainBar

/// A search with a tag starts from the notes that hold both the words and the tag, and must answer
/// exactly like the ranked statement it stands in for.
final class TagFirstSearchTests: XCTestCase {
    private var path = ""
    private var db: BrainDatabase!

    override func setUp() {
        path = brainBarTestTemporaryPath() + "tag-first-\(UUID().uuidString).db"
        db = BrainDatabase(path: path)
    }

    override func tearDown() {
        db.close()
        removeBrainBarTestDatabase(path)
    }

    private struct Answer: Equatable {
        var ids: [String]
        var scores: [Double]
        var incomplete: BrainDatabase.SearchOutcome.Incomplete?
    }

    private func answer(
        _ query: String, tag: String, limit: Int = 5, project: String? = nil, source: String? = nil,
        importanceMin: Double? = nil, hidden: Bool = false, timeLimit: TimeInterval? = nil
    ) throws -> Answer {
        let found = try db.search(
            query: query, limit: limit, project: project, source: source, tag: tag, importanceMin: importanceMin,
            subscriber: nil, unreadOnly: false, includeHiddenSourceClasses: hidden, timeLimit: timeLimit
        )
        return Answer(
            ids: found.rows.compactMap { $0["chunk_id"] as? String },
            scores: found.rows.compactMap { $0["score"] as? Double },
            incomplete: found.incomplete
        )
    }

    /// The answer of the one ranked statement.
    private func ranked(_ body: () throws -> Answer) rethrows -> Answer {
        let usual = db.tagFirstRowLimit
        db.tagFirstRowLimit = -1
        defer { db.tagFirstRowLimit = usual }
        return try body()
    }

    private func pageVisits(_ body: () throws -> Answer) throws -> (answer: Answer, visits: Int) {
        func total() throws -> Int {
            try db.withSQLiteHandleForTesting { (handle: OpaquePointer) -> Int in
                [SQLITE_DBSTATUS_CACHE_HIT, SQLITE_DBSTATUS_CACHE_MISS].reduce(0) { sum, counter in
                    var now: Int32 = 0, peak: Int32 = 0
                    sqlite3_db_status(handle, counter, &now, &peak, 0)
                    return sum + Int(now)
                }
            }
        }
        let before = try total()
        let found = try body()
        return (found, try total() - before)
    }

    /// `rows` notes in one write: the tests need many and `insertChunk` refreshes statistics each time.
    private func insert(_ rows: [(id: String, content: String, tags: String, project: String, importance: Int)]) {
        let values = rows.map { row in
            let text = [row.id, row.content, row.tags, row.project].map { "'" + $0.replacingOccurrences(of: "'", with: "''") + "'" }
            return "(\(text[0]), \(text[1]), '{}', 'brainbar', \(text[3]), 'note', \(row.importance), 's', \(text[2]), '', '', '2026-01-01T00:00:00Z', \(text[0]), '\(row.importance % 2 == 0 ? "mcp" : "claude_code")', 'active')"
        }
        db.exec("""
            INSERT INTO chunks (id, content, metadata, source_file, project, content_type, importance, conversation_id,
                                tags, summary, preview_text, created_at, brick_id, source, status)
            VALUES \(values.joined(separator: ",\n"))
        """)
    }

    func testRareTagWithACommonWordDoesNotReadEveryNoteWithTheWord() throws {
        insert((0..<600).map { ("n\($0)", "timeout note \($0) " + String(repeating: "filler ", count: $0 % 40), $0 == 597 ? "[\"fix\"]" : "[\"other\"]", "p", 5) })
        _ = try answer("timeout", tag: "other")

        let now = try pageVisits { try answer("timeout", tag: "fix") }
        let before = try pageVisits { try ranked { try answer("timeout", tag: "fix") } }

        XCTAssertEqual(now.answer.ids, ["n597"])
        XCTAssertEqual(now.answer, before.answer)
        // Work, not time. The ranked statement reads each of the 600 notes at least once.
        print("page visits: \(now.visits) from the tag, \(before.visits) from the ranking")
        XCTAssertGreaterThan(before.visits, 600)
        XCTAssertLessThan(now.visits, 300)
    }

    func testWholeNumberTagUsesIndexForCommonWord() throws {
        insert((0..<600).map { ("n\($0)", "timeout note", #"["other"]"#, "p", 5) })
        insert([
            ("plain", "timeout note", "[2026]", "p", 5),
            ("string", "timeout note", #"["2026"]"#, "p", 5),
            ("escaped", "timeout note", #"["20\u00326"]"#, "p", 5),
            ("longer", "timeout note", "[12026]", "p", 5),
        ])
        _ = try answer("timeout", tag: "other")
        for query in ["timeout", "imeo"] {
            let fast = try pageVisits { try answer(query, tag: "2026") }
            let slow = try pageVisits { try ranked { try answer(query, tag: "2026") } }
            XCTAssertEqual(Set(fast.answer.ids), ["plain", "string", "escaped"])
            XCTAssertEqual(fast.answer, slow.answer)
            XCTAssertGreaterThan(slow.visits, 600)
            XCTAssertLessThan(fast.visits, slow.visits / 2)
        }
    }

    func testRareSlashTagUsesTheIndexForBothSpellings() throws {
        insert((0..<600).map { ("n\($0)", "timeout note", #"["other"]"#, "p", 5) })
        insert([
            ("literal", "timeout note", #"["area/api"]"#, "p", 5),
            ("escaped", "timeout note", #"["area\/api"]"#, "p", 5),
            ("mixed", "timeout note", #"["area\/api/v2"]"#, "p", 5),
        ])
        let result = try pageVisits { try answer("timeout", tag: "area/api") }
        XCTAssertEqual(Set(result.answer.ids), ["literal", "escaped"])
        XCTAssertLessThan(result.visits, 300)
        XCTAssertEqual(Set(try answer("imeo", tag: "area/api").ids), ["literal", "escaped"])
        XCTAssertEqual(try answer("imeo", tag: "area/api/v2").ids, ["mixed"])
    }

    private func installTagIndex() {
        db.exec("CREATE TABLE chunk_tags(chunk_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY(chunk_id,tag))")
        db.exec("CREATE INDEX idx_chunk_tags_tag ON chunk_tags(tag)")
        for (name, event) in [("insert", "INSERT"), ("update", "UPDATE OF tags")] {
            db.exec("""
                CREATE TRIGGER chunk_tags_\(name) AFTER \(event) ON chunks WHEN json_valid(new.tags) BEGIN
                    DELETE FROM chunk_tags WHERE chunk_id=new.id;
                    INSERT OR IGNORE INTO chunk_tags SELECT new.id,value FROM json_each(new.tags);
                END
                """)
        }
        db.exec("CREATE TRIGGER chunk_tags_update_clear AFTER UPDATE OF tags ON chunks WHEN NOT json_valid(new.tags) BEGIN DELETE FROM chunk_tags WHERE chunk_id=new.id; END")
        db.exec("CREATE TRIGGER chunk_tags_delete AFTER DELETE ON chunks BEGIN DELETE FROM chunk_tags WHERE chunk_id=old.id; END")
    }

    private func makeRawTagFixture() {
        installTagIndex()
        insert([
            ("1", "note", #"["api-a","api-b",42]"#, "p", 5),
            ("2", "note", #"["api-b",{"a":1}]"#, "p", 5),
            ("3", "note", #"["api-a","api-b","old"]"#, "p", 5),
            ("4", "note", #"["api-a","old"]"#, "p", 5),
            ("5", "note", #"["api-a","old"]"#, "p", 5),
        ])
        db.exec("UPDATE chunks SET archived_at='x' WHERE id IN ('3','4','5')")
    }

    func testRawTagListOrderEligibilityAndNotice() throws {
        makeRawTagFixture()
        let raw = try db.tagList(exactBudget: 0)
        XCTAssertTrue(raw.raw)
        XCTAssertFalse(raw.cut)
        XCTAssertEqual(raw.rows.compactMap { $0["tag"] as? String }, ["api-a", "api-b"])
        XCTAssertEqual(raw.rows.compactMap { $0["count"] as? Int }, [4, 3])
        XCTAssertTrue(MCPRouter.tagListText(raw, query: nil).contains("retired and hidden"))
        for query: String? in [nil, "API"] {
            let raw = try db.tagList(query: query, exactBudget: 0)
            XCTAssertTrue(raw.raw)
            XCTAssertEqual(raw.rows.compactMap { $0["count"] as? Int }, [4, 3])
            XCTAssertEqual(MCPRouter.tagListText(raw, query: query).contains("rarer word"), query != nil)
            let exact = try db.tagList(query: query)
            XCTAssertFalse(exact.raw)
            XCTAssertEqual(exact.rows.compactMap { $0["tag"] as? String }, ["api-b", "api-a"])
            XCTAssertEqual(exact.rows.compactMap { $0["count"] as? Int }, [2, 1])
            XCTAssertFalse(MCPRouter.tagListText(exact, query: query).contains("retired"))
        }
    }

    func testRawTagListInterruptsSecondCountWithoutMixing() throws {
        makeRawTagFixture()
        insert((0..<100).map { ("extra\($0)", "note", #"["api-a","api-b"]"#, "p", 5) })
        let handle = try XCTUnwrap(db.dbHandle)
        sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_STMT), { _, _, stmt, _ in
            guard let stmt, let sql = sqlite3_expanded_sql(OpaquePointer(stmt)) else { return 0 }
            defer { sqlite3_free(sql) }
            let text = String(cString: sql)
            if text.contains("SELECT count(*) FROM chunk_tags t INDEXED"), text.contains("'api-b'") {
                Thread.sleep(forTimeInterval: 0.15)
            }
            return 0
        }, nil)
        defer { sqlite3_trace_v2(handle, 0, nil, nil) }
        let list = try db.tagList(exactBudget: 0.1)
        XCTAssertTrue(list.raw)
        XCTAssertFalse(list.cut)
        XCTAssertEqual(list.rows.compactMap { $0["count"] as? Int }, [104, 103])
    }

    func testRawTagListKeepsPrefixAtHardLimit() throws {
        makeRawTagFixture()
        let handle = try XCTUnwrap(db.dbHandle)
        sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_ROW), { _, _, stmt, _ in
            if let stmt, let sql = sqlite3_sql(OpaquePointer(stmt)),
               String(cString: sql).contains("SELECT 1 FROM chunk_tags t INDEXED") {
                Thread.sleep(forTimeInterval: 0.15)
            }
            return 0
        }, nil)
        defer { sqlite3_trace_v2(handle, 0, nil, nil) }
        let list = try db.tagList(timeLimit: 0.1, exactBudget: 0)
        XCTAssertTrue(list.cut)
        XCTAssertEqual(list.rows.compactMap { $0["tag"] as? String }, ["api-a"])
        let text = MCPRouter.tagListText(list, query: nil)
        XCTAssertTrue(text.contains("retired and hidden"))
        XCTAssertTrue(text.contains("incomplete"))
    }

    func testIndexedTagListChecksTextAndVisibilityBeforeLimiting() throws {
        installTagIndex()
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        insert([
            ("one", "note", #"["z","z"," A ","a","א","42",42,12,true,"  "]"#, "p", 5),
            ("two", "note", #"["a",42]"#, "p", 5),
            ("bad", "note", "[", "p", 5),
            ("obj", "note", #"{"key":"a"}"#, "p", 5),
            ("old", "note", #"["z","A"]"#, "p", 5),
            ("hidden", "note", #"["z","A"]"#, "p", 5),
            ("gone", "note", #"["z","A"]"#, "p", 5),
        ])
        db.exec("UPDATE chunks SET archived_at='x' WHERE id='old'")
        db.exec("UPDATE chunks SET source_class='desktop' WHERE id='hidden'")
        db.exec("UPDATE chunks SET superseded_by='two' WHERE id='gone'")
        let rows = try db.listTags()
        XCTAssertEqual(rows.compactMap { $0["tag"] as? String }, ["a", " A ", "42", "z", "א"])
        XCTAssertEqual(rows.compactMap { $0["count"] as? Int }, [2, 1, 1, 1, 1])
        XCTAssertEqual(try db.listTags(limit: 1).first?["tag"] as? String, "a")
        XCTAssertEqual(try db.listTags(query: "A").compactMap { $0["tag"] as? String }, ["a", " A "])
        db.exec("DROP TRIGGER chunk_tags_delete")
        XCTAssertEqual(try db.listTags(query: "z").first?["count"] as? Int, 2)
    }

    func testIndexedTagListDeadlineAndConcurrentWriter() throws {
        installTagIndex()
        insert([("1", "note", #"["a"]"#, "p", 5)])
        let writer = BrainDatabase(path: path)
        defer { writer.close() }
        writer.exec("BEGIN IMMEDIATE")
        writer.exec("UPDATE chunks SET tags='[\"b\"]' WHERE id='1'")
        XCTAssertThrowsError(try db.listTags(timeLimit: 0)) { error in
            guard case BrainDatabase.TagListError.timeLimit = error else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(try db.listTags().first?["tag"] as? String, "a")
        writer.exec("COMMIT")
        XCTAssertEqual(try db.listTags().first?["tag"] as? String, "b")
    }

    func testIndexedTagListPartialFillUntilWriterRepair() throws {
        insert([("1", "note", #"["a","z"]"#, "p", 5), ("2", "note", #"["z"]"#, "p", 5)])
        func winner() throws -> String? { try db.listTags(limit: 1).first?["tag"] as? String }
        XCTAssertEqual(try winner(), "z")
        installTagIndex()
        XCTAssertEqual(try winner(), "z")
        db.exec("INSERT INTO chunk_tags VALUES ('1','a'),('2','z')")
        XCTAssertEqual(try winner(), "a")
        db.exec("UPDATE chunks SET tags=tags WHERE id='1'")
        XCTAssertEqual(try winner(), "z")
    }

    func testListedSpellingFindsItsOwnNote() throws {
        insert([
            ("upper", "needle", #"["PR-2048"]"#, "p", 5),
            ("lower", "needle", #"["pr-2048"]"#, "p", 5),
            ("spaced", "needle", #"[" PR-2048 "]"#, "p", 5),
        ])
        let expected = ["PR-2048": "upper", "pr-2048": "lower", " PR-2048 ": "spaced"]
        for query: String? in [nil, "pR-"] {
            let tags = try db.listTags(query: query)
            XCTAssertEqual(Set(tags.compactMap { $0["tag"] as? String }), Set(expected.keys))
            for row in tags {
                let tag = try XCTUnwrap(row["tag"] as? String)
                XCTAssertEqual(row["count"] as? Int, 1)
                XCTAssertEqual(try answer("needle", tag: tag).ids, [try XCTUnwrap(expected[tag])])
            }
        }
    }

    func testTagsAndUnreadCountOnlyIncludeSearchableNotes() throws {
        _ = try db.upsertSubscription(agentID: "reader", tags: ["shared"])
        insert([
            ("live", "needle", #"["shared"]"#, "p", 5),
            ("desktop", "needle", #"["shared","private"]"#, "p", 5),
            ("worker", "needle", #"["shared","worker"]"#, "p", 5),
            ("archived", "needle", #"["shared","old"]"#, "p", 5),
        ])
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        db.exec("UPDATE chunks SET source_class = 'desktop' WHERE id = 'desktop'")
        db.exec("UPDATE chunks SET source_class = 'brain-worker' WHERE id = 'worker'")
        db.exec("UPDATE chunks SET archived_at = '2026-01-02' WHERE id = 'archived'")
        let tags = try db.listTags()
        XCTAssertEqual(tags.compactMap { $0["tag"] as? String }, ["shared"])
        XCTAssertEqual(tags.first?["count"] as? Int, 1)
        XCTAssertEqual(try db.unreadCount(agentID: "reader"), 1)
        XCTAssertEqual(try db.unreadCount(agentID: "reader", tags: ["old"]), 0)
    }

    func testPersonMemoriesUseSearchVisibilityWithAndWithoutContext() throws {
        let ids = ["live", "desktop", "agent-thinking", "brain-worker", "archived", "superseded", "aggregate", "invalid"]
        insert(ids.map { ($0, "needle " + $0, "[]", "p", 5) })
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        db.exec("ALTER TABLE chunks ADD COLUMN invalid_at TEXT")
        db.exec("UPDATE chunks SET source_class = id WHERE id IN ('desktop', 'agent-thinking', 'brain-worker')")
        db.exec("UPDATE chunks SET archived_at = '2026-01-02' WHERE id = 'archived'")
        db.exec("UPDATE chunks SET superseded_by = 'live' WHERE id = 'superseded'")
        db.exec("UPDATE chunks SET aggregated_into = 'live' WHERE id = 'aggregate'")
        db.exec("UPDATE chunks SET invalid_at = '2026-01-02' WHERE id = 'invalid'")
        try db.insertEntity(id: "person", type: "person", name: "Zephyrine")
        for id in ids {
            try db.linkEntityChunk(entityId: "person", chunkId: id)
        }
        for context: String? in [nil, "needle"] {
            let card = try XCTUnwrap(db.getPersonContext(name: "Zephyrine", context: context, numMemories: ids.count))
            let memories = try XCTUnwrap(card["memories"] as? [[String: Any]])
            XCTAssertEqual(memories.compactMap { $0["content"] as? String }, ["needle live"])
        }
    }

    func testRetiredIDStillFindsVisibleReferences() throws {
        insert([
            ("retired-note", "private needle", #"["x"]"#, "p", 5),
            ("mention-note", "see retired-note for the plan", #"["x"]"#, "p", 5),
        ])
        db.exec("UPDATE chunks SET archived_at = '2026-01-02' WHERE id = 'retired-note'")
        XCTAssertEqual(try answer("retired-note", tag: "x").ids, ["mention-note"])
    }

    func testHiddenIDStillFindsVisibleReferences() throws {
        insert([
            ("desktop-note", "private needle", #"["x"]"#, "p", 5),
            ("mention-note", "see desktop-note for the plan", #"["x"]"#, "p", 5),
        ])
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        db.exec("UPDATE chunks SET source_class = 'desktop' WHERE id = 'desktop-note'")
        XCTAssertEqual(try answer("desktop-note", tag: "x").ids, ["mention-note"])
        XCTAssertEqual(try answer("desktop-note", tag: "x", hidden: true).ids, ["desktop-note"])
    }

    func testAnswersLikeTheRankedStatement() throws {
        var random = SystemRandomNumberGenerator()
        let seed = UInt64.random(in: 0..<1_000_000, using: &random)
        var state = seed
        func pick(_ count: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(count))
        }
        let words = ["timeout", "cache", "search", "note", "fix", "bug", "זיכרון", "naïve", "retry", "tests"]
        let tags = [
            "fix", "Fix", "bug-fix", "bug", "a", "C++", "ci/cd", "two words", "זיכרון", "naïve", "🔥", "🔥 hot",
            "50%", "snake_case", "it\"s", "", "absent", "x\u{301}", "½", "fix bug", "fix\", \"bug",
        ]
        let rows = (0..<900).map { number -> (id: String, content: String, tags: String, project: String, importance: Int) in
            let own = (0..<pick(4)).map { _ in tags[pick(tags.count)] }
            let json = "[" + own.map { "\"" + $0.replacingOccurrences(of: "\"", with: "\\\"") + "\"" }.joined(separator: ", ") + "]"
            let content = (0..<(1 + pick(12))).map { _ in words[pick(words.count)] }.joined(separator: " ")
            return ("r\(number)", content, json, "p\(pick(3))", 1 + pick(9))
        }
        insert(rows)
        db.exec("UPDATE chunks SET archived_at = '2026-01-01T00:00:00Z' WHERE rowid % 11 = 0")
        db.exec("UPDATE chunks SET superseded_by = 'r1' WHERE rowid % 13 = 0")
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        db.exec("UPDATE chunks SET source_class = 'agent-thinking' WHERE rowid % 7 = 0")

        var withNotes = 0
        for _ in 0..<600 {
            let query = (0..<(1 + pick(5))).map { _ in words[pick(words.count)] }.joined(separator: " ")
            let tag = tags[pick(tags.count)]
            let limit = [1, 3, 5, 40][pick(4)]
            let project = pick(3) == 0 ? "p\(pick(3))" : nil
            let source = pick(4) == 0 ? "mcp" : nil
            let importance = pick(4) == 0 ? 6.0 : nil
            let hidden = pick(3) == 0
            func ask() throws -> Answer {
                try answer(query, tag: tag, limit: limit, project: project, source: source, importanceMin: importance, hidden: hidden)
            }
            let now = try ask()
            XCTAssertEqual(now, try ranked(ask), "seed \(seed): '\(query)' in '\(tag)'")
            withNotes += now.ids.isEmpty ? 0 : 1
        }
        XCTAssertGreaterThan(withNotes, 150)
    }

    func testRetirementAppliesToExactWordTrigramAndTaggedSearchWhenAvailable() throws {
        insert([
            ("old-note", "retirement", #"["fix"]"#, "p", 5),
            ("live-note", "retirement", #"["fix"]"#, "p", 5),
        ])
        XCTAssertEqual(try answer("old-note", tag: "fix").ids, ["old-note"])
        db.exec("ALTER TABLE chunks ADD COLUMN invalid_at TEXT")
        db.exec("UPDATE chunks SET invalid_at = '2026-01-02' WHERE id = 'old-note'")
        XCTAssertTrue(try db.search(query: "old-note", limit: 1).isEmpty)
        for query in ["retirement", "tirem"] {
            XCTAssertEqual(try db.search(query: query, limit: 5).compactMap { $0["chunk_id"] as? String }, ["live-note"])
            XCTAssertEqual(try answer(query, tag: "fix").ids, ["live-note"])
            XCTAssertEqual(try ranked { try answer(query, tag: "fix") }.ids, ["live-note"])
        }
    }

    func testExactAndRankedSearchUseLiteralTagsIncludingSubscriptions() throws {
        _ = try db.upsertSubscription(agentID: "reader", tags: ["a_b", "other"])
        insert([
            ("bad-note", "needle", #"["axb"]"#, "p", 5),
            ("case-note", "needle", #"["A_B"]"#, "p", 5),
            ("good-note", "needle", #"["a_b", "50%"]"#, "p", 5),
            ("percent-note", "needle", #"["500"]"#, "p", 5),
            ("broken-note", "needle", #"["a_b""#, "p", 5),
        ])
        XCTAssertTrue(try answer("bad-note", tag: "a_b").ids.isEmpty)
        XCTAssertEqual(try answer("good-note", tag: "a_b").ids, ["good-note"])
        for tag in ["a_b", "50%"] {
            XCTAssertEqual(try answer("needle", tag: tag).ids, ["good-note"])
            XCTAssertEqual(try ranked { try answer("needle", tag: tag) }.ids, ["good-note"])
        }
        XCTAssertEqual(try db.unreadCount(agentID: "reader"), 1)
        XCTAssertEqual(try db.unreadCount(agentID: "reader", tags: ["50%"]), 1)
        let unread = try db.search(query: "needle", limit: 5, subscriberID: "reader", unreadOnly: true)
        XCTAssertEqual(unread.compactMap { $0["chunk_id"] as? String }, ["good-note"])
    }

    /// The text index contains raw JSON. An escape in the middle of a tag must not lose a match.
    func testTagsInOtherJSONSpellingsAnswerLikeTheRankedStatement() throws {
        let spellings = [
            #"["abc"]"#, #"["a\u0062c"]"#, #"["\u0061bc"]"#, #"["ABC"]"#, #"["x","abc"]"#, #"[ "abc" ]"#,
            #"["area/api"]"#, #"["area\/api"]"#, #"["תגית"]"#, #"["\u05ea\u05d2\u05d9\u05ea"]"#, #"["\u05eaגית"]"#,
            #"["תג\u05D9\u05EA"]"#, #"["a\\b"]"#, #"["q\"x"]"#, "[true]", "[1.50]", #"[["abc"]]"#, #""abc""#,
        ]
        insert(spellings.enumerated().map { ("s\($0.offset)", "timeout note", $0.element, "p", 5) })
        var found: [String: Set<String>] = [:]
        for tag in ["abc", "a\\u0062c", "u0062c", "area/api", "area\\/api", "תגית", "\\u05ea\\u05d2\\u05d9\\u05ea", "a\\b", "a\\\\b", "q\"x", "q\\\"x", "1", "1.5", "true"] {
            let now = try answer("timeout", tag: tag, limit: 40)
            XCTAssertEqual(now, try ranked { try answer("timeout", tag: tag, limit: 40) }, "tag '\(tag)'")
            found[tag] = Set(now.ids)
        }
        XCTAssertEqual(found["abc"], ["s0", "s1", "s2", "s4", "s5"])
        XCTAssertEqual(found["תגית"], ["s8", "s9", "s10", "s11"])
        XCTAssertEqual(found["a\\u0062c"], [])
        XCTAssertEqual(found["area/api"], ["s6", "s7"])
        XCTAssertEqual(found["a\\b"], ["s12"])
        XCTAssertEqual(found["q\"x"], ["s13"])
        XCTAssertEqual(Set(try answer("imeo", tag: "abc", limit: 40).ids), found["abc"])
    }

    func testLegacyValuesMatchTheTextStoredByChunkTags() throws {
        insert([
            ("number-note", "timeout note", "[42]", "p", 5),
            ("string", "timeout note", #"["42"]"#, "p", 5),
            ("real", "timeout note", "[15e-1]", "p", 5),
            ("yes", "timeout note", "[true]", "p", 5),
            ("no", "timeout note", "[false]", "p", 5),
            ("null", "timeout note", "[null]", "p", 5),
            ("broken", "timeout note", "[42", "p", 5),
            ("scalar", "timeout note", "42", "p", 5),
            ("nested", "timeout note", "[[ 42 ]]", "p", 5),
        ])
        let expected: [String: Set<String>] = [
            "42": ["number-note", "string"], "1.5": ["real"], "1": ["yes"], "0": ["no"],
            "null": [], "true": [], "false": [], "[42]": ["nested"],
        ]
        for (tag, ids) in expected {
            for query in ["timeout", "imeo"] {
                let result = try answer(query, tag: tag)
                XCTAssertEqual(Set(result.ids), ids, tag)
                XCTAssertEqual(result, try ranked { try answer(query, tag: tag) }, tag)
            }
        }
        XCTAssertEqual(try answer("number-note", tag: "42").ids, ["number-note"])
    }

    func testMoreMatchesThanTheLimitAnswerTheSame() throws {
        insert((0..<50).map { ("n\($0)", "timeout note \($0)", "[\"fix\"]", "p", 5) })
        let expected = try answer("timeout", tag: "fix")
        db.tagFirstRowLimit = 10
        XCTAssertEqual(expected.ids.count, 5)
        XCTAssertEqual(try answer("timeout", tag: "fix"), expected)
    }

    func testAStoppedSearchStillSaysSo() throws {
        insert((0..<50).map { ("n\($0)", "timeout note \($0)", "[\"fix\"]", "p", 5) })
        XCTAssertEqual(try answer("timeout", tag: "fix", timeLimit: 0).incomplete, .timeLimit)
        XCTAssertEqual(try answer("timeout", tag: "absent", timeLimit: 0).incomplete, .timeLimit)
        XCTAssertNil(try answer("timeout", tag: "absent", timeLimit: 60).incomplete)
    }
}
