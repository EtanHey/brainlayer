import SQLite3
import XCTest
@testable import BrainBar

final class FileQuestionTests: XCTestCase {
    private var path = ""
    private var db: BrainDatabase!

    override func setUp() {
        path = brainBarTestTemporaryPath() + "file-question-\(UUID().uuidString).db"
        db = BrainDatabase(path: path)
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        db.exec("ALTER TABLE chunks ADD COLUMN invalid_at TEXT")
        db.exec("""
            CREATE TABLE file_interactions(id INTEGER PRIMARY KEY, file_path TEXT, timestamp TEXT,
                session_id TEXT, action TEXT, chunk_id TEXT, project TEXT);
            CREATE INDEX idx_file_interactions_path ON file_interactions(file_path);
            """)
    }

    override func tearDown() {
        db.close()
        removeBrainBarTestDatabase(path)
    }

    private func answer(_ query: String, project: String? = nil, limit: Int = 20,
                        seconds: TimeInterval = 8) throws -> BrainDatabase.SearchOutcome {
        try db.search(query: query, limit: limit, project: project, source: nil, tag: nil, importanceMin: nil,
                      subscriber: nil, unreadOnly: false, includeHiddenSourceClasses: false, timeLimit: seconds)
    }

    private func ids(_ query: String, project: String? = nil, limit: Int = 20) throws -> [String] {
        let found = try answer(query, project: project, limit: limit)
        XCTAssertNil(found.incomplete)
        return found.rows.compactMap { $0["chunk_id"] as? String }
    }

    func testQuestionMergesEditsWithMentionsBeforeLimiting() throws {
        db.exec("""
            INSERT INTO chunks(id, content, project, created_at) VALUES
                ('old', 'lantern.py', 'a', '2026-01-01'),
                ('new', 'תיקון src/app/lantern.py', 'a', '2026-01-03'),
                ('other', 'lantern.py', 'b', '2026-01-04'),
                ('noise', 'what happened in another place', 'a', '2026-01-05');
            INSERT INTO file_interactions VALUES
                (1, 'lantern.py', '2026-01-02', 's', 'edit', NULL, 'a'),
                (2, 'src/app/lantern.py', '2026-01-04', 's', 'write', NULL, 'a'),
                (3, 'lantern.py', '2026-01-06', 't', 'edit', NULL, 'b');
            """)
        for query in ["lantern.py", "what happened in lantern.py", "מה קרה lantern.py"] {
            XCTAssertEqual(try ids(query, project: "a", limit: 2), ["new", "file-interaction-1"], query)
        }
        XCTAssertEqual(try ids("lantern.py", project: "b"), ["file-interaction-3", "other"])
        let rows = try answer("src/app/lantern.py").rows.map { SearchResult(payload: $0) }
        XCTAssertEqual(rows.map(\.chunkID), ["file-interaction-2", "new"])
        XCTAssertEqual(rows.first?.displayText, "Stored edit (cannot be opened as a note) — write src/app/lantern.py")
        XCTAssertEqual(try answer("lantern.py", seconds: 0).incomplete, .timeLimit)
    }

    func testLiteralNamesAndNonFiles() throws {
        let names = ["desk lamp.py", "desk%lamp.py", "desk_lamp.py", "desk\"lamp.py", "desk'lamp.py", "index.ts"]
        for (i, name) in names.enumerated() {
            let literal = name.replacingOccurrences(of: "'", with: "''")
            db.exec("INSERT INTO chunks(id, content) VALUES ('n\(i)', 'changed \(literal)')")
            db.exec("INSERT INTO file_interactions VALUES (\(i), '\(literal)', '2000-01-01', 's', 'edit', NULL, 'a')")
        }
        db.exec("INSERT INTO chunks(id, content) VALUES ('decoy','index ts index.tsx deskXlamp.py')")
        for (i, name) in names.enumerated() {
            XCTAssertEqual(try ids(name, limit: 2), ["n\(i)", "file-interaction-\(i)"], name)
        }
        XCTAssertEqual(try ids("what changed in `desk lamp.py`?", limit: 2), ["n0", "file-interaction-0"])
        for (i, query) in ["v1.6.38", "etanheyman.com", "3.5"].enumerated() {
            db.exec("INSERT INTO chunks(id, content) VALUES ('prefix\(i)', '\(query)extra')")
            XCTAssertEqual(try ids(query), ["prefix\(i)"])
        }
    }

    func testHiddenNotesAndTheirEditsStayHidden() throws {
        for id in ["archived", "retired", "desktop", "personal", "agent-thinking", "brain-worker", "visible"] {
            db.exec("INSERT INTO chunks(id, content, project) VALUES ('\(id)', 'lantern.py', 'a')")
        }
        db.exec("""
            UPDATE chunks SET archived_at = '2026-01-01' WHERE id = 'archived';
            UPDATE chunks SET invalid_at = '2026-01-01' WHERE id = 'retired';
            UPDATE chunks SET source_class = id WHERE id IN ('desktop', 'agent-thinking', 'brain-worker');
            UPDATE chunks SET project = 'personal' WHERE id = 'personal';
            INSERT INTO file_interactions(file_path, action, project, chunk_id)
                SELECT 'lantern.py', 'edit', project, id FROM chunks WHERE id != 'visible';
            """)
        XCTAssertEqual(try ids("lantern.py", project: "a"), ["visible"])
        let personal = try ids("lantern.py", project: "personal")
        XCTAssertEqual(personal.count, 2)
        XCTAssertTrue(personal.contains("personal"))
        XCTAssertTrue(personal.contains { $0.hasPrefix("file-interaction-") })
        XCTAssertEqual(Set(try ids("lantern.py")), Set(personal + ["visible"]))
    }

    func testRouterKeepsInstallStepsWhenREADMEIsOnlyInQuestion() throws {
        db.exec("INSERT INTO chunks(id, content) VALUES ('install', 'install steps include amberkit')")
        let router = MCPRouter(profile: "core")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": ["name": "brain_search",
                       "arguments": ["query": "does the README.md explain the install steps"] as [String: Any]] as [String: Any]
        ])
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        XCTAssertTrue(content.contains { ($0["text"] as? String)?.contains("amberkit") == true })
    }

    func testFiveNextJSBumpsCannotDisplaceDecision() throws {
        db.exec("INSERT INTO chunks(id, content) VALUES ('decision', 'why did we choose remix over alternatives')")
        for i in 0..<5 {
            db.exec("INSERT INTO chunks(id, content) VALUES ('bump\(i)', 'bumped next.js')")
        }
        XCTAssertEqual(try ids("why did we choose next.js over remix", limit: 5).first, "decision")
    }

    func testASecondWordStillDecidesWhichMentionComesFirst() throws {
        db.exec("INSERT INTO chunks(id, content, created_at) VALUES ('crash', 'lantern.py crash in the parser', '2026-01-01')")
        for i in 0..<5 {
            db.exec("INSERT INTO chunks(id, content, created_at) VALUES ('new\(i)', 'renamed lantern.py', '2026-02-0\(i + 1)')")
        }
        for query in ["lantern.py crash", "crash lantern.py"] {
            XCTAssertEqual(try ids(query, limit: 5).first, "crash", query)
        }
        XCTAssertEqual(try ids("about lantern.py", limit: 5).count, 5)
    }

    func testWordSearchFillsPastLiteralHitsWithoutRepeatingThem() throws {
        db.exec("INSERT INTO chunks(id, content) VALUES ('plain', 'lantern.py'), ('hebrew', 'ב-lantern.py')")
        XCTAssertEqual(try ids("lantern.py"), ["plain", "hebrew"])
        XCTAssertTrue(try ids("what's wrong with 'lantern.py'").contains("plain"))
    }

    func testTopicalQuestionsKeepWordResultsEvenWithoutLiteralFilename() throws {
        let examples = [
            ("which node.js version does the worker run on", "worker version"),
            ("why was vue.js rejected for the dashboard", "dashboard rejected"),
            ("where is the retry backoff in drain_retry.py", "retry backoff drain_retry"),
            ("package.json scripts for the site", "site scripts"),
            ("how do we name CLAUDE.md files", "how we name files"),
            ("why \"slow\" in \"lantern.py\"", "slow"),
            ("lantern.py vs wick.py in tests", "wick.py tests"),
            ("ärger.py", "ÄRGER.py"),
            ("Лампа.py", "лампа.py"),
            ("lantern.py", "בlantern.py")
        ]
        for (i, example) in examples.enumerated() {
            db.exec("INSERT INTO chunks(id, content, project) VALUES ('n\(i)', '\(example.1)', 'p\(i)')")
            XCTAssertEqual(try ids(example.0, project: "p\(i)").first, "n\(i)", example.0)
        }
        db.exec("INSERT INTO chunks(id, content, tags) VALUES ('tagged', 'note', '[\"tags.py\"]')")
        XCTAssertEqual(try ids("tags.py"), ["tagged"])
    }

    func testRepeatedEditsLeaveRoomForNotes() throws {
        db.exec("INSERT INTO chunks(id, content, created_at) VALUES ('note', 'lantern.py', '2026-01-01')")
        for i in 0..<8 {
            db.exec("INSERT INTO file_interactions VALUES (\(i), 'lantern.py', '2026-02-0\(i + 1)', 's\(i / 2)', 'edit', NULL, 'a')")
        }
        XCTAssertEqual(try ids("lantern.py", limit: 5),
                       ["file-interaction-7", "file-interaction-5", "file-interaction-3", "note"])
    }

    func testBalancedBracketsRemainPartOfEditPath() throws {
        for (i, name) in ["[id].tsx", "(home).tsx"].enumerated() {
            db.exec("INSERT INTO file_interactions VALUES (\(i), '\(name)', '2026-01-01', 's', 'edit', NULL, 'a')")
            XCTAssertEqual(try ids(name), ["file-interaction-\(i)"])
        }
    }

    func testProductionPlanUsesBothIndexesAndWorksWithoutPathIndex() throws {
        db.exec("INSERT INTO chunks(id, content) VALUES ('note', 'lantern.py')")
        final class Trace { var sql = "" }
        let trace = Trace()
        try db.withSQLiteHandleForTesting { handle in
            sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_STMT), { _, context, statement, _ in
                guard let context, let statement, let sql = sqlite3_sql(OpaquePointer(statement)) else { return 0 }
                let text = String(cString: sql)
                if text.contains("FROM file_interactions") {
                    Unmanaged<Trace>.fromOpaque(context).takeUnretainedValue().sql = text
                }
                return 0
            }, Unmanaged.passUnretained(trace).toOpaque())
            defer { sqlite3_trace_v2(handle, 0, nil, nil) }
            XCTAssertEqual(try ids("lantern.py"), ["note"])
            XCTAssertFalse(trace.sql.isEmpty)
            var stmt: OpaquePointer?
            defer { sqlite3_finalize(stmt) }
            guard sqlite3_prepare_v2(handle, "EXPLAIN QUERY PLAN " + trace.sql, -1, &stmt, nil) == SQLITE_OK
            else { return XCTFail("Missing file query plan") }
            var plan = [String]()
            while sqlite3_step(stmt) == SQLITE_ROW { plan.append(String(cString: sqlite3_column_text(stmt, 3))) }
            XCTAssertTrue(plan.contains { $0.contains("SEARCH i USING INDEX idx_file_interactions_path") }, "\(plan)")
            XCTAssertTrue(plan.contains { $0.contains("VIRTUAL TABLE INDEX") && $0.contains("M") }, "\(plan)")
            XCTAssertFalse(plan.contains { $0.hasPrefix("SCAN c ") || $0.hasPrefix("SCAN i ") }, "\(plan)")
        }
        db.exec("DROP INDEX idx_file_interactions_path")
        XCTAssertEqual(try ids("מה קרה lantern.py"), ["note"])
    }
}
