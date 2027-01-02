import Darwin
import Foundation
import SQLite3
import XCTest
@testable import BrainBar

final class MenuStatsReaderTests: XCTestCase {
    private let root = URL(fileURLWithPath: brainBarTestTemporaryPath()).appendingPathComponent(UUID().uuidString)
    private var path: String { root.appendingPathComponent("notes.db").path }
    private let now = ISO8601DateFormatter().date(from: "2026-09-30T12:00:00Z")!.addingTimeInterval(0.5)
    private let configuration = BrainDatabase.OpenConfiguration(busyTimeoutMillis: 100, readOnly: true)
    private var restores: [() -> Void] = []
    private var writer: OpaquePointer?

    override func setUpWithError() throws {
        try super.setUpWithError()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        restores.append(isolateWatcherHealthEnvironment(root: root))
        for key in ["BRAINBAR_FALLBACK_REPLAY_GITS_ROOT", "BRAINLAYER_QUEUE_DIR"] {
            let old = ProcessInfo.processInfo.environment[key]
            setenv(key, root.path, 1)
            restores.append {
                if let old { setenv(key, old, 1) } else { unsetenv(key) }
            }
        }
        try create(path)
    }

    override func tearDownWithError() throws {
        sqlite3_close(writer)
        for restore in restores { restore() }
        try FileManager.default.removeItem(at: root)
        try super.tearDownWithError()
    }

    private func create(_ file: String) throws {
        try write("""
            CREATE TABLE chunks(created_at TEXT, source TEXT, metadata TEXT, archived INTEGER DEFAULT 0);
            CREATE INDEX idx_chunks_created ON chunks(created_at);
            CREATE INDEX idx_chunks_source ON chunks(source);
            CREATE TABLE watcher_liveness_events(chunk_id TEXT, ingested_at INTEGER);
            """, at: file)
    }

    private func write(_ sql: String, at file: String? = nil) throws {
        var db: OpaquePointer?
        defer { sqlite3_close(db) }
        guard sqlite3_open(file ?? path, &db) == SQLITE_OK,
              sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK else {
            throw NSError(domain: String(cString: sqlite3_errmsg(db)), code: 1)
        }
    }

    /// A read-only handle cannot make the write log itself. BrainBar's daemon holds the store open
    /// all day, so the tests in write-ahead mode keep one writer open as well.
    private func keepWriterOpen() throws {
        guard sqlite3_open(path, &writer) == SQLITE_OK,
              sqlite3_exec(writer, "PRAGMA journal_mode=WAL; SELECT count(*) FROM chunks", nil, nil, nil) == SQLITE_OK else {
            throw NSError(domain: String(cString: sqlite3_errmsg(writer)), code: 1)
        }
    }

    private func reader(_ minutes: Int = 60) -> BrainDatabase.MenuStatsReader {
        BrainDatabase.MenuStatsReader(path: path, openConfiguration: configuration,
                                      activityWindowMinutes: minutes, bucketCount: 12)
    }

    func testSixCountsMatchIndependentQueriesAfterEachCommitAndClockTick() throws {
        try keepWriterOpen()
        let reference = BrainDatabase(path: path, openConfiguration: configuration)
        let readers = [(30, reader(30)), (60, reader(60))]
        let mutations = [
            "",
            "INSERT INTO chunks VALUES ('2020-01-01 01:02:03','manual',NULL,0)",
            "INSERT INTO chunks VALUES ('2026-09-25T01:02:03Z','digest',NULL,0)",
            """
            INSERT INTO chunks VALUES
                ('2026-09-30T11:59:59.999Z',' MCP ','{}',0),
                ('2026-09-30 11:55:00','pending','{}',0),
                ('2026-09-30T13:31:00+02:00','fallback','{}',0),
                ('2026-09-30T06:00:05-06:00','mcp','bad json',0),
                ('2026-09-30T11:45:00','manual','{}',0),
                ('2026-09-30 11:01:00','precompact-hook',NULL,0),
                ('2026-09-29T12:00:00.600Z','mcp',NULL,0),
                ('2026-09-29T12:00:00.400Z','mcp',NULL,0),
                ('2026-09-30T12:00:00.700Z','mcp',NULL,0),
                ('2027-01-01 00:00:00','realtime_watcher',NULL,0),
                ('','mcp',NULL,0), ('oops','manual',NULL,0), (NULL,NULL,NULL,0)
            """,
            "UPDATE chunks SET source='realtime_watcher' WHERE rowid=3",
            "UPDATE chunks SET source='mcp' WHERE rowid=4",
            "UPDATE chunks SET metadata='{\"benchmark_label\":null}' WHERE rowid=4",
            "UPDATE chunks SET archived=1 WHERE rowid=6",
            "UPDATE chunks SET created_at='2026-09-30T11:59:55Z' WHERE rowid=1",
            "DELETE FROM chunks WHERE rowid=12",
            "DELETE FROM chunks WHERE rowid=6",
            "DROP INDEX idx_chunks_source",
            "ALTER TABLE chunks DROP COLUMN metadata",
        ]
        for (round, sql) in mutations.enumerated() {
            if !sql.isEmpty { try write(sql) }
            for (minutes, menu) in readers {
                for tick in [0.0, 0.001] {
                    let date = now.addingTimeInterval(Double(round) * 0.005 + tick)
                    let old = try reference.dashboardStats(activityWindowMinutes: minutes,
                                                           includeSignalCoverage: false, now: date)
                    let new = try menu.refresh(now: date)
                    let label = "round \(round), \(minutes)m, \(tick)s"
                    XCTAssertEqual(new.chunkCount, old.chunkCount, label)
                    XCTAssertEqual(new.lastWriteAt, old.lastWriteAt, label)
                    XCTAssertEqual(new.recentActivityBuckets, old.recentActivityBuckets, label)
                    XCTAssertEqual(new.recentAgentWriteBuckets, old.recentAgentWriteBuckets, label)
                    XCTAssertEqual(new.recentWriteFiveMinuteCount, old.recentWriteFiveMinuteCount, label)
                    XCTAssertEqual(new.brainStoreWrites, old.brainStoreWrites, label)
                }
            }
        }
    }

    private func denyNotes(_ menu: BrainDatabase.MenuStatsReader) throws {
        try menu.withHandleForTesting { handle in
            XCTAssertEqual(sqlite3_set_authorizer(handle, { _, action, table, _, _, _ in
                if action == SQLITE_READ, let table, String(cString: table) == "chunks" { return SQLITE_DENY }
                return SQLITE_OK
            }, nil), SQLITE_OK)
        }
    }

    func testUnchangedVersionSlidesWindowsWithoutReadingNotesAndExpiresFromFirstRead() throws {
        try write("""
            INSERT INTO chunks VALUES
                ('2026-09-30T12:00:05Z','mcp',NULL,0),
                ('2026-09-30T11:55:00Z','manual',NULL,0),
                ('2026-09-29T12:00:01Z','mcp',NULL,0);
            INSERT INTO watcher_liveness_events VALUES ('a',unixepoch('2026-09-30T11:59:01Z'));
            """)
        let menu = reader(30)
        let first = try menu.refresh(now: now)
        XCTAssertEqual(first.recentWriteFiveMinuteCount, 2)
        XCTAssertEqual(first.brainStoreWrites, .measured(1))
        XCTAssertEqual(first.watcherRecentDistinctChunkCount, 1)
        try denyNotes(menu)
        let second = try menu.refresh(now: now.addingTimeInterval(2))
        XCTAssertEqual(second.brainStoreWrites, .measured(0))
        XCTAssertEqual(second.recentWriteFiveMinuteCount, 1)
        XCTAssertEqual(second.watcherRecentDistinctChunkCount, 0)
        let third = try menu.refresh(now: now.addingTimeInterval(59))
        XCTAssertEqual(third.brainStoreWrites, .measured(1))
        XCTAssertEqual(third.recentAgentWriteBuckets.last, 1)
        XCTAssertThrowsError(try menu.refresh(now: now.addingTimeInterval(60)))
        // The failed handle and its authorizer must be gone.
        XCTAssertEqual(try menu.refresh(now: now.addingTimeInterval(61)).chunkCount, 3)
        try denyNotes(menu)
        _ = try menu.refresh(now: now.addingTimeInterval(70))
        XCTAssertThrowsError(try menu.refresh(now: now.addingTimeInterval(69)))
    }

    func testReadOnlyHandleLeavesNoTransactionBetweenRefreshes() throws {
        try keepWriterOpen()
        let menu = reader()
        for count in 0...2 {
            XCTAssertEqual(try menu.refresh(now: now).chunkCount, count)
            try menu.withHandleForTesting { handle in
                XCTAssertEqual(sqlite3_db_readonly(handle, "main"), 1)
                XCTAssertEqual(sqlite3_get_autocommit(handle), 1)
                XCTAssertNil(sqlite3_next_stmt(handle, nil))
            }
            try write("INSERT INTO chunks VALUES ('2026-09-30 12:00:00','manual',NULL,0)")
        }
    }

    func testSwapDuringOpenUsesRetriedMenuConnection() throws {
        let menu = reader()
        let original = path, other = root.appendingPathComponent("other.db").path
        try create(other)
        try write("INSERT INTO chunks VALUES ('2026-09-30 12:00:00','mcp',NULL,0)", at: other)
        let stats = try BrainDatabase.$afterOpenForTesting.withValue({
            if FileManager.default.fileExists(atPath: other) {
                try FileManager.default.removeItem(atPath: original)
                try FileManager.default.moveItem(atPath: other, toPath: original)
            }
        }) { try menu.refresh(now: now) }
        XCTAssertEqual(stats.chunkCount, 1)
        XCTAssertEqual(try menu.refresh(now: now).chunkCount, 1)
    }

    func testReplacementAtSamePathDiscardsConnectionAndCounts() throws {
        let menu = reader()
        XCTAssertEqual(try menu.refresh(now: now).chunkCount, 0)
        let other = root.appendingPathComponent("other.db").path
        try create(other)
        try write("INSERT INTO chunks VALUES ('2026-09-30 12:00:00','mcp',NULL,0)", at: other)
        XCTAssertEqual(rename(other, path), 0)
        XCTAssertEqual(try menu.refresh(now: now).brainStoreWrites, .measured(1))
    }
}
