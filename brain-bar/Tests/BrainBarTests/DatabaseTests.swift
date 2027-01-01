// DatabaseTests.swift — RED tests for BrainBar SQLite database layer.
//
// BrainBar embeds SQLite with:
// - WAL mode
// - FTS5 for full-text search
// - busy_timeout=5000
// - cache_size=-64000 (64MB)
// - synchronous=NORMAL
// - Single-writer architecture (no concurrent writes)

import XCTest
import SQLite3
@testable import BrainBar

final class DatabaseTests: XCTestCase {
    var db: BrainDatabase!
    var tempDBPath: String!
    private var restoreWatcherHealthEnvironment: (() -> Void)?

    override func setUp() {
        super.setUp()
        tempDBPath = brainBarTestTemporaryPath() + "brainbar-test-\(UUID().uuidString).db"
        restoreWatcherHealthEnvironment = isolateWatcherHealthEnvironment(
            root: URL(fileURLWithPath: brainBarTestTemporaryPath()).appendingPathComponent("brainbar-test-watcher-\(UUID().uuidString)")
        )
        db = BrainDatabase(path: tempDBPath)
    }

    override func tearDown() {
        restoreWatcherHealthEnvironment?()
        db.close()
        removeBrainBarTestDatabase(tempDBPath)
        super.tearDown()
    }

    // MARK: - PRAGMAs

    func testWALModeEnabled() throws {
        let mode = try db.pragma("journal_mode")
        XCTAssertEqual(mode, "wal")
    }

    func testBusyTimeoutSet() throws {
        let timeout = try db.pragma("busy_timeout")
        XCTAssertEqual(timeout, "30000")
    }

    func testCacheSizeSet() throws {
        let cacheSize = try db.pragma("cache_size")
        XCTAssertEqual(cacheSize, "-64000")
    }

    func testSynchronousNormal() throws {
        let sync = try db.pragma("synchronous")
        // NORMAL = 1
        XCTAssertEqual(sync, "1")
    }

    func testWriterWALRecyclePolicySurvivesReopen() throws {
        for _ in 0..<2 {
            XCTAssertEqual(try db.pragma("journal_size_limit"), "256000000")
            XCTAssertEqual(try db.pragma("wal_autocheckpoint"), "1000")
            db.close()
            db = BrainDatabase(path: tempDBPath)
        }
    }

    func testReadonlyConnectionDoesNotReceiveWriterWALPolicy() throws {
        _ = try db.pragma("journal_mode")
        let reader = BrainDatabase(path: tempDBPath, openConfiguration: .init(readOnly: true))
        defer { reader.close() }
        for name in ["journal_size_limit", "wal_autocheckpoint"] {
            let nativeDefault = try XCTUnwrap(sqliteScalarString(path: tempDBPath, sql: "PRAGMA \(name)"))
            XCTAssertEqual(try reader.pragma(name), nativeDefault)
        }
    }

    // MARK: - Schema

    func testChunksTableExists() throws {
        let exists = try db.tableExists("chunks")
        XCTAssertTrue(exists, "chunks table must exist")
    }

    func testFTSTableExists() throws {
        let exists = try db.tableExists("chunks_fts")
        XCTAssertTrue(exists, "chunks_fts FTS5 table must exist")
    }

    func testFTSTableUsesPrefixIndexAndUnicodeTokenizer() throws {
        let sql = try sqliteMasterSQL(name: "chunks_fts", path: tempDBPath)

        XCTAssertTrue(sql.contains("prefix='2 3 4'"))
        XCTAssertTrue(sql.contains("tokenize='unicode61 remove_diacritics 2'"))
    }

    func testBrainbarAgentsTableExists() throws {
        let exists = try db.tableExists("brainbar_agents")
        XCTAssertTrue(exists, "brainbar_agents table must exist")
    }

    func testBrainbarSubscriptionsTableExists() throws {
        let exists = try db.tableExists("brainbar_subscriptions")
        XCTAssertTrue(exists, "brainbar_subscriptions table must exist")
    }

    func testSchemaMigrationsTableIncludesDetailsForHybridHelperParity() throws {
        let columns = try sqliteTableColumns(path: tempDBPath, table: "schema_migrations")

        XCTAssertTrue(columns.contains("name"))
        XCTAssertTrue(columns.contains("applied_at"))
        XCTAssertTrue(
            columns.contains("details"),
            "Swift startup must keep schema_migrations compatible with the Phase D Python helper"
        )
    }

    func testLegacyFiveColumnFTSSchemaMigratesToSevenColumnsAndKeepsSearchWorking() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-legacy-fts-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    source_file TEXT NOT NULL DEFAULT 'brainbar',
                    project TEXT,
                    content_type TEXT DEFAULT 'assistant_text',
                    char_count INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'claude_code',
                    conversation_id TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    tags TEXT DEFAULT '[]',
                    summary TEXT,
                    importance REAL DEFAULT 5
                );
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    content, summary, tags, resolved_query, chunk_id UNINDEXED,
                    prefix='2 3 4',
                    tokenize='unicode61 remove_diacritics 2'
                );
                CREATE VIRTUAL TABLE chunks_fts_trigram USING fts5(
                    content, summary, tags, resolved_query, chunk_id UNINDEXED,
                    tokenize='trigram'
                );
                CREATE TRIGGER chunks_fts_insert AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(content, summary, tags, resolved_query, chunk_id)
                    VALUES (new.content, new.summary, new.tags, NULL, new.id);
                END;
                CREATE TRIGGER chunks_fts_update AFTER UPDATE ON chunks BEGIN
                    DELETE FROM chunks_fts WHERE chunk_id = old.id;
                    INSERT INTO chunks_fts(content, summary, tags, resolved_query, chunk_id)
                    VALUES (new.content, new.summary, new.tags, NULL, new.id);
                END;
                INSERT INTO chunks (
                    id, content, metadata, source_file, project, content_type,
                    char_count, source, conversation_id, tags, summary, importance
                )
                VALUES (
                    'legacy-fts-row',
                    'Legacy Swift FTS row mentions ContractNeedle',
                    '{}',
                    'brainbar',
                    'brainlayer',
                    'assistant_text',
                    43,
                    'mcp',
                    'legacy-session',
                    '["schema"]',
                    'Legacy summary',
                    5
                );
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let migrated = BrainDatabase(path: legacyPath)
        XCTAssertTrue(migrated.isOpen)
        XCTAssertNil(migrated.lastOpenError)

        let ftsColumns = try sqliteTableColumns(path: legacyPath, table: "chunks_fts")
        let trigramColumns = try sqliteTableColumns(path: legacyPath, table: "chunks_fts_trigram")
        XCTAssertTrue(ftsColumns.isSuperset(of: ["content", "summary", "tags", "resolved_query", "key_facts", "resolved_queries", "chunk_id"]))
        XCTAssertTrue(trigramColumns.isSuperset(of: ["content", "summary", "tags", "resolved_query", "key_facts", "resolved_queries", "chunk_id"]))

        let results = try migrated.search(query: "ContractNeedle", limit: 10)
        XCTAssertEqual(results.first?["chunk_id"] as? String, "legacy-fts-row")
        XCTAssertEqual(try sqliteCount(path: legacyPath, table: "chunks_fts"), 1)
        XCTAssertEqual(try sqliteCount(path: legacyPath, table: "chunks_fts_trigram"), 1)
        migrated.close()

        let reopened = BrainDatabase(path: legacyPath)
        defer { reopened.close() }
        XCTAssertTrue(reopened.isOpen)
        XCTAssertEqual(try sqliteCount(path: legacyPath, table: "chunks_fts"), 1)
        XCTAssertEqual(try sqliteCount(path: legacyPath, table: "chunks_fts_trigram"), 1)
        XCTAssertEqual(try reopened.search(query: "ContractNeedle", limit: 10).first?["chunk_id"] as? String, "legacy-fts-row")
    }

    func testValidSevenColumnFTSOpenDoesNotRepopulateWhenCountsMatch() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-valid-fts-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    source_file TEXT NOT NULL DEFAULT 'brainbar',
                    project TEXT,
                    content_type TEXT DEFAULT 'assistant_text',
                    char_count INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'claude_code',
                    conversation_id TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    tags TEXT DEFAULT '[]',
                    summary TEXT,
                    resolved_query TEXT,
                    key_facts TEXT,
                    resolved_queries TEXT,
                    importance REAL DEFAULT 5
                );
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id UNINDEXED,
                    prefix='2 3 4',
                    tokenize='unicode61 remove_diacritics 2'
                );
                INSERT INTO chunks (
                    id, content, metadata, source_file, project, content_type,
                    char_count, source, conversation_id, tags, summary, importance
                )
                VALUES (
                    'valid-fts-row',
                    'Valid FTS row mentions NoRepopulateNeedle',
                    '{}',
                    'brainbar',
                    'brainlayer',
                    'assistant_text',
                    43,
                    'mcp',
                    'valid-session',
                    '["schema"]',
                    'Chunk table summary',
                    5
                );
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                VALUES (
                    'Valid FTS row mentions NoRepopulateNeedle',
                    'FTS sentinel summary',
                    '["schema"]',
                    NULL,
                    NULL,
                    NULL,
                    'valid-fts-row'
                );
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let migrated = BrainDatabase(path: legacyPath)
        defer { migrated.close() }

        XCTAssertTrue(migrated.isOpen)
        XCTAssertEqual(
            try sqliteScalarString(path: legacyPath, sql: "SELECT summary FROM chunks_fts WHERE chunk_id = 'valid-fts-row'"),
            "FTS sentinel summary"
        )
        XCTAssertEqual(try migrated.search(query: "NoRepopulateNeedle", limit: 10).first?["chunk_id"] as? String, "valid-fts-row")
    }

    func testLegacyChunksSchemaAddsSenderColumnOnOpen() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-legacy-sender-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    conversation_id TEXT,
                    content_type TEXT
                )
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let legacyDB = BrainDatabase(path: legacyPath)
        defer { legacyDB.close() }

        XCTAssertTrue(legacyDB.isOpen)
        let columns = try sqliteTableColumns(path: legacyPath, table: "chunks")
        XCTAssertTrue(columns.contains("sender"))
    }

    func testReadOnlyLegacyChunksSchemaExpandChunkWithoutSenderColumn() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-readonly-legacy-sender-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    conversation_id TEXT,
                    project TEXT,
                    content_type TEXT,
                    importance REAL,
                    created_at TEXT,
                    summary TEXT,
                    tags TEXT
                );
                INSERT INTO chunks (
                    id, content, metadata, conversation_id, project, content_type,
                    importance, created_at, summary, tags
                ) VALUES
                    ('legacy-user-1', 'User asks for copy', '{}', 'legacy-thread', 'brainlayer', 'user_message', 5, '2026-05-28T21:00:00Z', '', '[]'),
                    ('legacy-assistant', 'Make your next big call with confidence.', '{}', 'legacy-thread', 'brainlayer', 'user_message', 5, '2026-05-28T21:01:00Z', '', '[]'),
                    ('legacy-user-2', 'Only this line was user-authored.', '{}', 'legacy-thread', 'brainlayer', 'user_message', 5, '2026-05-28T21:02:00Z', '', '[]');
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let legacyReader = BrainDatabase(
            path: legacyPath,
            openConfiguration: BrainDatabase.OpenConfiguration(readOnly: true)
        )
        defer { legacyReader.close() }

        XCTAssertTrue(legacyReader.isOpen)
        XCTAssertFalse(try sqliteTableColumns(path: legacyPath, table: "chunks").contains("sender"))

        let expanded = try legacyReader.expandChunk(
            id: "legacy-assistant", before: 1, after: 1, includeFullTargetContent: true
        )
        let target = try XCTUnwrap(expanded["target"] as? [String: Any])
        let context = try XCTUnwrap(expanded["context"] as? [[String: Any]])

        XCTAssertEqual(target["chunk_id"] as? String, "legacy-assistant")
        XCTAssertEqual(target["content"] as? String, "Make your next big call with confidence.")
        XCTAssertNil(target["sender"] as? String)
        XCTAssertEqual(context.compactMap { $0["chunk_id"] as? String }, ["legacy-user-1", "legacy-user-2"])
    }

    func testReadOnlyOpenConfigurationAllowsDashboardReadsButRejectsWrites() throws {
        try db.insertChunk(
            id: "readonly-seed",
            content: "Seed row for read-only dashboard stats",
            sessionId: "readonly",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )

        let reader = BrainDatabase(
            path: tempDBPath,
            openConfiguration: .init(readOnly: true)
        )
        defer { reader.close() }

        let stats = try reader.dashboardStats(activityWindowMinutes: 30, bucketCount: 6)
        XCTAssertEqual(stats.chunkCount, 1)
        XCTAssertThrowsError(
            try reader.insertChunk(
                id: "readonly-write",
                content: "This write must not land from the UI process",
                sessionId: "readonly",
                project: "brainlayer",
                contentType: "assistant_text",
                importance: 5
            )
        )
    }

    func testOpenConfigurationCanSkipStartupMigrationsForManagedLiveDatabase() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-skip-migrations-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    source_file TEXT NOT NULL DEFAULT 'brainbar'
                );
            """
        )
        let beforeSchemaObjects = try sqliteMasterObjectNames(path: legacyPath)
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let managedDB = BrainDatabase(
            path: legacyPath,
            openConfiguration: .init(runMigrations: false)
        )
        defer { managedDB.close() }

        XCTAssertTrue(managedDB.isOpen)
        XCTAssertFalse(
            try sqliteTableColumns(path: legacyPath, table: "chunks").contains("sender"),
            "Managed live opens must not run startup migrations or DDL that competes with the drain writer."
        )
        XCTAssertEqual(
            try sqliteMasterObjectNames(path: legacyPath),
            beforeSchemaObjects,
            "Managed live opens must remain schema-neutral and avoid startup DDL."
        )
    }

    func testStoreRollsBackInsertedChunkWhenPostInsertValidationFails() throws {
        let beforeCount = try sqliteCount(path: tempDBPath, table: "chunks")
        db.failNextStoreAfterInsertForTesting = true

        XCTAssertThrowsError(
            try db.store(
                content: "This capture must roll back completely",
                tags: ["atomicity"],
                importance: 7,
                source: "quick-capture"
            )
        )

        let afterCount = try sqliteCount(path: tempDBPath, table: "chunks")
        XCTAssertEqual(afterCount, beforeCount)
        let partialRows = try sqliteCount(
            path: tempDBPath,
            sql: "SELECT COUNT(*) FROM chunks WHERE content = 'This capture must roll back completely'"
        )
        XCTAssertEqual(partialRows, 0)
    }

    func testStoreOrQueueWithinBudgetQueuesReadOnlySQLiteFailures() throws {
        let queuePath = URL(fileURLWithPath: brainBarTestTemporaryPath())
            .appendingPathComponent("brainbar-readonly-queue-\(UUID().uuidString).jsonl")
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath.path, 1)
        defer {
            unsetenv("BRAINBAR_PENDING_STORES_PATH")
            try? FileManager.default.removeItem(at: queuePath)
        }

        let reader = BrainDatabase(
            path: tempDBPath,
            openConfiguration: .init(readOnly: true)
        )
        defer { reader.close() }

        let outcome = try reader.storeOrQueueWithinBudget(
            content: "Queued because the BrainBar DB handle is read-only",
            tags: ["readonly"],
            importance: 6,
            source: "quick-capture",
            busyTimeoutMillis: 1
        )

        guard case .queued(let queueID, let queuedAt, let chunkID, _) = outcome else {
            XCTFail("Expected queued outcome, got \(outcome)")
            return
        }
        XCTAssertFalse(queueID.isEmpty)
        XCTAssertTrue(chunkID.hasPrefix("brainbar-"))
        XCTAssertNotNil(ISO8601DateFormatter().date(from: queuedAt))
        let queuedPayload = try String(contentsOf: queuePath, encoding: .utf8)
        XCTAssertTrue(queuedPayload.contains("Queued because the BrainBar DB handle is read-only"))
        XCTAssertTrue(queuedPayload.contains(queueID))
        XCTAssertTrue(queuedPayload.contains(queuedAt))
        XCTAssertTrue(queuedPayload.contains(chunkID))
    }

    func testQueuedStorePreassignsChunkIDAndFlushReusesIt() throws {
        let queuePath = URL(fileURLWithPath: brainBarTestTemporaryPath())
            .appendingPathComponent("brainbar-preassigned-queue-\(UUID().uuidString).jsonl")
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath.path, 1)
        defer {
            unsetenv("BRAINBAR_PENDING_STORES_PATH")
            try? FileManager.default.removeItem(at: queuePath)
        }

        var lockDB: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        XCTAssertEqual(sqlite3_open_v2(tempDBPath, &lockDB, flags, nil), SQLITE_OK)
        guard let lockDB else {
            XCTFail("Failed to open secondary lock connection")
            return
        }
        defer { sqlite3_close(lockDB) }

        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        var lockHeld = true
        defer {
            if lockHeld {
                sqlite3_exec(lockDB, "ROLLBACK", nil, nil, nil)
            }
        }

        let queuedContent = "Queued store should preserve its preassigned chunk id"
        let outcome = try db.storeOrQueueWithinBudget(
            content: queuedContent,
            tags: ["queue-id-reuse"],
            importance: 6,
            source: "mcp",
            busyTimeoutMillis: 1
        )

        guard case .queued(let queueID, let queuedAt, let chunkID, _) = outcome else {
            XCTFail("Expected queued outcome, got \(outcome)")
            return
        }
        XCTAssertFalse(queueID.isEmpty)
        XCTAssertTrue(chunkID.hasPrefix("brainbar-"))
        XCTAssertNotNil(ISO8601DateFormatter().date(from: queuedAt))

        let queuedLines = try String(contentsOf: queuePath, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
        let firstQueuedLine = try XCTUnwrap(queuedLines.first)
        let queuedData = Data(firstQueuedLine.utf8)
        let queuedPayload = try XCTUnwrap(JSONSerialization.jsonObject(with: queuedData) as? [String: Any])
        XCTAssertEqual(queuedPayload["content"] as? String, queuedContent)
        XCTAssertEqual(queuedPayload["queue_id"] as? String, queueID)
        XCTAssertEqual(queuedPayload["chunk_id"] as? String, chunkID)

        XCTAssertEqual(sqlite3_exec(lockDB, "ROLLBACK", nil, nil, nil), SQLITE_OK)
        lockHeld = false

        let flushed = db.flushPendingStores()
        XCTAssertEqual(flushed.count, 1)
        XCTAssertEqual(flushed.first?.storedChunk.chunkID, chunkID)
        XCTAssertEqual(
            try sqliteScalarString(path: tempDBPath, sql: "SELECT id FROM chunks WHERE content = '\(queuedContent)'"),
            chunkID
        )
    }

    func testFlushPendingStoresUsesQueuedAtAsCreatedAtAndPreservesProject() throws {
        let queuePath = URL(fileURLWithPath: brainBarTestTemporaryPath())
            .appendingPathComponent("brainbar-stamping-queue-\(UUID().uuidString).jsonl")
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath.path, 1)
        defer {
            unsetenv("BRAINBAR_PENDING_STORES_PATH")
            try? FileManager.default.removeItem(at: queuePath)
        }

        let queuedAt = "2026-06-06T18:45:12Z"
        let chunkID = "brainbar-queuedstamp1"
        let payload: [String: Any] = [
            "content": "Queued BrainBar store must keep reservation metadata",
            "tags": ["brainbar", "queue"],
            "importance": 8,
            "source": "mcp",
            "queue_id": "queue-stamp-test",
            "queued_at": queuedAt,
            "chunk_id": chunkID,
            "project": "brainlayer"
        ]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        try (data + Data([0x0A])).write(to: queuePath)

        let flushed = db.flushPendingStores()

        XCTAssertEqual(flushed.count, 1)
        XCTAssertEqual(flushed.first?.storedChunk.chunkID, chunkID)
        XCTAssertEqual(
            try sqliteScalarString(path: tempDBPath, sql: "SELECT created_at FROM chunks WHERE id = '\(chunkID)'"),
            queuedAt
        )
        XCTAssertEqual(
            try sqliteScalarString(path: tempDBPath, sql: "SELECT project FROM chunks WHERE id = '\(chunkID)'"),
            "brainlayer"
        )
    }

    func testStoreOrQueueWithinDefaultBudgetStoresAfterBriefWriteLock() throws {
        let queuePath = URL(fileURLWithPath: brainBarTestTemporaryPath())
            .appendingPathComponent("brainbar-brief-lock-queue-\(UUID().uuidString).jsonl")
        setenv("BRAINBAR_PENDING_STORES_PATH", queuePath.path, 1)
        defer {
            unsetenv("BRAINBAR_PENDING_STORES_PATH")
            try? FileManager.default.removeItem(at: queuePath)
        }

        var lockDB: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        XCTAssertEqual(sqlite3_open_v2(tempDBPath, &lockDB, flags, nil), SQLITE_OK)
        guard let lockDB else {
            XCTFail("Failed to open secondary lock connection")
            return
        }
        defer { sqlite3_close(lockDB) }

        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        let releaseExpectation = expectation(description: "release brief write lock")
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.2, execute: DispatchWorkItem {
            sqlite3_exec(lockDB, "COMMIT", nil, nil, nil)
            releaseExpectation.fulfill()
        })

        let outcome = try db.storeOrQueueWithinBudget(
            content: "StoreOrQueue should wait through a brief writer lock",
            tags: ["brief-lock"],
            importance: 6,
            source: "mcp"
        )

        guard case .stored(let stored) = outcome else {
            XCTFail("Expected stored outcome after brief lock, got \(outcome)")
            wait(for: [releaseExpectation], timeout: 2.0)
            return
        }
        XCTAssertTrue(stored.chunkID.hasPrefix("brainbar-"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
        wait(for: [releaseExpectation], timeout: 2.0)
    }

    func testInjectionEventsTableExists() throws {
        let exists = try db.tableExists("injection_events")
        XCTAssertTrue(exists, "injection_events table must exist")
    }

    func testQueueIDExpressionIndexExists() throws {
        let sql = try sqliteMasterSQL(name: "idx_chunks_brainbar_queue_id", path: tempDBPath)

        XCTAssertTrue(sql.contains("json_extract(metadata, '$.brainbar_queue_id')"))
        XCTAssertTrue(sql.contains("json_valid(metadata)"))
        XCTAssertTrue(sql.contains("json_extract(metadata, '$.brainbar_queue_id') IS NOT NULL"))
    }

    func testQueueIDExpressionIndexMigratesExistingSchema() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-legacy-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let legacyDB = BrainDatabase(path: legacyPath)
        defer { legacyDB.close() }

        let sql = try sqliteMasterSQL(name: "idx_chunks_brainbar_queue_id", path: legacyPath)
        XCTAssertTrue(sql.contains("json_extract(metadata, '$.brainbar_queue_id')"))
    }

    func testQueueIDExpressionIndexMigratesExistingSchemaWithMalformedMetadata() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-legacy-malformed-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                INSERT INTO chunks (id, content, metadata)
                VALUES ('legacy-bad-metadata', 'Legacy malformed metadata row', '{not json');
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let legacyDB = BrainDatabase(path: legacyPath)
        defer { legacyDB.close() }

        XCTAssertTrue(legacyDB.isOpen)
        let sql = try sqliteMasterSQL(name: "idx_chunks_brainbar_queue_id", path: legacyPath)
        XCTAssertTrue(sql.contains("json_valid(metadata)"))
    }

    func testQueueIDLookupUsesExpressionIndex() throws {
        db.exec("""
            INSERT INTO chunks (
                id, content, metadata, source_file, project, content_type, char_count, source, tags, importance, preview_text
            ) VALUES (
                'queued-indexed',
                'Queued chunk metadata lookup',
                '{"brainbar_queue_id":"brainbar-pending-lookup"}',
                'brainbar-store',
                'brainbar',
                'assistant_text',
                28,
                'mcp',
                '[]',
                5,
                'Queued chunk metadata lookup'
            )
        """)

        let plan = try sqliteQueryPlan(
            path: tempDBPath,
            sql: """
                EXPLAIN QUERY PLAN
                SELECT 1
                FROM chunks
                WHERE json_valid(metadata)
                  AND json_extract(metadata, '$.brainbar_queue_id') = ?
                LIMIT 1
            """,
            binds: ["brainbar-pending-lookup"]
        )

        XCTAssertTrue(
            plan.contains(where: { $0.localizedCaseInsensitiveContains("idx_chunks_brainbar_queue_id") }),
            "Queue ID dedupe lookups should use the dedicated expression index"
        )
    }

    func testLargeTrigramDesyncDoesNotForceSynchronousStartupRebuild() {
        let decision = BrainDatabase.trigramStartupRepairDecision(
            tableExists: true,
            schemaIsValid: true,
            chunkCount: 359_890,
            trigramCount: 0
        )

        XCTAssertEqual(decision, .skipBackfill)
    }

    func testTrigramMaintenanceBatchSizeIsClampedForExternalInput() {
        XCTAssertEqual(BrainDatabase.normalizedTrigramMaintenanceBatchSize(0), 1)
        XCTAssertEqual(BrainDatabase.normalizedTrigramMaintenanceBatchSize(42), 42)
        XCTAssertEqual(
            BrainDatabase.normalizedTrigramMaintenanceBatchSize(Int.max),
            BrainDatabase.maximumTrigramMaintenanceBatchSize
        )
    }

    func testTrigramReadFailureCannotReportDone() throws {
        try seedTrigramMaintenanceRows(count: 4)
        let handle = try XCTUnwrap(db.dbHandle)
        // Arm the interrupt at statement start, after prepare, so sqlite3_step itself fails.
        for query in ["SELECT COUNT(*) FROM chunks", "SELECT COALESCE(MAX(rowid), 0), COUNT(*)"] {
            var events: [BrainDatabase.TrigramMaintenanceProgress] = []
            try query.withCString { prefix in
                func armFailure() {
                    sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_STMT), { _, context, statement, _ in
                        guard let context, let statement,
                              let sql = sqlite3_sql(OpaquePointer(statement)),
                              String(cString: sql).hasPrefix(String(cString: context.assumingMemoryBound(to: CChar.self)))
                        else { return 0 }
                        sqlite3_interrupt(sqlite3_db_handle(OpaquePointer(statement)))
                        return 0
                    }, UnsafeMutableRawPointer(mutating: prefix))
                }
                defer { sqlite3_trace_v2(handle, 0, nil, nil) }
                let firstCount = query.hasPrefix("SELECT COUNT")
                if firstCount { armFailure() }
                XCTAssertThrowsError(try db.triggerTrigramRebuild(batchSize: 2, progress: { event in
                    events.append(event)
                    if event.state == .running { armFailure() }
                })) { error in
                    guard case BrainDatabase.DBError.step(SQLITE_INTERRUPT) = error else {
                        return XCTFail("Unexpected error \(error)")
                    }
                }
                XCTAssertEqual(events.map(\.processed), firstCount ? [] : [2])
            }
        }
    }

    func testTrigramReceiptCountsOnlyRowsStillPresent() throws {
        try seedTrigramMaintenanceRows(count: 4)
        let result = try db.triggerTrigramRebuild(batchSize: 2, progress: { event in
            guard event.state == .running, event.processed == 2 else { return }
            do {
                try sqliteExecWrite(path: self.tempDBPath, sql: "DELETE FROM chunks WHERE id='trigram-maintenance-3'")
            } catch { XCTFail("Fixture write failed: \(error)") }
        })
        XCTAssertEqual(result.total, 4)
        XCTAssertEqual(result.processed, 3)
    }

    func testTriggerTrigramRebuildBackfillsInBatchesWithProgress() throws {
        try seedTrigramMaintenanceRows(count: 5)
        try sqliteExecWrite(path: tempDBPath, sql: "DELETE FROM chunks_fts_trigram")
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 0)

        var events: [BrainDatabase.TrigramMaintenanceProgress] = []
        let final = try db.triggerTrigramRebuild(batchSize: 2, progress: { event in
            events.append(event)
        })

        XCTAssertEqual(final.state, .done)
        XCTAssertEqual(final.total, 5)
        XCTAssertEqual(final.processed, 5)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 5)
        XCTAssertGreaterThanOrEqual(events.filter { $0.state == .running }.count, 2)
        XCTAssertEqual(events.last?.state, .done)
    }

    func testTriggerTrigramRebuildHonorsCancellationBetweenBatches() throws {
        try seedTrigramMaintenanceRows(count: 5)
        try sqliteExecWrite(path: tempDBPath, sql: "DELETE FROM chunks_fts_trigram")

        var events: [BrainDatabase.TrigramMaintenanceProgress] = []
        let final = try db.triggerTrigramRebuild(
            batchSize: 2,
            shouldCancel: { !events.isEmpty },
            progress: { event in events.append(event) }
        )

        XCTAssertEqual(final.state, .cancelled)
        XCTAssertEqual(final.processed, 2)
        XCTAssertEqual(final.total, 5)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 2)
        XCTAssertEqual(events.last?.state, .cancelled)
    }

    func testTriggerTrigramRebuildCancellationPreservesUnprocessedLiveRows() throws {
        try seedTrigramMaintenanceRows(count: 5)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 5)

        var events: [BrainDatabase.TrigramMaintenanceProgress] = []
        let final = try db.triggerTrigramRebuild(
            batchSize: 2,
            shouldCancel: { !events.isEmpty },
            progress: { event in events.append(event) }
        )

        XCTAssertEqual(final.state, .cancelled)
        XCTAssertEqual(final.processed, 2)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 5)
    }

    func testTriggerTrigramRebuildAllowsWritersBetweenBatches() throws {
        try seedTrigramMaintenanceRows(count: 4)
        try sqliteExecWrite(path: tempDBPath, sql: "DELETE FROM chunks_fts_trigram")

        var insertedDuringProgress = false
        var concurrentInsertError: Error?
        let final = try db.triggerTrigramRebuild(batchSize: 2, progress: { event in
            guard event.state == .running, !insertedDuringProgress else { return }
            do {
                try sqliteExecWrite(
                    path: self.tempDBPath,
                    sql: """
                        INSERT INTO chunks (
                            id, content, metadata, source_file, project, content_type, importance, conversation_id, char_count, tags, summary, preview_text
                        ) VALUES (
                            'trigram-concurrent-writer',
                            'Concurrent writer should acquire the lock between trigram batches',
                            '{}',
                            'brainbar',
                            'brainlayer',
                            'assistant_text',
                            5,
                            'trigram-maintenance',
                            67,
                            '[]',
                            '',
                            'Concurrent writer should acquire the lock between trigram batches'
                        )
                    """
                )
                insertedDuringProgress = true
            } catch {
                concurrentInsertError = error
            }
        })

        XCTAssertEqual(final.state, .done)
        XCTAssertNil(concurrentInsertError)
        XCTAssertTrue(insertedDuringProgress)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks"), 5)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 5)
    }

    func testTriggerTrigramRebuildProgressTracksActualRowsAcrossSparseRowIDs() throws {
        try seedTrigramMaintenanceRows(count: 5)
        try sqliteExecWrite(
            path: tempDBPath,
            sql: "DELETE FROM chunks WHERE id IN ('trigram-maintenance-2', 'trigram-maintenance-4')"
        )
        try sqliteExecWrite(path: tempDBPath, sql: "DELETE FROM chunks_fts_trigram")

        var runningProgress: [Int] = []
        let final = try db.triggerTrigramRebuild(batchSize: 2, progress: { event in
            guard event.state == .running else { return }
            runningProgress.append(event.processed)
        })

        XCTAssertEqual(runningProgress, [2, 3])
        XCTAssertEqual(final.state, .done)
        XCTAssertEqual(final.processed, 3)
        XCTAssertEqual(final.total, 3)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 3)
    }

    func testTriggerTrigramRebuildDoesNotDuplicateRowsWhenChunkUpdatesBetweenBatches() throws {
        try seedTrigramMaintenanceRows(count: 4)
        try sqliteExecWrite(path: tempDBPath, sql: "DELETE FROM chunks_fts_trigram")

        var updatedDuringProgress = false
        var concurrentUpdateError: Error?
        let final = try db.triggerTrigramRebuild(batchSize: 2, progress: { event in
            guard event.state == .running, !updatedDuringProgress else { return }
            do {
                try sqliteExecWrite(
                    path: self.tempDBPath,
                    sql: """
                        UPDATE chunks
                        SET content = 'Updated not-yet-processed chunk during trigram maintenance'
                        WHERE id = 'trigram-maintenance-3'
                    """
                )
                updatedDuringProgress = true
            } catch {
                concurrentUpdateError = error
            }
        })

        XCTAssertEqual(final.state, .done)
        XCTAssertNil(concurrentUpdateError)
        XCTAssertTrue(updatedDuringProgress)
        XCTAssertEqual(
            try sqliteCount(
                path: tempDBPath,
                sql: "SELECT COUNT(*) FROM chunks_fts_trigram WHERE chunk_id = 'trigram-maintenance-3'"
            ),
            1
        )
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 4)
    }

    func testUpsertSubscriptionRecoversMissingPubSubTables() throws {
        db.exec("DROP TABLE IF EXISTS brainbar_subscriptions")
        db.exec("DROP TABLE IF EXISTS brainbar_agents")

        let record = try db.upsertSubscription(agentID: "agent-a", tags: ["agent-message"])

        XCTAssertEqual(record.agentID, "agent-a")
        XCTAssertEqual(record.tags, ["agent-message"])
        XCTAssertTrue(try db.tableExists("brainbar_agents"))
        XCTAssertTrue(try db.tableExists("brainbar_subscriptions"))
    }

    // MARK: - Search (FTS5)

    func testFTSSearchReturnsResults() throws {
        // Insert a test chunk
        try db.insertChunk(
            id: "test-chunk-1",
            content: "Authentication was implemented using JWT tokens with refresh rotation",
            sessionId: "session-1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )

        let results = try db.search(query: "authentication JWT", limit: 10)
        XCTAssertFalse(results.isEmpty, "FTS search should find the inserted chunk")
        XCTAssertEqual(results.first?["chunk_id"] as? String, "test-chunk-1")
    }

    func testFTSSearchHidesDesktopAndAlwaysExcludesBrainWorkersWhenSourceClassExists() throws {
        db.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        let rows: [(String, String?)] = [
            ("source-class-cli", "cli-agent"),
            ("source-class-desktop", "desktop"),
            ("source-class-agent-thinking", "agent-thinking"),
            ("source-class-subagent", "subagent"),
            ("source-class-brain-worker", "brain-worker"),
            ("source-class-fleet", "fleet-coordination"),
            ("source-class-null", nil),
        ]
        for (chunkID, sourceClass) in rows {
            try db.insertChunk(
                id: chunkID,
                content: "SwiftSourceClassNeedle searchable contract \(chunkID)",
                sessionId: "source-class-session",
                project: "brainlayer",
                contentType: "assistant_text",
                importance: 7
            )
            if let sourceClass {
                db.exec("UPDATE chunks SET source_class = '\(sourceClass)' WHERE id = '\(chunkID)'")
            }
        }

        let resultIDs = Set(try db.search(query: "SwiftSourceClassNeedle", limit: 20).compactMap {
            $0["chunk_id"] as? String
        })
        let expected = Set(["source-class-cli", "source-class-subagent", "source-class-fleet", "source-class-null"])

        XCTAssertEqual(resultIDs, expected)
        XCTAssertFalse(resultIDs.contains("source-class-desktop"))
        XCTAssertFalse(resultIDs.contains("source-class-agent-thinking"))
        XCTAssertFalse(resultIDs.contains("source-class-brain-worker"))
        XCTAssertTrue(try db.search(query: "source-class-desktop", limit: 1).isEmpty)
        XCTAssertTrue(try db.search(query: "source-class-agent-thinking", limit: 1).isEmpty)

        // The unadvertised opt-in reveals desktop and thinking, never brain-workers (#1824).
        let optedIn = Set(try db.search(query: "SwiftSourceClassNeedle", limit: 20, includeHiddenSourceClasses: true)
            .compactMap { $0["chunk_id"] as? String })
        XCTAssertEqual(optedIn, expected.union(["source-class-desktop", "source-class-agent-thinking"]))
        XCTAssertTrue(
            try db.search(query: "source-class-brain-worker", limit: 1, includeHiddenSourceClasses: true).isEmpty
        )
        XCTAssertTrue(try db.search(query: "source-class-brain-worker", limit: 1).isEmpty)
    }

    func testSearchSkipsTrigramFallbackWhenTableMissingAndMigrationsDisabled() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-no-trigram-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    source_file TEXT NOT NULL DEFAULT 'brainbar',
                    project TEXT,
                    content_type TEXT DEFAULT 'assistant_text',
                    char_count INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'claude_code',
                    conversation_id TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    tags TEXT DEFAULT '[]',
                    summary TEXT,
                    importance REAL DEFAULT 5,
                    superseded_by TEXT,
                    aggregated_into TEXT,
                    archived_at TEXT,
                    archived INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active'
                );
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id UNINDEXED,
                    prefix='2 3 4',
                    tokenize='unicode61 remove_diacritics 2'
                );
                INSERT INTO chunks (
                    id, content, metadata, source_file, project, content_type,
                    char_count, source, conversation_id, tags, summary, importance, status
                )
                VALUES (
                    'legacy-no-trigram-row',
                    'Primary FTS row mentions NoTrigramNeedle',
                    '{}',
                    'brainbar',
                    'brainlayer',
                    'assistant_text',
                    39,
                    'mcp',
                    'legacy-session',
                    '["schema"]',
                    'Legacy summary',
                    5,
                    'active'
                );
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, key_facts, resolved_queries, chunk_id)
                VALUES ('Primary FTS row mentions NoTrigramNeedle', 'Legacy summary', '["schema"]', NULL, NULL, NULL, 'legacy-no-trigram-row');
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }
        let legacy = BrainDatabase(
            path: legacyPath,
            openConfiguration: .init(readOnly: false, runMigrations: false)
        )
        defer { legacy.close() }
        XCTAssertTrue(legacy.isOpen)
        XCTAssertFalse(try legacy.tableExists("chunks_fts_trigram"))

        let results = try legacy.search(query: "NoTrigramNeedle", limit: 10)

        XCTAssertFalse(try legacy.tableExists("chunks_fts_trigram"))
        XCTAssertEqual(results.first?["chunk_id"] as? String, "legacy-no-trigram-row")
    }

    func testFTSSearchLongNaturalLanguageQueryUsesRecallMode() throws {
        try db.insertChunk(
            id: "sonnet-role-rule",
            content: "CURSOR SPAWN RULE: repoGolem launcher Cursor workers must pin model:sonnet with explicit role contracts.",
            sessionId: "session-sonnet-rule",
            project: "golems",
            contentType: "assistant_text",
            importance: 9
        )

        let results = try db.search(
            query: "cursor spawned with model sonnet model not pinned repoGolem under specification",
            limit: 10,
            project: "golems"
        )
        let resultIDs = results.compactMap { $0["chunk_id"] as? String }

        XCTAssertTrue(resultIDs.contains("sonnet-role-rule"))
    }

    func testProjectScopedSearchIncludesGlobalChunks() throws {
        try db.insertChunk(
            id: "global-role-contract",
            content: "GlobalRoleContractNeedle applies to every repoGolem worker role.",
            sessionId: "session-global-role",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 8
        )
        db.exec("UPDATE chunks SET project = NULL WHERE id = 'global-role-contract'")

        let results = try db.search(query: "GlobalRoleContractNeedle", limit: 10, project: "golems")
        let resultIDs = results.compactMap { $0["chunk_id"] as? String }

        XCTAssertTrue(resultIDs.contains("global-role-contract"))
    }

    func testSearchReturnsEmptyForNoMatch() throws {
        let results = try db.search(query: "xyznonexistent123", limit: 10)
        XCTAssertTrue(results.isEmpty)
    }

    func testSearchReturnsEmptyForBlankQuery() throws {
        try db.insertChunk(
            id: "blank-query-decoy",
            content: "Blank searches should not hit arbitrary content.",
            sessionId: "session-blank",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )

        let results = try db.search(query: "   ", limit: 10)

        XCTAssertTrue(results.isEmpty)
    }

    func testSearchExactChunkIDShortCircuitsFTS() throws {
        try db.insertChunk(
            id: "brainbar-5ac50aa1-ed5",
            content: "Exact chunk lookup should not require the identifier to appear in content.",
            sessionId: "session-exact",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 9
        )
        try db.insertChunk(
            id: "brainbar-d01",
            content: "Decoy chunk mentions brainbar-5ac50aa1-ed5 but must not outrank the exact chunk id.",
            sessionId: "session-decoy",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 9
        )

        let results = try db.search(query: "brainbar-5ac50aa1-ed5", limit: 10)

        XCTAssertEqual(results.first?["chunk_id"] as? String, "brainbar-5ac50aa1-ed5")
    }

    func testSearchExactChunkIDRespectsProjectScope() throws {
        try db.insertChunk(
            id: "brainbar-scoped-001",
            content: "Project-scoped exact id lookup should return only matching project chunks.",
            sessionId: "session-scope",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 8
        )

        let scoped = try db.search(query: "brainbar-scoped-001", limit: 10, project: "brainlayer")
        let wrongScope = try db.search(query: "brainbar-scoped-001", limit: 10, project: "voicelayer")

        XCTAssertEqual(scoped.first?["chunk_id"] as? String, "brainbar-scoped-001")
        XCTAssertTrue(wrongScope.isEmpty)
    }

    func testSearchUsesTrigramFTSForIdentifierSubstrings() throws {
        try db.insertChunk(
            id: "trigram-hit",
            content: "stalker-golem queue note",
            sessionId: "session-trigram",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )

        let results = try db.search(query: "alker-go", limit: 10)

        XCTAssertEqual(results.first?["chunk_id"] as? String, "trigram-hit")
    }

    func testSearchAliasExpansionPreservesMultiwordSemantics() throws {
        db.exec("""
            INSERT INTO kg_entities (id, entity_type, name)
            VALUES ('entity-project-atlas', 'project', 'Project Atlas');
        """)
        db.exec("""
            INSERT INTO kg_entity_aliases (alias, entity_id)
            VALUES ('AtlasX', 'entity-project-atlas');
        """)
        try db.insertChunk(
            id: "alias-good",
            content: "Project Atlas reviewed rollout yesterday.",
            sessionId: "session-alias-good",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 8
        )
        try db.insertChunk(
            id: "alias-bad",
            content: "Met with Project Atlas yesterday.",
            sessionId: "session-alias-bad",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 8
        )

        let results = try db.search(query: "AtlasX rollout", limit: 10)
        let resultIDs = results.compactMap { $0["chunk_id"] as? String }

        XCTAssertTrue(resultIDs.contains("alias-good"))
        XCTAssertFalse(resultIDs.contains("alias-bad"))
    }

    func testSearchAliasExpansionNormalizesDotsConsistently() throws {
        db.exec("""
            INSERT INTO kg_entities (id, entity_type, name)
            VALUES ('entity-openai', 'org', 'Open.AI');
        """)
        db.exec("""
            INSERT INTO kg_entity_aliases (alias, entity_id)
            VALUES ('OpenAI', 'entity-openai');
        """)
        try db.insertChunk(
            id: "alias-dot",
            content: "Open.AI roadmap review notes.",
            sessionId: "session-alias-dot",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 8
        )

        let results = try db.search(query: "OpenAI roadmap", limit: 10)

        XCTAssertEqual(results.first?["chunk_id"] as? String, "alias-dot")
    }

    // MARK: - Store

    func testStoreCreatesChunk() throws {
        let stored = try db.store(
            content: "Decision: Use GRDB for SQLite access",
            tags: ["decision", "architecture"],
            importance: 8,
            source: "mcp"
        )

        XCTAssertFalse(stored.chunkID.isEmpty, "store should return a chunk ID")
        XCTAssertGreaterThan(stored.rowID, 0)

        // Verify it's searchable
        let results = try db.search(query: "GRDB SQLite", limit: 10)
        XCTAssertFalse(results.isEmpty)

        let createdAt = try XCTUnwrap(sqliteScalarString(
            path: tempDBPath,
            sql: "SELECT created_at FROM chunks WHERE id = '\(stored.chunkID)'"
        ))
        XCTAssertNotNil(ISO8601DateFormatter().date(from: createdAt))

        let stats = try db.dashboardStats(activityWindowMinutes: 5, bucketCount: 5)
        XCTAssertGreaterThan(stats.recentWriteFiveMinuteCount, 0)
    }

    // Honest-NULL contract for BrainBar dedupe columns.
    //
    // A from-scratch Swift port of Python's simhash64 shipped briefly and diverged: byte-identical
    // content produced fingerprints 25-31 hamming bits apart, so BrainBar rows carried values that
    // looked computed but could never match a Python-written row (find_duplicate's threshold is 3).
    // Until a faithful port lands with exact-hex parity tests against Python, store() must bind NULL
    // for all six columns. This test exists so nobody reintroduces a divergent port casually: a
    // shape assertion ("16 hex chars", "4 chars") passes for any wrong value, NULL does not.
    func testStoreBindsNullDedupeColumns() throws {
        let stored = try db.store(
            content: "Honest-NULL dedupe payload",
            tags: ["dedupe"],
            importance: 5,
            source: "mcp"
        )

        let escapedID = stored.chunkID.replacingOccurrences(of: "'", with: "''")

        // Guard the assertion below: if the row were missing, every IS NULL sum would be over an
        // empty result set and prove nothing.
        XCTAssertEqual(
            try sqliteScalarInt(path: tempDBPath, sql: "SELECT COUNT(*) FROM chunks WHERE id = '\(escapedID)'"),
            1,
            "stored chunk row must exist before asserting its dedupe columns"
        )

        let nullCount = try sqliteScalarInt(
            path: tempDBPath,
            sql: """
            SELECT (dedupe_hash IS NULL)
                 + (simhash IS NULL)
                 + (simhash_band_0 IS NULL)
                 + (simhash_band_1 IS NULL)
                 + (simhash_band_2 IS NULL)
                 + (simhash_band_3 IS NULL)
            FROM chunks WHERE id = '\(escapedID)'
            """
        )

        XCTAssertEqual(
            nullCount,
            6,
            "BrainBar must bind NULL for dedupe_hash, simhash and simhash_band_0..3 — a non-NULL value here is a dedupe port that has not been proven byte-identical to Python"
        )
    }

    func testNoAnalyzeOnOpenWriteOrReplay() throws {
        let root = URL(fileURLWithPath: brainBarTestTemporaryPath()).appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let path = root.appendingPathComponent("notes.db").path
        let database = BrainDatabase(path: path)
        database.close()
        removeBrainBarTestDatabase(path)
        let log = StatementLog()
        database.beforeSchemaForTesting = { try log.install(on: $0) }
        defer { database.close() }
        func analyses() -> [String] {
            log.statements.filter { $0.trimmingCharacters(in: .whitespacesAndNewlines).uppercased().hasPrefix("ANALYZE") }
        }
        database.reopenIfNeeded()
        XCTAssertTrue(database.isOpen)
        XCTAssertFalse(log.statements.isEmpty)
        XCTAssertEqual(analyses(), [])

        try database.insertChunk(id: "original", content: "Original note", sessionId: "session-1",
                                 project: "brainbar", contentType: "assistant_text", importance: 7)
        let outcome = try database.storeOrQueueWithinBudget(
            content: "Replacement note", tags: [], importance: 6, source: "mcp"
        )
        guard case let .stored(next) = outcome else { return XCTFail("Expected an immediate store") }
        XCTAssertTrue(try database.supersedeChunk(oldChunkID: "original", newChunkID: next.chunkID))
        XCTAssertTrue(try database.archiveChunk(id: next.chunkID))
        let queued = try database.queuePendingStore(content: "Replay note", tags: [], importance: 5, source: "mcp")
        XCTAssertEqual(database.flushPendingStores().map { $0.storedChunk.chunkID }, [queued.chunkID])
        XCTAssertEqual(analyses(), [])

        database.close()
        database.reopenIfNeeded()
        XCTAssertTrue(database.isOpen)
        XCTAssertEqual(analyses(), [])
    }

    func testStoreRetriesThroughTransientWriteLock() throws {
        var lockDB: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        XCTAssertEqual(sqlite3_open_v2(tempDBPath, &lockDB, flags, nil), SQLITE_OK)
        guard let lockDB else {
            XCTFail("Failed to open secondary lock connection")
            return
        }
        defer { sqlite3_close(lockDB) }

        XCTAssertEqual(sqlite3_exec(lockDB, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)

        let releaseExpectation = expectation(description: "release write lock")
        DispatchQueue.global().asyncAfter(deadline: .now() + 5.5, execute: DispatchWorkItem {
            sqlite3_exec(lockDB, "COMMIT", nil, nil, nil)
            releaseExpectation.fulfill()
        })

        let startedAt = Date()
        let stored = try db.store(
            content: "Store after transient lock",
            tags: ["retry"],
            importance: 5,
            source: "mcp"
        )

        XCTAssertFalse(stored.chunkID.isEmpty)
        XCTAssertGreaterThan(Date().timeIntervalSince(startedAt), 5.0)
        wait(for: [releaseExpectation], timeout: 7.0)
    }

    func testRecordInjectionEventPersistsSessionQueryChunkIDsAndTokenCount() throws {
        try db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "voicebar sleep recovery",
            chunkIDs: ["chunk-1", "chunk-2"],
            tokenCount: 77
        )

        let events = try db.listInjectionEvents(limit: 5)

        XCTAssertEqual(events.count, 1)
        XCTAssertEqual(events.first?.sessionID, "claude-session-1")
        XCTAssertEqual(events.first?.query, "voicebar sleep recovery")
        XCTAssertEqual(events.first?.chunkIDs, ["chunk-1", "chunk-2"])
        XCTAssertEqual(events.first?.tokenCount, 77)
    }

    func testListInjectionEventsPreservesRecipientIdentityAndSelectionReasonWhenRecorded() throws {
        try db.insertChunk(
            id: "recorded-identity-chunk",
            content: "Recorded recipient metadata should survive feed scoping.",
            sessionId: "recorded-recipient",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 6
        )
        db.exec("ALTER TABLE injection_events ADD COLUMN session_name TEXT")
        db.exec("ALTER TABLE injection_events ADD COLUMN agent_name TEXT")
        db.exec("ALTER TABLE injection_events ADD COLUMN project_name TEXT")
        db.exec("ALTER TABLE injection_events ADD COLUMN project TEXT")
        db.exec("ALTER TABLE injection_events ADD COLUMN selection_reason TEXT")
        db.exec("""
            INSERT INTO injection_events (
                session_id, timestamp, query, chunk_ids, token_count,
                session_name, agent_name, project_name, project, selection_reason
            ) VALUES (
                'recorded-recipient', '2026-09-08T09:00:00.000Z',
                'why was this memory selected', '["recorded-identity-chunk"]', 41,
                'Release proof', 'brainlayerClaude', '', 'brainlayer',
                'Keyword and recency match'
            )
        """)

        let event = try XCTUnwrap(db.listInjectionEvents(limit: 1).first)

        XCTAssertEqual(event.sessionName, "Release proof")
        XCTAssertEqual(event.agentName, "brainlayerClaude")
        XCTAssertEqual(event.projectName, "brainlayer")
        XCTAssertEqual(event.selectionReason, "Keyword and recency match")
    }

    func testListInjectionEventsLoadsChunkDisplayMetadata() throws {
        try db.insertChunk(
            id: "chunk-human",
            content: "This is the chunk content the card should title itself from.",
            sessionId: "session-human",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 6,
            tags: "[\"pr-merge\"]"
        )
        db.exec("""
            UPDATE chunks
            SET summary = 'Human readable chunk summary',
                source = 'mcp',
                source_file = 'precompact:abc123',
                metadata = '{"attributionAgent":"brainlayerClaude-source"}'
            WHERE id = 'chunk-human'
        """)
        try db.recordInjectionEvent(
            sessionID: "session-human",
            query: "source prompt should be only the trigger",
            chunkIDs: ["chunk-human"],
            tokenCount: 33,
            timestamp: "2026-03-31T04:00:00.000Z"
        )

        let event = try XCTUnwrap(db.listInjectionEvents(limit: 1).first)

        XCTAssertEqual(event.displayTitle, "Human readable chunk summary")
        XCTAssertEqual(event.triggeredByText, "Triggered by: source prompt should be only the trigger")
        XCTAssertEqual(event.chunks.first?.sourceFile, "precompact:abc123")
        XCTAssertEqual(event.chunks.first?.storingAgent, "brainlayerClaude-source")
        XCTAssertEqual(event.storingAgentText, "Agent brainlayerClaude-source")
        XCTAssertEqual(event.primaryKind.label, "Checkpoint")
    }

    func testListInjectionEventsLoadsResumableClaudeConversationID() throws {
        let conversationID = "3679128a-f371-445f-82ba-b3946e2f20b6"
        try db.insertChunk(
            id: "chunk-resume",
            content: "This chunk belongs to a Claude Code JSONL conversation.",
            sessionId: "brainlayer-session",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 6
        )
        db.exec("""
            UPDATE chunks
            SET metadata = '{"session_id":"brainlayer-session","claude_conversation_id":"\(conversationID)"}',
                source = 'realtime_watcher',
                source_file = '/Users/etanheyman/.claude/projects/-Users-etanheyman-Gits-brainlayer/\(conversationID).jsonl'
            WHERE id = 'chunk-resume'
        """)
        try db.recordInjectionEvent(
            sessionID: "brainlayer-session",
            query: "copy should resume Claude Code conversation",
            chunkIDs: ["chunk-resume"],
            tokenCount: 33,
            timestamp: "2026-03-31T04:00:00.000Z"
        )

        let event = try XCTUnwrap(db.listInjectionEvents(limit: 1).first)

        XCTAssertEqual(event.sessionID, "brainlayer-session")
        XCTAssertEqual(event.claudeConversationID, conversationID)
        XCTAssertEqual(event.chunks.first?.claudeConversationID, conversationID)
    }

    func testListInjectionEventsRejectsImportedYoutubeSeedChunks() throws {
        try db.insertChunk(
            id: "live-hook",
            content: "Injected project context for brainlayer hook session.",
            sessionId: "session-live",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )
        db.exec("""
            UPDATE chunks
            SET source = 'mcp',
                source_file = 'precompact:live-hook',
                tags = '["hook-injection"]'
            WHERE id = 'live-hook'
        """)

        try db.insertChunk(
            id: "youtube:UIy-WQCZdAM:179",
            content: "Andrew Huberman and Andy Galpin discuss WHOOP overtraining podcast rules.",
            sessionId: "seed-video",
            project: "coach",
            contentType: "transcript",
            importance: 5
        )
        db.exec("""
            UPDATE chunks
            SET source = 'youtube',
                source_file = 'youtube:UIy-WQCZdAM',
                tags = '["manual_seed","podcast"]'
            WHERE id = 'youtube:UIy-WQCZdAM:179'
        """)

        try db.insertChunk(
            id: "seed-with-spaces",
            content: "Imported seed tagged with whitespace should not consume the feed limit.",
            sessionId: "seed-spaced",
            project: "coach",
            contentType: "assistant_text",
            importance: 5
        )
        db.exec("""
            UPDATE chunks
            SET source = 'mcp',
                source_file = 'seed:manual',
                tags = '[" seed "]'
            WHERE id = 'seed-with-spaces'
        """)

        db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "actual live hook",
            chunkIDs: ["live-hook"],
            tokenCount: 24,
            timestamp: "2026-05-29T00:01:00.000Z"
        )
        db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "video seed should not render",
            chunkIDs: ["youtube:UIy-WQCZdAM:179"],
            tokenCount: 57,
            timestamp: "2026-05-29T00:02:00.000Z"
        )
        db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "spaced seed should not consume limit",
            chunkIDs: ["seed-with-spaces"],
            tokenCount: 31,
            timestamp: "2026-05-29T00:03:00.000Z"
        )
        db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "missing and seed should not consume limit",
            chunkIDs: ["missing-live-candidate", "youtube:UIy-WQCZdAM:179"],
            tokenCount: 44,
            timestamp: "2026-05-29T00:04:00.000Z"
        )

        let events = try db.listInjectionEvents(sessionID: "claude-session-1", limit: 1)

        XCTAssertEqual(events.map(\.query), ["actual live hook"])
        XCTAssertEqual(events.first?.chunkIDs, ["live-hook"])
        XCTAssertFalse(events.flatMap(\.chunks).contains { chunk in
            chunk.source == "youtube" || chunk.sourceFile.hasPrefix("youtube:")
        })
    }

    func testListInjectionEventsKeepsUnresolvedIDsWhenLiveChunkExists() throws {
        try db.insertChunk(
            id: "live-hook",
            content: "Injected project context for brainlayer hook session.",
            sessionId: "session-live",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )
        db.exec("""
            UPDATE chunks
            SET source = 'mcp',
                source_file = 'precompact:live-hook',
                tags = '["hook-injection"]'
            WHERE id = 'live-hook'
        """)

        db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "live hook with unresolved legacy id",
            chunkIDs: ["missing-legacy-id", "live-hook"],
            tokenCount: 24,
            timestamp: "2026-05-29T00:01:00.000Z"
        )

        let event = try XCTUnwrap(db.listInjectionEvents(sessionID: "claude-session-1", limit: 1).first)

        XCTAssertEqual(event.chunkIDs, ["missing-legacy-id", "live-hook"])
        XCTAssertEqual(event.chunks.map(\.id), ["live-hook"])
    }

    func testListInjectionEventsPreservesModeAfterFeedScoping() throws {
        try db.insertChunk(
            id: "live-hook-mode",
            content: "Injected project context for degraded hook session.",
            sessionId: "session-live",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )
        db.exec("""
            UPDATE chunks
            SET source = 'mcp',
                source_file = 'precompact:live-hook-mode',
                tags = '["hook-injection"]'
            WHERE id = 'live-hook-mode'
        """)

        db.recordInjectionEvent(
            sessionID: "claude-session-1",
            query: "degraded mode survives scoping",
            chunkIDs: ["live-hook-mode"],
            tokenCount: 24,
            timestamp: "2026-05-29T00:01:00.000Z"
        )
        db.exec("UPDATE injection_events SET mode = 'degraded' WHERE query = 'degraded mode survives scoping'")

        let event = try XCTUnwrap(db.listInjectionEvents(sessionID: "claude-session-1", limit: 1).first)

        XCTAssertEqual(event.mode, "degraded")
        XCTAssertEqual(event.chunkRibbonStatusText, nil)
    }

    func testListInjectionEventsReadOnlyLegacyDBWithoutModeFallsBackToNormal() throws {
        let legacyPath = brainBarTestTemporaryPath() + "brainbar-legacy-injection-events-\(UUID().uuidString).db"
        try sqliteExecWrite(
            path: legacyPath,
            sql: """
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL DEFAULT '',
                    source_file TEXT NOT NULL DEFAULT '',
                    content_type TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE injection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
                    query TEXT NOT NULL,
                    chunk_ids TEXT NOT NULL,
                    token_count INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO injection_events (session_id, timestamp, query, chunk_ids, token_count)
                VALUES ('legacy-session', '2026-05-29T00:01:00.000Z', 'legacy no mode', '[]', 0);
            """
        )
        defer {
            removeBrainBarTestDatabase(legacyPath)
            try? FileManager.default.removeItem(atPath: legacyPath + "-wal")
            try? FileManager.default.removeItem(atPath: legacyPath + "-shm")
        }

        let legacyDB = BrainDatabase(path: legacyPath, openConfiguration: .init(readOnly: true))
        defer { legacyDB.close() }

        let event = try XCTUnwrap(legacyDB.listInjectionEvents(sessionID: "legacy-session", limit: 1).first)

        XCTAssertEqual(event.query, "legacy no mode")
        XCTAssertEqual(event.mode, "normal")
    }

    func testListInjectionEventsFiltersBySessionAndNewestFirst() throws {
        try db.recordInjectionEvent(
            sessionID: "session-a",
            query: "older event",
            chunkIDs: ["old-1"],
            tokenCount: 10,
            timestamp: "2026-03-31T04:00:00.000Z"
        )
        try db.recordInjectionEvent(
            sessionID: "session-b",
            query: "other session",
            chunkIDs: ["other-1"],
            tokenCount: 20,
            timestamp: "2026-03-31T04:01:00.000Z"
        )
        try db.recordInjectionEvent(
            sessionID: "session-a",
            query: "newer event",
            chunkIDs: ["new-1", "new-2"],
            tokenCount: 30,
            timestamp: "2026-03-31T04:02:00.000Z"
        )

        let filtered = try db.listInjectionEvents(sessionID: "session-a", limit: 10)

        XCTAssertEqual(filtered.map(\.query), ["newer event", "older event"])
    }

    // MARK: - Filter: project

    func testSearchFiltersByProject() throws {
        try db.insertChunk(id: "proj-a-1", content: "Authentication uses JWT tokens", sessionId: "s1", project: "alpha", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "proj-b-1", content: "Authentication uses OAuth tokens", sessionId: "s2", project: "beta", contentType: "assistant_text", importance: 5)

        let filtered = try db.search(query: "authentication tokens", limit: 10, project: "alpha")
        XCTAssertEqual(filtered.count, 1, "Should return only alpha project chunk")
        XCTAssertEqual(filtered.first?["project"] as? String, "alpha")
    }

    func testSearchWithoutProjectReturnsAll() throws {
        try db.insertChunk(id: "all-a", content: "Database migration script", sessionId: "s1", project: "alpha", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "all-b", content: "Database migration tool", sessionId: "s2", project: "beta", contentType: "assistant_text", importance: 5)

        let all = try db.search(query: "database migration", limit: 10)
        XCTAssertEqual(all.count, 2, "Without filter, both projects should be returned")
    }

    // MARK: - Filter: importance_min

    func testSearchFiltersByImportanceMin() throws {
        try db.insertChunk(id: "imp-low", content: "Logging configuration setup", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 3)
        try db.insertChunk(id: "imp-high", content: "Logging security audit", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 8)

        let filtered = try db.search(query: "logging", limit: 10, importanceMin: 7.0)
        XCTAssertEqual(filtered.count, 1, "Should return only high-importance chunk")
        XCTAssertEqual(filtered.first?["chunk_id"] as? String, "imp-high")
    }

    // MARK: - Filter: tag

    func testSearchFiltersByTag() throws {
        try db.insertChunk(id: "tag-1", content: "Fixed the authentication bug in login flow", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"bug-fix\", \"auth\"]")
        try db.insertChunk(id: "tag-2", content: "Fixed the authentication bug in signup flow", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5)

        let filtered = try db.search(query: "authentication bug", limit: 10, tag: "bug-fix")
        XCTAssertEqual(filtered.count, 1, "Should return only tagged chunk")
        XCTAssertEqual(filtered.first?["chunk_id"] as? String, "tag-1")
    }

    // MARK: - Filter: combined

    func testSearchCombinesFilters() throws {
        try db.insertChunk(id: "combo-1", content: "API rate limiting implementation", sessionId: "s1", project: "alpha", contentType: "assistant_text", importance: 9)
        try db.insertChunk(id: "combo-2", content: "API rate limiting design", sessionId: "s2", project: "beta", contentType: "assistant_text", importance: 9)
        try db.insertChunk(id: "combo-3", content: "API rate limiting notes", sessionId: "s3", project: "alpha", contentType: "assistant_text", importance: 3)

        let filtered = try db.search(query: "API rate limiting", limit: 10, project: "alpha", importanceMin: 7.0)
        XCTAssertEqual(filtered.count, 1, "Should match only alpha + high importance")
        XCTAssertEqual(filtered.first?["chunk_id"] as? String, "combo-1")
    }

    // MARK: - Production rowid divergence

    /// Simulates production DB where FTS5 rowids don't match chunks rowids.
    /// In production, Python's trigger doesn't set explicit rowid, so after
    /// FTS5 table rebuilds, rowids diverge. The JOIN must use chunk_id, not rowid.
    func testImportanceFilterWorksWithDivergedRowids() throws {
        // Insert two chunks normally (synced rowids via trigger)
        try db.insertChunk(id: "div-1", content: "Unimportant chatter about weather", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 2)
        try db.insertChunk(id: "div-2", content: "Critical architecture decision about caching", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 9)

        // Simulate production rebuild: drop FTS5 table + triggers, recreate, re-populate
        // This creates divergent rowids: FTS5 rows get new rowids 1,2 but chunks keep original rowids
        db.exec("DROP TRIGGER IF EXISTS chunks_fts_insert")
        db.exec("DROP TRIGGER IF EXISTS chunks_fts_delete")
        db.exec("DROP TRIGGER IF EXISTS chunks_fts_update")
        db.exec("DROP TABLE IF EXISTS chunks_fts")
        db.exec("""
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                content, summary, tags, resolved_query, chunk_id UNINDEXED
            )
        """)
        // Re-populate WITHOUT explicit rowid (matches production trigger behavior).
        // FTS5 auto-assigns rowid 1 to div-2 and rowid 2 to div-1 (or vice versa),
        // which WON'T match the chunks table rowids.
        // Insert in REVERSE order to guarantee mismatch: FTS5 rowid 1 = high-importance chunk.
        db.exec("""
            INSERT INTO chunks_fts(content, summary, tags, resolved_query, chunk_id)
            SELECT content, summary, tags, NULL, id FROM chunks ORDER BY id DESC
        """)
        // Recreate trigger matching production (no explicit rowid)
        db.exec("""
            CREATE TRIGGER chunks_fts_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(content, summary, tags, resolved_query, chunk_id)
                VALUES (new.content, new.summary, new.tags, NULL, new.id);
            END
        """)

        // Search with importance_min=7 — should return ONLY the high-importance chunk
        let filtered = try db.search(query: "architecture decision caching", limit: 10, importanceMin: 7.0)
        XCTAssertEqual(filtered.count, 1, "Should return only high-importance chunk")
        XCTAssertEqual(filtered.first?["chunk_id"] as? String, "div-2")

        // Also verify the returned importance is correct (not from wrong row)
        let importance = filtered.first?["importance"]
        XCTAssertNotNil(importance, "importance should be present")
        // Should be 9, not 2 (which would happen if rowids mapped to wrong chunk)
        if let imp = importance as? Int {
            XCTAssertGreaterThanOrEqual(imp, 7, "Returned importance must be >= 7")
        } else if let imp = importance as? Double {
            XCTAssertGreaterThanOrEqual(imp, 7.0, "Returned importance must be >= 7")
        }
    }

    /// Verify ALL results from importance_min search actually have importance >= threshold.
    func testAllResultsRespectImportanceMin() throws {
        try db.insertChunk(id: "all-1", content: "Vector database indexing strategies", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 3)
        try db.insertChunk(id: "all-2", content: "Vector database performance tuning", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 7)
        try db.insertChunk(id: "all-3", content: "Vector database scaling patterns", sessionId: "s3", project: "test", contentType: "assistant_text", importance: 9)

        let results = try db.search(query: "vector database", limit: 10, importanceMin: 7.0)
        XCTAssertEqual(results.count, 2, "Should return only chunks with importance >= 7")
        for result in results {
            if let imp = result["importance"] as? Int {
                XCTAssertGreaterThanOrEqual(imp, 7, "Every result must have importance >= 7")
            } else if let imp = result["importance"] as? Double {
                XCTAssertGreaterThanOrEqual(imp, 7.0, "Every result must have importance >= 7")
            }
        }
    }

    // MARK: - Concurrent reads

    func testConcurrentReadsDoNotBlock() throws {
        // Insert test data
        try db.insertChunk(
            id: "concurrent-1",
            content: "Test chunk for concurrent reads",
            sessionId: "session-1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )

        let expectation = XCTestExpectation(description: "concurrent reads")
        expectation.expectedFulfillmentCount = 10
        let database = db!

        for _ in 0..<10 {
            DispatchQueue.global().async {
                do {
                    let results = try database.search(query: "concurrent", limit: 5)
                    XCTAssertFalse(results.isEmpty)
                } catch {
                    XCTFail("Concurrent read failed: \(error)")
                }
                expectation.fulfill()
            }
        }

        wait(for: [expectation], timeout: 5.0)
    }

    // MARK: - Search Ranking (FTS5 BM25)

    func testSearchResultsHaveNonZeroScore() throws {
        try db.insertChunk(id: "score-1", content: "BrainBar Swift daemon formatting", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)

        let results = try db.search(query: "BrainBar daemon", limit: 5)
        XCTAssertFalse(results.isEmpty)
        let score = results.first?["score"] as? Double ?? 0
        XCTAssertGreaterThan(score, 0, "Search results should have a non-zero relevance score")
    }

    func testMultiWordSearchUsesAND() throws {
        // "overnight hardening sprint" should match chunk with ALL three words,
        // not chunks with just "sprint" alone (OR would match both)
        try db.insertChunk(id: "and-1", content: "The overnight hardening sprint produced great results with improved stability.", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "and-2", content: "We had a quick sprint planning session this morning.", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5)

        let results = try db.search(query: "overnight hardening sprint", limit: 5)
        // Only and-1 should match (has all 3 words). and-2 only has "sprint".
        XCTAssertEqual(results.count, 1, "AND mode: only chunks with ALL query terms should match")
        XCTAssertEqual(results.first?["chunk_id"] as? String, "and-1")
    }

    func testSearchResultsOrderedByRelevance() throws {
        // "sprint" appears in content of both, but the first has it more prominently
        try db.insertChunk(id: "rel-1", content: "The overnight hardening sprint was a success. Sprint results show improvements.", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "rel-2", content: "We discussed various topics including weather and sprint planning briefly.", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5)

        let results = try db.search(query: "sprint", limit: 5)
        XCTAssertEqual(results.count, 2)
        let score1 = results[0]["score"] as? Double ?? 0
        let score2 = results[1]["score"] as? Double ?? 0
        XCTAssertGreaterThanOrEqual(score1, score2, "Results should be ordered by relevance (highest score first)")
    }

    // MARK: - brain_tags (list unique tags with counts)

    func testListTagsReturnsUniqueTags() throws {
        try db.insertChunk(id: "tag-1", content: "First chunk", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"swift\", \"macos\"]")
        try db.insertChunk(id: "tag-2", content: "Second chunk", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"swift\", \"daemon\"]")
        try db.insertChunk(id: "tag-3", content: "Third chunk", sessionId: "s3", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"daemon\"]")

        let tags = try db.listTags(limit: 10)
        XCTAssertFalse(tags.isEmpty)
        // swift=2, daemon=2, macos=1
        let swiftTag = tags.first(where: { $0["tag"] as? String == "swift" })
        XCTAssertNotNil(swiftTag)
        XCTAssertEqual(swiftTag?["count"] as? Int, 2)
        let daemonTag = tags.first(where: { $0["tag"] as? String == "daemon" })
        XCTAssertEqual(daemonTag?["count"] as? Int, 2)
    }

    func testListTagsFiltersByQuery() throws {
        try db.insertChunk(id: "tq-1", content: "A", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"architecture\", \"swift\"]")
        try db.insertChunk(id: "tq-2", content: "B", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"archival\", \"python\"]")

        let tags = try db.listTags(query: "arch", limit: 10)
        let tagNames = tags.compactMap { $0["tag"] as? String }
        XCTAssertTrue(tagNames.contains("architecture"))
        XCTAssertTrue(tagNames.contains("archival"))
        XCTAssertFalse(tagNames.contains("swift"))
    }

    // MARK: - brain_update (update chunk content/tags/importance)

    func testUpdateChunkImportance() throws {
        try db.insertChunk(id: "upd-1", content: "Original content", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)

        try db.updateChunk(id: "upd-1", importance: 9)

        let results = try db.search(query: "Original content", limit: 1)
        XCTAssertEqual(results.first?["importance"] as? Double, 9.0)
    }

    func testUpdateChunkTags() throws {
        try db.insertChunk(id: "upd-2", content: "Tag update test", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"old-tag\"]")

        try db.updateChunk(id: "upd-2", tags: ["new-tag", "updated"])

        let results = try db.search(query: "Tag update test", limit: 1)
        let tagsStr = results.first?["tags"] as? String ?? ""
        XCTAssertTrue(tagsStr.contains("new-tag"))
        XCTAssertTrue(tagsStr.contains("updated"))
        XCTAssertFalse(tagsStr.contains("old-tag"))
    }

    func testUpdateChunkThrowsOnNonExistentChunk() throws {
        XCTAssertThrowsError(try db.updateChunk(id: "nonexistent-chunk-id", importance: 9)) { error in
            XCTAssertTrue(error is BrainDatabase.DBError, "Should throw DBError")
            if case BrainDatabase.DBError.noResult = error {
                // Expected error type
            } else {
                XCTFail("Expected DBError.noResult, got \(error)")
            }
        }
    }

    // MARK: - brain_expand (get chunk + surrounding context)

    func testExpandChunkReturnsSurroundingContext() throws {
        // Insert 5 chunks in same session
        for i in 1...5 {
            try db.insertChunk(id: "exp-\(i)", content: "Chunk number \(i) in session", sessionId: "expand-session", project: "test", contentType: "assistant_text", importance: 5)
        }

        let expanded = try db.expandChunk(id: "exp-3", before: 2, after: 2)
        XCTAssertNotNil(expanded["target"])
        let context = expanded["context"] as? [[String: Any]] ?? []
        // Should have surrounding chunks from same session
        XCTAssertGreaterThanOrEqual(context.count, 2, "Should return at least 2 surrounding chunks")
    }

    func testExpandChunkCapsTargetByDefaultAndAllowsFullTargetOptIn() throws {
        let fullBody = "BEGIN-" + String(repeating: "complete target body ", count: 300) + "END-OF-FULL-CONTENT"
        try db.insertChunk(
            id: "exp-full-target",
            content: fullBody,
            sessionId: "expand-full-session",
            project: "test",
            contentType: "assistant_text",
            importance: 5
        )

        let capped = try db.expandChunk(id: "exp-full-target", before: 0, after: 0)
        let cappedTarget = capped["target"] as? [String: Any] ?? [:]
        let cappedContent = cappedTarget["content"] as? String ?? ""
        XCTAssertFalse(cappedContent.contains("END-OF-FULL-CONTENT"))
        XCTAssertLessThan(cappedContent.count, fullBody.count)

        let full = try db.expandChunk(
            id: "exp-full-target",
            before: 0,
            after: 0,
            includeFullTargetContent: true
        )
        let fullTarget = full["target"] as? [String: Any] ?? [:]
        XCTAssertEqual(fullTarget["content"] as? String, fullBody)
    }

    // MARK: - brain_entity (lookup entity + relations)

    func testEntityLookup() throws {
        try db.insertEntity(id: "ent-bl", type: "project", name: "BrainLayer", metadata: "{\"description\": \"Local knowledge pipeline\"}")
        try db.insertEntity(id: "ent-eh", type: "person", name: "Etan Heyman", metadata: "{}")
        try db.insertRelation(sourceId: "ent-eh", targetId: "ent-bl", relationType: "works_on")

        let entity = try db.lookupEntity(query: "BrainLayer")
        XCTAssertNotNil(entity)
        XCTAssertEqual(entity?["name"] as? String, "BrainLayer")
        XCTAssertEqual(entity?["entity_type"] as? String, "project")
        let relations = entity?["relations"] as? [[String: Any]] ?? []
        XCTAssertFalse(relations.isEmpty, "Should include relations")
    }

    func testEntityLookupFollowsMergedParentsBeforeSubstringAndStopsAtCycles() throws {
        try db.insertEntity(id: "notes", type: "person", name: "Ada Scribe")
        try db.insertEntity(id: "old", type: "person", name: "Ada S")
        try db.insertEntity(id: "middle", type: "person", name: "Former spelling")
        try db.insertEntity(id: "live", type: "person", name: "Ada Stone")
        try db.insertChunk(id: "memo", content: "Survivor note", sessionId: "s", project: "p",
                           contentType: "user_message", importance: 5)
        try db.linkEntityChunk(entityId: "live", chunkId: "memo")
        XCTAssertEqual(sqlite3_exec(db.dbHandle, """
            ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active';
            ALTER TABLE kg_entities ADD COLUMN parent_id TEXT;
            UPDATE kg_entities SET status='archived', parent_id='middle' WHERE id='old';
            UPDATE kg_entities SET status='archived', parent_id='live' WHERE id='middle';
            INSERT INTO kg_entity_aliases(alias, entity_id, alias_type) VALUES
              ('Ada S', 'middle', 'merge_variant'), ('Former spelling', 'live', 'merge_variant');
            """, nil, nil, nil), SQLITE_OK)
        let card = try XCTUnwrap(db.getPersonContext(name: "Ada S", context: nil, numMemories: 1))
        XCTAssertEqual(card["entity_id"] as? String, "live")
        XCTAssertEqual(card["memory_count"] as? Int, 1)
        XCTAssertEqual(try db.lookupEntity(query: "ada s")?["entity_id"] as? String, "live")
        try db.insertEntity(id: "current", type: "company", name: "Ada S")
        XCTAssertEqual(try db.lookupEntity(query: "Ada S")?["entity_id"] as? String, "current")
        XCTAssertEqual(try db.lookupEntity(query: "Ada S", entityType: "person")?["entity_id"] as? String, "live")
        db.exec("UPDATE kg_entities SET parent_id='old' WHERE id='middle'")
        db.exec("UPDATE kg_entity_aliases SET entity_id='old' WHERE alias='Former spelling'")
        XCTAssertEqual(try db.lookupEntity(query: "Former spelling")?["entity_id"] as? String, "middle")
        XCTAssertNil(try db.lookupEntity(query: "ormer spell"))
    }

    func testEntityLookupArchivedExactAfterSurvivorAndAliasBeforeLiveSubstring() throws {
        try db.insertEntity(id: "long", type: "person", name: "Benjamin")
        try db.insertEntity(id: "ben", type: "person", name: "Ben")
        try db.insertEntity(id: "alias", type: "person", name: "Benny")
        try db.insertEntity(id: "co", type: "company", name: "Other")
        XCTAssertEqual(sqlite3_exec(db.dbHandle, """
            ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active';
            ALTER TABLE kg_entities ADD COLUMN parent_id TEXT;
            UPDATE kg_entities SET status='archived' WHERE id='ben';
            INSERT INTO kg_entity_aliases(alias, entity_id) VALUES ('Ben', 'co');
            """, nil, nil, nil), SQLITE_OK)
        func person(_ name: String) throws -> String? {
            try db.lookupEntity(query: name, entityType: "person")?["entity_id"] as? String
        }
        XCTAssertEqual(try person("Ben"), "ben")
        XCTAssertEqual(try person("BEN"), "ben")
        XCTAssertEqual(try db.lookupEntity(query: "Ben")?["entity_id"] as? String, "co")
        XCTAssertNil(try db.lookupEntity(query: "Ben", entityType: "project"))
        db.exec("UPDATE kg_entities SET parent_id='missing' WHERE id='ben'")
        XCTAssertEqual(try person("Ben"), "ben")
        db.exec("UPDATE kg_entities SET parent_id='co' WHERE id='ben'")
        XCTAssertEqual(try person("Ben"), "ben")
        db.exec("INSERT INTO kg_entity_aliases(alias, entity_id) VALUES ('Ben', 'alias')")
        XCTAssertEqual(try person("Ben"), "alias")
        db.exec("UPDATE kg_entities SET parent_id='long' WHERE id='ben'")
        XCTAssertEqual(try person("Ben"), "alias")
        db.exec("INSERT INTO kg_entity_aliases(alias, entity_id) VALUES ('BEN', 'long')")
        XCTAssertEqual(try person("Ben"), "long")
        try db.insertEntity(id: "exact", type: "person", name: "BEN")
        XCTAssertEqual(try person("Ben"), "exact")
    }

    func testEntityLookupShowsPrunedChildInsteadOfItsHierarchyParent() throws {
        try db.insertEntity(id: "corp", type: "company", name: "Violet Corp")
        try db.insertEntity(id: "labs", type: "company", name: "Violet Labs")
        XCTAssertEqual(sqlite3_exec(db.dbHandle, """
            ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active';
            ALTER TABLE kg_entities ADD COLUMN parent_id TEXT;
            UPDATE kg_entities SET status='archived', parent_id='corp' WHERE id='labs';
            """, nil, nil, nil), SQLITE_OK)
        let pruned = try XCTUnwrap(db.lookupEntity(query: "violet labs"))
        XCTAssertEqual(pruned["entity_id"] as? String, "labs")
        XCTAssertEqual(pruned["archived"] as? Bool, true)
        db.exec("INSERT INTO kg_entity_aliases(alias, entity_id) VALUES ('Old Labs', 'labs')")
        let alias = try XCTUnwrap(db.lookupEntity(query: "Old Labs"))
        XCTAssertEqual(alias["entity_id"] as? String, "labs")
        XCTAssertEqual(alias["archived"] as? Bool, true)
    }

    func testEntityLookupUsesOnlyCurrentAliasesOfRequestedType() throws {
        try db.insertEntity(id: "ada", type: "person", name: "Ada Stone")
        try db.insertEntity(id: "co", type: "company", name: "Short Name Services")
        XCTAssertEqual(sqlite3_exec(db.dbHandle, """
            INSERT INTO kg_entity_aliases(alias, entity_id, valid_from, valid_to) VALUES
              ('Short Name', 'ada', NULL, NULL), ('Short Name', 'co', NULL, NULL),
              ('Past', 'ada', NULL, '2000-01-01'), ('Future', 'ada', '2999-01-01', NULL);
            """, nil, nil, nil), SQLITE_OK)
        XCTAssertEqual(try db.lookupEntity(query: "short name", entityType: "person")?["entity_id"] as? String, "ada")
        XCTAssertEqual(try db.lookupEntity(query: "Short Name", entityType: "company")?["entity_id"] as? String, "co")
        XCTAssertNil(try db.lookupEntity(query: "Past"))
        XCTAssertNil(try db.lookupEntity(query: "Future"))
        try db.insertEntity(id: "exact", type: "person", name: "SHORT NAME")
        XCTAssertEqual(try db.lookupEntity(query: "Short Name", entityType: "person")?["entity_id"] as? String, "exact")
    }

    func testEntityLookupIgnoresObservationDatesAndRespectsReadableAliasBounds() throws {
        try sqliteExecWrite(path: tempDBPath, sql: """
            ALTER TABLE kg_entities ADD COLUMN valid_from TEXT;
            INSERT INTO kg_entities(id, entity_type, name, valid_from, valid_until, expired_at) VALUES
              ('project', 'project', 'Violet', NULL, '2000-01-01', NULL),
              ('library', 'library', 'Quartz', 'unreadable', NULL, NULL),
              ('expired', 'library', 'Retired', NULL, NULL, '2000-01-01'),
              ('longer', 'library', 'Unretired', NULL, NULL, NULL),
              ('other', 'project', 'Indigo', NULL, NULL, NULL);
            INSERT INTO kg_entity_aliases(alias, entity_id, valid_from, valid_to) VALUES
              ('Unknown start', 'other', 'unreadable', NULL),
              ('Unknown end', 'other', NULL, 'unreadable'),
              ('Ended', 'other', 'unreadable', '2000-01-01'),
              ('Later', 'other', '2999-01-01', 'unreadable');
            """)
        XCTAssertEqual(try db.lookupEntity(query: "Violet")?["entity_id"] as? String, "project")
        XCTAssertEqual(try db.lookupEntity(query: "Quartz")?["entity_id"] as? String, "library")
        let retired = try XCTUnwrap(db.lookupEntity(query: "Retired"))
        XCTAssertEqual(retired["entity_id"] as? String, "expired")
        XCTAssertEqual(retired["archived"] as? Bool, true)
        for name in ["Unknown start", "Unknown end"] {
            XCTAssertEqual(try db.lookupEntity(query: name)?["entity_id"] as? String, "other", name)
        }
        XCTAssertNil(try db.lookupEntity(query: "Ended"))
        XCTAssertNil(try db.lookupEntity(query: "Later"))
    }

    func testEntityLookupNotFound() throws {
        let entity = try db.lookupEntity(query: "NonexistentEntity12345")
        XCTAssertNil(entity)
    }

    // #663: a differently-cased query must resolve the existing entity, not fall
    // through to the substring tier and return an unrelated card that merely
    // contains the query. Names are synthetic.
    private func setEntityImportance(_ id: String, _ importance: Double) throws {
        let handle = try XCTUnwrap(db.dbHandle)
        let sql = "UPDATE kg_entities SET importance = \(importance) WHERE id = '\(id)'"
        XCTAssertEqual(sqlite3_exec(handle, sql, nil, nil, nil), SQLITE_OK)
    }

    func testEntityLookupResolvesDifferentCaseToCanonicalEntity() throws {
        // Inserted first so a full-scan substring match reaches it before "Nimbus".
        try db.insertEntity(id: "ent-notes", type: "topic", name: "Old Nimbus Notes")
        try db.insertEntity(id: "ent-nimbus", type: "company", name: "Nimbus")
        try db.insertEntity(id: "ent-avery", type: "person", name: "Avery Quill")
        try db.insertRelation(sourceId: "ent-avery", targetId: "ent-nimbus", relationType: "works_at")

        for query in ["Nimbus", "nimbus", "NIMBUS", "nImBuS"] {
            let entity = try XCTUnwrap(try db.lookupEntity(query: query), "query \(query)")
            XCTAssertEqual(entity["entity_id"] as? String, "ent-nimbus", "query \(query)")
            XCTAssertEqual(entity["name"] as? String, "Nimbus", "canonical name kept for \(query)")
            let relations = entity["relations"] as? [[String: Any]] ?? []
            XCTAssertEqual(relations.first?["target_name"] as? String, "Avery Quill", "query \(query)")
        }
        // Substring fallback is untouched.
        XCTAssertEqual(try db.lookupEntity(query: "old nimbus")?["entity_id"] as? String, "ent-notes")
    }

    func testEntityLookupExactCasePrecedesAndCaseVariantsAreDeterministic() throws {
        try db.insertEntity(id: "ent-lower", type: "company", name: "Nimbus")
        try db.insertEntity(id: "ent-upper", type: "company", name: "NIMBUS")
        try setEntityImportance("ent-lower", 0.2)
        try setEntityImportance("ent-upper", 0.9)

        // Exact spelling wins regardless of importance.
        XCTAssertEqual(try db.lookupEntity(query: "Nimbus")?["entity_id"] as? String, "ent-lower")
        XCTAssertEqual(try db.lookupEntity(query: "NIMBUS")?["entity_id"] as? String, "ent-upper")
        // No exact spelling: higher importance wins.
        XCTAssertEqual(try db.lookupEntity(query: "nimbus")?["entity_id"] as? String, "ent-upper")
        // Importance tie: binary name order ("NIMBUS" < "Nimbus"), stable across calls.
        try setEntityImportance("ent-upper", 0.2)
        for _ in 0..<3 {
            XCTAssertEqual(try db.lookupEntity(query: "nimbus")?["entity_id"] as? String, "ent-upper")
        }
        // Entity-type filter still applies to the case-insensitive tier.
        XCTAssertNil(try db.lookupEntity(query: "nimbus", entityType: "person"))
    }

    func testEntityLookupMissingDifferentCaseDoesNotCreateEntity() throws {
        try db.insertEntity(id: "ent-nimbus", type: "company", name: "Nimbus")
        XCTAssertNil(try db.lookupEntity(query: "nimbuz"))
        XCTAssertNil(try db.lookupEntity(query: "NIMBUZ"))

        let handle = try XCTUnwrap(db.dbHandle)
        var stmt: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM kg_entities", -1, &stmt, nil), SQLITE_OK)
        defer { sqlite3_finalize(stmt) }
        XCTAssertEqual(sqlite3_step(stmt), SQLITE_ROW)
        XCTAssertEqual(sqlite3_column_int(stmt, 0), 1, "lookup must never create entities")
    }

    // MARK: - brain_recall (session context)

    func testRecallStatsMode() throws {
        try db.insertChunk(id: "rc-1", content: "Stats test chunk", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)

        let stats = try db.recallStats()
        XCTAssertNotNil(stats["total_chunks"])
        let total = stats["total_chunks"] as? Int ?? 0
        XCTAssertGreaterThan(total, 0)
    }

    func testRecallStatsCoverageCountsAnyTerminalStatusAsEnriched() throws {
        try db.insertChunk(id: "rc-success", content: "Recall stats success", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "rc-duplicate", content: "Recall stats duplicate", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "rc-noise", content: "Recall stats noise", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "rc-pending", content: "Recall stats pending", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        db.exec("UPDATE chunks SET enrich_status = 'success' WHERE id = 'rc-success'")
        db.exec("UPDATE chunks SET enrich_status = 'duplicate' WHERE id = 'rc-duplicate'")
        db.exec("UPDATE chunks SET enrich_status = 'noise' WHERE id = 'rc-noise'")

        let stats = try db.recallStats()

        XCTAssertEqual(stats["total_chunks"] as? Int, 4)
        XCTAssertEqual(stats["enriched_chunks"] as? Int, 3)
        XCTAssertEqual(stats["enrichment_pct"] as? Double, 75.0)
    }

    // MARK: - brain_digest (rule-based entity extraction)

    func testDigestKeepsUnknownRegexMatchesAsReviewableCandidates() throws {
        let content = "Both Julius met Both Julius and So Kimi. But Ben said Oh God. Moving On was a section heading."
        try db.insertEntity(id: "digest-entity-both-julius", type: "concept", name: "Both Julius")
        let result = try db.digest(content: content)
        let entities = result["entities"] as? [String] ?? []
        let candidates = try XCTUnwrap(result["entity_candidates"] as? [[String: Any]])
        XCTAssertTrue(entities.isEmpty, "Unknown regex matches must not become digest-produced concepts")
        XCTAssertEqual(
            Set(candidates.compactMap { $0["surface"] as? String }),
            Set(["Both Julius", "So Kimi", "But Ben", "Oh God", "Moving On"])
        )
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "kg_entities"), 1)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let persisted = try XCTUnwrap(storedMetadata(chunkID)["digest_entity_candidates"] as? [[String: Any]])
        XCTAssertEqual(persisted.count, 5)
        for candidate in persisted {
            let surface = try XCTUnwrap(candidate["surface"] as? String)
            let span = NSRange(location: try XCTUnwrap(candidate["start_utf16"] as? Int), length: try XCTUnwrap(candidate["length_utf16"] as? Int))
            XCTAssertEqual((content as NSString).substring(with: span), surface)
            XCTAssertEqual(candidate["source_chunk_id"] as? String, chunkID)
            XCTAssertEqual(candidate["extractor_version"] as? String, "brainbar-digest-regex-v2")
        }
    }

    func testDigestExtractsKeyPhrases() throws {
        let content = "Decision: Use SQLite for storage. The architecture should support real-time indexing."
        let result = try db.digest(content: content)
        XCTAssertNotNil(result["chunks_created"])
    }

    func testStoreMergesDigestCandidateMetadataWithQueueProvenance() throws {
        _ = try db.store(
            content: "candidate metadata merge",
            tags: ["digest"],
            importance: 5,
            source: "digest",
            chunkID: "digest-metadata-merge",
            queueID: "existing-queue-id",
            metadata: [
                "pre_existing_key": "preserved",
                "digest_entity_candidates": [["surface": "Both Julius"]]
            ]
        )
        let metadata = try storedMetadata("digest-metadata-merge")
        XCTAssertEqual(metadata["brainbar_queue_id"] as? String, "existing-queue-id")
        XCTAssertEqual(metadata["pre_existing_key"] as? String, "preserved")
        XCTAssertEqual(
            (metadata["digest_entity_candidates"] as? [[String: Any]])?.first?["surface"] as? String,
            "Both Julius"
        )
    }

    func testDigestScopesChunkToProject() throws {
        let content = "Etan Heyman discussed BrainLayer architecture. The project uses SQLite and Swift to ship a fast retrieval pipeline for memories."
        let result = try db.digest(content: content, project: "gen16-scope")
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)

        let scoped = try db.search(query: "BrainLayer architecture", limit: 10, project: "gen16-scope")
        XCTAssertTrue(scoped.contains(where: { ($0["chunk_id"] as? String) == chunkID }),
                      "Digested chunk should be findable via search scoped to its project")

        let otherProject = try db.search(query: "BrainLayer architecture", limit: 10, project: "some-other-project")
        XCTAssertFalse(otherProject.contains(where: { ($0["chunk_id"] as? String) == chunkID }),
                       "Digested chunk should NOT appear under a different project scope")
    }

    func testDigestEntitiesResolvableViaLookup() throws {
        try db.insertEntity(id: "project-brainlayer", type: "project", name: "BrainLayer")
        let content = "Etan Heyman discussed BrainLayer architecture with Claude. The project uses SQLite and Swift."
        let result = try db.digest(content: content)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let entities = result["entities"] as? [String] ?? []
        let name = try XCTUnwrap(entities.first(where: { $0.contains("BrainLayer") }))

        let entity = try XCTUnwrap(try db.lookupEntity(query: name),
                                   "Digest-extracted entity should be resolvable via lookupEntity")
        let entityID = try XCTUnwrap(entity["entity_id"] as? String)
        XCTAssertEqual(entity["name"] as? String, name)

        XCTAssertEqual(
            try sqliteScalarInt(path: tempDBPath, sql: "SELECT COUNT(*) FROM kg_entity_chunks WHERE entity_id = '\(entityID)' AND chunk_id = '\(chunkID)'"),
            1,
            "Digested chunk should be linked to its extracted entity"
        )
    }

    func testDigestReusesActiveCanonicalPersonAndLanguageAliasInMixedText() throws {
        try sqliteExecWrite(path: tempDBPath, sql: "ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active'")
        try db.insertEntity(id: "person-andrew-kelley", type: "person", name: "Andrew Kelley")
        try db.insertEntity(id: "technology-ecmascript", type: "technology", name: "ECMAScript")
        try db.insertEntity(id: "person-but-ben", type: "person", name: "But Ben")
        try sqliteExecWrite(
            path: tempDBPath,
            sql: """
                INSERT INTO kg_entity_aliases (alias, entity_id, alias_type)
                VALUES ('JavaScript', 'technology-ecmascript', 'name');
                UPDATE kg_entities SET status = 'archived' WHERE id = 'person-but-ben';
            """
        )
        let content = "שלום 👋 Andrew Kelley כתב JavaScript. But Ben אמר שלום."
        let result = try db.digest(content: content, title: "כותרת 👋")
        let entities = Set(result["entities"] as? [String] ?? [])
        let candidates = try XCTUnwrap(result["entity_candidates"] as? [[String: Any]])
        XCTAssertEqual(entities, Set(["Andrew Kelley", "ECMAScript"]))
        XCTAssertEqual(candidates.compactMap { $0["surface"] as? String }, ["But Ben"])
        XCTAssertEqual(result["entities_created"] as? Int, 2)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, sql: "SELECT COUNT(*) FROM kg_entities WHERE entity_type = 'concept'"), 0)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let persisted = try XCTUnwrap(storedMetadata(chunkID)["digest_entity_candidates"] as? [[String: Any]])
        let candidate = try XCTUnwrap(persisted.first)
        let storedContent = try XCTUnwrap(sqliteScalarString(path: tempDBPath, sql: "SELECT content FROM chunks WHERE id = '\(chunkID)'"))
        let span = NSRange(location: try XCTUnwrap(candidate["start_utf16"] as? Int), length: try XCTUnwrap(candidate["length_utf16"] as? Int))
        XCTAssertEqual((storedContent as NSString).substring(with: span), "But Ben", "Offsets are UTF-16 code units after an emoji")
        XCTAssertEqual(candidate["span_basis"] as? String, "stored_chunk_content")
    }

    func testDigestLeavesAmbiguousAliasAsCandidate() throws {
        try db.insertEntity(id: "technology-js-one", type: "technology", name: "ECMAScript")
        try db.insertEntity(id: "technology-js-two", type: "technology", name: "Node Language")
        try sqliteExecWrite(
            path: tempDBPath,
            sql: """
                INSERT INTO kg_entity_aliases (alias, entity_id, alias_type) VALUES ('JavaScript', 'technology-js-one', 'name');
                INSERT INTO kg_entity_aliases (alias, entity_id, alias_type) VALUES ('JavaScript', 'technology-js-two', 'name');
                INSERT INTO kg_entity_aliases (alias, entity_id, alias_type, valid_to) VALUES ('CoffeeScript', 'technology-js-one', 'name', '2000-01-01T00:00:00Z');
                INSERT INTO kg_entity_aliases (alias, entity_id, alias_type, valid_from) VALUES ('FutureScript', 'technology-js-one', 'name', '2999-01-01T00:00:00Z');
            """
        )

        let result = try db.digest(content: "JavaScript, CoffeeScript, and FutureScript power runtimes.")
        let entities = result["entities"] as? [String] ?? []
        let candidates = try XCTUnwrap(result["entity_candidates"] as? [[String: Any]])

        XCTAssertTrue(entities.isEmpty)
        XCTAssertEqual(candidates.compactMap { $0["surface"] as? String }, ["JavaScript", "CoffeeScript", "FutureScript"])
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "kg_entity_chunks"), 0)
    }

    private func storedMetadata(_ chunkID: String) throws -> [String: Any] {
        let text = try XCTUnwrap(sqliteScalarString(path: tempDBPath, sql: "SELECT metadata FROM chunks WHERE id = '\(chunkID)'"))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    func testDigestReusesExistingConceptEntityWithoutReplacingMetadata() throws {
        try db.insertEntity(
            id: "concept-existing-brainlayer",
            type: "concept",
            name: "BrainLayer",
            metadata: "{\"description\":\"enriched concept\"}"
        )

        let result = try db.digest(content: "BrainLayer architecture uses SQLite and Swift for local retrieval.")
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)

        let entity = try XCTUnwrap(try db.lookupEntity(query: "BrainLayer"))
        let entityID = try XCTUnwrap(entity["entity_id"] as? String)
        XCTAssertEqual(entityID, "concept-existing-brainlayer")
        XCTAssertEqual(entity["metadata"] as? String, "{\"description\":\"enriched concept\"}")

        let matchingRows = try sqliteScalarInt(path: tempDBPath, sql: "SELECT COUNT(*) FROM kg_entities WHERE name = 'BrainLayer'")
        XCTAssertEqual(matchingRows, 1, "Digest should not create a duplicate concept row for an existing name")

        XCTAssertEqual(
            try sqliteScalarInt(path: tempDBPath, sql: "SELECT COUNT(*) FROM kg_entity_chunks WHERE entity_id = '\(entityID)' AND chunk_id = '\(chunkID)'"),
            1
        )
    }

    func testDigestReusesExistingCrossTypeEntityInsteadOfCreatingConceptDuplicate() throws {
        try db.insertEntity(
            id: "project-brainlayer",
            type: "project",
            name: "BrainLayer",
            metadata: "{\"description\":\"canonical project\"}"
        )

        let result = try db.digest(content: "BrainLayer architecture uses SQLite and Swift for local retrieval.")
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)

        let entity = try XCTUnwrap(try db.lookupEntity(query: "BrainLayer"))
        let entityID = try XCTUnwrap(entity["entity_id"] as? String)
        XCTAssertEqual(entityID, "project-brainlayer")
        XCTAssertEqual(entity["entity_type"] as? String, "project")

        let conceptRows = try sqliteScalarInt(path: tempDBPath, sql: "SELECT COUNT(*) FROM kg_entities WHERE name = 'BrainLayer' AND entity_type = 'concept'")
        XCTAssertEqual(conceptRows, 0, "Digest should link the canonical entity instead of creating an ambiguous concept duplicate")

        XCTAssertEqual(
            try sqliteScalarInt(path: tempDBPath, sql: "SELECT COUNT(*) FROM kg_entity_chunks WHERE entity_id = '\(entityID)' AND chunk_id = '\(chunkID)'"),
            1
        )
    }

    func testDigestStorageFailureReportsZeroPersistedEntities() throws {
        db.failNextStoreAfterInsertForTesting = true

        let result = try db.digest(content: "Etan Heyman discussed BrainLayer architecture with Claude.")

        XCTAssertEqual(result["chunks_created"] as? Int, 0)
        XCTAssertEqual(result["entities_created"] as? Int, 0)
        XCTAssertNotNil(result["error"])
    }

    func testDigestTitlePrependedToChunk() throws {
        let content = "The pipeline ingests raw transcripts and produces durable memory chunks for retrieval."
        let result = try db.digest(content: content, title: "Gen16 Digest Title")
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let chunk = try XCTUnwrap(try db.getChunk(id: chunkID))
        let storedContent = try XCTUnwrap(chunk["content"] as? String)
        XCTAssertTrue(storedContent.hasPrefix("Gen16 Digest Title"),
                      "Title should be prepended to the digested chunk content")
    }

    func testAuditPairedUpdateRollsBackOnTagFailure() throws {
        try seedTrigramMaintenanceRows(count: 1)
        let id = "trigram-maintenance-0"
        try sqliteExecWrite(path: tempDBPath, sql: """
            CREATE TRIGGER reject_tags BEFORE UPDATE OF tags ON chunks BEGIN
                SELECT RAISE(ABORT, 'invented tag failure');
            END;
            """)
        let fields = "SELECT importance || ':' || tags FROM chunks"
        let before = try sqliteScalarString(path: tempDBPath, sql: fields)
        XCTAssertThrowsError(try db.updateChunk(id: id, importance: 9, tags: ["violet"]))
        XCTAssertEqual(try sqliteScalarString(path: tempDBPath, sql: fields), before)
        try sqliteExecWrite(path: tempDBPath, sql: "DROP TRIGGER reject_tags")
        XCTAssertEqual(try db.updateChunk(id: id, importance: 9, tags: ["violet"]), ["violet"])
        XCTAssertEqual(try sqliteCount(path: tempDBPath, sql:
            "SELECT COUNT(*) FROM chunks WHERE importance=9 AND json_extract(tags,'$[0]')='violet'"), 1)
    }

    func testOldCorrectionRefusalNamesStateAndTarget() throws {
        let cases = [
            ("archived_at='2025-01-01'", "is archived"),
            ("status='archived'", "is archived"),
            ("aggregated_into='trigram-maintenance-0'", "was folded into trigram-maintenance-0"),
            ("status='superseded'", "was superseded"),
            ("invalid_at='2025-01-01'", "is invalid"),
            ("status='paused'", "is inactive"),
            ("superseded_by='trigram-maintenance-0'", "was already superseded by trigram-maintenance-0"),
        ]
        try seedTrigramMaintenanceRows(count: cases.count + 2)
        try sqliteExecWrite(path: tempDBPath, sql: "ALTER TABLE chunks ADD COLUMN invalid_at TEXT")
        for (index, entry) in cases.enumerated() {
            let old = "trigram-maintenance-\(index + 2)"
            try sqliteExecWrite(path: tempDBPath, sql: "UPDATE chunks SET \(entry.0) WHERE id='\(old)'")
            let changes = sqlite3_total_changes(db.dbHandle)
            XCTAssertThrowsError(try db.supersedeChunk(oldChunkID: old, newChunkID: "trigram-maintenance-1"), entry.0) { error in
                XCTAssertEqual(error.localizedDescription, "Old note \(old) \(entry.1)")
            }
            XCTAssertEqual(sqlite3_total_changes(db.dbHandle), changes, entry.0)
        }
    }

    func testQueuedCorrectionOfFoldedTargetKeepsBothNotes() throws {
        let queue = URL(fileURLWithPath: brainBarTestTemporaryPath()).appendingPathComponent("\(UUID()).jsonl")
        setenv("BRAINBAR_PENDING_STORES_PATH", queue.path, 1)
        defer {
            unsetenv("BRAINBAR_PENDING_STORES_PATH")
            try? FileManager.default.removeItem(at: queue)
        }
        try seedTrigramMaintenanceRows(count: 2)
        let old = "trigram-maintenance-0"
        let line = #"{"content":"Revised estimate","tags":[],"importance":5,"source":"mcp","queue_id":"waiting","chunk_id":"queued-note","supersedes":"\#(old)"}"#
        try Data((line + "\n").utf8).write(to: queue)
        try sqliteExecWrite(path: tempDBPath, sql: "UPDATE chunks SET aggregated_into='trigram-maintenance-1' WHERE id='\(old)'")
        XCTAssertEqual(db.flushPendingStores().map { $0.storedChunk.chunkID }, ["queued-note"])
        XCTAssertEqual(try db.getChunk(id: "queued-note")?["content"] as? String, "Revised estimate")
        XCTAssertEqual(try sqliteCount(path: tempDBPath, sql: """
            SELECT COUNT(*) FROM chunks WHERE id='\(old)' AND aggregated_into='trigram-maintenance-1'
              AND status='active' AND superseded_by IS NULL AND archived_at IS NULL
            """), 1)
        XCTAssertTrue(db.flushPendingStores().isEmpty)
    }

    func testArchiveReasonWithNULWritesNothing() throws {
        try seedTrigramMaintenanceRows(count: 1)
        let changes = sqlite3_total_changes(db.dbHandle)
        XCTAssertThrowsError(try db.archiveChunk(id: "trigram-maintenance-0", reason: "first\0second")) { error in
            XCTAssertTrue(error.localizedDescription.contains("archive reason contains NUL"))
        }
        XCTAssertEqual(sqlite3_total_changes(db.dbHandle), changes)
    }

    func testConcurrentCorrectionsKeepFirstSuccessor() throws {
        try seedTrigramMaintenanceRows(count: 3)
        let peer = BrainDatabase(path: tempDBPath)
        defer { peer.close() }
        let writers = [try XCTUnwrap(db), peer]
        let old = "trigram-maintenance-0"
        let targets = ["trigram-maintenance-1", "trigram-maintenance-2"]
        for writer in writers {
            XCTAssertNil(try writer.getChunk(id: old)?["superseded_by"] as? String)
        }
        let conflict = expectation(description: "One stale correction")
        DispatchQueue.concurrentPerform(iterations: 2) { index in
            let writer = writers[index]
            do {
                let accepted = try writer.supersedeChunk(oldChunkID: old, newChunkID: targets[index])
                XCTAssertTrue(accepted)
            } catch {
                XCTAssertTrue(error.localizedDescription.contains(targets[1 - index]), "\(error)")
                conflict.fulfill()
            }
        }
        wait(for: [conflict], timeout: 1)
        let winner = try XCTUnwrap(try db.getChunk(id: old)?["superseded_by"] as? String)
        let loser = try XCTUnwrap(targets.first { $0 != winner })
        XCTAssertTrue(try peer.supersedeChunk(oldChunkID: old, newChunkID: winner))
        XCTAssertThrowsError(try peer.supersedeChunk(oldChunkID: old, newChunkID: loser)) { error in
            XCTAssertTrue(error.localizedDescription.contains(winner))
        }
        XCTAssertEqual(try db.getChunk(id: old)?["superseded_by"] as? String, winner)
    }

    func testAuditReplacementMustBeActiveAndAcyclic() throws {
        try seedTrigramMaintenanceRows(count: 7)
        func id(_ n: Int) -> String { "trigram-maintenance-\(n)" }
        func refuse(_ n: Int, _ reason: String) throws {
            XCTAssertThrowsError(try db.supersedeChunk(oldChunkID: id(0), newChunkID: id(n))) { error in
                XCTAssertTrue(error.localizedDescription.lowercased().contains(reason), "\(error)")
            }
            XCTAssertEqual(try sqliteCount(path: tempDBPath, sql:
                "SELECT COUNT(*) FROM chunks WHERE id='\(id(0))' AND status='active' AND superseded_by IS NULL"), 1)
        }
        XCTAssertTrue(try db.supersedeChunk(oldChunkID: id(1), newChunkID: id(0)))
        XCTAssertEqual(try db.getChunk(id: id(1))?["superseded_by"] as? String, id(0))
        try refuse(1, "cycle")
        XCTAssertTrue(try db.supersedeChunk(oldChunkID: id(2), newChunkID: id(3)))
        try refuse(2, "superseded")
        XCTAssertTrue(try db.supersedeChunk(oldChunkID: id(3), newChunkID: id(0)))
        try refuse(2, "cycle")
        try sqliteExecWrite(path: tempDBPath, sql: """
            UPDATE chunks SET archived_at='2025-01-01' WHERE id='\(id(4))';
            UPDATE chunks SET aggregated_into='\(id(0))' WHERE id='\(id(5))';
            UPDATE chunks SET status='superseded' WHERE id='\(id(6))';
            """)
        try refuse(4, "archived")
        try refuse(5, "aggregated")
        try refuse(6, "superseded")
        XCTAssertFalse(try db.supersedeChunk(oldChunkID: id(0), newChunkID: id(0)))
        XCTAssertTrue(try db.search(query: "fixture", limit: 10).contains { $0["chunk_id"] as? String == id(0) })
    }

    func testAuditDeliveredStopsAtReturnedAliasPage() throws {
        try sqliteExecWrite(path: tempDBPath, sql: """
            INSERT INTO kg_entities(id, entity_type, name) VALUES ('color', 'concept', 'Azure');
            INSERT INTO kg_entity_aliases(alias, entity_id) VALUES ('sky', 'color');
            """)
        _ = try db.upsertSubscription(agentID: "reader", tags: ["color"])
        for (n, word) in ["sky", "Azure", "Azure"].enumerated() {
            try db.insertChunk(id: "note-\(n)", content: "\(word) example \(n)", sessionId: "colors",
                               project: "colors", contentType: "assistant_text", importance: 5, tags: #"["color"]"#)
        }
        let rows = try db.search(query: "sky", limit: 2, subscriberID: "reader", unreadOnly: true)
        XCTAssertEqual(rows.compactMap { $0["chunk_id"] as? String }, ["note-0", "note-1"])
        let subscriber = try XCTUnwrap(db.subscription(agentID: "reader"))
        XCTAssertEqual(subscriber.lastDeliveredSeq, 2)
        XCTAssertEqual(subscriber.lastAckedSeq, 0)
    }

    func testAuditEntityNameLiteralSubstrings() throws {
        try sqliteExecWrite(path: tempDBPath, sql: """
            INSERT INTO kg_entities(id, entity_type, name) VALUES ('other', 'person', 'dataXlab');
            """)
        for (n, symbol) in ["_", "%", "\\"].enumerated() {
            let query = "data\(symbol)lab"
            XCTAssertNil(try db.lookupEntity(query: query, entityType: "person"))
            try sqliteExecWrite(path: tempDBPath, sql:
                "INSERT INTO kg_entities(id, entity_type, name) VALUES ('literal\(n)', 'project', 'The \(query) group')")
            XCTAssertEqual(try db.lookupEntity(query: query, entityType: "project")?["entity_id"] as? String,
                           "literal\(n)")
        }
    }

    func testAuditRoutedTrigramRebuildPreservesWriterAndRowIDs() throws {
        try seedTrigramMaintenanceRows(count: 6)
        try sqliteExecWrite(path: tempDBPath, sql: """
            DROP TRIGGER chunks_fts_trigram_insert;
            DROP TRIGGER chunks_fts_trigram_update;
            DROP TRIGGER chunks_fts_update;
            CREATE TABLE chunk_fts_rowids(chunk_id TEXT PRIMARY KEY, trigram_rowid INTEGER, fts_rowid INTEGER);
            INSERT INTO chunk_fts_rowids SELECT id, -1, 42 FROM chunks;
            UPDATE chunks SET content_class=CASE rowid WHEN 1 THEN 'test' WHEN 2 THEN 'operational'
                WHEN 3 THEN 'benchmark' WHEN 4 THEN 'cold' WHEN 5 THEN NULL ELSE 'knowledge' END;
            CREATE TRIGGER chunks_fts_trigram_insert AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts_trigram(content,chunk_id) SELECT new.content,new.id
                WHERE COALESCE(new.content_class,'knowledge') NOT IN ('operational','test','benchmark','cold');
                INSERT INTO chunk_fts_rowids(chunk_id,trigram_rowid) SELECT new.id,last_insert_rowid()
                WHERE COALESCE(new.content_class,'knowledge') NOT IN ('operational','test','benchmark','cold')
                ON CONFLICT(chunk_id) DO UPDATE SET trigram_rowid=excluded.trigram_rowid;
            END;
            CREATE TRIGGER chunks_fts_update AFTER UPDATE OF content_class ON chunks BEGIN
                DELETE FROM chunks_fts_trigram WHERE rowid=(
                    SELECT trigram_rowid FROM chunk_fts_rowids WHERE chunk_id=old.id);
                UPDATE chunk_fts_rowids SET trigram_rowid=NULL WHERE chunk_id=old.id;
            END;
            """)
        let trigger = try sqliteMasterSQL(name: "chunks_fts_trigram_insert", path: tempDBPath)
        _ = try db.triggerTrigramRebuild(batchSize: 2)
        XCTAssertEqual(try sqliteMasterSQL(name: "chunks_fts_trigram_insert", path: tempDBPath), trigger)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 2)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, sql: """
            SELECT COUNT(*) FROM chunks_fts_trigram t JOIN chunk_fts_rowids r ON r.chunk_id=t.chunk_id
            WHERE t.rowid=r.trigram_rowid AND r.fts_rowid=42 AND t.chunk_id IN ('trigram-maintenance-4','trigram-maintenance-5')
            """), 2)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, sql:
            "SELECT COUNT(*) FROM chunk_fts_rowids WHERE trigram_rowid IS NULL AND fts_rowid=42"), 4)
        try sqliteExecWrite(path: tempDBPath, sql: """
            UPDATE chunks SET content_class='cold' WHERE id='trigram-maintenance-5';
            INSERT INTO chunks(id,content,content_class) VALUES ('after','violet','knowledge'),('hidden','amber','test');
            UPDATE chunks SET content='other amber' WHERE id='hidden';
            """)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 2)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, sql:
            "SELECT COUNT(*) FROM chunks_fts_trigram WHERE chunk_id IN ('trigram-maintenance-4','after')"), 2)
    }

    func testAuditNativeTrigramWritesFollowClassChanges() throws {
        try seedTrigramMaintenanceRows(count: 1)
        _ = try db.triggerTrigramRebuild()
        try sqliteExecWrite(path: tempDBPath, sql: """
            UPDATE chunks SET content_class='benchmark';
            INSERT INTO chunks(id,content,content_class) VALUES ('hidden','sapphire','cold');
            """)
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 0)
        try sqliteExecWrite(path: tempDBPath, sql: "UPDATE chunks SET content_class='knowledge' WHERE id='hidden'")
        XCTAssertEqual(try sqliteCount(path: tempDBPath, table: "chunks_fts_trigram"), 1)
    }

    private func seedTrigramMaintenanceRows(count: Int) throws {
        for index in 0..<count {
            try db.insertChunk(
                id: "trigram-maintenance-\(index)",
                content: "Trigram maintenance fixture \(index)",
                sessionId: "trigram-maintenance",
                project: "brainlayer",
                contentType: "assistant_text",
                importance: 5
            )
        }
    }
}

private func sqliteMasterSQL(name: String, path: String) throws -> String {
    try withSQLiteConnection(path: path) { db in
        try scalarString(
            db: db,
            sql: "SELECT sql FROM sqlite_master WHERE name = ?",
            bind: { stmt in
                sqlite3_bind_text(stmt, 1, name, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self))
            }
        ) ?? ""
    }
}

private func sqliteQueryPlan(path: String, sql: String, binds: [String]) throws -> [String] {
    try withSQLiteConnection(path: path) { db in
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard rc == SQLITE_OK else {
            throw NSError(domain: "DatabaseTests", code: Int(rc))
        }
        defer { sqlite3_finalize(stmt) }

        for (index, value) in binds.enumerated() {
            sqlite3_bind_text(
                stmt,
                Int32(index + 1),
                value,
                -1,
                unsafeBitCast(-1, to: sqlite3_destructor_type.self)
            )
        }

        var details: [String] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let text = sqlite3_column_text(stmt, 3) {
                details.append(String(cString: text))
            }
        }
        return details
    }
}

private func sqliteTableColumns(path: String, table: String) throws -> Set<String> {
    try withSQLiteConnection(path: path) { db in
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(db, "PRAGMA table_info(\(table))", -1, &stmt, nil)
        guard rc == SQLITE_OK else {
            throw NSError(domain: "DatabaseTests", code: Int(rc))
        }
        defer { sqlite3_finalize(stmt) }

        var columns = Set<String>()
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let text = sqlite3_column_text(stmt, 1) {
                columns.insert(String(cString: text))
            }
        }
        return columns
    }
}

private func sqliteMasterObjectNames(path: String) throws -> Set<String> {
    try withSQLiteConnection(path: path) { db in
        var stmt: OpaquePointer?
        let rc = sqlite3_prepare_v2(
            db,
            "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'",
            -1,
            &stmt,
            nil
        )
        guard rc == SQLITE_OK else {
            throw NSError(domain: "DatabaseTests", code: Int(rc))
        }
        defer { sqlite3_finalize(stmt) }

        var names = Set<String>()
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let text = sqlite3_column_text(stmt, 0) {
                names.insert(String(cString: text))
            }
        }
        return names
    }
}

private func withSQLiteConnection<T>(path: String, body: (OpaquePointer) throws -> T) throws -> T {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "DatabaseTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }
    return try body(db)
}

private func sqliteExecWrite(path: String, sql: String) throws {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(
        path,
        &db,
        SQLITE_OPEN_CREATE | SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX,
        nil
    )
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "DatabaseTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }

    let execRC = sqlite3_exec(db, sql, nil, nil, nil)
    guard execRC == SQLITE_OK else {
        throw NSError(domain: "DatabaseTests", code: Int(execRC))
    }
}

private func sqliteCount(path: String, table: String) throws -> Int {
    try sqliteCount(path: path, sql: "SELECT COUNT(*) FROM \(table)")
}

private func sqliteCount(path: String, sql: String) throws -> Int {
    try withSQLiteConnection(path: path) { db in
        try scalarInt(
            db: db,
            sql: sql,
            bind: { _ in }
        )
    }
}

private func sqliteScalarString(path: String, sql: String) throws -> String? {
    try withSQLiteConnection(path: path) { db in
        try scalarString(
            db: db,
            sql: sql,
            bind: { _ in }
        )
    }
}

private func sqliteScalarInt(path: String, sql: String) throws -> Int {
    try withSQLiteConnection(path: path) { db in
        try scalarInt(
            db: db,
            sql: sql,
            bind: { _ in }
        )
    }
}

private func scalarString(
    db: OpaquePointer,
    sql: String,
    bind: (OpaquePointer?) -> Void
) throws -> String? {
    var stmt: OpaquePointer?
    let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
    guard rc == SQLITE_OK else {
        throw NSError(domain: "DatabaseTests", code: Int(rc))
    }
    defer { sqlite3_finalize(stmt) }
    bind(stmt)
    guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
    guard let value = sqlite3_column_text(stmt, 0) else { return nil }
    return String(cString: value)
}

private func scalarInt(
    db: OpaquePointer,
    sql: String,
    bind: (OpaquePointer?) -> Void
) throws -> Int {
    var stmt: OpaquePointer?
    let rc = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
    guard rc == SQLITE_OK else {
        throw NSError(domain: "DatabaseTests", code: Int(rc))
    }
    defer { sqlite3_finalize(stmt) }
    bind(stmt)
    guard sqlite3_step(stmt) == SQLITE_ROW else { return 0 }
    return Int(sqlite3_column_int(stmt, 0))
}
