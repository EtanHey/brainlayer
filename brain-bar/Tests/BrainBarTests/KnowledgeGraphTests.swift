// MCP entity lookup and digest schema contracts.
import XCTest
import SQLite3
import AppKit
@testable import BrainBar

final class KGDatabaseTests: XCTestCase {
    var db: BrainDatabase!
    var tempDBPath: String!

    override func setUp() {
        super.setUp()
        tempDBPath = brainBarTestTemporaryPath() + "brainbar-kg-test-\(UUID().uuidString).db"
        db = BrainDatabase(path: tempDBPath)
    }

    override func tearDown() {
        db.close()
        try? FileManager.default.removeItem(atPath: tempDBPath)
        try? FileManager.default.removeItem(atPath: tempDBPath + "-wal")
        try? FileManager.default.removeItem(atPath: tempDBPath + "-shm")
        super.tearDown()
    }

    // MARK: - Schema

    func testKGEntityChunksTableExists() throws {
        let exists = try db.tableExists("kg_entity_chunks")
        XCTAssertTrue(exists, "kg_entity_chunks table must exist")
    }

    func testEntityCacheExcludesArchivedEntities() throws {
        guard let handle = db.dbHandle else {
            return XCTFail("Expected database handle")
        }
        XCTAssertEqual(
            sqlite3_exec(handle, "ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active'", nil, nil, nil),
            SQLITE_OK
        )
        try db.insertEntity(id: "person-active", type: "person", name: "Andrew Kelley")
        try db.insertEntity(id: "person-archived", type: "person", name: "But Ben")
        try db.insertEntity(id: "digest-entity-both-julius", type: "concept", name: "Both Julius")
        XCTAssertEqual(
            sqlite3_exec(handle, "UPDATE kg_entities SET status = 'archived' WHERE id = 'person-archived'", nil, nil, nil),
            SQLITE_OK
        )

        let cache = EntityCache()
        cache.load(from: db)

        XCTAssertEqual(cache.detectEntities(in: "Andrew Kelley and But Ben").map(\.name), ["Andrew Kelley"])
    }

    func testNativeFactReadCost() throws {
        let handle = try XCTUnwrap(db.dbHandle)
        func execute(_ sql: String) throws {
            guard sqlite3_exec(handle, sql, nil, nil, nil) == SQLITE_OK else {
                throw NSError(domain: String(cString: sqlite3_errmsg(handle)), code: 1)
            }
        }
        try execute("""
            ALTER TABLE kg_relations ADD COLUMN source_chunk_id TEXT;
            ALTER TABLE kg_relations ADD COLUMN confidence REAL DEFAULT 1;
            ALTER TABLE chunks ADD COLUMN source_class TEXT;
            ALTER TABLE chunks ADD COLUMN invalid_at TEXT;
            CREATE INDEX IF NOT EXISTS idx_kg_relations_source ON kg_relations(source_id);
            CREATE INDEX IF NOT EXISTS idx_kg_relations_target ON kg_relations(target_id);
            CREATE INDEX IF NOT EXISTS idx_kg_entities_name ON kg_entities(name);
            CREATE TABLE chunk_id_alias(old_chunk_id TEXT PRIMARY KEY, canonical_chunk_id TEXT);
            CREATE TABLE IF NOT EXISTS chunk_tags(chunk_id TEXT, tag TEXT, PRIMARY KEY(chunk_id, tag));
            INSERT INTO kg_entities(id, entity_type, name) VALUES ('p','person','Zephyrine');
            WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<2000)
            INSERT INTO kg_entities(id, entity_type, name) SELECT 'e'||i, 'company', 'Co'||i FROM seq;
            INSERT INTO chunks(id, content) SELECT id, printf('%020480d', 1) FROM kg_entities WHERE id!='p';
            INSERT INTO kg_relations(id, source_id, target_id, relation_type, source_chunk_id)
            SELECT id, 'p', id, 'works_at', id FROM chunks;
            INSERT INTO kg_relations(id, source_id, target_id, relation_type, source_chunk_id)
            SELECT 'unrelated'||id, id, 'e1', 'other', id FROM chunks WHERE id!='e1';
            """)
        final class Reads {
            var statements = [String]()
            var visits = [String: Int]()
        }
        let reads = Reads()
        let context = Unmanaged.passUnretained(reads).toOpaque()
        defer { withExtendedLifetime(reads) {} }
        XCTAssertEqual(sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_STMT), { _, pointer, stmt, _ in
            guard let pointer, let sql = sqlite3_sql(OpaquePointer(stmt)) else { return 0 }
            Unmanaged<Reads>.fromOpaque(pointer).takeUnretainedValue().statements.append(String(cString: sql))
            return 0
        }, context), SQLITE_OK)
        defer { sqlite3_trace_v2(handle, 0, nil, nil) }
        func lookup() throws -> Int {
            try db.lookupEntityFacts(entityIDs: ["p"]).count
        }
        let start = DispatchTime.now().uptimeNanoseconds
        XCTAssertEqual(try lookup(), 20)
        let elapsed = DispatchTime.now().uptimeNanoseconds - start
        sqlite3_trace_v2(handle, 0, nil, nil)
        let sql = try XCTUnwrap(reads.statements.last)
        XCTAssertTrue(sql.contains("FROM kg_relations"))
        var plan = [String]()
        try db.withStatement("EXPLAIN QUERY PLAN " + sql) { stmt in
            while sqlite3_step(stmt) == SQLITE_ROW {
                plan.append(String(cString: sqlite3_column_text(stmt, 3)))
            }
        }
        // Repeat through flattenable views to count rows reached, including rows
        // discarded by ORDER BY / LIMIT. The plan above has no instrumentation.
        XCTAssertEqual(sqlite3_create_function_v2(handle, "visit", 2, SQLITE_UTF8, context, { call, _, values in
            let reads = Unmanaged<Reads>.fromOpaque(sqlite3_user_data(call)).takeUnretainedValue()
            if let tag = values?[0].flatMap(sqlite3_value_text) {
                reads.visits[String(cString: tag), default: 0] += 1
            }
            sqlite3_result_value(call, values?[1])
        }, nil, nil, nil), SQLITE_OK)
        defer { sqlite3_create_function_v2(handle, "visit", 2, SQLITE_UTF8, nil, nil, nil, nil, nil) }
        // Count actual content evaluations separately from cheap metadata probes.
        try execute("""
            CREATE TEMP VIEW chunks AS SELECT id, visit('content',content) AS content,
                source_class, invalid_at, chunk_origin, tags, superseded_by, archived_at, aggregated_into
                FROM main.chunks WHERE visit('chunks', rowid)
            """)
        for table in ["kg_relations", "kg_entities", "chunk_tags", "chunk_id_alias"] {
            try execute("CREATE TEMP VIEW \(table) AS SELECT * FROM main.\(table) WHERE visit('\(table)', rowid)")
        }
        XCTAssertEqual(try lookup(), 20)
        print("Native facts, 2000 relations, 20480 bytes each, \(elapsed) ns: \(reads.statements.count) statements, visits \(reads.visits), plan \(plan)")
        XCTAssertEqual(reads.visits["kg_relations"], 2000)
        XCTAssertEqual(reads.visits["chunks"], 2020)
        let evaluations = try XCTUnwrap(reads.visits["content"])
        XCTAssertGreaterThanOrEqual(evaluations, 20)
        XCTAssertLessThanOrEqual(evaluations, 100, "text checked before limit")
        XCTAssertFalse(plan.isEmpty)
        for step in plan where step.hasPrefix("SCAN ") {
            XCTAssertTrue(step == "SCAN ranked" || step.contains("CONSTANT ROW") || step.contains("subquery"), step)
        }

        // Compare the exact ordered list on both revisions, including equal scores,
        // a retired source with a kept note, and more text rejects than the limit.
        try execute("""
            UPDATE main.kg_relations SET confidence = CAST(substr(id,2) AS INTEGER) % 7,
                relation_type = 'uses_' || id WHERE source_id='p';
            UPDATE main.chunks SET source_class='desktop' WHERE CAST(substr(id,2) AS INTEGER) % 11=0;
            UPDATE main.chunks SET archived_at='2000' WHERE CAST(substr(id,2) AS INTEGER) % 13=0;
            UPDATE main.chunks SET content='┌─brain_search: audit' WHERE CAST(substr(id,2) AS INTEGER) % 7=6;
            UPDATE main.kg_relations SET confidence=8 WHERE id='e5';
            UPDATE main.chunks SET superseded_by='e1' WHERE id='e5';
            INSERT INTO main.chunk_id_alias VALUES ('e5','e1');
            """)
        let ordered = try db.lookupEntityFacts(entityIDs: ["p"]).map(\.relationType)
        print("Native ordered facts: " + ordered.joined(separator: ","))
        XCTAssertEqual(ordered.count, 20)
        XCTAssertTrue(ordered.contains("uses_e5"))
        XCTAssertFalse(ordered.contains("uses_e6"))
        XCTAssertEqual(ordered, try db.lookupEntityFacts(entityIDs: ["p"], limit: 2000).prefix(20).map(\.relationType))
    }

    func testLookupEntityOmitsExpiredRelation() throws {
        try db.insertEntity(id: "person-etan", type: "person", name: "Etan")
        try db.insertEntity(id: "company-domica", type: "company", name: "Domica")
        try db.insertRelation(sourceId: "person-etan", targetId: "company-domica", relationType: "cto_of")

        guard let handle = db.dbHandle else {
            XCTFail("Expected database handle")
            return
        }

        XCTAssertEqual(
            sqlite3_exec(
                handle,
                """
                UPDATE kg_relations
                SET expired_at = '2026-05-24T00:00:00Z',
                    valid_until = '2026-05-24T00:00:00Z'
                WHERE source_id = 'person-etan' AND target_id = 'company-domica'
                """,
                nil,
                nil,
                nil
            ),
            SQLITE_OK
        )

        let payload = try XCTUnwrap(db.lookupEntity(query: "Etan"))
        let card = EntityCard(lookupPayload: payload)
        XCTAssertTrue(card.relations.isEmpty)
    }

    func testReadOnlyLegacyKGRelationSchemaDoesNotRequireExpirationColumns() throws {
        db.close()
        try? FileManager.default.removeItem(atPath: tempDBPath)
        try createLegacyKGDatabaseWithoutRelationExpirationColumns(path: tempDBPath)

        let reader = BrainDatabase(path: tempDBPath, openConfiguration: .init(readOnly: true))
        defer { reader.close() }

        let payload = try XCTUnwrap(reader.lookupEntity(query: "Etan"))
        let card = EntityCard(lookupPayload: payload)

        XCTAssertEqual(card.relations.first?.targetName, "Domica")
        XCTAssertEqual(card.relations.first?.targetEntityId, "company-domica")
        XCTAssertEqual(card.relations.first?.direction, "outgoing")
        XCTAssertNil(card.relations.first?.validUntil)
        XCTAssertNil(card.relations.first?.expiredAt)
    }
}

private func createLegacyKGDatabaseWithoutRelationExpirationColumns(path: String) throws {
    var handle: OpaquePointer?
    let openRC = sqlite3_open_v2(
        path,
        &handle,
        SQLITE_OPEN_CREATE | SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX,
        nil
    )
    guard openRC == SQLITE_OK, let handle else {
        throw NSError(domain: "KnowledgeGraphTests", code: Int(openRC))
    }
    defer { sqlite3_close(handle) }

    let sql = """
        CREATE TABLE kg_entities (
            id TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            metadata TEXT DEFAULT '{}',
            description TEXT,
            importance REAL DEFAULT 0.5
        );
        CREATE TABLE kg_relations (
            id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            properties TEXT DEFAULT '{}',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(source_id, target_id, relation_type)
        );
        INSERT INTO kg_entities (id, entity_type, name, metadata, description)
        VALUES
            ('person-etan', 'person', 'Etan', '{}', NULL),
            ('company-domica', 'company', 'Domica', '{}', NULL);
        INSERT INTO kg_relations (id, source_id, target_id, relation_type)
        VALUES ('person-etan-cto_of-company-domica', 'person-etan', 'company-domica', 'cto_of');
    """
    let execRC = sqlite3_exec(handle, sql, nil, nil, nil)
    guard execRC == SQLITE_OK else {
        throw NSError(domain: "KnowledgeGraphTests", code: Int(execRC))
    }
}
