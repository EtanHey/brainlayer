import Foundation
import SQLite3
import XCTest
@testable import BrainBar

final class AliasBatchTests: XCTestCase {
    private func fixture() -> BrainDatabase {
        let db = BrainDatabase(path: ":memory:")
        db.userLexicalAliases = LexicalDefenseUserAliases(url: URL(fileURLWithPath: "/dev/null/missing"))
        db.exec("""
            INSERT INTO kg_entities(id, entity_type, name) VALUES
            ('1','org','Zed Group'), ('2','org','A_B.C'), ('3','org','A BC'),
            ('4','org','Second'), ('5','org','Upper Only');
            INSERT INTO kg_entity_aliases(alias, entity_id) VALUES
            ('a-bc','1'), ('ABC','4'), ('אב-ג','2'), ('café','1'), ('CAFÉ','5'),
            ('cafe\u{301}','4'), ('ab','5'), ('w599','1');
            """)
        return db
    }

    // Original per-token query, including the UNION's binary ordering.
    private func reference(_ query: String, _ db: BrainDatabase) throws -> [String] {
        try db.withSQLiteHandleForTesting { handle in
            var result = [query]
            for token in query.split(separator: " ").map(String.init) {
                let key = token.lowercased().filter { !"-_. ".contains($0) }
                guard key.count >= 3 else { continue }
                let sql = """
                    SELECT name FROM kg_entities
                    WHERE lower(replace(replace(replace(replace(name, '-', ''), '_', ''), '.', ''), ' ', '')) = ?
                    UNION SELECT alias FROM kg_entity_aliases
                    WHERE lower(replace(replace(replace(replace(alias, '-', ''), '_', ''), '.', ''), ' ', '')) = ?
                    UNION SELECT e.name FROM kg_entity_aliases a JOIN kg_entities e ON e.id = a.entity_id
                    WHERE lower(replace(replace(replace(replace(a.alias, '-', ''), '_', ''), '.', ''), ' ', '')) = ?
                    """
                var stmt: OpaquePointer?
                XCTAssertEqual(sqlite3_prepare_v2(handle, sql, -1, &stmt, nil), SQLITE_OK)
                defer { sqlite3_finalize(stmt) }
                for i: Int32 in 1...3 {
                    sqlite3_bind_text(stmt, i, key, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self))
                }
                var code = sqlite3_step(stmt)
                while code == SQLITE_ROW {
                    let name = String(cString: sqlite3_column_text(stmt, 0))
                    if name != token, let range = query.range(of: token) {
                        result.append(query.replacingCharacters(in: range, with: name))
                    }
                    code = sqlite3_step(stmt)
                }
                XCTAssertEqual(code, SQLITE_DONE)
            }
            var seen = Set<String>()
            return result.filter { seen.insert($0.lowercased()).inserted }
        }
    }

    func testOrderedVariants() throws {
        let db = fixture()
        defer { db.close() }
        let long = (0..<600).map { "w\($0)" }.joined(separator: " ")
        for query in ["אבג ab abc abc a.bc A_BC zedgroup CAFÉ", "café cafe\u{301}", "ab a", long] {
            let actual = try db.expansionForTesting(query)
            XCTAssertNil(actual.failure)
            XCTAssertEqual(actual.variants, try reference(query, db))
        }
        XCTAssertTrue(try db.expansionForTesting(long).variants.last?.hasSuffix("Zed Group") == true)
        try db.withSQLiteHandleForTesting { handle in
            sqlite3_limit(handle, SQLITE_LIMIT_VARIABLE_NUMBER, 3)
            let query = "abc other words אבג café w599"
            XCTAssertEqual(try db.expansionForTesting(query).variants, try reference(query, db))
        }
    }

    func testFullScanSteps() throws {
        let db = fixture()
        defer { db.close() }
        func steps(_ query: String) throws -> Int32 {
            try db.withSQLiteHandleForTesting { handle in
                var total: Int32 = 0
                return try withUnsafeMutablePointer(to: &total) { counter in
                    sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_PROFILE), { _, context, statement, _ in
                        context!.assumingMemoryBound(to: Int32.self).pointee +=
                            sqlite3_stmt_status(OpaquePointer(statement), SQLITE_STMTSTATUS_FULLSCAN_STEP, 0)
                        return 0
                    }, counter)
                    defer { sqlite3_trace_v2(handle, 0, nil, nil) }
                    XCTAssertNil(try db.expansionForTesting(query).failure)
                    return counter.pointee
                }
            }
        }
        let one = try steps("abc")
        let eight = try steps("abc words other names test more last eight")
        print("Full scan steps one=\(one) eight=\(eight)")
        XCTAssertGreaterThan(one, 0)
        XCTAssertEqual(eight, one)
    }

    func testAlternatingTimings() throws {
        let db = fixture()
        defer { db.close() }
        db.exec("""
            WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<13995)
            INSERT INTO kg_entities(id, entity_type, name) SELECT 'id'||i,'org','Name '||i FROM n;
            WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<2592)
            INSERT INTO kg_entity_aliases(alias, entity_id) SELECT 'term-'||i,'id'||i FROM n;
            """)
        let query = "abc term1 name10 term33 term44 term55 term66 term2592"
        let expected = try reference(query, db)
        XCTAssertTrue(expected.contains { $0.hasSuffix("Name 2592") })
        var samples = [[Double](), [Double]()]
        for round in 0..<11 {
            for index in [round % 2, 1 - round % 2] {
                let start = DispatchTime.now().uptimeNanoseconds
                let result = try index == 0 ? reference(query, db) : db.expansionForTesting(query).variants
                samples[index].append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
                XCTAssertEqual(result, expected)
            }
        }
        print("Median milliseconds old/current \(samples.map { $0.sorted()[5] })")
    }
}
