import Foundation
import SQLite3
import XCTest
@testable import BrainBar

/// Counts the bytes SQLite asks the system for, on every connection opened while it is installed.
/// Memory mapping is switched off for those files, so no read can pass it by.
final class SQLiteReadMeter: @unchecked Sendable {
    static let shared = SQLiteReadMeter()
    private let lock = NSLock()
    private var total: Int64 = 0
    fileprivate let original: UnsafeMutablePointer<sqlite3_vfs>
    private let metered: UnsafeMutablePointer<sqlite3_vfs>
    private var methods: [UnsafePointer<sqlite3_io_methods>: UnsafeMutablePointer<sqlite3_io_methods>] = [:]
    fileprivate var originals: [UnsafePointer<sqlite3_io_methods>: UnsafePointer<sqlite3_io_methods>] = [:]

    private init() {
        original = sqlite3_vfs_find(nil)
        metered = .allocate(capacity: 1)
        metered.initialize(to: original.pointee)
        metered.pointee.pNext = nil
        metered.pointee.zName = UnsafePointer(strdup("brainbar-read-meter"))
        metered.pointee.xOpen = { _, name, file, flags, outFlags in
            let meter = SQLiteReadMeter.shared
            let code = meter.original.pointee.xOpen(meter.original, name, file, flags, outFlags)
            if code == SQLITE_OK, let file, let methods = file.pointee.pMethods {
                file.pointee.pMethods = UnsafePointer(meter.counting(methods))
            }
            return code
        }
    }

    func install() { XCTAssertEqual(sqlite3_vfs_register(metered, 1), SQLITE_OK) }

    func uninstall() {
        sqlite3_vfs_register(original, 1)
        sqlite3_vfs_unregister(metered)
    }

    func bytes(during body: () throws -> Void) rethrows -> Int64 {
        let before = current
        try body()
        return current - before
    }

    var current: Int64 { lock.withLock { total } }

    fileprivate func add(_ bytes: Int32) { lock.withLock { total += Int64(bytes) } }

    private func counting(_ source: UnsafePointer<sqlite3_io_methods>) -> UnsafeMutablePointer<sqlite3_io_methods> {
        lock.withLock {
            if let known = methods[source] { return known }
            let copy = UnsafeMutablePointer<sqlite3_io_methods>.allocate(capacity: 1)
            copy.initialize(to: source.pointee)
            copy.pointee.iVersion = min(source.pointee.iVersion, 2)  // 3 adds memory mapping
            copy.pointee.xRead = { file, buffer, count, offset in
                let meter = SQLiteReadMeter.shared
                meter.add(count)
                let original = meter.lock.withLock { meter.originals[file!.pointee.pMethods]! }
                return original.pointee.xRead(file, buffer, count, offset)
            }
            methods[source] = copy
            originals[UnsafePointer(copy)] = source
            return copy
        }
    }
}

/// BrainBar at rest: the coverage counts must not read the notes again every few minutes.
@MainActor
final class SignalCoverageReadsTests: XCTestCase {
    func testASecondRoundDoesNotReadTheNotesAgain() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let path = root.appendingPathComponent("invented.db").path
        let writer = BrainDatabase(path: path)
        try CoverageStore.prepare(writer)
        // 3,000 notes of 12 KB: 36 MB of notes beside well under 1 MB of ids.
        try CoverageStore.add(writer, 1...3_000, contentBytes: 12_000)
        try writer.withSQLiteHandleForTesting { XCTAssertEqual(sqlite3_wal_checkpoint_v2($0, nil, SQLITE_CHECKPOINT_TRUNCATE, nil, nil), SQLITE_OK) }
        writer.close()

        SQLiteReadMeter.shared.install()
        defer { SQLiteReadMeter.shared.uninstall() }
        let stats = BrainBarDashboardFixture.makeCollector().stats
        let collector = StatsCollector(
            dbPath: path, daemonMonitor: DaemonHealthMonitor(targetPID: 0), agentActivityMonitor: .synthetic,
            statsRefreshCoalesceInterval: 0, dashboardStatsProvider: { stats }, signalCoverageStartDelay: 0,
            databaseOpenConfiguration: .init(readOnly: true))
        defer { collector.stop() }

        collector.refresh(force: true)
        await collector.waitForFixtureRefresh()
        XCTAssertNil(collector.lastSignalCoverageError)
        XCTAssertEqual(collector.stats.signalEligibleChunkCount, 3_000)
        let first = SQLiteReadMeter.shared.current
        collector.refresh(force: true)
        await collector.waitForFixtureRefresh()
        let second = SQLiteReadMeter.shared.current - first

        XCTAssertEqual(collector.stats.signalEligibleChunkCount, 3_000)
        XCTAssertEqual(collector.stats.vectorIndexedChunkCount, 3_000)
        print("coverage reads: second round \(second) bytes")
        XCTAssertGreaterThan(second, 0, "The second round must really have read the store")
        XCTAssertLessThan(second, 2_000_000, "A round at rest read \(second) bytes: that is the notes, not their indexes")
        XCTAssertFalse(collector.stats.textCoverageIsAvailable)

        collector.setShowsTextCoverage(true)
        await collector.waitForFixtureRefresh()
        XCTAssertNil(collector.lastSignalCoverageError)
        let reader = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
        defer { reader.close() }
        XCTAssertEqual(collector.stats.signalCoverageSnapshot, try reader.dashboardSignalCoverageSnapshot())
        XCTAssertEqual(collector.stats.ftsIndexedChunkCount, 3_000)
    }
}

/// An invented store with the indexes vector_store.py gives the real one.
enum CoverageStore {
    static let indexes = [
        "CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(status)",
        "CREATE INDEX IF NOT EXISTS idx_chunks_decay_score ON chunks(decay_score) WHERE archived_at IS NULL",
        "CREATE INDEX IF NOT EXISTS idx_chunks_content_class ON chunks(content_class)",
    ]

    static func prepare(_ db: BrainDatabase, indexes: [String] = indexes) throws {
        try run(db, "CREATE TABLE IF NOT EXISTS chunk_vectors_rowids(rowid INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL)")
        for column in ["superseded_by TEXT", "aggregated_into TEXT", "archived_at TEXT", "status TEXT", "decay_score REAL"] {
            let name = String(column.prefix { $0 != " " })
            if try !columns(db).contains(name) { try run(db, "ALTER TABLE chunks ADD COLUMN \(column)") }
        }
        for sql in indexes { try run(db, sql) }
    }

    static func add(_ db: BrainDatabase, _ range: ClosedRange<Int>, contentBytes: Int = 200, vectors: Bool = true) throws {
        let numbers = "WITH RECURSIVE n(i) AS (VALUES (\(range.lowerBound)) UNION ALL SELECT i + 1 FROM n WHERE i < \(range.upperBound))"
        try run(db, "BEGIN IMMEDIATE")
        try run(db, """
            \(numbers) INSERT INTO chunks(id, content, status) \
            SELECT 'note-' || i, 'invented ' || i || ' ' || hex(randomblob(\(contentBytes / 2))), 'active' FROM n
            """)
        if vectors { try run(db, "\(numbers) INSERT INTO chunk_vectors_rowids(id) SELECT 'note-' || i FROM n") }
        try run(db, "COMMIT")
    }

    static func run(_ db: BrainDatabase, _ sql: String) throws {
        try db.withSQLiteHandleForTesting { handle in
            guard sqlite3_exec(handle, sql, nil, nil, nil) == SQLITE_OK else {
                throw NSError(domain: "CoverageStore", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "\(String(cString: sqlite3_errmsg(handle))): \(sql.prefix(200))"])
            }
        }
    }

    static func columns(_ db: BrainDatabase) throws -> Set<String> {
        try db.withSQLiteHandleForTesting { handle in
            var statement: OpaquePointer?
            defer { sqlite3_finalize(statement) }
            XCTAssertEqual(sqlite3_prepare_v2(handle, "PRAGMA table_info(chunks)", -1, &statement, nil), SQLITE_OK)
            var names: Set<String> = []
            while sqlite3_step(statement) == SQLITE_ROW { names.insert(String(cString: sqlite3_column_text(statement, 1))) }
            return names
        }
    }
}
