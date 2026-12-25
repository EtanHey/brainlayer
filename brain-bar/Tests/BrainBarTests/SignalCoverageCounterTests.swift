import Foundation
import SQLite3
import XCTest
@testable import BrainBar

final class SignalCoverageCounterTests: XCTestCase {
    private var root = URL(fileURLWithPath: "/")
    private var path: String { root.appendingPathComponent("invented.db").path }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: root) }

    // MARK: Same numbers

    func testCountsEqualTheFullCountInTwoHundredAndFortyInventedStates() throws {
        try checkParity(states: 240, indexes: CoverageStore.indexes, seed: 8)
    }

    func testAStoreWithoutTheIndexesIsCountedInFullEveryRound() throws {
        try checkParity(states: 60, indexes: [], seed: 9)
    }

    private func checkParity(states: Int, indexes: [String], seed: UInt64) throws {
        var random = Seeded(state: seed)
        let withText = counter(), vectorOnly = counter()
        var writer = try newStore(notes: 40, indexes: indexes)
        var next = 1_000, done: [String: Int] = [:], differing = Set<Int>()
        func pick() throws -> String {
            let ids = try strings(writer, "SELECT id FROM chunks ORDER BY id")
            return ids.isEmpty ? "none" : ids[Int(random.next() % UInt64(ids.count))]
        }
        let kinds = ["add", "add hidden class", "add empty", "archive", "unarchive", "supersede", "merge", "delete",
                     "reuse rowid", "replace row", "drop vector", "vector without note", "change class", "drop text row",
                     "hide source", "vacuum"]
        for state in 0..<states {
            for _ in 0...(random.next() % 3) {
                let kind = kinds[Int(random.next() % UInt64(kinds.count))]
                next += 1
                let id = try pick()
                switch kind {
                case "add": try CoverageStore.add(writer, next...next, vectors: random.next() % 2 == 0)
                case "add hidden class":
                    let route = ["operational", "test", "benchmark", "cold"][Int(random.next() % 4)]
                    try run(writer, "INSERT INTO chunks(id, content, status, content_class) VALUES ('note-\(next)', 'invented', 'active', '\(route)')")
                case "add empty": try run(writer, "INSERT INTO chunks(id, content) VALUES ('note-\(next)', '')")
                case "archive": try run(writer, "UPDATE chunks SET archived_at = '2026-12-25' WHERE id = '\(id)'")
                case "unarchive": try run(writer, "UPDATE chunks SET archived_at = NULL WHERE archived_at IS NOT NULL")
                case "supersede": try run(writer, "UPDATE chunks SET superseded_by = 'x', status = 'superseded' WHERE id = '\(id)'")
                case "merge": try run(writer, "UPDATE chunks SET aggregated_into = 'x', archived_at = '2026-12-25', status = 'superseded' WHERE id = '\(id)'")
                case "delete": try run(writer, "DELETE FROM chunks WHERE id = '\(id)'")
                case "reuse rowid":
                    try run(writer, "DELETE FROM chunks WHERE rowid = (SELECT max(rowid) FROM chunks)")
                    try run(writer, "INSERT INTO chunks(id, content, superseded_by, status) VALUES ('note-\(next)', 'invented', 'x', 'superseded')")
                case "replace row": try run(writer, "INSERT OR REPLACE INTO chunks(id, content, status) VALUES ('\(id)', 'again', 'active')")
                case "drop vector": try run(writer, "DELETE FROM chunk_vectors_rowids WHERE id = '\(id)'")
                case "vector without note": try run(writer, "INSERT INTO chunk_vectors_rowids(id) VALUES ('gone-\(next)')")
                case "change class": try run(writer, "UPDATE chunks SET content_class = CASE content_class WHEN 'cold' THEN 'knowledge' ELSE 'cold' END WHERE id = '\(id)'")
                case "drop text row":
                    try run(writer, "DELETE FROM \(random.next() % 2 == 0 ? "chunks_fts" : "chunks_fts_trigram") WHERE chunk_id = '\(id)'")
                case "hide source": try run(writer, "UPDATE chunks SET source = 'desktop' WHERE id = '\(id)'")
                default: try run(writer, "VACUUM")
                }
                done[kind, default: 0] += 1
            }
            if state % 30 == 29 {  // another store at the same path, with the same ids in other states
                close(writer)
                writer = try newStore(notes: 30 + state / 10, indexes: indexes, replacing: true)
                try run(writer, "UPDATE chunks SET superseded_by = 'x', status = 'superseded' WHERE rowid % 3 = 0")
                done["replace store", default: 0] += 1
            }
            let expected = try writer.dashboardSignalCoverageSnapshot()
            XCTAssertEqual(try withText.snapshot(includeTextCounts: true), expected, "state \(state): \(done)")
            let vector = try vectorOnly.snapshot(includeTextCounts: false)
            XCTAssertFalse(vector.hasTextCounts)
            XCTAssertEqual(vector.eligibleChunkCount, expected.eligibleChunkCount, "state \(state)")
            XCTAssertEqual(vector.vectorIndexedChunkCount, expected.vectorIndexedChunkCount, "state \(state)")
            differing.insert(expected.eligibleChunkCount * 1_000_000 + expected.vectorIndexedChunkCount * 1_000 + expected.trigramIndexedChunkCount)
            XCTAssertGreaterThan(expected.ftsIndexedChunkCount, 0)
        }
        close(writer)
        for kind in kinds + ["replace store"] { XCTAssertGreaterThan(done[kind] ?? 0, 0, "\(kind) never happened") }
        XCTAssertGreaterThan(differing.count, states / 3, "The states must differ from one another")
        print("coverage parity: \(states) states, \(differing.count) distinct, \(done.sorted { $0.key < $1.key })")
    }

    /// Writers set `status` with every supersede or merge, so neither of these comes from one. The daily full count
    /// is what finds them: a supersede without a status, and a merge without one whose archiving the decay job undid.
    func testEditsNoIndexShowsAreFoundByTheDailyFullCount() throws {
        let clock = Clock()
        let writer = try newStore(notes: 20)
        defer { close(writer) }
        let counter = counter(now: { clock.now })
        XCTAssertEqual(try counter.snapshot(includeTextCounts: false).eligibleChunkCount, 20)
        try run(writer, "UPDATE chunks SET superseded_by = 'by hand' WHERE id = 'note-7'")
        try run(writer, "UPDATE chunks SET aggregated_into = 'by hand', archived_at = '2026-12-25' WHERE id = 'note-8'")
        try run(writer, "UPDATE chunks SET archived_at = NULL WHERE id = 'note-8'")
        clock.now += 3_600
        XCTAssertEqual(try counter.snapshot(includeTextCounts: false).eligibleChunkCount, 20)
        clock.now += SignalCoverageCounter.fullCountInterval
        XCTAssertEqual(try counter.snapshot(includeTextCounts: false).eligibleChunkCount, 18)
    }

    // MARK: Order of events, forced between two pieces

    func testNotesThatChangeDuringACountAreCountedAsTheyAreAtItsEnd() throws {
        let writer = try newStore(notes: 9_000)
        defer { close(writer) }
        for text in [false, true] {
            let first = 10_000 + (text ? 100 : 0)
            // The text indexes come first: 10 pieces. Gap 12 is then inside the reading of the notes, as gap 2 is without them.
            let events = Events([text ? 12 : 2: {
                try CoverageStore.add(writer, first...(first + 9), vectors: false)
                // One note already read, one not yet read.
                try self.run(writer, "UPDATE chunks SET archived_at = '2026-12-25' WHERE rowid IN (\(first - 9_990), 8990 - \(first - 10_000))")
                try self.run(writer, "UPDATE chunks SET superseded_by = 'x', status = 'superseded' WHERE rowid IN (\(first - 9_980), 8980 - \(first - 10_000))")
                try self.run(writer, "DELETE FROM chunk_vectors_rowids WHERE id = 'note-5'")
            }])
            let result = try counter(betweenPieces: events.next).snapshot(includeTextCounts: text)
            XCTAssertGreaterThan(events.count, 3, "The count must have been under way")
            XCTAssertNil(events.error)
            let expected = try writer.dashboardSignalCoverageSnapshot()
            XCTAssertEqual(result.eligibleChunkCount, expected.eligibleChunkCount)
            XCTAssertEqual(result.vectorIndexedChunkCount, expected.vectorIndexedChunkCount)
            if text { XCTAssertEqual(result, expected) }
        }
    }

    func testAStoreReplacedDuringACountIsCountedFromItsStart() throws {
        close(try newStore(notes: 9_000))
        let events = Events([2: { self.close(try self.newStore(notes: 5_000, replacing: true)) }])
        let counter = counter(betweenPieces: events.next)
        let result = try counter.snapshot(includeTextCounts: true)
        XCTAssertNil(events.error)
        let reader = BrainDatabase(path: path)
        defer { close(reader) }
        XCTAssertEqual(result, try reader.dashboardSignalCoverageSnapshot())
        XCTAssertEqual(result.eligibleChunkCount, 5_000)
    }

    func testAStoreReplacedAgainAndAgainGivesNoNumber() throws {
        close(try newStore(notes: 5_000))
        let replace: () throws -> Void = { self.close(try self.newStore(notes: 5_000, replacing: true)) }
        let events = Events([1: replace, 2: replace])
        let counter = counter(betweenPieces: events.next)
        XCTAssertThrowsError(try counter.snapshot(includeTextCounts: false)) {
            XCTAssertEqual($0 as? SignalCoverageCounter.Failure, .storeReplaced)
        }
        XCTAssertNil(events.error)
        XCTAssertEqual(try counter.snapshot(includeTextCounts: false).eligibleChunkCount, 5_000, "The next round counts it")
    }

    func testACancelledCountLeavesNothingHalfCounted() async throws {
        let writer = try newStore(notes: 9_000)
        defer { close(writer) }
        let events = Events([2: { withUnsafeCurrentTask { $0?.cancel() } }])
        let counter = counter(betweenPieces: events.next)
        let cancelled = await Task { Result { try counter.snapshot(includeTextCounts: true) } }.value
        XCTAssertThrowsError(try cancelled.get()) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(try counter.snapshot(includeTextCounts: true), try writer.dashboardSignalCoverageSnapshot())
    }

    // MARK: The write-ahead file

    func testTheWriteAheadFileCanBeResetBetweenAnyTwoPieces() throws {
        let writer = try newStore(notes: 9_000)
        defer { close(writer) }
        var results: [Bool] = []
        let resets = Events([:], everyTime: {
            try self.run(writer, "UPDATE chunks SET project = 'p' WHERE id = 'note-1'")
            results.append(try self.resetWAL(writer))
        })
        _ = try counter(betweenPieces: resets.next).snapshot(includeTextCounts: true)
        XCTAssertNil(resets.error)
        XCTAssertGreaterThan(results.count, 8)
        XCTAssertFalse(results.contains(false), "A read transaction was open between two pieces")

        // The check can fail: inside one long read transaction, as the old count ran, the reset is refused.
        let reader = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
        defer { close(reader) }
        try reader.withReadTransaction {
            try reader.forEachRow("SELECT count(*) FROM chunks") { _ in }
            try self.run(writer, "UPDATE chunks SET project = 'q' WHERE id = 'note-1'")
            XCTAssertFalse(try self.resetWAL(writer))
        }
    }

    // MARK: Helpers

    private func counter(
        now: @escaping @Sendable () -> Date = { Date() }, betweenPieces: @escaping @Sendable () -> Void = {}
    ) -> SignalCoverageCounter {
        SignalCoverageCounter(path: path, openConfiguration: .init(readOnly: true), now: now, betweenPieces: betweenPieces)
    }

    private func newStore(notes: Int, indexes: [String] = CoverageStore.indexes, replacing: Bool = false) throws -> BrainDatabase {
        guard replacing else {
            let db = BrainDatabase(path: path)
            try CoverageStore.prepare(db, indexes: indexes)
            try CoverageStore.add(db, 1...notes)
            return db
        }
        let other = root.appendingPathComponent("other-\(UUID().uuidString).db").path
        let db = BrainDatabase(path: other)
        try CoverageStore.prepare(db, indexes: indexes)
        try CoverageStore.add(db, 1...notes)
        XCTAssertTrue(try resetWAL(db))
        close(db)
        for suffix in ["-wal", "-shm"] { try? FileManager.default.removeItem(atPath: path + suffix) }
        guard rename(other, path) == 0 else { throw CocoaError(.fileWriteUnknown) }
        return BrainDatabase(path: path)
    }

    private func close(_ db: BrainDatabase) { db.close() }
    private func run(_ db: BrainDatabase, _ sql: String) throws { try CoverageStore.run(db, sql) }

    private func resetWAL(_ db: BrainDatabase) throws -> Bool {
        try db.withSQLiteHandleForTesting { handle in
            sqlite3_busy_timeout(handle, 0)
            defer { sqlite3_busy_timeout(handle, 30_000) }
            return sqlite3_wal_checkpoint_v2(handle, nil, SQLITE_CHECKPOINT_TRUNCATE, nil, nil) == SQLITE_OK
        }
    }

    private func strings(_ db: BrainDatabase, _ sql: String) throws -> [String] {
        var result: [String] = []
        try db.forEachRow(sql) { result.append(String(cString: sqlite3_column_text($0, 0))) }
        return result
    }
}

private struct Seeded: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e37_79b9_7f4a_7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return z ^ (z >> 31)
    }
}

private final class Clock: @unchecked Sendable { var now = Date(timeIntervalSince1970: 1_798_000_000) }

/// What happens at the n-th gap between two pieces. The counter calls it on the test's own thread.
private final class Events: @unchecked Sendable {
    private let actions: [Int: () throws -> Void]
    private(set) var count = 0
    private(set) var error: Error?
    private let everyTime: () throws -> Void
    init(_ actions: [Int: () throws -> Void], everyTime: @escaping () throws -> Void = {}) {
        self.actions = actions
        self.everyTime = everyTime
    }
    func next() {
        count += 1
        do { try actions[count]?(); try everyTime() } catch { self.error = error }
    }
}
