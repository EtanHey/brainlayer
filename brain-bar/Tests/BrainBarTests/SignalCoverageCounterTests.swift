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

    func testSharesEqualTheFullCountInTwoHundredAndFortyInventedStates() throws {
        try checkParity(states: 240, indexes: CoverageStore.indexes, seed: 8)
    }

    func testAStoreWithoutTheIndexesIsCountedInFullEveryRound() throws {
        try checkParity(states: 60, indexes: [], seed: 9)
    }

    private func checkParity(states: Int, indexes: [String], seed: UInt64) throws {
        var random = Seeded(state: seed)
        let counter = counter()
        var writer = try newStore(notes: 40, indexes: indexes)
        var next = 1_000, done: [String: Int] = [:], differing = Set<Int>()
        func pick() throws -> String {
            let ids = try strings(writer, "SELECT id FROM chunks ORDER BY id")
            return ids.isEmpty ? "none" : ids[Int(random.next() % UInt64(ids.count))]
        }
        var kinds = ["add", "add empty", "archive", "unarchive", "supersede", "merge", "archive and supersede without status",
                     "delete", "reuse rowid", "replace row", "drop vector", "vector without note", "hide source", "vacuum"]
        if !indexes.isEmpty { kinds += ["drop an index", "build the indexes"] }
        for state in 0..<states {
            for _ in 0...(random.next() % 3) {
                let kind = kinds[Int(random.next() % UInt64(kinds.count))]
                next += 1
                let id = try pick()
                switch kind {
                case "add": try CoverageStore.add(writer, next...next, vectors: random.next() % 2 == 0)
                case "add empty": try run(writer, "INSERT INTO chunks(id, content) VALUES ('note-\(next)', '')")
                case "archive": try run(writer, "UPDATE chunks SET archived_at = '2026-12-25' WHERE id = '\(id)'")
                case "unarchive":  // not a superseded note without a status: that is testEditsNoIndexShowsAreFoundByTheDailyFullCount
                    try run(writer, "UPDATE chunks SET archived_at = NULL WHERE archived_at IS NOT NULL AND (superseded_by IS NULL OR status = 'superseded')")
                case "supersede": try run(writer, "UPDATE chunks SET superseded_by = 'x', status = 'superseded' WHERE id = '\(id)'")
                case "merge": try run(writer, "UPDATE chunks SET aggregated_into = 'x', archived_at = '2026-12-25', status = 'superseded' WHERE id = '\(id)'")
                case "archive and supersede without status":  // dedupe.py until this change, and old rows it left
                    try run(writer, "UPDATE chunks SET superseded_by = 'x', archived_at = '2026-12-25' WHERE id = '\(id)'")
                case "delete": try run(writer, "DELETE FROM chunks WHERE id = '\(id)'")
                case "reuse rowid":
                    try run(writer, "DELETE FROM chunks WHERE rowid = (SELECT max(rowid) FROM chunks)")
                    try run(writer, "INSERT INTO chunks(id, content, superseded_by, status) VALUES ('note-\(next)', 'invented', 'x', 'superseded')")
                case "replace row": try run(writer, "INSERT OR REPLACE INTO chunks(id, content, status) VALUES ('\(id)', 'again', 'active')")
                case "drop vector": try run(writer, "DELETE FROM chunk_vectors_rowids WHERE id = '\(id)'")
                case "vector without note": try run(writer, "INSERT INTO chunk_vectors_rowids(id) VALUES ('gone-\(next)')")
                case "drop an index": try run(writer, "DROP INDEX IF EXISTS \(random.next() % 2 == 0 ? "idx_chunks_status" : "idx_chunks_decay_score")")
                case "build the indexes": for sql in indexes { try run(writer, sql) }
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
            let result = try counter.snapshot()
            XCTAssertFalse(result.hasTextCounts)
            XCTAssertEqual(try counter.snapshot(includeTextCounts: true), expected, "all five, state \(state): \(done)")
            XCTAssertEqual(result.eligibleChunkCount, expected.eligibleChunkCount, "state \(state): \(done)")
            XCTAssertEqual(result.vectorIndexedChunkCount, expected.vectorIndexedChunkCount, "state \(state): \(done)")
            differing.insert(expected.eligibleChunkCount * 1_000 + expected.vectorIndexedChunkCount)
        }
        close(writer)
        for kind in kinds + ["replace store"] { XCTAssertGreaterThan(done[kind] ?? 0, 0, "\(kind) never happened") }
        // Only the two counts this counter takes make a state different here, so fewer differ than with a text count.
        XCTAssertGreaterThan(differing.count, states / 4, "The states must differ from one another")
        print("coverage parity: \(states) states, \(differing.count) distinct, \(done.sorted { $0.key < $1.key })")
    }

    func testTextCountsFollowActualIndexRowsAcrossGapsDuplicatesAndMissingTables() throws {
        // Start before BrainBar installs any triggers. Each table can be missing or out of sync.
        var handle: OpaquePointer?
        XCTAssertEqual(sqlite3_open(path, &handle), SQLITE_OK)
        XCTAssertEqual(sqlite3_exec(handle, """
            CREATE TABLE chunks(id TEXT PRIMARY KEY, content TEXT, content_class TEXT,
                                archived_at TEXT, superseded_by TEXT, aggregated_into TEXT);
            """, nil, nil, nil), SQLITE_OK)
        sqlite3_close(handle)
        let writer = BrainDatabase(path: path, openConfiguration: .init(runMigrations: false))
        defer { close(writer) }
        let counter = counter()
        func check(_ label: String) throws {
            XCTAssertEqual(try counter.snapshot(includeTextCounts: true), try writer.dashboardSignalCoverageSnapshot(), label)
        }
        try check("empty")
        try run(writer, """
            INSERT INTO chunks(id, content, content_class) VALUES
                ('a','a',NULL), ('b','b','knowledge'), ('c','c','knowledge'), ('empty','','knowledge'),
                ('d','d','operational'), ('e','e','test'), ('f','f','benchmark'), ('g','g','cold');
            INSERT INTO chunks(id, content, archived_at, superseded_by, aggregated_into) VALUES
                ('h','h','today',NULL,NULL), ('i','i',NULL,'new',NULL), ('j','j',NULL,NULL,'new');
            CREATE TABLE chunk_vectors_rowids(id TEXT);
            INSERT INTO chunk_vectors_rowids SELECT id FROM chunks;
            INSERT INTO chunk_vectors_rowids VALUES ('a');
            """)
        try check("no text indexes")
        try run(writer, """
            CREATE VIRTUAL TABLE chunks_fts USING fts5(content, chunk_id UNINDEXED);
            INSERT INTO chunks_fts(rowid, chunk_id) VALUES (-15, 'a'), (0, 'missing'), (99999, 'c');
            INSERT INTO chunks_fts(chunk_id) SELECT id FROM chunks WHERE id NOT IN ('a', 'b');
            CREATE TABLE chunk_fts_rowids(chunk_id TEXT PRIMARY KEY, fts_rowid INTEGER, trigram_rowid INTEGER);
            INSERT INTO chunk_fts_rowids VALUES ('b', 99999, NULL);
            """)
        try check("stale pointers, unrelated rowids and no trigrams")
        try run(writer, """
            CREATE VIRTUAL TABLE chunks_fts_trigram USING fts5(content, chunk_id UNINDEXED, tokenize='trigram');
            INSERT INTO chunks_fts_trigram(rowid, chunk_id) VALUES (9223372036854775807, 'b');
            """)
        try check("missing different notes in each index")
        XCTAssertEqual(try counter.snapshot(includeTextCounts: true),
                       .init(eligibleChunkCount: 7, ftsEligibleChunkCount: 3, vectorIndexedChunkCount: 7,
                             ftsIndexedChunkCount: 2, trigramIndexedChunkCount: 1))
        try run(writer, "ALTER TABLE chunks RENAME COLUMN content_class TO old_class")
        try check("no content class")
    }

    func testTextCountReleasesEveryReadEvenAcrossDuplicateAndOrphanPages() throws {
        let writer = try newStore(notes: 4_001)
        defer { close(writer) }
        try run(writer, """
            INSERT INTO chunks_fts(chunk_id) SELECT 'note-1' FROM chunks;
            INSERT INTO chunks_fts_trigram(chunk_id) SELECT 'missing' FROM chunks;
            """)
        let expected = try writer.dashboardSignalCoverageSnapshot()
        var results: [Bool] = []
        let resets = Events([:], everyTime: {
            try self.run(writer, "UPDATE chunks SET project = '\(results.count)' WHERE id = 'note-1'")
            results.append(try self.resetWAL(writer))
        })
        XCTAssertEqual(try counter(betweenPieces: resets.next).snapshot(includeTextCounts: true), expected)
        XCTAssertNil(resets.error)
        // 3 pages each for notes and vectors, 5 each for keywords and trigrams.
        XCTAssertGreaterThanOrEqual(results.count, 15)
        XCTAssertFalse(results.contains(false))

        // Control: interrupt the old count inside its real SQLite scan, after it has a snapshot.
        let reader = BrainDatabase(path: path, openConfiguration: .init(readOnly: true))
        defer { close(reader) }
        var blocked: Bool?
        let probe = Events([1: {
            try self.run(writer, "UPDATE chunks SET project = 'control' WHERE id = 'note-1'")
            blocked = try !self.resetWAL(writer)
        }])
        try reader.withSQLiteHandleForTesting { handle in
            sqlite3_progress_handler(handle, 10_000, { context in
                Unmanaged<Events>.fromOpaque(context!).takeUnretainedValue().next()
                return 0
            }, Unmanaged.passUnretained(probe).toOpaque())
            defer { sqlite3_progress_handler(handle, 0, nil, nil) }
            XCTAssertEqual(try reader.dashboardSignalCoverageSnapshot(), expected)
        }
        XCTAssertNil(probe.error)
        XCTAssertEqual(blocked, true)
        XCTAssertTrue(try resetWAL(writer))
    }

    func testNewAndEditedNotesDuringTheKeywordWalkDoNotCreateABacklog() throws {
        let writer = try newStore(notes: 4_001)
        defer { close(writer) }
        // Three vector pages, then the first keyword page. The edit moves a still
        // unread keyword row beyond the original end of that index.
        let events = Events([4: {
            try CoverageStore.add(writer, 4_002...4_002)
            try self.run(writer, "UPDATE chunks SET content = 'edited' WHERE id = 'note-4000'")
        }])
        let result = try counter(betweenPieces: events.next).snapshot(includeTextCounts: true)
        XCTAssertNil(events.error)
        XCTAssertGreaterThan(events.count, 4)
        XCTAssertEqual(result.ftsEligibleChunkCount, 4_001)
        XCTAssertEqual(result.vectorIndexedChunkCount, 4_001)
        XCTAssertEqual(result.ftsIndexedChunkCount, result.ftsEligibleChunkCount)
        XCTAssertEqual(result.trigramIndexedChunkCount, result.ftsEligibleChunkCount)
    }

    func testWarmRoundVerifiesANoteThatMovedBehindTheArchiveCursor() throws {
        let writer = try newStore(notes: 4_001)
        defer { close(writer) }
        try run(writer, "UPDATE chunks SET decay_score = 1")
        var warm = false
        let events = Events([4: {
            try self.run(writer, "UPDATE chunks SET decay_score = 0.9 WHERE id = 'note-4000'")
        }])
        let gaps = Events([:], everyTime: {
            if warm { events.next() }
        })
        let reader = counter(betweenPieces: gaps.next)
        XCTAssertEqual(try reader.snapshot().eligibleChunkCount, 4_001)
        warm = true
        XCTAssertEqual(try reader.snapshot().eligibleChunkCount, 4_001)
        XCTAssertGreaterThan(events.count, 4)
        XCTAssertNil(events.error)
    }

    func testStatusTiesSeekByRowidWithoutSorting() throws {
        let writer = try newStore(notes: 1)
        defer { close(writer) }
        let index = ChunkIndex(column: "status", hint: " INDEXED BY idx_chunks_status")
        let sql = index.sql(after: index.tiePredicate(after: 2_000), limit: SignalCoverageCounter.pieceSize)
        var plan = [String]()
        try writer.forEachRow("EXPLAIN QUERY PLAN " + sql) {
            plan.append(String(cString: sqlite3_column_text($0, 3)))
        }
        let detail = plan.joined(separator: " ").lowercased()
        XCTAssertTrue(detail.contains("covering index idx_chunks_status"), detail)
        XCTAssertTrue(detail.contains("status=? and rowid>?"), detail)
        XCTAssertFalse(detail.contains("temp b-tree"), detail)
    }

    func testPauseTracksOnlyThePreviousPieceAndClampsBothEnds() throws {
        let writer = try newStore(notes: 1)
        defer { close(writer) }
        final class Timer: @unchecked Sendable {
            var ticks: UInt64 = 0
            var pauses: [UInt32] = []
            let durations: [UInt64] = [1_000_000, 32_000_000, 500_000_000, 7_000_000]
            var starting = true
            func now() -> UInt64 {
                defer { starting.toggle() }
                if !starting, pauses.count < durations.count { ticks += durations[pauses.count] }
                return ticks
            }
            func pause(_ us: UInt32) {
                pauses.append(us)
                ticks += UInt64(us) * 1_000
            }
        }
        let timer = Timer()
        let reader = SignalCoverageCounter(path: path, openConfiguration: .init(readOnly: true),
                                           uptime: timer.now, betweenPieces: timer.pause)
        _ = try reader.snapshot(includeTextCounts: true)
        XCTAssertEqual(timer.pauses, [5_000, 32_000, 250_000, 7_000])
    }

    func testRetiringNotesBetweenIndexAndEligibilityReadsCannotOvercount() throws {
        let writer = try newStore(notes: 2_001)
        defer { close(writer) }
        // Two pages in each of the three indexes. All those hits still exist when
        // the eligibility scan starts, but only one note is still searchable.
        let events = Events([6: {
            try self.run(writer, "UPDATE chunks SET archived_at = 'today' WHERE id != 'note-1'")
        }])
        let result = try counter(betweenPieces: events.next).snapshot(includeTextCounts: true)
        XCTAssertNil(events.error)
        XCTAssertEqual(result, .init(eligibleChunkCount: 1, vectorIndexedChunkCount: 1,
                                     ftsIndexedChunkCount: 1, trigramIndexedChunkCount: 1))
    }

    func testTextCountDiscardsCancelledAndReplacedRounds() async throws {
        close(try newStore(notes: 4_001))
        let events = Events([4: { withUnsafeCurrentTask { $0?.cancel() } }])
        let interrupted = counter(betweenPieces: events.next)
        let result = await Task { Result { try interrupted.snapshot(includeTextCounts: true) } }.value
        XCTAssertThrowsError(try result.get()) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(events.count, 4)

        let replace = Events([4: { self.close(try self.newStore(notes: 17, replacing: true)) }])
        let fresh = try counter(betweenPieces: replace.next).snapshot(includeTextCounts: true)
        XCTAssertNil(replace.error)
        XCTAssertEqual(fresh, .init(eligibleChunkCount: 17, vectorIndexedChunkCount: 17,
                                    ftsIndexedChunkCount: 17, trigramIndexedChunkCount: 17))
    }

    /// Neither of these shows in an index: a supersede without a status, and a merge without one whose archiving was
    /// undone before the next round. Writers must set `status` (tests/test_supersede_sets_status.py keeps them to it);
    /// for a store where one did not, the daily full count finds it.
    func testEditsNoIndexShowsAreFoundByTheDailyFullCount() throws {
        let clock = Clock()
        let writer = try newStore(notes: 20)
        defer { close(writer) }
        let counter = counter(now: { clock.now })
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 20)
        try run(writer, "UPDATE chunks SET superseded_by = 'by hand' WHERE id = 'note-7'")
        try run(writer, "UPDATE chunks SET aggregated_into = 'by hand', archived_at = '2026-12-25' WHERE id = 'note-8'")
        try run(writer, "UPDATE chunks SET archived_at = NULL WHERE id = 'note-8'")
        clock.now += 3_600
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 20)
        clock.now += SignalCoverageCounter.fullCountInterval
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 18)
    }

    // MARK: The indexes and columns change

    func testAnArchivedNoteIsNotCountedFromMemoryWhenTheArchiveIndexIsBuilt() throws {
        let writer = try newStore(notes: 20, indexes: [CoverageStore.indexes[0]])
        defer { close(writer) }
        let counter = counter()
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 20)
        for sql in CoverageStore.indexes { try run(writer, sql) }
        try run(writer, "UPDATE chunks SET archived_at = '2026-12-25' WHERE id = 'note-5'")
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 19)
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 19)
    }

    func testAnIndexThatCannotAnswerIsNotChosen() throws {
        let decoy = "CREATE INDEX aaa ON chunks(project) WHERE (status)"
        for (indexes, isFullCount) in [([decoy] + CoverageStore.indexes, false), ([decoy, CoverageStore.indexes[1]], true),
            ([CoverageStore.indexes[0], "CREATE INDEX \"b \"\"b\" ON chunks( decay_score ) WHERE ( archived_at  IS NULL )"], false)] {
            let writer = try newStore(notes: 5_000, indexes: indexes, replacing: FileManager.default.fileExists(atPath: path))
            defer { close(writer) }
            let events = Events([:]), counter = counter(betweenPieces: events.next)
            XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 5_000)
            let first = events.count
            XCTAssertGreaterThan(first, 0)
            try run(writer, "UPDATE chunks SET superseded_by = 'x', status = 'superseded' WHERE id = 'note-5'")
            XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 4_999)
            // Warm rounds still yield between index pages. Only a full round repeats
            // all the note pages and the second index pass.
            let second = events.count - first
            if isFullCount {
                XCTAssertEqual(second, first, "\(indexes)")
            } else {
                XCTAssertGreaterThan(second, 0)
                XCTAssertLessThan(second, first, "\(indexes)")
            }
        }
    }

    // MARK: Order of events, forced between two pieces

    func testNotesThatChangeDuringACountAreCountedAsTheyAreAtItsEnd() throws {
        let writer = try newStore(notes: 9_000)
        defer { close(writer) }
        // The three index scans each take five pages before the first note page.
        let events = Events([17: {
            try CoverageStore.add(writer, 10_000...10_009, vectors: false)
            // One note already read, one not yet read.
            try self.run(writer, "UPDATE chunks SET archived_at = '2026-12-25' WHERE rowid IN (10, 8990)")
            try self.run(writer, "UPDATE chunks SET superseded_by = 'x', status = 'superseded' WHERE rowid IN (20, 8980)")
            try self.run(writer, "DELETE FROM chunk_vectors_rowids WHERE id = 'note-5'")
        }])
        let result = try counter(betweenPieces: events.next).snapshot()
        XCTAssertGreaterThan(events.count, 17, "The count must have been under way")
        XCTAssertNil(events.error)
        let expected = try writer.dashboardSignalCoverageSnapshot()
        XCTAssertEqual(result.eligibleChunkCount, expected.eligibleChunkCount)
        XCTAssertEqual(result.vectorIndexedChunkCount, expected.vectorIndexedChunkCount)
    }

    func testAStoreReplacedDuringACountIsCountedFromItsStart() throws {
        close(try newStore(notes: 9_000))
        let events = Events([2: { self.close(try self.newStore(notes: 5_000, replacing: true)) }])
        let counter = counter(betweenPieces: events.next)
        let result = try counter.snapshot()
        XCTAssertNil(events.error)
        XCTAssertEqual(result, .init(eligibleChunkCount: 5_000, vectorIndexedChunkCount: 5_000))
    }

    /// No file before the open, so the open makes one. Another store takes its place while that one is counted.
    func testAStoreThatAppearsDuringTheOpenIsCheckedLikeAnyOther() throws {
        let events = Events([1: { self.close(try self.newStore(notes: 50, replacing: true)) }])
        let counter = SignalCoverageCounter(
            path: path, openConfiguration: .init(), now: { events.next(); return Date() }, betweenPieces: { _ in })
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 50)
        XCTAssertNil(events.error)
    }

    func testAStoreReplacedAgainAndAgainGivesNoNumber() throws {
        close(try newStore(notes: 5_000))
        let replace: () throws -> Void = { self.close(try self.newStore(notes: 5_000, replacing: true)) }
        let events = Events([1: replace, 2: replace])
        let counter = counter(betweenPieces: events.next)
        XCTAssertThrowsError(try counter.snapshot()) {
            XCTAssertEqual($0 as? SignalCoverageCounter.Failure, .storeReplaced)
        }
        XCTAssertNil(events.error)
        XCTAssertEqual(try counter.snapshot().eligibleChunkCount, 5_000, "The next round counts it")
    }

    func testACancelledCountLeavesNothingHalfCounted() async throws {
        let writer = try newStore(notes: 9_000)
        defer { close(writer) }
        let events = Events([2: { withUnsafeCurrentTask { $0?.cancel() } }])
        let counter = counter(betweenPieces: events.next)
        let cancelled = await Task { Result { try counter.snapshot() } }.value
        XCTAssertThrowsError(try cancelled.get()) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(try counter.snapshot(), .init(eligibleChunkCount: 9_000, vectorIndexedChunkCount: 9_000))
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
        _ = try counter(betweenPieces: resets.next).snapshot()
        XCTAssertNil(resets.error)
        XCTAssertGreaterThan(results.count, 3)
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
        SignalCoverageCounter(path: path, openConfiguration: .init(readOnly: true), now: now,
                              betweenPieces: { _ in betweenPieces() })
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
