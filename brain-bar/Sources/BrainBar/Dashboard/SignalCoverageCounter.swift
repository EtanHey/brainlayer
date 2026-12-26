import Foundation
import SQLite3

/// Keeps the searchable share current without reading every note each time.
///
/// Whether a note counts (it has text, and is not superseded, merged or archived) can only be read from the
/// note itself, and reading all of them is most of the store. So that answer is kept in memory, one word per
/// note, next to a signature of what the store's own indexes say about the note: its id, its status, and
/// whether it is archived. A vector-only round reads those indexes and rereads only the notes whose
/// signature changed. Writers must set the status of a note they supersede or merge
/// (`tests/test_supersede_sets_status.py`). An edit that leaves the signature as it was (text emptied in place,
/// `superseded_by` set by hand) is found by the full count, which runs on the first round, once every
/// `fullCountInterval`, and whenever the indexes or columns it relies on are no longer the same.
///
/// A text request takes a fresh count of all five numbers. Each piece has its own read transaction.
/// With writers active these are observations over a round, not one instant. An edit behind a cursor
/// can wait for the next round. Each numerator counts only members of its own denominator.
final class SignalCoverageCounter: @unchecked Sendable {
    static let pieceSize = 2_000
    static let fullCountInterval: TimeInterval = 24 * 3_600
    private static let maximumPasses = 8

    enum Failure: Error, Equatable, CustomStringConvertible {
        case storeReplaced
        case storeKeepsChanging

        var description: String {
            switch self {
            case .storeReplaced: "the database was replaced during the count"
            case .storeKeepsChanging: "notes changed faster than they could be counted"
            }
        }
    }

    private let path: String
    private let openConfiguration: BrainDatabase.OpenConfiguration
    private let now: @Sendable () -> Date
    /// Runs between two pieces, with no transaction open: lets writers in, and lets tests force an order of events.
    private let betweenPieces: @Sendable (UInt32) -> Void
    private let uptime: @Sendable () -> UInt64

    private let lock = NSLock()
    private var identity: BrainDatabase.FileIdentity?
    /// What `notes` was read with. A signature made with other indexes does not mean the same.
    private var layout: Layout?
    private var fullCountStartedAt: Date?
    private var notes = NoteWords()

    init(
        path: String,
        openConfiguration: BrainDatabase.OpenConfiguration,
        now: @escaping @Sendable () -> Date = { Date() },
        uptime: @escaping @Sendable () -> UInt64 = { DispatchTime.now().uptimeNanoseconds },
        betweenPieces: @escaping @Sendable (UInt32) -> Void = { usleep($0) }
    ) {
        self.path = path
        self.openConfiguration = openConfiguration
        self.now = now
        self.uptime = uptime
        self.betweenPieces = betweenPieces
    }

    func snapshot(includeTextCounts: Bool = false) throws -> BrainDatabase.SignalCoverageSnapshot {
        try measurement(includeTextCounts: includeTextCounts).counts
    }

    struct Measurement: Sendable {
        let counts: BrainDatabase.SignalCoverageSnapshot
        let store: BrainDatabase.FileIdentity?
    }

    func measurement(includeTextCounts: Bool) throws -> Measurement {
        lock.lock()
        defer { lock.unlock() }
        let counts: BrainDatabase.SignalCoverageSnapshot
        do {
            counts = try countOpenedStore(includeTextCounts: includeTextCounts)
        } catch Failure.storeReplaced {
            // One fresh start on the new store. Nothing counted in the old one is kept.
            counts = try countOpenedStore(includeTextCounts: includeTextCounts)
        }
        return Measurement(counts: counts, store: identity)
    }

    private func countOpenedStore(includeTextCounts: Bool) throws -> BrainDatabase.SignalCoverageSnapshot {
        try Task.checkCancellation()
        let before = BrainDatabase.FileIdentity(path: path)
        let database = BrainDatabase(path: path, openConfiguration: openConfiguration)
        defer { database.close() }
        database.reopenIfNeeded()
        // No file before the open: this open made it, or another process did just then. It is checked from here on.
        let expected = before ?? database.openedFileIdentity
        if expected == nil || identity != expected {
            forget()
            identity = expected
        }
        // The path must name one file from the open until after the count: then that file was counted.
        let requireSameStore = { [path] in
            guard BrainDatabase.FileIdentity(path: path) == expected else { throw Failure.storeReplaced }
        }
        do {
            var started = uptime()
            let scan = CoverageScan(database: database) { [betweenPieces, uptime] in
                let microseconds = (uptime() - started) / 1_000
                betweenPieces(UInt32(min(250_000, max(5_000, microseconds))))
                try Task.checkCancellation()
                try requireSameStore()
                started = uptime()
            }
            let result = try includeTextCounts ? scan.allCounts() : count(scan)
            try Task.checkCancellation()
            try requireSameStore()
            return result
        } catch {
            try requireSameStore()
            throw error
        }
    }

    private func forget() {
        identity = nil
        layout = nil
        fullCountStartedAt = nil
        notes = NoteWords()
    }

    private func count(_ scan: CoverageScan) throws -> BrainDatabase.SignalCoverageSnapshot {
        for pass in 0..<Self.maximumPasses {
            let layout = try scan.database.withReadTransaction { try Layout(scan.database) }
            if layout != self.layout || (pass == 0 && isFullCountDue(layout)) {
                self.layout = layout
                notes = NoteWords()
                fullCountStartedAt = now()
            }
            let unread = try readIndexes(scan, layout)
            for start in stride(from: 0, to: unread.count, by: Self.pieceSize) {
                let piece = unread[start..<min(start + Self.pieceSize, unread.count)]
                try scan.database.withReadTransaction { try readNotes(piece, scan.database, layout) }
                try scan.pause()
            }
            if unread.count <= Self.pieceSize { return totals() }
        }
        throw Failure.storeKeepsChanging
    }

    private func isFullCountDue(_ layout: Layout) -> Bool {
        guard layout.showsLifecycleChanges, let fullCountStartedAt else { return true }
        // A clock set back makes the age negative; count again rather than trust it.
        return !(0..<Self.fullCountInterval).contains(now().timeIntervalSince(fullCountStartedAt))
    }

    /// Reads the indexes, carries over what is known of every unchanged note, and returns the notes to read.
    private func readIndexes(_ scan: CoverageScan, _ layout: Layout) throws -> [Int64] {
        var current = NoteWords()
        try scan.index(layout.ids) { row in
            var word = NoteWords.present | NoteWords.signature(sqlite3_column_text(row, 0), sqlite3_column_bytes(row, 0))
            if sqlite3_column_int(row, 2) != 0 { word |= NoteWords.hasVector }
            current[sqlite3_column_int64(row, 1)] = word
        }
        if layout.ids.vectorLookup == nil {
            try scan.members("chunk_vectors_rowids", id: "id") { current[$0] |= NoteWords.hasVector }
        }
        if let index = layout.unarchived {
            try scan.index(index) { row in current[sqlite3_column_int64(row, 1)] |= NoteWords.unarchived }
        }
        if let index = layout.status {
            try scan.index(index) { row in
                current[sqlite3_column_int64(row, 1)] ^=
                    NoteWords.signature(sqlite3_column_text(row, 0), sqlite3_column_bytes(row, 0))
            }
        }
        var unread: [Int64] = []
        current.updateEach { rowid, word in
            guard word & NoteWords.present != 0 else { return }
            let known = notes[rowid]
            // A falling decay score can move a live note behind the archive cursor.
            // Verify a disappearance against the note before dropping its eligibility.
            if layout.unarchived != nil, word & NoteWords.unarchived == 0, known & NoteWords.unarchived == 0 { return }
            if known & NoteWords.comparable == word & NoteWords.comparable {
                word |= known & NoteWords.eligible
            } else {
                // Kept without a signature until it is read, so an interrupted count asks for it again.
                word &= NoteWords.hasVector
                unread.append(rowid)
            }
        }
        notes = current
        return unread.sorted()
    }

    private func readNotes(_ rowids: ArraySlice<Int64>, _ database: BrainDatabase, _ layout: Layout) throws {
        try database.withStatement(layout.noteSQL) { statement in
            for rowid in rowids {
                sqlite3_reset(statement)
                sqlite3_bind_int64(statement, 1, rowid)
                let code = sqlite3_step(statement)
                guard code != SQLITE_DONE else { notes[rowid] = 0; continue }  // deleted since
                guard code == SQLITE_ROW else { throw BrainDatabase.DBError.step(code) }
                var word = notes[rowid] & NoteWords.hasVector | NoteWords.present
                    | NoteWords.signature(sqlite3_column_text(statement, 0), sqlite3_column_bytes(statement, 0))
                if layout.status != nil {
                    word ^= NoteWords.signature(sqlite3_column_text(statement, 1), sqlite3_column_bytes(statement, 1))
                }
                if layout.unarchived != nil, sqlite3_column_int(statement, 2) != 0 { word |= NoteWords.unarchived }
                if sqlite3_column_int(statement, 3) != 0 { word |= NoteWords.eligible }
                notes[rowid] = word
            }
        }
    }

    private func totals() -> BrainDatabase.SignalCoverageSnapshot {
        var eligible = 0, withVector = 0
        notes.forEach { _, word in
            guard word & NoteWords.eligible != 0 else { return }
            eligible += 1
            if word & NoteWords.hasVector != 0 { withVector += 1 }
        }
        return .init(eligibleChunkCount: eligible, vectorIndexedChunkCount: withVector)
    }
}

private struct CoverageScan {
    let database: BrainDatabase
    let pause: () throws -> Void
    private var limit: Int { SignalCoverageCounter.pieceSize }

    /// FTS rowids are allocated independently on insert. Neither chunk_id is unique. The pointer
    /// table can be stale, and docsize knows only the FTS rowid. Resolve the actual rows through
    /// chunks.id (its primary key) and set one bit per note per index, even across page boundaries.
    func allCounts() throws -> BrainDatabase.SignalCoverageSnapshot {
        // Fix the population before walking any index. An edit can move an existing
        // note's FTS entry to the live tail while we are paging.
        var end: Int64?
        try database.forEachRow("SELECT rowid FROM chunks ORDER BY rowid DESC LIMIT 1") { end = sqlite3_column_int64($0, 0) }
        guard let end else {
            return .init(eligibleChunkCount: 0, vectorIndexedChunkCount: 0, ftsIndexedChunkCount: 0, trigramIndexedChunkCount: 0)
        }
        let searchable = try database.searchableChunkWhereClause(alias: "c", includeHiddenSources: true)
        let knowledge = try database.knowledgeClassPredicate()
        var matches = NoteWords()
        let keyword: UInt64 = 2, trigram: UInt64 = 4
        try members("chunk_vectors_rowids", id: "id") { matches[$0] |= NoteWords.hasVector }
        try members("chunks_fts", id: "chunk_id") { matches[$0] |= keyword }
        try members("chunks_fts_trigram", id: "chunk_id") { matches[$0] |= trigram }

        var eligible = 0, textEligible = 0, vectors = 0, keywords = 0, trigrams = 0
        try rows("chunks", through: end, selecting: "(\(searchable)), (\(knowledge))") { row in
            guard sqlite3_column_int(row, 1) != 0 else { return }
            eligible += 1
            let word = matches[sqlite3_column_int64(row, 0)]
            if word & NoteWords.hasVector != 0 { vectors += 1 }
            guard sqlite3_column_int(row, 2) != 0 else { return }
            textEligible += 1
            if word & keyword != 0 { keywords += 1 }
            if word & trigram != 0 { trigrams += 1 }
        }
        return .init(eligibleChunkCount: eligible, ftsEligibleChunkCount: textEligible,
                     vectorIndexedChunkCount: vectors, ftsIndexedChunkCount: keywords, trigramIndexedChunkCount: trigrams)
    }

    func members(_ table: String, id: String, visit: (Int64) -> Void) throws {
        guard try database.tableExists(table), try database.columnNames(of: table).contains(id) else { return }
        // A scalar lookup leaves orphans in the input to LIMIT. An inner join could scan the
        // entire table looking for a single surviving note.
        try rows(table, selecting: "(SELECT n.rowid FROM chunks AS n WHERE n.id = c.\(id))") { row in
            if sqlite3_column_type(row, 1) != SQLITE_NULL { visit(sqlite3_column_int64(row, 1)) }
        }
    }

    /// Index walks end on a short page. Only the note walk has a fixed upper bound, so a walk
    /// that new rows keep ahead of gives up after 20 million rows.
    /// Each statement is finalized (ending its implicit read) before pausing.
    private func rows(_ table: String, through end: Int64 = .max, selecting columns: String,
                      visit: (OpaquePointer) -> Void) throws {
        var next = Int64.min
        for _ in 0..<10_000 {
            var last: Int64?
            var count = 0
            try database.forEachRow("""
                SELECT c.rowid, \(columns) FROM \(table) AS c
                WHERE c.rowid BETWEEN \(next) AND \(end) ORDER BY c.rowid LIMIT \(limit)
                """) { row in
                last = sqlite3_column_int64(row, 0)
                count += 1
                visit(row)
            }
            try pause()
            guard count == limit, let last, last < end else { return }
            next = last + 1
        }
        throw SignalCoverageCounter.Failure.storeKeepsChanging
    }

    /// The vector-only rounds must stay on the small covering indexes. Finish ties by
    /// rowid, then seek to greater keys. A single status (or NULL) can span millions of rows.
    func index(_ index: ChunkIndex, visit: (OpaquePointer) -> Void) throws {
        var key: OpaquePointer?
        defer { sqlite3_value_free(key) }
        var rowid: Int64 = 0
        while true {
            var remaining = limit
            var nextKey: OpaquePointer?
            func read(_ predicate: String, bindKey: Bool) throws {
                try database.withStatement(index.sql(after: predicate, limit: remaining)) { statement in
                    if bindKey {
                        let code = sqlite3_bind_value(statement, 1, key)
                        guard code == SQLITE_OK else { throw BrainDatabase.DBError.step(code) }
                    }
                    while true {
                        let code = sqlite3_step(statement)
                        if code == SQLITE_DONE { return }
                        guard code == SQLITE_ROW else { throw BrainDatabase.DBError.step(code) }
                        visit(statement)
                        remaining -= 1
                        if remaining == 0 {
                            rowid = sqlite3_column_int64(statement, 1)
                            nextKey = sqlite3_value_dup(sqlite3_column_value(statement, 0))
                            guard nextKey != nil else { throw BrainDatabase.DBError.step(SQLITE_NOMEM) }
                            return
                        }
                    }
                }
            }
            if let key {
                try read(index.tiePredicate(after: rowid), bindKey: true)
                if remaining > 0 {
                    let isNull = sqlite3_value_type(key) == SQLITE_NULL
                    try read(index.column + (isNull ? " IS NOT NULL" : " > ?"), bindKey: !isNull)
                }
            } else {
                try read("1", bindKey: false)
            }
            sqlite3_value_free(key)
            key = nextKey
            try pause()
            if key == nil { return }
        }
    }
}

struct ChunkIndex: Equatable {
    let column: String
    var hint = ""
    var filter = "1"
    var vectorLookup: String?

    func tiePredicate(after rowid: Int64) -> String {
        "\(column) IS ? AND rowid > \(rowid)"
    }

    func sql(after predicate: String, limit: Int) -> String {
        "SELECT \(column), rowid, \(vectorLookup ?? "0") FROM chunks\(hint) "
            + "WHERE \(filter) AND \(predicate) ORDER BY \(column), rowid LIMIT \(limit)"
    }
}

/// The statements for the store as it is now. When one of them changes, nothing known is used again.
private struct Layout: Equatable {
    let ids: ChunkIndex
    let unarchived: ChunkIndex?
    let status: ChunkIndex?
    /// One note by rowid: id, status, not archived, counts.
    let noteSQL: String
    /// False when an index is missing that would show a note being superseded or archived: then every round reads all notes.
    let showsLifecycleChanges: Bool

    init(_ database: BrainDatabase) throws {
        let columns = try database.columnNames(of: "chunks")
        // Keep the warm path walking both id indexes in the same order. Without a usable
        // vector index, page through the vector rows separately instead of scanning per note.
        var lookup: String?
        try database.forEachRow("""
            SELECT list.name FROM pragma_index_list('chunk_vectors_rowids') AS list
            JOIN pragma_index_xinfo(list.name) AS x
            WHERE list.partial = 0 AND x.seqno = 0 AND x.name = 'id' AND x.coll = 'BINARY' LIMIT 1
            """) { row in
            let name = String(cString: sqlite3_column_text(row, 0)).replacingOccurrences(of: "\"", with: "\"\"")
            lookup = "EXISTS (SELECT 1 FROM chunk_vectors_rowids AS v INDEXED BY \"\(name)\" WHERE v.id = chunks.id)"
        }
        ids = ChunkIndex(column: "id", vectorLookup: lookup)
        var indexes: [(name: String, isPartial: Bool, columns: String)] = []
        try database.forEachRow("""
            SELECT list.name, list.partial, x.name
            FROM pragma_index_list('chunks') AS list JOIN pragma_index_xinfo(list.name) AS x
            WHERE x.seqno = 0 AND x.desc = 0 AND x.coll = 'BINARY'
              AND (SELECT count(*) FROM pragma_index_info(list.name)) = 1
            ORDER BY list.name
            """) { row in
            guard let name = sqlite3_column_text(row, 0) else { return }
            indexes.append((
                String(cString: name).replacingOccurrences(of: "\"", with: "\"\""), sqlite3_column_int(row, 1) != 0,
                sqlite3_column_text(row, 2).map { String(cString: $0) } ?? ""))
        }
        // Only use an archive index if SQLite agrees that it covers every unarchived note.
        var archiveIndex: ChunkIndex?, statusIndex: ChunkIndex?
        for index in indexes {
            let hint = " INDEXED BY \"\(index.name)\""
            if index.isPartial, archiveIndex == nil, ["decay_score", "last_retrieved"].contains(index.columns) {
                let candidate = ChunkIndex(column: index.columns, hint: hint, filter: "archived_at IS NULL")
                if (try? database.withStatement(candidate.sql(after: "1", limit: 1)) { _ in }) != nil {
                    archiveIndex = candidate
                }
            } else if !index.isPartial, index.columns == "status" {
                statusIndex = ChunkIndex(column: "status", hint: hint)
            }
        }
        unarchived = archiveIndex
        status = statusIndex
        let counts = try database.searchableChunkWhereClause(alias: "c", includeHiddenSources: true)
        noteSQL = "SELECT c.id, \(columns.contains("status") ? "c.status" : "NULL"), "
            + "\(columns.contains("archived_at") ? "c.archived_at IS NULL" : "1"), "
            + "(\(counts)) FROM chunks AS c WHERE c.rowid = ?"
        showsLifecycleChanges = (unarchived != nil || !columns.contains("archived_at"))
            && (status != nil || columns.isDisjoint(with: ["superseded_by", "aggregated_into"]))
    }
}

/// One word per note, by rowid, in blocks so that gaps in the rowids cost nothing.
private struct NoteWords {
    static let hasVector: UInt64 = 1
    static let eligible: UInt64 = 2
    static let unarchived: UInt64 = 4
    static let present: UInt64 = 8
    /// What must be equal for a note to count as unchanged.
    static let comparable: UInt64 = ~(hasVector | eligible)

    private static let blockBits: Int64 = 12
    private var blocks: [Int64: [UInt64]] = [:]

    subscript(rowid: Int64) -> UInt64 {
        get { blocks[rowid >> Self.blockBits]?[Int(rowid & ((1 << Self.blockBits) - 1))] ?? 0 }
        _modify {
            yield &blocks[rowid >> Self.blockBits, default: Array(repeating: 0, count: 1 << Self.blockBits)][
                Int(rowid & ((1 << Self.blockBits) - 1))]
        }
    }

    func forEach(_ body: (Int64, UInt64) -> Void) {
        for (block, words) in blocks {
            for (offset, word) in words.enumerated() where word != 0 { body(block << Self.blockBits | Int64(offset), word) }
        }
    }

    mutating func updateEach(_ body: (Int64, inout UInt64) -> Void) {
        for block in Array(blocks.keys) {
            blocks[block]!.withUnsafeMutableBufferPointer { words in
                for offset in words.indices { body(block << Self.blockBits | Int64(offset), &words[offset]) }
            }
        }
    }

    /// FNV-1a with a final mix, the four flag bits cleared. NULL has its own value.
    static func signature(_ text: UnsafePointer<UInt8>?, _ length: Int32) -> UInt64 {
        var hash: UInt64 = text == nil ? 0x9e37_79b9_7f4a_7c15 : 0xcbf2_9ce4_8422_2325
        if let text {
            for index in 0..<Int(length) { hash = (hash ^ UInt64(text[index])) &* 0x0000_0100_0000_01b3 }
        }
        hash ^= hash >> 33
        hash = hash &* 0xff51_afd7_ed55_8ccd
        hash ^= hash >> 33
        return hash & ~15
    }
}
