import Foundation
import SQLite3

/// Keeps the searchable share current without reading every note each time.
///
/// Whether a note counts (it has text, and is not superseded, merged or archived) can only be read from the
/// note itself, and reading all of them is most of the store. So that answer is kept in memory, one word per
/// note, next to a signature of what the store's own indexes say about the note: its id, its status, and
/// whether it is archived. A round reads those indexes, never the notes, and rereads only the notes whose
/// signature changed. Writers must set the status of a note they supersede or merge
/// (`tests/test_supersede_sets_status.py`). An edit that leaves the signature as it was (text emptied in place,
/// `superseded_by` set by hand) is found by the full count, which runs on the first round, once every
/// `fullCountInterval`, and whenever the indexes or columns it relies on are no longer the same.
///
/// The two text-index counts are not taken here: `BrainDatabase.dashboardSignalCoverageSnapshot()` counts them.
///
/// Nothing here writes, and no read transaction covers more than `pieceSize` notes plus one pass over the
/// indexes, so the write-ahead file can be reset while a full count runs.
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
    private let betweenPieces: @Sendable () -> Void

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
        betweenPieces: @escaping @Sendable () -> Void = { usleep(5_000) }
    ) {
        self.path = path
        self.openConfiguration = openConfiguration
        self.now = now
        self.betweenPieces = betweenPieces
    }

    /// The searchable notes, and those of them with a vector, as of one moment.
    func snapshot() throws -> BrainDatabase.SignalCoverageSnapshot {
        lock.lock()
        defer { lock.unlock() }
        do {
            return try countOpenedStore()
        } catch Failure.storeReplaced {
            // One fresh start on the new store. Nothing counted in the old one is kept.
            return try countOpenedStore()
        }
    }

    private func countOpenedStore() throws -> BrainDatabase.SignalCoverageSnapshot {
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
            let result = try count(database, requireSameStore: requireSameStore)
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

    private func count(
        _ database: BrainDatabase, requireSameStore: () throws -> Void
    ) throws -> BrainDatabase.SignalCoverageSnapshot {
        for pass in 0..<Self.maximumPasses {
            // The layout is read in the same transaction as the indexes it names: another process may migrate the store.
            let (layout, unread, result) = try database.withReadTransaction {
                () -> (Layout, [Int64], BrainDatabase.SignalCoverageSnapshot?) in
                let layout = try Layout(database)
                if layout != self.layout || (pass == 0 && isFullCountDue(layout)) {
                    self.layout = layout
                    notes = NoteWords()
                    fullCountStartedAt = now()
                }
                let unread = try readIndexes(database, layout)
                guard unread.count <= Self.pieceSize else { return (layout, unread, nil) }
                // Few enough to read inside this transaction, so both numbers describe the same moment.
                try readNotes(unread[...], database, layout)
                return (layout, unread, totals())
            }
            if let result { return result }
            for start in stride(from: 0, to: unread.count, by: Self.pieceSize) {
                let piece = unread[start..<min(start + Self.pieceSize, unread.count)]
                try database.withReadTransaction { try readNotes(piece, database, layout) }
                betweenPieces()
                try Task.checkCancellation()
                try requireSameStore()
            }
        }
        throw Failure.storeKeepsChanging
    }

    private func isFullCountDue(_ layout: Layout) -> Bool {
        guard layout.showsLifecycleChanges, let fullCountStartedAt else { return true }
        // A clock set back makes the age negative; count again rather than trust it.
        return !(0..<Self.fullCountInterval).contains(now().timeIntervalSince(fullCountStartedAt))
    }

    /// Reads the indexes, carries over what is known of every unchanged note, and returns the notes to read.
    private func readIndexes(_ database: BrainDatabase, _ layout: Layout) throws -> [Int64] {
        var current = NoteWords()
        try database.forEachRow(layout.idsSQL) { row in
            var word = NoteWords.present | NoteWords.signature(sqlite3_column_text(row, 0), sqlite3_column_bytes(row, 0))
            if sqlite3_column_int(row, 2) != 0 { word |= NoteWords.hasVector }
            current[sqlite3_column_int64(row, 1)] = word
        }
        if let sql = layout.unarchivedSQL {
            try database.forEachRow(sql) { row in current[sqlite3_column_int64(row, 0)] |= NoteWords.unarchived }
        }
        if let sql = layout.statusSQL {
            try database.forEachRow(sql) { row in
                current[sqlite3_column_int64(row, 0)] ^=
                    NoteWords.signature(sqlite3_column_text(row, 1), sqlite3_column_bytes(row, 1))
            }
        }
        var unread: [Int64] = []
        current.updateEach { rowid, word in
            guard word & NoteWords.present != 0 else { return }
            // Archived: it does not count, whatever was known of it, and its text need not be read to know that.
            if layout.unarchivedSQL != nil, word & NoteWords.unarchived == 0 { return }
            let known = notes[rowid]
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
                if layout.statusSQL != nil {
                    word ^= NoteWords.signature(sqlite3_column_text(statement, 1), sqlite3_column_bytes(statement, 1))
                }
                if layout.unarchivedSQL != nil, sqlite3_column_int(statement, 2) != 0 { word |= NoteWords.unarchived }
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

/// The statements for the store as it is now. When one of them changes, nothing known is used again.
private struct Layout: Equatable {
    /// id, rowid, has a vector: from the id indexes of the two tables.
    let idsSQL: String
    /// rowid of every note that is not archived, from an index that holds only those.
    let unarchivedSQL: String?
    /// rowid, status: from the status index.
    let statusSQL: String?
    /// One note by rowid: id, status, not archived, counts.
    let noteSQL: String
    /// False when an index is missing that would show a note being superseded or archived: then every round reads all notes.
    let showsLifecycleChanges: Bool

    init(_ database: BrainDatabase) throws {
        let columns = try database.columnNames(of: "chunks")
        let vectors = "chunk_vectors_rowids"
        let hasVectors = try database.tableExists(vectors) && database.columnNames(of: vectors).contains("id")
        idsSQL = "SELECT c.id, c.rowid, "
            + (hasVectors ? "EXISTS (SELECT 1 FROM \(vectors) AS v WHERE v.id = c.id)" : "0") + " FROM chunks AS c"

        var indexes: [(name: String, isPartial: Bool, columns: String)] = []
        try database.forEachRow("""
            SELECT name, partial, (SELECT group_concat(name) FROM pragma_index_info(list.name))
            FROM pragma_index_list('chunks') AS list ORDER BY name
            """) { row in
            guard let name = sqlite3_column_text(row, 0) else { return }
            indexes.append((
                String(cString: name).replacingOccurrences(of: "\"", with: "\"\""), sqlite3_column_int(row, 1) != 0,
                sqlite3_column_text(row, 2).map { String(cString: $0) } ?? ""))
        }
        // SQLite refuses to prepare a statement that an index cannot answer in full. No index left means full counts.
        func answered(_ sql: String) -> String? { (try? database.withStatement(sql) { _ in }).map { sql } }
        var unarchived: String?, status: String?
        for index in indexes {
            if index.isPartial {
                unarchived = unarchived
                    ?? answered("SELECT rowid FROM chunks INDEXED BY \"\(index.name)\" WHERE archived_at IS NULL")
            } else if index.columns == "status" {
                status = status ?? answered("SELECT rowid, status FROM chunks INDEXED BY \"\(index.name)\"")
            }
        }
        unarchivedSQL = unarchived
        statusSQL = status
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
