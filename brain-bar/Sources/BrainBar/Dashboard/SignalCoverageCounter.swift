import Foundation
import SQLite3

/// Keeps the dashboard's coverage counts current without reading every note each time.
///
/// Whether a note counts (it has text, and is not superseded, merged or archived) can only be read from the
/// note itself, and reading all of them is most of the store. So that answer is kept in memory, one word per
/// note, next to a signature of what the store's own indexes say about the note: its id, its status, and
/// whether it is archived. A round reads those indexes, never the notes, and rereads only the notes whose
/// signature changed. Every writer that supersedes, merges or archives a note changes its status or its
/// `archived_at` with it. An edit that changes neither (text emptied in place, `superseded_by` set by hand)
/// is found by the full count, which runs on the first round and then once every `fullCountInterval`.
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

    /// The counts as of one moment. `includeTextCounts` adds the two text-index counts, which read those indexes whole.
    func snapshot(includeTextCounts: Bool) throws -> BrainDatabase.SignalCoverageSnapshot {
        lock.lock()
        defer { lock.unlock() }
        do {
            return try countOpenedStore(includeTextCounts: includeTextCounts)
        } catch Failure.storeReplaced {
            // One fresh start on the new store. Nothing counted in the old one is kept.
            return try countOpenedStore(includeTextCounts: includeTextCounts)
        }
    }

    private func countOpenedStore(includeTextCounts: Bool) throws -> BrainDatabase.SignalCoverageSnapshot {
        let expected = BrainDatabase.FileIdentity(path: path)
        let database = BrainDatabase(path: path, openConfiguration: openConfiguration)
        defer { database.close() }
        database.reopenIfNeeded()
        if identity != expected {
            forget()
            identity = expected
        }
        // The path must name one file from before the open until after the count: then that file was counted.
        let requireSameStore = { [path] in
            guard let expected else { return }  // no file yet: the open created it, or fails with its own error
            guard BrainDatabase.FileIdentity(path: path) == expected else { throw Failure.storeReplaced }
        }
        do {
            let result = try count(database, includeTextCounts: includeTextCounts, requireSameStore: requireSameStore)
            try requireSameStore()
            return result
        } catch {
            try requireSameStore()
            throw error
        }
    }

    private func forget() {
        identity = nil
        fullCountStartedAt = nil
        notes = NoteWords()
    }

    private func count(
        _ database: BrainDatabase,
        includeTextCounts: Bool,
        requireSameStore: () throws -> Void
    ) throws -> BrainDatabase.SignalCoverageSnapshot {
        let layout = try Layout(database)
        let age = fullCountStartedAt.map { now().timeIntervalSince($0) }
        // A clock set back makes the age negative; count again rather than trust it.
        if !layout.showsLifecycleChanges || !(age.map { (0..<Self.fullCountInterval).contains($0) } ?? false) {
            notes = NoteWords()
            fullCountStartedAt = now()
        }
        func pause() throws {
            betweenPieces()
            try Task.checkCancellation()
            try requireSameStore()
        }

        var text = includeTextCounts ? TextIndexes(layout) : nil
        while try text?.readPiece(database, limit: Self.pieceSize) == true { try pause() }

        for _ in 0..<Self.maximumPasses {
            var unread: [Int64] = []
            let result: BrainDatabase.SignalCoverageSnapshot? = try database.withReadTransaction {
                unread = try readIndexes(database, layout)
                guard unread.count <= Self.pieceSize else { return nil }
                // Few enough to read inside this transaction, so every number describes the same moment.
                try readNotes(unread[...], database, layout)
                while try text?.readPiece(database, limit: Self.pieceSize) == true {}
                return try totals(database, layout, text)
            }
            if let result { return result }
            for start in stride(from: 0, to: unread.count, by: Self.pieceSize) {
                let piece = unread[start..<min(start + Self.pieceSize, unread.count)]
                try database.withReadTransaction { try readNotes(piece, database, layout) }
                try pause()
            }
        }
        throw Failure.storeKeepsChanging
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
            let known = notes[rowid]
            if known & NoteWords.comparable == word & NoteWords.comparable {
                word |= known & NoteWords.eligible
            } else if layout.unarchivedSQL == nil || word & NoteWords.unarchived != 0 {
                // Kept without a signature until it is read, so an interrupted count asks for it again.
                word &= NoteWords.hasVector
                unread.append(rowid)
            }  // else archived: it does not count, and its text need not be read to know that.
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

    private func totals(
        _ database: BrainDatabase, _ layout: Layout, _ text: TextIndexes?
    ) throws -> BrainDatabase.SignalCoverageSnapshot {
        var eligible = 0, withVector = 0
        guard var found = text?.found else {
            notes.forEach { _, word in
                guard word & NoteWords.eligible != 0 else { return }
                eligible += 1
                if word & NoteWords.hasVector != 0 { withVector += 1 }
            }
            return .init(eligibleChunkCount: eligible, vectorIndexedChunkCount: withVector)
        }
        if let sql = layout.notKnowledgeSQL {
            try database.forEachRow(sql) { row in found[sqlite3_column_int64(row, 0)] |= TextIndexes.notKnowledge }
        }
        var knowledge = 0, inWords = 0, inTrigrams = 0
        notes.forEach { rowid, word in
            guard word & NoteWords.eligible != 0 else { return }
            eligible += 1
            if word & NoteWords.hasVector != 0 { withVector += 1 }
            let bits = found[rowid]
            guard bits & TextIndexes.notKnowledge == 0 else { return }
            knowledge += 1
            if bits & TextIndexes.bit(0) != 0 { inWords += 1 }
            if bits & TextIndexes.bit(1) != 0 { inTrigrams += 1 }
        }
        return .init(
            eligibleChunkCount: eligible, ftsEligibleChunkCount: knowledge, vectorIndexedChunkCount: withVector,
            ftsIndexedChunkCount: inWords, trigramIndexedChunkCount: inTrigrams
        )
    }
}

/// The statements for the store as it is now. Read again every round: another process may migrate it.
private struct Layout {
    /// id, rowid, has a vector: from the id indexes of the two tables.
    let idsSQL: String
    /// rowid of every note that is not archived, from an index that holds only those.
    let unarchivedSQL: String?
    /// rowid, status: from the status index.
    let statusSQL: String?
    /// One note by rowid: id, status, not archived, counts.
    let noteSQL: String
    let notKnowledgeSQL: String?
    let textTables: [String?]
    /// False when an index is missing that would show a note being superseded or archived: then every round reads all notes.
    let showsLifecycleChanges: Bool

    init(_ database: BrainDatabase) throws {
        let columns = try database.columnNames(of: "chunks")
        func table(_ name: String, holding column: String) throws -> String? {
            guard try database.tableExists(name) else { return nil }
            return try database.columnNames(of: name).contains(column) ? name : nil
        }
        let vectors = try table("chunk_vectors_rowids", holding: "id")
        idsSQL = "SELECT c.id, c.rowid, "
            + (vectors.map { "EXISTS (SELECT 1 FROM \($0) AS v WHERE v.id = c.id)" } ?? "0") + " FROM chunks AS c"

        var unarchivedIndex: String?, statusIndex: String?
        try database.forEachRow("SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'chunks' ORDER BY name") {
            guard let name = sqlite3_column_text($0, 0).map({ String(cString: $0) }),
                  let sql = sqlite3_column_text($0, 1).map({ String(cString: $0) })?.lowercased() else { return }
            let words = sql.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            if words.hasSuffix(") where archived_at is null") { unarchivedIndex = unarchivedIndex ?? name }
            if words.hasSuffix("(status)") { statusIndex = statusIndex ?? name }
        }
        func quoted(_ name: String) -> String { "\"" + name.replacingOccurrences(of: "\"", with: "\"\"") + "\"" }
        unarchivedSQL = unarchivedIndex.map {
            "SELECT rowid FROM chunks INDEXED BY \(quoted($0)) WHERE archived_at IS NULL"
        }
        statusSQL = statusIndex.map { "SELECT rowid, status FROM chunks INDEXED BY \(quoted($0))" }
        let counts = try database.searchableChunkWhereClause(alias: "c", includeHiddenSources: true)
        noteSQL = "SELECT c.id, \(columns.contains("status") ? "c.status" : "NULL"), "
            + "\(columns.contains("archived_at") ? "c.archived_at IS NULL" : "1"), "
            + "(\(counts)) FROM chunks AS c WHERE c.rowid = ?"
        showsLifecycleChanges = (unarchivedIndex != nil || !columns.contains("archived_at"))
            && (statusIndex != nil || columns.isDisjoint(with: ["superseded_by", "aggregated_into"]))
        // The classes vector_store.py's triggers keep out of the two knowledge text indexes.
        notKnowledgeSQL = columns.contains("content_class")
            ? "SELECT rowid FROM chunks WHERE content_class IN ('operational', 'test', 'benchmark', 'cold')" : nil
        textTables = try [table("chunks_fts", holding: "chunk_id"), table("chunks_fts_trigram", holding: "chunk_id")]
    }
}

/// Which notes the two text indexes hold, read in pieces. Rows added while it reads come last, so they are read too.
private struct TextIndexes {
    static let notKnowledge: UInt64 = 1
    static func bit(_ table: Int) -> UInt64 { 2 << UInt64(table) }

    private let tables: [String?]
    private var lastRowids: [Int64]
    var found = NoteWords()

    init(_ layout: Layout) {
        tables = layout.textTables
        lastRowids = tables.map { _ in Int64.min }
    }

    /// False once both indexes have been read to their end.
    mutating func readPiece(_ database: BrainDatabase, limit: Int) throws -> Bool {
        for (index, table) in tables.enumerated() {
            guard let table else { continue }
            var rows = 0
            var last = lastRowids[index]
            try database.forEachRow("""
                SELECT signal.rowid, c.rowid FROM \(table) AS signal LEFT JOIN chunks AS c ON c.id = signal.chunk_id
                WHERE signal.rowid > \(last) ORDER BY signal.rowid LIMIT \(limit)
                """) { row in
                rows += 1
                last = sqlite3_column_int64(row, 0)
                if sqlite3_column_type(row, 1) != SQLITE_NULL { found[sqlite3_column_int64(row, 1)] |= Self.bit(index) }
            }
            lastRowids[index] = last
            if rows > 0 { return true }
        }
        return false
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
