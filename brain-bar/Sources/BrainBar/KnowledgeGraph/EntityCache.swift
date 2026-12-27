import BrainBarLifecycle
import Foundation
import os
import SQLite3

final class EntityCache: @unchecked Sendable {
    struct DetectedEntity {
        let id: String
        var additionalIDs: [String] = []
        var ids: [String] { [id] + additionalIDs }
        let name: String
    }

    private var entityMap: [String: DetectedEntity] = [:]
    private var sortedNames: [String] = []
    private let queue = DispatchQueue(label: "com.brainbar.entitycache", attributes: .concurrent)

    private var refreshTimer: DispatchSourceTimer?

    func load(from database: BrainDatabase) {
        guard let newMap = try? database.withSQLiteHandle(Self.readNames) else { return }
        var names = Array(newMap.keys)
        names.sort { $0.count > $1.count }

        queue.async(flags: .barrier) {
            self.entityMap = newMap
            self.sortedNames = names
        }
        NSLog("[BrainBar] EntityCache loaded: %d entities", newMap.count)
    }

    private static func readNames(_ db: OpaquePointer) -> [String: DetectedEntity]? {
        // Keep a cursor open across both reads to pin SQLite's implicit snapshot.
        // Finalizing it leaves any transaction owned by the caller alone.
        var snapshot: OpaquePointer?
        let prepared = sqlite3_prepare_v2(db, "SELECT 1 FROM sqlite_schema LIMIT 1", -1, &snapshot, nil)
        guard prepared == SQLITE_OK else { return failedRead("snapshot", prepared) }
        defer { sqlite3_finalize(snapshot) }
        let first = sqlite3_step(snapshot)
        guard first == SQLITE_ROW else { return failedRead("snapshot", first) }

        guard let columns = tableColumns(db) else { return nil }
        var filters = columns.contains("status") ? ["COALESCE(status, 'active') = 'active'"] : []
        if columns.contains("expired_at") { filters.append("expired_at IS NULL") }
        filters.append(columns.contains("user_verified")
            ? "NOT (id LIKE 'digest-entity-%' AND entity_type = 'concept' AND COALESCE(user_verified, 0) = 0)"
            : "NOT (id LIKE 'digest-entity-%' AND entity_type = 'concept')")
        let sql = "SELECT id, name FROM kg_entities WHERE " + filters.joined(separator: " AND ")
        var stmt: OpaquePointer?
        let result = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
        guard result == SQLITE_OK else { return failedRead("names", result) }
        defer { sqlite3_finalize(stmt) }

        var newMap: [String: DetectedEntity] = [:]
        while true {
            let step = sqlite3_step(stmt)
            if step == SQLITE_DONE { return newMap }
            guard step == SQLITE_ROW else { return failedRead("names", step) }
            guard let idPtr = sqlite3_column_text(stmt, 0),
                  let namePtr = sqlite3_column_text(stmt, 1) else { continue }
            let id = String(cString: idPtr)
            let name = String(cString: namePtr)
            let key = name.lowercased()
            if newMap[key] == nil {
                newMap[key] = DetectedEntity(id: id, name: name)
            } else {
                newMap[key]?.additionalIDs.append(id)
            }
        }
    }

    private static func tableColumns(_ db: OpaquePointer) -> Set<String>? {
        var stmt: OpaquePointer?
        let result = sqlite3_prepare_v2(db, "PRAGMA table_info(kg_entities)", -1, &stmt, nil)
        guard result == SQLITE_OK else { return failedRead("columns", result) }
        defer { sqlite3_finalize(stmt) }
        var columns = Set<String>()
        while true {
            let step = sqlite3_step(stmt)
            if step == SQLITE_DONE { return columns }
            guard step == SQLITE_ROW else { return failedRead("columns", step) }
            guard let namePtr = sqlite3_column_text(stmt, 1) else { continue }
            columns.insert(String(cString: namePtr))
        }
    }

    private static let logger = BrainBarLog.logger("entity-cache")

    private static func failedRead<T>(_ part: String, _ code: Int32) -> T? {
        // Public on purpose (fixed text only): NSLog text is redacted in the unified log.
        let reason = String(cString: sqlite3_errstr(code))
        logger.error("refresh failed at \(part, privacy: .public) (SQLite \(code, privacy: .public): \(reason, privacy: .public)), keeping previous names")
        return nil
    }

    func startRefreshTimer(db: BrainDatabase) {
        refreshTimer?.cancel()
        refreshTimer = nil

        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 60, repeating: 60)
        let handler: @Sendable () -> Void = { [weak self, weak db] in
            guard let db else { return }
            self?.load(from: db)
        }
        timer.setEventHandler(handler: handler)
#if DEBUG
        refreshHandlerForTesting = handler
#endif
        timer.resume()
        refreshTimer = timer
    }

    func stopRefreshTimer() {
        refreshTimer?.cancel()
        refreshTimer = nil
    }

#if DEBUG
    private var refreshHandlerForTesting: (@Sendable () -> Void)?

    func fireRefreshTimerForTesting() {
        refreshHandlerForTesting?()
    }

    func enqueueWorkForTesting(_ work: @escaping @Sendable () -> Void) {
        queue.async(execute: work)
    }

    func stopAndDrainForTesting(deadline: DispatchTime) -> FixtureShutdownResult {
        stopRefreshTimer()
        return drainFixtureQueueForTesting(queue, deadline: deadline, flags: .barrier)
    }
#endif

    /// Detect known entity names in a search query.
    /// Returns detected entities ordered by match priority (multi-word first, then single-word).
    func detectEntities(in query: String) -> [DetectedEntity] {
        let queryLower = query.lowercased()
        let words = queryLower.split(separator: " ").map(String.init)
        var results: [DetectedEntity] = []
        var matched = Set<String>()

        queue.sync {
            for key in sortedNames where key.contains(" ") && queryLower.contains(key) {
                if let entry = entityMap[key], !matched.contains(key) {
                    results.append(entry)
                    matched.insert(key)
                }
            }
            for word in words {
                if let entry = entityMap[word], !matched.contains(word) {
                    results.append(entry)
                    matched.insert(word)
                }
            }
        }
        return results
    }

    var count: Int {
        queue.sync { entityMap.count }
    }
}
