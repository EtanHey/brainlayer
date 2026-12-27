import Foundation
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
        let columns = Self.tableColumns(db)
        var filters = columns.contains("status") ? ["COALESCE(status, 'active') = 'active'"] : []
        if columns.contains("expired_at") { filters.append("expired_at IS NULL") }
        filters.append(columns.contains("user_verified")
            ? "NOT (id LIKE 'digest-entity-%' AND entity_type = 'concept' AND COALESCE(user_verified, 0) = 0)"
            : "NOT (id LIKE 'digest-entity-%' AND entity_type = 'concept')")
        let sql = "SELECT id, name FROM kg_entities WHERE " + filters.joined(separator: " AND ")
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK
        else { return nil }
        defer { sqlite3_finalize(stmt) }

        var newMap: [String: DetectedEntity] = [:]
        while sqlite3_step(stmt) == SQLITE_ROW {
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

        return newMap
    }

    private static func tableColumns(_ db: OpaquePointer) -> Set<String> {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "PRAGMA table_info(kg_entities)", -1, &stmt, nil) == SQLITE_OK else { return [] }
        defer { sqlite3_finalize(stmt) }
        var columns = Set<String>()
        while sqlite3_step(stmt) == SQLITE_ROW {
            guard let namePtr = sqlite3_column_text(stmt, 1) else { continue }
            columns.insert(String(cString: namePtr))
        }
        return columns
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
