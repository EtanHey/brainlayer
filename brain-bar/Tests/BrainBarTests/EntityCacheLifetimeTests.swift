import Foundation
import SQLite3
import XCTest
@testable import BrainBar

final class EntityCacheLifetimeTests: XCTestCase {
    func testInterruptedNamesReadKeepsFullListUntilNextRefresh() throws {
        try checkInterruptedRefresh(statement: "SELECT id, name FROM kg_entities")
    }

    func testInterruptedColumnReadKeepsExpiredNamesOutUntilNextRefresh() throws {
        try checkInterruptedRefresh(statement: "PRAGMA table_info(kg_entities)")
    }

    private func checkInterruptedRefresh(statement: String) throws {
        let path = brainBarTestTemporaryDirectory().appendingPathComponent("names-\(UUID()).db").path
        let db = BrainDatabase(path: path)
        defer {
            db.close()
            removeBrainBarTestDatabase(path)
        }
        let cache = EntityCache()
        defer { XCTAssertEqual(cache.stopAndDrainForTesting(deadline: .now() + 5), .finished) }
        for name in ["Amber", "Birch", "Cedar", "Dune"] {
            try db.insertEntity(id: name, type: "person", name: name)
        }
        cache.load(from: db)
        cache.startRefreshTimer(db: db)
        func ids() -> [String] {
            cache.detectEntities(in: "Amber Birch Cedar Dune Elm").map(\.id)
        }
        XCTAssertEqual(ids(), ["Amber", "Birch", "Cedar", "Dune"])
        try db.insertEntity(id: "Elm", type: "person", name: "Elm")
        try db.withSQLiteHandleForTesting { handle in
            XCTAssertEqual(sqlite3_exec(handle, "UPDATE kg_entities SET expired_at = '2000-01-01' WHERE id = 'Elm'",
                                        nil, nil, nil), SQLITE_OK)
            XCTAssertEqual(sqlite3_exec(handle, "UPDATE kg_entities SET name = 'Grove' WHERE id = 'Amber'",
                                        nil, nil, nil), SQLITE_OK)
            // Arm only after a row has been delivered. Interrupt once so a fallback
            // query without the expiry filter would still be able to run.
            let probe = ReadInterruption(prefix: statement)
            let context = Unmanaged.passUnretained(probe).toOpaque()
            defer {
                sqlite3_progress_handler(handle, 0, nil, nil)
                sqlite3_trace_v2(handle, 0, nil, nil)
                withExtendedLifetime(probe) {}
            }
            XCTAssertEqual(sqlite3_trace_v2(handle, UInt32(SQLITE_TRACE_ROW), { _, context, stmt, _ in
                let probe = Unmanaged<ReadInterruption>.fromOpaque(context!).takeUnretainedValue()
                if let sql = sqlite3_sql(OpaquePointer(stmt)), String(cString: sql).hasPrefix(probe.prefix) {
                    probe.rows += 1
                }
                return 0
            }, context), SQLITE_OK)
            sqlite3_progress_handler(handle, 1, { context in
                let probe = Unmanaged<ReadInterruption>.fromOpaque(context!).takeUnretainedValue()
                guard probe.rows == 2, !probe.interrupted else { return 0 }
                probe.interrupted = true
                return 1
            }, context)
            cache.fireRefreshTimerForTesting()
            XCTAssertTrue(probe.interrupted)
        }
        XCTAssertEqual(ids(), ["Amber", "Birch", "Cedar", "Dune"])
        XCTAssertTrue(cache.detectEntities(in: "Elm Grove").isEmpty)
        cache.fireRefreshTimerForTesting()
        XCTAssertEqual(ids(), ["Birch", "Cedar", "Dune"])
        XCTAssertEqual(cache.detectEntities(in: "Grove").map(\.id), ["Amber"])
    }

    func testCloseWaitsUntilBorrowedSQLiteReadFinishes() throws {
        let root = brainBarTestTemporaryDirectory().appendingPathComponent("brainbar-entity-lifetime-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let db = BrainDatabase(path: root.appendingPathComponent("test.db").path)
        defer { db.close() }
        try db.insertEntity(id: "race-person", type: "person", name: "Race Person")
        let cache = EntityCache()
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let readFinished = DispatchSemaphore(value: 0)
        let closeStarted = DispatchSemaphore(value: 0)
        let closeFinished = DispatchSemaphore(value: 0)
        defer { release.signal() }
        let gate = ReadGate(entered: entered, release: release)
        defer { withExtendedLifetime(gate) {} }
        try db.withSQLiteHandleForTesting { handle in
            sqlite3_set_authorizer(handle, { context, _, _, _, _, _ in
                let gate = Unmanaged<ReadGate>.fromOpaque(context!).takeUnretainedValue()
                if !gate.didEnter {
                    gate.didEnter = true
                    gate.entered.signal()
                    _ = gate.release.wait(timeout: .now() + 5)
                }
                return SQLITE_OK
            }, Unmanaged.passUnretained(gate).toOpaque())
        }
        DispatchQueue.global().async {
            defer { readFinished.signal() }
            cache.load(from: db)
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 5), .success)
        DispatchQueue.global().async {
            closeStarted.signal()
            db.close()
            closeFinished.signal()
        }
        XCTAssertEqual(closeStarted.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(closeFinished.wait(timeout: .now() + 0.05), .timedOut)
        release.signal()
        XCTAssertEqual(readFinished.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(closeFinished.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(cache.detectEntities(in: "Race Person").map(\.id), ["race-person"])
    }

    func testCacheRefreshAfterOwnerCloseRetainsSafeSnapshot() throws {
        let root = brainBarTestTemporaryDirectory().appendingPathComponent("brainbar-entity-lifetime-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let db = BrainDatabase(path: root.appendingPathComponent("test.db").path)
        defer { db.close() }
        try db.insertEntity(id: "lifetime-person", type: "person", name: "Fixture Person")
        let cache = EntityCache()
        defer { XCTAssertEqual(cache.stopAndDrainForTesting(deadline: .now() + 5), .finished) }
        cache.load(from: db)
        XCTAssertEqual(cache.detectEntities(in: "Fixture Person").map(\.id), ["lifetime-person"])
        cache.startRefreshTimer(db: db)
        db.close()
        cache.fireRefreshTimerForTesting()
        XCTAssertEqual(cache.detectEntities(in: "Fixture Person").map(\.id), ["lifetime-person"])
    }
    func testTimerDoesNotReadRetiredHandleEvenWhenSQLiteCloseIsBusy() throws {
        let root = brainBarTestTemporaryDirectory().appendingPathComponent("entity-timer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let db = BrainDatabase(path: root.appendingPathComponent("test.db").path)
        try db.insertEntity(id: "timer-person", type: "person", name: "Original Person")
        let cache = EntityCache()
        defer { XCTAssertEqual(cache.stopAndDrainForTesting(deadline: .now() + 5), .finished) }
        cache.load(from: db)
        XCTAssertEqual(cache.detectEntities(in: "Original Person").map(\.id), ["timer-person"])
        cache.startRefreshTimer(db: db)

        // A pending statement keeps the retired handle allocated: the old timer then
        // deterministically reads the changed row instead of relying on a use-after-free crash.
        let handle = try XCTUnwrap(db.dbHandle)
        var pending: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(handle, "SELECT 1", -1, &pending, nil), SQLITE_OK)
        defer {
            sqlite3_finalize(pending)
            sqlite3_close(handle)
        }
        XCTAssertEqual(sqlite3_exec(handle, "UPDATE kg_entities SET name = 'Changed Person'", nil, nil, nil), SQLITE_OK)
        db.close()
        cache.fireRefreshTimerForTesting()
        XCTAssertEqual(cache.detectEntities(in: "Original Person").map(\.id), ["timer-person"])
        XCTAssertTrue(cache.detectEntities(in: "Changed Person").isEmpty)
    }
}

private final class ReadGate: @unchecked Sendable {
    var didEnter = false
    let entered: DispatchSemaphore
    let release: DispatchSemaphore

    init(entered: DispatchSemaphore, release: DispatchSemaphore) {
        self.entered = entered
        self.release = release
    }
}

private final class ReadInterruption {
    let prefix: String
    var rows = 0
    var interrupted = false

    init(prefix: String) { self.prefix = prefix }
}
