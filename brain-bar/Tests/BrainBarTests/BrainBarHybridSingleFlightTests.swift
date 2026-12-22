import Foundation
import BrainBarLifecycle
import XCTest
@testable import BrainBar

final class BrainBarHybridSingleFlightTests: XCTestCase {
    final class ParkedExecutor: @unchecked Sendable {
        let lock = NSLock()
        var work: [@Sendable () -> Void] = []
        var submissions = 0
        func submit(_ action: @escaping @Sendable () -> Void) {
            lock.lock(); defer { lock.unlock() }
            submissions += 1; work.append(action)
        }
        func drain() {
            lock.lock(); let pending = work; work = []; lock.unlock()
            pending.forEach { $0() }
        }
    }
    final class Helper: HybridSearchClientProtocol, @unchecked Sendable {
        func search(arguments: [String: Any]) throws -> HybridSearchResponse { .init(text: "helper") }
    }
    func testDefaultBudgetAdmitsMeasuredColdHelperLatency() throws {
        let router = MCPRouter(profile: "full", hybridSearchClient: Helper(),
            hybridSearchExecutor: { action in
                DispatchQueue.global().asyncAfter(deadline: .now() + 4.1, execute: action)
            })
        XCTAssertEqual(try router.hybridSearchWithinBudget(arguments: [:])?.text, "helper")
    }

    func testHealthyConcurrentSearchesBothReachHybridClient() throws {
        let entered = DispatchSemaphore(value: 0)
        let executor = ParkedExecutor()
        let router = MCPRouter(profile: "full", hybridSearchClient: Helper(), hybridSearchBudget: 5,
            hybridSearchExecutor: { action in
                executor.submit(action)
                entered.signal()
            })
        let finished = expectation(description: "both callers finish")
        finished.expectedFulfillmentCount = 2
        for _ in 0..<2 {
            DispatchQueue.global().async {
                defer { finished.fulfill() }
                do {
                    XCTAssertEqual(try router.hybridSearchWithinBudget(arguments: [:])?.text, "helper")
                } catch { XCTFail("Unexpected error: \(error)") }
            }
        }
        XCTAssertEqual(entered.wait(timeout: .now() + 1), .success)
        XCTAssertEqual(entered.wait(timeout: .now() + 1), .success)
        executor.drain()
        wait(for: [finished], timeout: 6)
        XCTAssertEqual(executor.submissions, 2)
    }

    func testTimedOutSearchKeepsAdmissionUntilWorkerActuallyFinishes() throws {
        let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(".build.noindex/search-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let db = BrainDatabase(path: root.appendingPathComponent("test.db").path)
        defer { db.close() }
        let executor = ParkedExecutor()
        defer { executor.drain() }
        let router = MCPRouter(profile: "full", hybridSearchClient: Helper(), hybridSearchBudget: 0.001,
            hybridSearchExecutor: { executor.submit($0) })
        router.setDatabases(write: db, read: db)
        for id in 1...3 {
            let response = router.handle(["jsonrpc": "2.0", "id": id, "method": "tools/call",
                "params": ["name": "brain_search", "arguments": ["query": "fixture"]]])
            XCTAssertTrue(String(describing: response).contains("Search mode: BrainBar database fallback"))
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            let route = try XCTUnwrap(result["_meta"] as? [String: Any])
            try checkTiming(route)
            XCTAssertEqual(route["s"] as? String, "l")
            XCTAssertEqual(route["why"] as? String, id == 1 ? "budget_exceeded" : "helper_busy")
            if id > 1 { XCTAssertTrue(String(describing: response).contains("hybrid helper busy past budget")) }
        }
        XCTAssertEqual(executor.submissions, 1, "Timeout must not admit another blocked worker")
        executor.drain()
        _ = router.handle(["jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": ["query": "fixture"]]])
        XCTAssertEqual(executor.submissions, 2, "Actual completion releases admission")
    }
}

extension BrainBarHybridSingleFlightTests {
    private func checkTiming(_ route: [String: Any]) throws {
        let ms = try XCTUnwrap(route["ms"] as? [String: Double])
        let total = try XCTUnwrap(ms["t"])
        let sum = ms.filter { !["t", "c"].contains($0.key) }.values.reduce(0, +)
        XCTAssertEqual(sum, total, accuracy: 0.001)
        XCTAssertTrue(ms.values.allSatisfy { $0 >= 0 })
        for key in ["w", "g", "p", "u"] { XCTAssertNotNil(ms[key]) }
    }

    func testTimingOnHelperAndLocalRoutes() throws {
        let path = brainBarTestTemporaryPath() + "timing-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let warming = RecordingHybridSearchClient()
        warming.ready = false
        let cached = RecordingHybridSearchClient(response: .init(text: "hit",
            metadata: ["ms": ["t": 1, "e": 0.5, "c": 1, "private": 42]]), delay: 0.005)
        let empty = RecordingHybridSearchClient(response: .init(text: "empty",
            metadata: ["structuredContent": ["total": 0]]), delay: 0.005)
        let cases: [(RecordingHybridSearchClient?, String?)] = [
            (cached, nil), (empty, "empty_results"), (warming, "not_ready"),
            (nil, "helper_not_eligible"), (RecordingHybridSearchClient(), "helper_error"),
            (RecordingHybridSearchClient(error: BrainBarKegLaunch.Blocked.updating), "helper_updating")
        ]
        for (client, reason) in cases {
            let router = MCPRouter(profile: "full", hybridSearchClient: client)
            router.setDatabases(write: db, read: db)
            let response = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "arguments": ["query": "fixture"]]])
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            let route = try XCTUnwrap(result["_meta"] as? [String: Any])
            XCTAssertEqual(route["s"] as? String, reason == nil ? "h" : "l")
            XCTAssertEqual(route["why"] as? String, reason)
            try checkTiming(route)
            let ms = try XCTUnwrap(route["ms"] as? [String: Double])
            XCTAssertNil(ms["private"])
            if reason == nil {
                XCTAssertEqual(ms["c"], 1)
                XCTAssertEqual(ms["e"], 0.5)
            }
            if reason == "empty_results" { XCTAssertGreaterThan(try XCTUnwrap(ms["w"]), 0) }
        }
    }
}

extension BrainBarHybridSingleFlightTests {
    private final class PairedClient: HybridSearchClientProtocol, @unchecked Sendable {
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        func search(arguments: [String: Any]) throws -> HybridSearchResponse {
            entered.signal()
            _ = release.wait(timeout: .now() + 3)
            let cached = arguments["query"] as? String == "cached"
            return .init(text: "hit", metadata: ["ms": ["t": 0, "c": cached ? 1 : 0]])
        }
    }

    func testConcurrentSearchTimingIsRequestLocal() throws {
        let path = brainBarTestTemporaryPath() + "paired-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let client = PairedClient()
        let router = MCPRouter(profile: "full", hybridSearchClient: client)
        router.setDatabases(write: db, read: db)
        let done = expectation(description: "both replies")
        done.expectedFulfillmentCount = 2
        for query in ["cached", "cold"] {
            DispatchQueue.global().async {
                defer { done.fulfill() }
                let reply = router.handle(["jsonrpc": "2.0", "id": query, "method": "tools/call",
                    "params": ["name": "brain_search", "arguments": ["query": query]]])
                let result = reply["result"] as? [String: Any]
                let route = result?["_meta"] as? [String: Any]
                let ms = route?["ms"] as? [String: Double]
                XCTAssertNotNil(ms)
                XCTAssertEqual(ms?["c"] == 1, query == "cached")
            }
        }
        for _ in 0..<2 { XCTAssertEqual(client.entered.wait(timeout: .now() + 2), .success) }
        for _ in 0..<2 { client.release.signal() }
        wait(for: [done], timeout: 5)
    }
}
