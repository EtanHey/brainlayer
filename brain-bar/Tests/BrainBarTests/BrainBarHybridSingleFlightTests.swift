import Foundation
import SQLite3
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
        let db = BrainDatabase(path: root.appendingPathComponent("test.db").path)
        let executor = ParkedExecutor()
        let router = MCPRouter(profile: "full", hybridSearchClient: Helper(), hybridSearchBudget: 0.001,
            hybridSearchExecutor: { executor.submit($0) })
        defer {
            executor.drain()
            XCTAssertEqual(finishRoutedStoreFixture(router, database: db, directory: root), .finished)
        }
        router.setDatabases(write: db, read: db)
        for id in 1...3 {
            let response = router.handle(["jsonrpc": "2.0", "id": id, "method": "tools/call",
                "params": ["name": "brain_search", "_meta": ["brainlayer/timing": true], "arguments": ["query": "fixture"]]])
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
            "params": ["name": "brain_search", "_meta": ["brainlayer/timing": true], "arguments": ["query": "fixture"]]])
        XCTAssertEqual(executor.submissions, 2, "Actual completion releases admission")
    }

    func testTimingBytesInEncodedReply() throws {
        let timing = SearchTiming()
        timing.waitMS = 120.6
        timing.helper = ["t": 118.5, "e": 23.4, "k": 33.1, "v": 4.2, "f": 12.3, "r": 18.2]
        timing.kgMS = 0.1
        timing.formatMS = 2.2
        func reply(_ meta: [String: Any]) throws -> Data {
            try MCPFraming.encodeJSONResponse(["jsonrpc": "2.0", "id": 1, "result": [
                "content": [["type": "text", "text": "hit"]], "_meta": meta
            ]])
        }
        let encoded = try reply(["s": "h", "ms": timing.wire(totalMS: 123.4)])
        let json = String(decoding: encoded, as: UTF8.self)
        XCTAssertNil(json.range(of: #"\.\d{2}"#, options: .regularExpression), json)
        XCTAssertEqual(try reply(["s": "h"]).count, 94)
        XCTAssertEqual(encoded.count - (try reply(["s": "h"])).count, 102)
    }

    func testHelperOverlapIsFlaggedBeforeClamping() throws {
        let timing = SearchTiming()
        timing.waitMS = 4
        timing.helper = ["t": 3, "e": 2, "k": 1.01]
        timing.localMS = 1.2
        let ms = timing.wire(totalMS: 6)
        XCTAssertEqual(ms["o"], 1)
        XCTAssertEqual(ms["l"], 1.2)
        XCTAssertEqual(ms["u"], 0.8)
        try checkTiming(["ms": ms])
    }

    func testNewHelperStagesReachTheReply() throws {
        let timing = SearchTiming()
        timing.waitMS = 12
        timing.helper = ["t": 10, "s": 1, "q": 2, "e": 3, "x": 0.5, "n": 1.5]
        let ms = timing.wire(totalMS: 13)
        XCTAssertEqual(ms["s"], 1)
        XCTAssertEqual(ms["q"], 2)
        XCTAssertEqual(ms["x"], 0.5)
        XCTAssertEqual(ms["n"], 1.5)
        XCTAssertEqual(ms["h"], 2)
        XCTAssertNil(ms["o"])
        try checkTiming(["ms": ms])
    }

    private func checkTiming(_ route: [String: Any]) throws {
        let ms = try XCTUnwrap(route["ms"] as? [String: Decimal])
        let total = try XCTUnwrap(ms["t"])
        let sum = ms.filter { !["t", "c", "o"].contains($0.key) }.values.reduce(0, +)
        XCTAssertEqual(sum, total)
        XCTAssertTrue(ms.values.allSatisfy { $0 >= 0 })
        for key in ["w", "g", "p", "u"] { XCTAssertNotNil(ms[key]) }
    }

    func testSearchTimingRequiresExplicitBooleanOnBothRoutes() throws {
        let path = brainBarTestTemporaryPath() + "opt-in-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let helper = RecordingHybridSearchClient(response: .init(text: "hit", metadata: [:]))
        for local in [false, true] {
            let router = MCPRouter(profile: "full", hybridSearchClient: local ? nil : helper)
            router.setDatabases(write: db, read: db)
            var baseline: Data?
            let cases: [(String, Bool)] = [("{}", false), (#"{"brainlayer/timing":false}"#, false),
                (#"{"brainlayer/timing":1}"#, false),
                (#"{"brainlayer/timing":"true"}"#, false), (#"{"brainlayer/timing":null}"#, false),
                (#"{"brainlayer/timing":true,"private":"discard"}"#, true)]
            for (value, requested) in cases {
                var params: [String: Any] = ["name": "brain_search", "arguments": ["query": "fixture"]]
                if value != "{}" { params["_meta"] = try JSONSerialization.jsonObject(with: Data(value.utf8)) }
                let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params])
                var result = try XCTUnwrap(reply["result"] as? [String: Any])
                var route = try XCTUnwrap(result["_meta"] as? [String: Any])
                if requested {
                    try checkTiming(route)
                    route.removeValue(forKey: "ms")
                }
                XCTAssertEqual(route as? [String: String], local ? ["s": "l", "why": "helper_not_eligible"] : ["s": "h"])
                result["_meta"] = route
                let bytes = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
                if let baseline { XCTAssertEqual(bytes, baseline) } else { baseline = bytes }
            }
        }
        XCTAssertTrue(helper.requests.allSatisfy { $0["_meta"] == nil })
    }

    /// `question_record.py` leaves a marked search out of the record; the answer must not show it.
    func testAMeasuringRunIsMarkedForTheHelperAndAnsweredTheSame() throws {
        let path = brainBarTestTemporaryPath() + "unrecorded-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let helper = RecordingHybridSearchClient(response: .init(text: "hit", metadata: [:]))
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabases(write: db, read: db)
        let cases: [(meta: String, arguments: [String: Any], marked: Bool)] = [
            ("{}", [:], false), (#"{"brainlayer/unrecorded":true}"#, [:], true),
            (#"{"brainlayer/timing":true}"#, [:], true), (#"{"brainlayer/unrecorded":1}"#, [:], false),
            (#"{"brainlayer/unrecorded":"true"}"#, [:], false), (#"{"brainlayer/unrecorded":false}"#, [:], false),
            ("{}", ["_unrecorded": true], false),
        ]
        var replies: [Data] = []
        for (meta, extra, marked) in cases {
            let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [
                "name": "brain_search", "_meta": try JSONSerialization.jsonObject(with: Data(meta.utf8)),
                "arguments": extra.merging(["query": "fixture"]) { $1 },
            ]])
            XCTAssertEqual(helper.requests.last?["_unrecorded"] as? Bool, marked ? true : nil, meta)
            if !meta.contains("timing") {
                replies.append(try JSONSerialization.data(withJSONObject: reply, options: [.sortedKeys]))
            }
        }
        XCTAssertEqual(Set(replies).count, 1)
    }

    func testEmptyPrimaryWordCutReturnsLocalNote() throws {
        let path = brainBarTestTemporaryPath() + "empty-cut-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertChunk(id: "one", content: "lantern from local store", sessionId: "s1",
                           project: "test", contentType: "assistant_text", importance: 8)
        let empty: [String: Any] = ["results": [], "total": 0, "fts_incomplete": true]
        let client = RecordingHybridSearchClient(response: .init(text: "No results found.",
            metadata: ["structuredContent": empty, "fts_incomplete": true]))
        let router = MCPRouter(profile: "full", hybridSearchClient: client)
        router.setDatabases(write: db, read: db)
        let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": ["name": "brain_search", "arguments": ["query": "lantern"]]])
        let result = try XCTUnwrap(reply["result"] as? [String: Any])
        XCTAssertEqual(result["_meta"] as? [String: String], ["s": "l", "why": "empty_results"])
        XCTAssertNil(result["structuredContent"])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = try XCTUnwrap(content.first?["text"] as? String)
        XCTAssertTrue(text.contains("lantern from local store"), text)
        XCTAssertFalse(text.contains("Word search stopped early"))
        XCTAssertFalse(text.contains("No results found."))
    }

    func testWeakMatchSurvivesCompactAndFullRepliesOnce() throws {
        let path = brainBarTestTemporaryPath() + "weak-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let warning = "No strong match: none of these notes looks like an answer, so it may not be in the memory."
        let rows = [["chunk_id": "one", "snippet": "lantern"]]
        for weak in [false, true] {
            var fields: [String: Any] = ["results": rows, "total": 1]
            if weak { fields["weak_match"] = true }
            let suffix = weak ? "\n" + warning : ""
            let client = RecordingHybridSearchClient(response: .init(
                text: "full answer" + suffix, metadata: ["structuredContent": fields]))
            let router = MCPRouter(profile: "full", hybridSearchClient: client)
            router.setDatabases(write: db, read: db)
            for detail in ["compact", "full"] {
                let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": ["name": "brain_search", "arguments": ["query": "fixture", "detail": detail]]])
                let result = try XCTUnwrap(reply["result"] as? [String: Any])
                XCTAssertEqual(result["structuredContent"] as? NSDictionary, fields as NSDictionary)
                let content = try XCTUnwrap(result["content"] as? [[String: Any]])
                let expected = detail == "full" ? "full answer" : TextFormatter.formatSearchResults(
                    query: "fixture", results: rows.map(SearchResult.init(payload:)), total: 1, scopedProject: nil)
                XCTAssertEqual(content.first?["text"] as? String, expected + suffix)
            }
        }
    }

    func testWeakMatchOmittedWhenCompactReplyShowsLocalFacts() throws {
        let path = brainBarTestTemporaryPath() + "weak-facts-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "tree", type: "project", name: "Quillon")
        try db.insertEntity(id: "tool", type: "tool", name: "Widget")
        try db.insertRelation(sourceId: "tree", targetId: "tool", relationType: "uses")
        let fields: [String: Any] = ["results": [["chunk_id": "one", "snippet": "orchard"]],
                                     "total": 1, "weak_match": true]
        let client = RecordingHybridSearchClient(response: .init(
            text: "full answer", metadata: ["structuredContent": fields]))
        let router = MCPRouter(profile: "full", hybridSearchClient: client)
        router.setDatabases(write: db, read: db)
        for include in [true, false] {
            let args: [String: Any] = ["query": "which orchard uses Quillon today",
                                       "detail": "compact", "include_kg": include]
            let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "arguments": args]])
            let result = try XCTUnwrap(reply["result"] as? [String: Any])
            let content = try XCTUnwrap(result["content"] as? [[String: Any]])
            let text = try XCTUnwrap(content.first?["text"] as? String)
            XCTAssertEqual(text.contains("uses: Widget"), include)
            XCTAssertEqual(text.contains("No strong match:"), !include)
            var expected = fields
            if include { expected.removeValue(forKey: "weak_match") }
            XCTAssertEqual(result["structuredContent"] as? NSDictionary, expected as NSDictionary)
        }
    }

    func testWeakMatchRequiresSuccessfulEmptyFactRead() throws {
        let path = brainBarTestTemporaryPath() + "empty-facts-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "tree", type: "project", name: "Quillon")
        let fields: [String: Any] = ["results": [["chunk_id": "one", "snippet": "orchard"]],
                                     "total": 1, "weak_match": true]
        let client = RecordingHybridSearchClient(response: .init(
            text: "full answer", metadata: ["structuredContent": fields]))
        let router = MCPRouter(profile: "full", hybridSearchClient: client)
        router.setDatabases(write: db, read: db)
        let args: [String: Any] = ["query": "which orchard uses Quillon today",
                                   "detail": "compact", "include_kg": true]
        for failed in [false, true] {
            if failed {
                // Shadow the relations table on this connection so preparing the facts query fails.
                XCTAssertEqual(sqlite3_exec(db.dbHandle, "CREATE TEMP TABLE kg_relations (id TEXT)", nil, nil, nil), SQLITE_OK)
                XCTAssertThrowsError(try db.lookupEntityFacts(entityIDs: ["tree"]))
            } else {
                XCTAssertTrue(try db.lookupEntityFacts(entityIDs: ["tree"]).isEmpty)
            }
            let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "arguments": args]])
            let result = try XCTUnwrap(reply["result"] as? [String: Any])
            let content = try XCTUnwrap(result["content"] as? [[String: Any]])
            let text = try XCTUnwrap(content.first?["text"] as? String)
            XCTAssertEqual(text.contains("No strong match:"), !failed)
            var expected = fields
            if failed { expected.removeValue(forKey: "weak_match") }
            XCTAssertEqual(result["structuredContent"] as? NSDictionary, expected as NSDictionary)
        }
    }

    func testPrimaryWordCutSurvivesCompactFullAndMergedRepliesWithoutTiming() throws {
        let path = brainBarTestTemporaryPath() + "cut-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let warning = "Word search stopped early. Results may be incomplete."
        let hit: [String: Any] = ["chunk_id": "one", "snippet": "lantern"]
        let cases: [([String: Any]?, String)] = [
            (["results": [hit], "total": 1], "full answer"),
            (["context": [hit], "total": 1], "think answer"),
            (nil, "timeline\nrecall")
        ]
        for (fields, body) in cases {
            let rows = fields?["results"] as? [[String: Any]]
            let notice = warning + (rows == nil ? "" : " Try again with fewer, rarer words.")
            for detail in ["compact", "full"] {
                for cut in [false, true] {
                    var metadata: [String: Any] = ["ms": ["ftsInterrupted": 1]]
                    var structured = fields
                    if cut {
                        structured?["fts_incomplete"] = true
                        // Exercise both carriers together and each one on its own.
                        if rows == nil { metadata["fts_incomplete"] = true }
                    }
                    if let structured { metadata["structuredContent"] = structured }
                    let client = RecordingHybridSearchClient(response: .init(text: body, metadata: metadata))
                    let router = MCPRouter(profile: "full", hybridSearchClient: client)
                    router.setDatabases(write: db, read: db)
                    let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": ["name": "brain_search", "arguments": ["query": "fixture", "detail": detail]]])
                    let result = try XCTUnwrap(reply["result"] as? [String: Any])
                    XCTAssertEqual(result["_meta"] as? [String: String], ["s": "h"])
                    XCTAssertNil(result["fts_incomplete"])
                    if var expectedFields = structured {
                        if cut { expectedFields["notice"] = notice }
                        XCTAssertEqual(result["structuredContent"] as? NSDictionary, expectedFields as NSDictionary)
                    } else {
                        XCTAssertNil(result["structuredContent"])
                    }
                    let content = try XCTUnwrap(result["content"] as? [[String: Any]])
                    let text = try XCTUnwrap(content.first?["text"] as? String)
                    var expected = body
                    if detail == "compact", let rows {
                        expected = TextFormatter.formatSearchResults(
                            query: "fixture", results: rows.map(SearchResult.init(payload:)),
                            total: rows.count, scopedProject: nil
                        )
                    }
                    XCTAssertEqual(text, expected + (cut ? "\n" + notice : ""))
                }
            }
        }
    }

    func testSearchObservationsAreOptInAndAllowlisted() throws {
        let path = brainBarTestTemporaryPath() + "observations-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        func route(_ observations: [String: Any], requested: Bool) throws -> [String: Any] {
            let client = RecordingHybridSearchClient(response: .init(text: "hit", metadata: ["ms": observations]))
            let router = MCPRouter(profile: "full", hybridSearchClient: client)
            router.setDatabases(write: db, read: db)
            let reply = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "_meta": ["brainlayer/timing": requested],
                           "arguments": ["query": "fixture"]]])
            let result = try XCTUnwrap(reply["result"] as? [String: Any])
            return try XCTUnwrap(result["_meta"] as? [String: Any])
        }
        let observations: [String: Any] = ["device": "cpu", "presence": "present", "retry": 1,
                                           "ftsInterrupted": 1, "flat": "load"]
        XCTAssertEqual(try route(observations, requested: false) as? [String: String], ["s": "h"])
        let timed = try route(observations, requested: true)
        try checkTiming(timed)
        XCTAssertEqual(timed["d"] as? String, "cpu")
        XCTAssertEqual(timed["i"] as? String, "present")
        XCTAssertEqual(timed["b"] as? Int, 1)
        XCTAssertEqual(timed["x"] as? Int, 1)
        XCTAssertEqual(timed["f"] as? String, "load")
        XCTAssertEqual(try route(["flat": "reuse"], requested: true)["f"] as? String, "reuse")
        let invalid = try route(["device": "private", "presence": "private", "retry": -1,
                                 "ftsInterrupted": "private", "flat": "private"], requested: true)
        XCTAssertEqual(Set(invalid.keys), ["s", "ms"])
        let invalidScans: [[String: Any]] = [["flat": 1], ["flatFallback": ""], ["flat": "load", "flatFallback": false]]
        for fields in invalidScans {
            XCTAssertNil(try route(fields, requested: true)["f"])
        }
        for fields in [["flatFallback": "private"], ["flat": "reuse", "flatFallback": "private"]] {
            XCTAssertEqual(try route(fields, requested: false) as? [String: String], ["s": "h"])
            let fallback = try route(fields, requested: true)
            try checkTiming(fallback)
            XCTAssertEqual(Set(fallback.keys), ["s", "ms", "f"])
            XCTAssertEqual(fallback["f"] as? String, "fallback")
        }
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
            metadata: ["structuredContent": ["total": 0], "ms": ["flat": "reuse"]]), delay: 0.005)
        let cases: [(RecordingHybridSearchClient?, String?)] = [
            (cached, nil), (empty, "empty_results"), (warming, "not_ready"),
            (nil, "helper_not_eligible"), (RecordingHybridSearchClient(), "helper_error"),
            (RecordingHybridSearchClient(error: BrainBarKegLaunch.Blocked.updating), "helper_updating")
        ]
        for (client, reason) in cases {
            let router = MCPRouter(profile: "full", hybridSearchClient: client)
            router.setDatabases(write: db, read: db)
            let response = router.handle(["jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": ["name": "brain_search", "_meta": ["brainlayer/timing": true], "arguments": ["query": "fixture"]]])
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            let route = try XCTUnwrap(result["_meta"] as? [String: Any])
            XCTAssertEqual(route["s"] as? String, reason == nil ? "h" : "l")
            XCTAssertEqual(route["why"] as? String, reason)
            try checkTiming(route)
            let ms = try XCTUnwrap(route["ms"] as? [String: Decimal])
            XCTAssertNil(ms["private"])
            XCTAssertEqual(ms["l"] != nil, reason != nil)
            if reason == nil {
                XCTAssertEqual(ms["c"], 1)
                XCTAssertEqual(ms["e"], 0.5)
            }
            if reason == "empty_results" {
                XCTAssertGreaterThan(try XCTUnwrap(ms["w"]), 0)
                XCTAssertEqual(route["f"] as? String, "reuse")
            }
        }
    }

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
                    "params": ["name": "brain_search", "_meta": ["brainlayer/timing": true], "arguments": ["query": query]]])
                let result = reply["result"] as? [String: Any]
                let route = result?["_meta"] as? [String: Any]
                let ms = route?["ms"] as? [String: Decimal]
                XCTAssertNotNil(ms)
                XCTAssertEqual(ms?["c"] == 1, query == "cached")
            }
        }
        for _ in 0..<2 { XCTAssertEqual(client.entered.wait(timeout: .now() + 2), .success) }
        for _ in 0..<2 { client.release.signal() }
        wait(for: [done], timeout: 5)
    }
}
