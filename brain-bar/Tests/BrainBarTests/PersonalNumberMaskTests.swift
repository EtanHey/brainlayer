// PersonalNumberMaskTests.swift — labelled ID and bank account numbers in stored text.
//
// BrainBar writes memories without Python, so the Python mask is ported and both suites
// assert tests/fixtures/personal_numbers/golden.json. Every number here is synthetic.

import Foundation
import SQLite3
import XCTest
@testable import BrainBar

final class PersonalNumberMaskTests: XCTestCase {
    private struct GoldenFile: Decodable {
        struct Case: Decodable {
            let name: String
            let input: String
            let output: String
        }
        let cases: [Case]
    }

    private let id = "123456782"
    private let account = "12345678"
    private let marker = "[personal-number]"
    private let tempDir = brainBarTestTemporaryDirectory()
        .appendingPathComponent("brainbar-numbers-\(UUID().uuidString)", isDirectory: true)
    private var dbPath: String { tempDir.appendingPathComponent("brainbar.db").path }

    private var body: String { "הטופס של דוגמה ת.ז \(id) בלשכה. Bank account \(account) is on file." }
    private var maskedBody: String { "הטופס של דוגמה ת.ז \(marker) בלשכה. Bank account \(marker) is on file." }

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        PersonalNumberMask.enabledForTesting = true
    }

    override func tearDownWithError() throws {
        PersonalNumberMask.enabledForTesting = nil
        // The log of queued stores is written in the background and would bring the folder back.
        DeferredStoreTelemetry.waitForWritesForTesting()
        try? FileManager.default.removeItem(at: tempDir)
    }

    private func rows(_ sql: String) throws -> [[String]] {
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbPath, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK else {
            throw NSError(domain: "PersonalNumberMaskTests", code: 1)
        }
        defer { sqlite3_close(handle) }
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(handle, sql, -1, &statement, nil) == SQLITE_OK else {
            throw NSError(domain: "PersonalNumberMaskTests", code: 2, userInfo: [NSLocalizedDescriptionKey: sql])
        }
        defer { sqlite3_finalize(statement) }
        var out: [[String]] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            out.append((0..<sqlite3_column_count(statement)).map { column in
                sqlite3_column_text(statement, column).map { String(cString: $0) } ?? ""
            })
        }
        return out
    }

    private func queue() throws -> String {
        try String(contentsOf: tempDir.appendingPathComponent("pending-stores.jsonl"), encoding: .utf8)
    }

    private func fixture(_ name: String) throws -> Data {
        try Data(contentsOf: URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/personal_numbers/\(name).json"))
    }

    func testMetadataKeepsTheSamePointersAsPython() throws {
        let document = try XCTUnwrap(
            JSONSerialization.jsonObject(with: fixture("pointer_fields")) as? [String: Any]
        )
        XCTAssertEqual(try XCTUnwrap(document["fields"] as? [String]), PersonalNumberMask.pointerFields.sorted())
        for golden in try XCTUnwrap(document["cases"] as? [[String: Any]]) {
            let masked = PersonalNumberMask.forStorage(metadata: try XCTUnwrap(golden["input"] as? [String: Any]))
            let expected = try XCTUnwrap(golden["output"] as? [String: Any])
            XCTAssertEqual(masked as NSDictionary, expected as NSDictionary, "\(golden["name"] ?? "")")
        }
    }

    func testStoreMasksFreeTextInMetadataAndKeepsPointers() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        let stored = try db.store(
            content: "an ordinary note", tags: [], importance: 5, source: "mcp",
            metadata: ["session_id": "ID \(id)", "note": "ID \(id)"]
        )
        let row = try XCTUnwrap(try rows("SELECT metadata FROM chunks WHERE id = '\(stored.chunkID)'").first)
        let metadata = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(row[0].utf8)) as? [String: Any])
        XCTAssertEqual(metadata["session_id"] as? String, "ID \(id)")
        XCTAssertEqual(metadata["note"] as? String, "ID \(marker)")
    }

    func testGoldenFixtureMatchesPython() throws {
        let cases = try JSONDecoder().decode(GoldenFile.self, from: fixture("golden")).cases
        XCTAssertGreaterThan(cases.count, 70)
        for golden in cases {
            // Scalars, not String ==: canonical equivalence would hide a difference.
            let masked = PersonalNumberMask.mask(golden.input)
            XCTAssertEqual(Array(masked.unicodeScalars), Array(golden.output.unicodeScalars), golden.name)
            XCTAssertEqual(PersonalNumberMask.mask(masked), masked, "second pass: \(golden.name)")
        }
    }

    func testOnlyLabelledTurnsItOnAndTheEnvFileBeatsTheEnvironment() throws {
        let home = URL(fileURLWithPath: "/synthetic-home")
        func enabled(_ environment: [String: String], file: String? = nil) -> Bool {
            PersonalNumberMask.isEnabled(environment: environment, home: home) { url in
                XCTAssertEqual(url.path, "/synthetic-home/.config/brainlayer/brainlayer.env")
                guard let file else { throw CocoaError(.fileReadNoSuchFile) }
                return Data(file.utf8)
            }
        }
        let key = PersonalNumberMask.setting
        XCTAssertFalse(enabled([:]))
        XCTAssertTrue(enabled([key: "labelled"]))
        for value in ["", "off", "0", "1", "true", "all", "labeled"] { XCTAssertFalse(enabled([key: value]), value) }
        XCTAssertFalse(enabled([key: "labelled"], file: "\(key)=off\n"))

        // The same cases as test_number_mask.py, which also runs them through the real launcher.
        let document = try XCTUnwrap(JSONSerialization.jsonObject(with: fixture("env_file")) as? [String: Any])
        let cases = try XCTUnwrap(document["cases"] as? [[String: Any]])
        XCTAssertGreaterThan(cases.count, 15)
        for golden in cases {
            let inherited = golden["inherited"] as? String
            XCTAssertEqual(
                enabled(inherited.map { [key: $0] } ?? [:], file: golden["file"] as? String),
                golden["enabled"] as? Bool, "\(golden["name"] ?? "")"
            )
        }
    }

    func testAnUnreadableEnvFileLeavesTheEnvironmentInCharge() {
        let home = URL(fileURLWithPath: "/synthetic-home")
        for (value, expected) in [("labelled", true), ("off", false)] {
            let enabled = PersonalNumberMask.isEnabled(
                environment: [PersonalNumberMask.setting: value], home: home
            ) { _ in throw CocoaError(.fileReadNoPermission) }
            XCTAssertEqual(enabled, expected, value)
        }
    }

    func testOffStoresAndQueuesTheTextUnchanged() throws {
        // Not nil: that would read the setting this test process inherited. The default is
        // tested above, with an empty environment.
        PersonalNumberMask.enabledForTesting = false
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        let stored = try db.store(content: body, tags: ["passport \(id)"], importance: 5, source: "mcp")
        let row = try XCTUnwrap(try rows("SELECT content, tags FROM chunks WHERE id = '\(stored.chunkID)'").first)
        XCTAssertEqual(row, [body, "[\"passport \(id)\"]"])

        _ = try db.queuePendingStore(content: "second " + body, tags: [], importance: 5, source: "mcp", chunkID: "off")
        let waiting = try queue()
        XCTAssertTrue(waiting.contains(id))
        XCTAssertFalse(waiting.contains("numbers_masked"))
    }

    func testStoreMasksTheRowItsTagsAndTheSearchCopies() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        let stored = try db.store(
            content: body, tags: ["passport \(id)"], importance: 5, source: "mcp", conversationID: "synthetic"
        )

        let row = try XCTUnwrap(try rows("SELECT content, tags FROM chunks WHERE id = '\(stored.chunkID)'").first)
        XCTAssertEqual(row, [maskedBody, "[\"passport \(marker)\"]"])
        for table in ["chunks", "chunks_fts", "chunks_fts_trigram"] {
            let blob = try rows("SELECT * FROM \(table)").flatMap { $0 }.joined(separator: "|")
            XCTAssertFalse(blob.contains(id) || blob.contains(account), table)
        }
        XCTAssertEqual(try rows("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH '\"בלשכה\"'"), [["1"]])

        let repeated = try db.store(
            content: maskedBody, tags: [], importance: 5, source: "mcp", conversationID: "synthetic"
        )
        XCTAssertEqual(stored.chunkID, repeated.chunkID, "the masked text is the same memory")
    }

    func testTheWaitingQueueHoldsMaskedTextAndReplayKeepsIt() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        _ = try db.queuePendingStore(
            content: body, tags: ["passport \(id)"], importance: 5, source: "mcp", chunkID: "waiting"
        )
        let waiting = try queue()
        XCTAssertFalse(waiting.contains(id) || waiting.contains(account))
        XCTAssertTrue(waiting.contains("\"numbers_masked\":true"))

        // A flush that skips the line rewrites it, and the mark survives.
        XCTAssertTrue(db.flushPendingStores(excludingChunkIDs: ["waiting"]).isEmpty)
        XCTAssertTrue(try queue().contains("\"numbers_masked\":true"))

        XCTAssertEqual(db.flushPendingStores().map(\.storedChunk.chunkID), ["waiting"])
        XCTAssertEqual(try rows("SELECT content FROM chunks WHERE id = 'waiting'"), [[maskedBody]])
    }

    func testReplayMasksAnUnmarkedLineAndLeavesAMarkedOneAlone() throws {
        // A marked line went through the mask when it was queued. Finding its text
        // unchanged proves the replay does not run the mask a second time.
        var lines = Data()
        for (chunkID, marked) in [("older", false), ("marked", true)] {
            var line: [String: Any] = [
                "content": "\(chunkID) passport \(id)", "tags": [String](), "importance": 5, "source": "mcp",
                "chunk_id": chunkID,
            ]
            if marked { line["numbers_masked"] = true }
            lines += try JSONSerialization.data(withJSONObject: line) + Data("\n".utf8)
        }
        try lines.write(to: tempDir.appendingPathComponent("pending-stores.jsonl"))
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        XCTAssertEqual(db.flushPendingStores().count, 2)
        XCTAssertEqual(try rows("SELECT content FROM chunks WHERE id = 'older'"), [["older passport \(marker)"]])
        XCTAssertEqual(try rows("SELECT content FROM chunks WHERE id = 'marked'"), [["marked passport \(id)"]])
    }

    func testDigestMasksTitleAndTextAndItsOffsetsIndexTheStoredText() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        let result = try db.digest(
            content: "\(account)\nthen Alice Wonderland brought passport \(id)", title: "Bank account"
        )
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let row = try XCTUnwrap(try rows("SELECT content, metadata FROM chunks WHERE id = '\(chunkID)'").first)
        // The label ends the title and the number starts the text: one stream, as stored.
        XCTAssertEqual(row[0], "Bank account\n\n\(marker)\nthen Alice Wonderland brought passport \(marker)")
        let metadata = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(row[1].utf8)) as? [String: Any])
        let candidates = try XCTUnwrap(metadata["digest_entity_candidates"] as? [[String: Any]])
        XCTAssertFalse(candidates.isEmpty)
        for candidate in candidates {
            let range = NSRange(
                location: try XCTUnwrap(candidate["start_utf16"] as? Int),
                length: try XCTUnwrap(candidate["length_utf16"] as? Int)
            )
            XCTAssertEqual((row[0] as NSString).substring(with: range), candidate["surface"] as? String)
        }
    }

    func testUpdateMasksTags() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        let stored = try db.store(content: "an ordinary note", tags: ["a"], importance: 5, source: "mcp")
        try db.updateChunk(id: stored.chunkID, tags: ["passport \(id)"])
        XCTAssertEqual(
            try rows("SELECT tags FROM chunks WHERE id = '\(stored.chunkID)'"), [["[\"passport \(marker)\"]"]]
        )
    }

    // MARK: Tags

    func testATagListIsMaskedAsOneListLikePython() throws {
        let document = try XCTUnwrap(JSONSerialization.jsonObject(with: fixture("tags")) as? [String: Any])
        let cases = try XCTUnwrap(document["cases"] as? [[String: Any]])
        XCTAssertGreaterThan(cases.count, 10)
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        for golden in cases {
            let name = golden["name"] as? String ?? ""
            let tags = try XCTUnwrap(golden["input"] as? [String])
            let expected = try XCTUnwrap(golden["output"] as? [String])
            func stored(_ id: String) throws -> [String]? {
                let row = try XCTUnwrap(try rows("SELECT tags FROM chunks WHERE id = '\(id)'").first)
                return try JSONSerialization.jsonObject(with: Data(row[0].utf8)) as? [String]
            }
            let direct = try db.store(content: "direct \(name)", tags: tags, importance: 5, source: "mcp").chunkID
            XCTAssertEqual(try stored(direct), expected, "store: \(name)")
            try db.updateChunk(id: direct, tags: ["other"])
            try db.updateChunk(id: direct, tags: tags)
            XCTAssertEqual(try stored(direct), expected, "update: \(name)")
            _ = try db.queuePendingStore(
                content: "queued \(name)", tags: tags, importance: 5, source: "mcp", chunkID: "queued"
            )
            let line = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(try queue().utf8)) as? [String: Any])
            XCTAssertEqual(line["tags"] as? [String], expected, "queue: \(name)")
            XCTAssertEqual(db.flushPendingStores().count, 1)
            XCTAssertEqual(try stored("queued"), expected, "replay: \(name)")
            db.exec("DELETE FROM chunks")
        }
    }

    func testDigestMasksTheNamesItAddsAsTags() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        try db.insertEntity(id: "e1", type: "person", name: "Alice passport \(id)")
        db.exec("INSERT INTO kg_entity_aliases (alias, entity_id) VALUES ('Alice Wonderland', 'e1')")
        let result = try db.digest(content: "yesterday Alice Wonderland came by.")
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let row = try XCTUnwrap(try rows("SELECT tags, content FROM chunks WHERE id = '\(chunkID)'").first)
        XCTAssertEqual(row, ["[\"digest\",\"Alice passport \(marker)\"]", "yesterday Alice Wonderland came by."])
    }

    // MARK: The caller's model

    func testTheCallersModelIsMaskedInTheQueueAndOnEveryRoute() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        func model(_ chunkID: String) throws -> String? {
            let row = try XCTUnwrap(try rows("SELECT metadata FROM chunks WHERE id = '\(chunkID)'").first)
            return (try JSONSerialization.jsonObject(with: Data(row[0].utf8)) as? [String: Any])?["model"] as? String
        }
        let raw = "passport is \(id)", masked = "passport is \(marker)"
        guard case .stored(let direct) = try db.storeOrQueueWithinBudget(
            content: "direct", tags: [], importance: 5, source: "mcp", callerModel: raw
        ) else { return XCTFail("the store was queued") }
        XCTAssertEqual(try model(direct.chunkID), masked)

        _ = try db.queuePendingStore(
            content: "queued", tags: [], importance: 5, source: "mcp", chunkID: "queued", callerModel: raw
        )
        XCTAssertFalse(try queue().contains(id))
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertEqual(try model("queued"), masked)

        // A line whose mark covers content and tags only, as the mark says.
        let line: [String: Any] = [
            "content": "marked", "tags": [String](), "importance": 5, "source": "mcp",
            "chunk_id": "marked", "caller_model": raw, "numbers_masked": true,
        ]
        try (JSONSerialization.data(withJSONObject: line) + Data("\n".utf8))
            .write(to: tempDir.appendingPathComponent("pending-stores.jsonl"))
        XCTAssertTrue(db.flushPendingStores(excludingChunkIDs: ["marked"]).isEmpty)
        XCTAssertFalse(try queue().contains(id))
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertEqual(try model("marked"), masked)
    }

    func testAnOrdinaryCallersModelIsKept() throws {
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        _ = try db.queuePendingStore(
            content: "queued", tags: [], importance: 5, source: "mcp", chunkID: "queued", callerModel: "model-7-20261224"
        )
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertTrue(try rows("SELECT metadata FROM chunks")[0][0].contains("model-7-20261224"))
    }

    func testAVeryLongDigitRunIsHandled() {
        let run = String(repeating: "1 ", count: 200_000)
        XCTAssertEqual(PersonalNumberMask.mask("passport " + run), "passport " + run)
    }
}
