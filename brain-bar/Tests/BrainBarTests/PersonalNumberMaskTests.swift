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
    private var tempDir: URL!
    private var dbPath: String!

    private var body: String { "הטופס של דוגמה ת.ז \(id) בלשכה. Bank account \(account) is on file." }
    private var maskedBody: String { "הטופס של דוגמה ת.ז \(marker) בלשכה. Bank account \(marker) is on file." }

    override func setUpWithError() throws {
        tempDir = brainBarTestTemporaryDirectory()
            .appendingPathComponent("brainbar-numbers-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        dbPath = tempDir.appendingPathComponent("brainbar.db").path
        PersonalNumberMask.enabledForTesting = true
    }

    override func tearDownWithError() throws {
        PersonalNumberMask.enabledForTesting = nil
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

    func testGoldenFixtureMatchesPython() throws {
        let fixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/personal_numbers/golden.json")
        let cases = try JSONDecoder().decode(GoldenFile.self, from: Data(contentsOf: fixture)).cases
        XCTAssertGreaterThan(cases.count, 40)
        for golden in cases {
            // Scalars, not String ==: canonical equivalence would hide a difference.
            let masked = PersonalNumberMask.mask(golden.input)
            XCTAssertEqual(Array(masked.unicodeScalars), Array(golden.output.unicodeScalars), golden.name)
            XCTAssertEqual(PersonalNumberMask.mask(masked), masked, "second pass: \(golden.name)")
        }
    }

    func testOnlyLabelledTurnsItOnAndTheEnvironmentBeatsTheFile() {
        let home = URL(fileURLWithPath: "/synthetic-home")
        func enabled(_ environment: [String: String], file: String? = nil) -> Bool {
            PersonalNumberMask.isEnabled(environment: environment, home: home) { url in
                XCTAssertEqual(url.path, "/synthetic-home/.config/brainlayer/brainlayer.env")
                return file.map { Data($0.utf8) }
            }
        }
        let key = PersonalNumberMask.setting
        XCTAssertFalse(enabled([:]))
        XCTAssertTrue(enabled([key: "labelled"]))
        for value in ["", "off", "0", "1", "true", "all", "labeled"] { XCTAssertFalse(enabled([key: value]), value) }
        XCTAssertTrue(enabled([:], file: "OTHER=1\nexport \(key)=\"labelled\"\n"))
        XCTAssertFalse(enabled([:], file: "# \(key)=labelled\n"))
        XCTAssertFalse(enabled([key: "off"], file: "\(key)=labelled\n"))
    }

    func testOffStoresAndQueuesTheTextUnchanged() throws {
        PersonalNumberMask.enabledForTesting = nil
        XCTAssertFalse(PersonalNumberMask.isEnabled, "off is the default")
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

    func testAVeryLongDigitRunIsHandled() {
        let run = String(repeating: "1 ", count: 200_000)
        XCTAssertEqual(PersonalNumberMask.mask("passport " + run), "passport " + run)
    }
}
