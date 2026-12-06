import Foundation
import XCTest
@testable import BrainBar

@MainActor
final class BrainBarScheduleTests: XCTestCase {
    func testSaveOnlyWritesTheEditedJobAndShowsReadback() async throws {
        let fixture = try ScheduleFixture()
        let runner = ScheduleRunner { arguments in
            if arguments == ["schedule", "list", "--schema", "2", "--json"] {
                return .init(terminationStatus: 0, stdout: fixture.list)
            }
            return .init(terminationStatus: 0, stdout: fixture.save)
        }
        let model = BrainBarScheduleModel(runner: runner)
        await model.load()
        let before = model.row(id: "backup-daily")?.time?.wireValue
        XCTAssertEqual(before, "16:30")
        model.editTime(id: "jsonl-backup", time: .init(hour: 16, minute: 30))
        XCTAssertEqual(runner.commands, [["schedule", "list", "--schema", "2", "--json"]])
        await model.save(id: "jsonl-backup")?.value
        XCTAssertEqual(runner.commands.dropFirst().map { $0 }, [
            ["schedule", "set", "jsonl-backup", "--schema", "2", "--time", "16:30", "--if-revision", "example-2", "--json"],
        ])
        XCTAssertEqual(model.row(id: "jsonl-backup")?.time?.wireValue, "16:31")
        XCTAssertEqual(model.row(id: "backup-daily")?.time?.wireValue, before)
    }
}

struct ScheduleFixture: Sendable {
    let list: String
    let save: String
    let stale: String

    init() throws {
        let url = try XCTUnwrap(Bundle.module.url(
            forResource: "per-job-schedule-v2-fixtures", withExtension: "json", subdirectory: "Fixtures/Schedule"
        ))
        let fixture = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        list = try Self.encode(XCTUnwrap(fixture["list"]))
        save = try Self.backupReply(XCTUnwrap(fixture["save"]), time: "16:31")
        stale = try Self.backupReply(XCTUnwrap(fixture["stale_save"]), time: "19:20")
    }

    func list(updating id: String, patch: [String: Any], extras: [[String: Any]] = []) throws -> String {
        var reply = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(list.utf8)) as? [String: Any])
        let jobs = try XCTUnwrap(reply["jobs"] as? [[String: Any]])
        reply["jobs"] = jobs.map { job in
            job["id"] as? String == id ? job.merging(patch, uniquingKeysWith: { _, new in new }) : job
        } + extras
        reply["safeguards"] = [["id": "wal-checkpoint-fallback", "interval_seconds": 900,
                                "reason": "Checks WAL size independently of the scheduled tidy."]]
        return try Self.encode(reply)
    }

    func reply(id: String, patch: [String: Any]) throws -> String {
        let reply = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(list.utf8)) as? [String: Any])
        let jobs = try XCTUnwrap(reply["jobs"] as? [[String: Any]])
        let job = try XCTUnwrap(jobs.first { $0["id"] as? String == id }).merging(patch, uniquingKeysWith: { _, new in new })
        return try Self.encode(["schema": 2, "status": "ok", "job": job])
    }

    private static func backupReply(_ reply: Any, time: String) throws -> String {
        var envelope = try XCTUnwrap(reply as? [String: Any])
        var job = try XCTUnwrap(envelope["job"] as? [String: Any])
        job["id"] = "jsonl-backup"
        job["title"] = "Back up sessions"
        job["time"] = time
        job["next_run"] = "2026-12-05T\(time):00+02:00"
        envelope["job"] = job
        return try encode(envelope)
    }

    static func encode(_ object: Any) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }
}

final class ScheduleRunner: BrainLayerCLIRunning, @unchecked Sendable {
    private let lock = NSLock()
    private let response: @Sendable ([String]) -> BrainLayerCLIResult?
    private var recorded: [[String]] = []

    init(_ response: @escaping @Sendable ([String]) -> BrainLayerCLIResult?) {
        self.response = response
    }

    var commands: [[String]] { lock.withLock { recorded } }

    func run(_ arguments: [String], timeout: TimeInterval) -> BrainLayerCLIResult? {
        lock.withLock { recorded.append(arguments) }
        return response(arguments)
    }
}
