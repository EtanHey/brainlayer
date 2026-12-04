import XCTest
@testable import BrainBar

@MainActor
final class BrainBarScheduleTests: XCTestCase {
    func testTimePickerShowsLaunchdReadbackInsteadOfRequestedTime() async throws {
        let runner = ScheduleRunner { arguments, _ in
            switch arguments {
            case ["schedule", "list", "--json"]:
                .init(terminationStatus: 0, stdout: """
                {"schema":1,"jobs":[\(Self.job(time: "14:00", nextRun: "2026-12-04T14:00:00+02:00"))]}
                """)
            case ["schedule", "set", "backup", "--time", "16:30", "--json"]:
                .init(terminationStatus: 0, stdout: """
                {"status":"ok","job":\(Self.job(time: "16:31", nextRun: "2026-12-04T16:31:00+02:00"))}
                """)
            default:
                nil
            }
        }
        let model = BrainBarScheduleModel(runner: runner, debounce: .zero)
        await model.load()
        XCTAssertEqual(model.rows.first?.time?.wireValue, "14:00")

        model.editTime(id: "backup", time: .init(hour: 16, minute: 30))
        XCTAssertEqual(model.rows.first?.time?.wireValue, "16:30")
        await model.waitForSave(id: "backup")
        XCTAssertEqual(model.rows.first?.time?.wireValue, "16:31")
        XCTAssertEqual(model.rows.first?.nextRun, ISO8601DateFormatter().date(from: "2026-12-04T16:31:00+02:00"))
    }

    nonisolated private static func job(time: String, nextRun: String) -> String {
        """
        {"id":"backup","label":"com.brainlayer.maintenance","title":"Maintenance and backups","enabled":true,"time":"\(time)","next_run":"\(nextRun)","editable":true,"source":"setting","reason":""}
        """
    }
}

private struct ScheduleRunner: BrainLayerCLIRunning {
    let response: @Sendable ([String], TimeInterval) -> BrainLayerCLIResult?

    func run(_ arguments: [String], timeout: TimeInterval) -> BrainLayerCLIResult? {
        response(arguments, timeout)
    }
}
