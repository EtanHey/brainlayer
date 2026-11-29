import Darwin
import Foundation
import XCTest
@testable import BrainBar

/// Deliberate, read-only local profiling. Never runs against a real home in the normal suite.
final class IdleCPUMeasurementTests: XCTestCase {
    private func cpu(_ who: Int32) -> Double {
        var usage = rusage()
        getrusage(who, &usage)
        return Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
            + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1_000_000
    }

    private func measure(_ name: String, _ body: () throws -> Void) rethrows {
        for iteration in 1...10 {
            let wall = ProcessInfo.processInfo.systemUptime
            let own = cpu(RUSAGE_SELF), children = cpu(RUSAGE_CHILDREN)
            try body()
            print(String(format: "CPU_TIMING,%@,%d,%.6f,%.6f,%.6f", name, iteration,
                         ProcessInfo.processInfo.systemUptime - wall,
                         cpu(RUSAGE_SELF) - own, cpu(RUSAGE_CHILDREN) - children))
            fflush(stdout)
        }
    }

    func testReadOnlyRealSamplers() throws {
        guard ProcessInfo.processInfo.environment["BRAINBAR_MEASURE_REAL_HOME"] == "1" else {
            throw XCTSkip("Opt in explicitly to read-only real-home measurements")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        measure("transcripts") {
            let counts = AgentTranscriptActivity.count(home: home, now: Date())
            XCTAssertEqual(counts.count, 4)
        }
        measure("agents") {
            XCTAssertTrue(AgentActivityMonitor.live.sample().isMeasured)
        }
        try measure("dashboard") {
            let db = BrainDatabase(path: home.appendingPathComponent(".local/share/brainlayer/brainlayer.db").path,
                                   openConfiguration: .init(readOnly: true, runMigrations: false))
            defer { db.close() }
            db.reopenIfNeeded()
            let stats = try db.dashboardStats(activityWindowMinutes: 60, bucketCount: 12, includeSignalCoverage: false)
            XCTAssertGreaterThan(stats.chunkCount, 0)
        }
        measure("watcher") {
            switch LaunchctlWatcherProcessProbe().sample() {
            case .running, .absent: break
            case .failure, .ownerUnknown: XCTFail("Watcher process probe was unmeasurable")
            }
        }
        measure("cli-status") {
            let result = ProcessBrainLayerCLIRunner().run(["jobs", "component", "watch", "status"], timeout: 5)
            XCTAssertNotNil(result)
            XCTAssertEqual(result?.terminationStatus, 0)
            XCTAssertEqual(result?.timedOut, false)
        }
    }

}
