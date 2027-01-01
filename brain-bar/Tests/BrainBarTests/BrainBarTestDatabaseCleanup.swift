import Foundation
import XCTest
@testable import BrainBar

typealias BrainBarFixtureCleanupResult = FixtureShutdownResult

/// A router starts a queue scan and an entity refresh timer when attached.
/// Leave the database and directory intact if either still has work in flight.
func finishRoutedStoreFixture(
    _ router: MCPRouter, database: BrainDatabase, directory: URL, deadline: DispatchTime = .now() + 5
) -> FixtureShutdownResult {
    guard router.finishOwnedWorkForTesting(deadline: deadline) == .finished else { return .timedOut }
    database.close()
    removeStoreFixtureDirectory(directory)
    return .finished
}

func removeStoreFixtureDirectory(_ directory: URL, file: StaticString = #filePath, line: UInt = #line) {
    do {
        try FileManager.default.removeItem(at: directory)
    } catch {
        let files = (try? FileManager.default.subpathsOfDirectory(atPath: directory.path))?.sorted()
        XCTFail("Could not remove \(directory.path): \(error). Remaining files: \(files ?? ["<unreadable>"])",
                file: file, line: line)
    }
}

@discardableResult
func finishBrainBarSocketFixture(
    _ server: BrainBarServer,
    database: BrainDatabase,
    path: String,
    deadline: DispatchTime = .now() + 5
) -> BrainBarFixtureCleanupResult {
    guard server.stopAndDrainForTesting(deadline: deadline) == .finished else { return .timedOut }
    database.close()
    removeBrainBarTestDatabase(path)
    return .finished
}

/// Darwin Foundation can ignore TMPDIR; use the runner's explicit suite-owned root.
func brainBarTestTemporaryDirectory() -> URL {
    if let path = ProcessInfo.processInfo.environment["BRAINBAR_TEST_TMP_ROOT"] {
        return URL(fileURLWithPath: path, isDirectory: true)
    }
    return FileManager.default.temporaryDirectory
}

func brainBarTestTemporaryPath() -> String { brainBarTestTemporaryDirectory().path + "/" }

/// Remove only this fixture's database and its SQLite sidecars and store marker, after closing its connections.
func removeBrainBarTestDatabase(_ path: String, file: StaticString = #filePath, line: UInt = #line) {
    for suffix in ["", "-wal", "-shm", ".drain-seen"] {
        let ownedPath = path + suffix
        guard FileManager.default.fileExists(atPath: ownedPath) else { continue }
        do { try FileManager.default.removeItem(atPath: ownedPath) }
        catch { XCTFail("Unable to remove owned fixture \(ownedPath): \(error)", file: file, line: line) }
    }
}
