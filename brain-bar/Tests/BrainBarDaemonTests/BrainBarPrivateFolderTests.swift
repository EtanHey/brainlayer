import Darwin
import XCTest
@testable import BrainBarDaemon

final class BrainBarPrivateFolderTests: XCTestCase {
    func testPrivateRootsAndOverrides() throws {
        let files = FileManager.default
        let home = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try files.createDirectory(at: home, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: home) }
        let data = home.appendingPathComponent(".local/share/brainlayer")
        let runtime = home.appendingPathComponent(".brainlayer")
        let shared = home.appendingPathComponent("shared")
        try files.createDirectory(at: shared, withIntermediateDirectories: false)
        XCTAssertEqual(chmod(shared.path, 0o755), 0)
        func start(_ parent: URL) {
            BrainBarDaemonMain.preparePrivateFolders(home: home, dbPath: parent.appendingPathComponent("brainlayer.db").path)
        }
        func mode(_ url: URL) throws -> Int {
            let attributes = try files.attributesOfItem(atPath: url.path)
            return try XCTUnwrap(attributes[.posixPermissions] as? NSNumber).intValue
        }

        start(shared)
        XCTAssertEqual(try mode(shared), 0o755)
        XCTAssertFalse(files.fileExists(atPath: data.path))
        start(data)
        XCTAssertEqual(try mode(data), 0o700)
        XCTAssertEqual(try mode(runtime), 0o700)
        XCTAssertEqual(chmod(data.path, 0o755), 0)
        XCTAssertEqual(chmod(runtime.path, 0o555), 0)
        let child = data.appendingPathComponent("logs")
        let file = child.appendingPathComponent("note")
        try files.createDirectory(at: child, withIntermediateDirectories: false)
        try Data("example".utf8).write(to: file)
        XCTAssertEqual(chmod(child.path, 0o755), 0)
        XCTAssertEqual(chmod(file.path, 0o644), 0)
        BrainBarDaemonMain.preparePrivateFolders(
            home: home, dbPath: data.appendingPathComponent("brainlayer.db").path, owner: geteuid() &+ 1
        )
        XCTAssertEqual(try mode(data), 0o755)
        XCTAssertEqual(try mode(runtime), 0o555)
        start(data)
        start(data)
        XCTAssertEqual(try mode(data), 0o700)
        XCTAssertEqual(try mode(runtime), 0o500)
        XCTAssertEqual(try mode(child), 0o755)
        XCTAssertEqual(try mode(file), 0o644)
        try files.removeItem(at: runtime)
        try files.createSymbolicLink(at: runtime, withDestinationURL: shared)
        start(data)
        XCTAssertEqual(try mode(shared), 0o755)
    }

    func testStatusFirstAndLinkedHome() throws {
        let files = FileManager.default
        let scratch = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let real = scratch.appendingPathComponent("real")
        let home = scratch.appendingPathComponent("alias")
        try files.createDirectory(at: real, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: scratch) }
        try files.createSymbolicLink(at: home, withDestinationURL: real)
        let root = home.appendingPathComponent(".local/share/brainlayer")
        let receipt = BrainBarUIStatusReceipt(renderedAt: Date(), dot: .green, source: "test",
            verdictEvaluatedAt: nil, reasons: [], appVersion: "test", gitCommit: "test")
        let target = root.appendingPathComponent("brainbar-ui-status.json")
        try receipt.write(to: target, home: home)
        func permissions() throws -> Int {
            let attributes = try files.attributesOfItem(atPath: root.path)
            return try XCTUnwrap(attributes[.posixPermissions] as? NSNumber).intValue
        }
        XCTAssertEqual(try permissions(), 0o700)
        XCTAssertEqual(chmod(root.path, 0o755), 0)
        try receipt.write(to: target, home: home)
        XCTAssertEqual(try permissions(), 0o755)
        BrainBarDaemonMain.preparePrivateFolders(home: home, dbPath: root.appendingPathComponent("brainlayer.db").path)
        XCTAssertEqual(try permissions(), 0o700)
    }
}
