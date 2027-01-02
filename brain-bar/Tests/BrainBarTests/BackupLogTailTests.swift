import XCTest
import os
@testable import BrainBar

final class BackupLogTailTests: XCTestCase {
    private let real = #"{"backup_log_provenance":"real","attempted_at":"2026-12-30T04:00:00Z","verified":true}"#

    private func fixture() throws -> URL {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".build.noindex")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let url = root.appendingPathComponent(UUID().uuidString)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    private func sources(_ url: URL, bytes: OSAllocatedUnfairLock<Int>) -> BrainBarBackupSources {
        let missing = url.appendingPathExtension("missing")
        return BrainBarBackupSources(
            paths: .init(launchAgents: missing, databaseLog: url, archiveLog: missing,
                         maintenanceLog: missing, snapshotDirectory: missing, archiveDirectory: missing),
            readFile: { path in
                guard path == url, let data = try? Data(contentsOf: path) else { return nil }
                bytes.withLock { $0 += data.count }
                return data
            }, listDirectory: { _ in [] }, isRegularFile: { _ in false })
    }

    private let pass = #"{"mode":"full","dry_run":false,"vacuum_after_bytes":1,"ts":"2026-01-01T00:00:00Z"}"#
    private let abort = #"{"mode":"full","dry_run":false,"backup_status":"חסר","ts":"2026-02-01T00:00:00Z"}"#

    private func compare(_ text: String, at url: URL, sizes: [Int]) throws {
        try Data(text.utf8).write(to: url)
        let original = BrainBarBackupSources(
            paths: .init(launchAgents: url, databaseLog: url, archiveLog: url, maintenanceLog: url,
                         snapshotDirectory: url, archiveDirectory: url),
            readFile: { path in path == url ? Data(text.utf8) : nil },
            listDirectory: { _ in [] }, isRegularFile: { _ in false })
        let now = Date()
        func rows(_ source: BrainBarBackupSources) -> [BrainBarBackupScheduleRow] {
            source.rows(now: now, calendar: .current, formatDate: { String($0.timeIntervalSince1970) })
        }
        let expected = rows(original)
        let evidence = original.maintenanceEvidence()
        for size in sizes {
            var subject = original
            subject.logTail = BackupLogTail(blockSize: size)
            XCTAssertEqual(rows(subject), expected, "block \(size) in \(text)")
            XCTAssertEqual(subject.maintenanceEvidence(), evidence, "block \(size) in \(text)")
        }
    }

    func testEveryBlockEdgeAndMixedRecords() throws {
        let url = try fixture()
        let small = "\n" + real + "\n" + pass + "\n\n" + abort
        try compare(small, at: url, sizes: Array(1...small.utf8.count))
        let records = [real, pass, abort, "{}", "", "bad", String(real.prefix(57)),
                       #"{"backup_log_provenance":"test","attempted_at":"2026-02-01T00:00:00Z"}"#,
                       #"{"mode":"full","dry_run":false,"vacuum_after_bytes":1}"#,
                       #"{"mode":"full","dry_run":true,"ts":"2026-02-01T00:00:00Z"}"#,
                       #"{"progress":1}"#]
        for separator in ["\n", "\r\n", "\r", "\u{2028}"] {
            for _ in 0..<16 {
                try compare(records.shuffled().joined(separator: separator), at: url, sizes: [7])
            }
        }
        for text in ["", "bad", "{}", pass + "\r\n", real + "\r\n\n", pass + "\n" + abort + "\n{"] {
            try compare(text, at: url, sizes: [1, 64])
        }
    }

    func testDamagedRowsAreSkippedOnEitherSide() throws {
        let url = try fixture()
        let broken = Data([0xff, 10])
        try (broken + Data((pass + "\n" + abort + "\n").utf8) + broken).write(to: url)
        let summary = BackupLogTail(blockSize: 3).read(url, kind: .weeklyMaintenance)
        XCTAssertTrue(summary.readable)
        XCTAssertNotNil(summary.run)
        XCTAssertTrue(summary.incomplete?.reason.contains("חסר") == true)
    }

    func testNoAnswerCachedAndWeeklyEvidenceSharesRead() throws {
        let url = try fixture()
        let bytes = OSAllocatedUnfairLock(initialState: 0)
        let tail = BackupLogTail(blockSize: 9) { count in bytes.withLock { $0 += count } }
        let data = Data(String(repeating: "{\"test\":true}\n", count: 200).utf8)
        try data.write(to: url)
        for _ in 0..<2 { XCTAssertNil(tail.read(url, kind: .databaseBackup).run) }
        XCTAssertEqual(bytes.withLock { $0 }, data.count)
        let weekly = Data((pass + "\n" + abort).utf8)
        try weekly.write(to: url)
        let missing = url.appendingPathExtension("absent")
        let source = BrainBarBackupSources(
            paths: .init(launchAgents: missing, databaseLog: missing, archiveLog: missing,
                         maintenanceLog: url, snapshotDirectory: missing, archiveDirectory: missing),
            readFile: { _ in nil }, listDirectory: { _ in [] }, isRegularFile: { _ in false }, logTail: tail)
        let rows = source.rows(now: Date(), calendar: .current, formatDate: { _ in "date" })
        XCTAssertTrue(rows[2].lastRun.contains("last attempt"))
        XCTAssertEqual(source.maintenanceEvidence().weeklyCompletion, .completed(BackupLogReader.isoDate("2026-01-01T00:00:00Z")!))
        XCTAssertEqual(bytes.withLock { $0 }, data.count + weekly.count)
    }

    func testGrowthCutAndReplacementBetweenBlocks() throws {
        let url = try fixture()
        let original = Data((pass + "\n" + abort).utf8)
        let replacement = Data((pass.replacingOccurrences(of: "2026", with: "2025")).utf8)
        for change in 0..<3 {
            try original.write(to: url)
            let fired = OSAllocatedUnfairLock(initialState: false)
            let tail = BackupLogTail(blockSize: 5) { _ in
                guard fired.withLock({ flag in defer { flag = true }; return !flag }) else { return }
                do {
                    if change == 0 {
                        let file = try FileHandle(forWritingTo: url)
                        defer { try? file.close() }
                        try file.seekToEnd()
                        try file.write(contentsOf: Data([10]) + replacement)
                    } else {
                        try replacement.write(to: url, options: change == 1 ? [] : .atomic)
                    }
                } catch { XCTFail("\(error)") }
            }
            let first = tail.read(url, kind: .weeklyMaintenance)
            // Atomic replacement leaves the original descriptor on the complete old file.
            XCTAssertEqual(first.run, BackupLogReader.lastRun(.weeklyMaintenance, log: change == 2 ? original : replacement))
            XCTAssertEqual(first.incomplete != nil, change == 2)
            let next = tail.read(url, kind: .weeklyMaintenance)
            XCTAssertEqual(next.run, BackupLogReader.lastRun(.weeklyMaintenance, log: replacement))
            XCTAssertNil(next.incomplete)
        }
    }

    func testRecentRunReadsLessThanOneMB() throws {
        let url = try fixture()
        let row = Data((real + String(repeating: " ", count: 3333 - real.utf8.count) + "\n").utf8)
        try Data().write(to: url)
        let file = try FileHandle(forWritingTo: url)
        for _ in 0..<18_000 { try file.write(contentsOf: row) }
        try file.close()
        let bytes = OSAllocatedUnfairLock(initialState: 0)
        var reader = sources(url, bytes: bytes)
        reader.logTail = BackupLogTail { count in bytes.withLock { $0 += count } }
        let rows = reader.rows(now: Date(), calendar: .current, formatDate: { _ in "today" })
        XCTAssertTrue(rows[0].lastRun.contains("today · verified"))
        XCTAssertGreaterThan(bytes.withLock { $0 }, 0)
        XCTAssertLessThan(bytes.withLock { $0 }, 1_000_000)
    }
}
