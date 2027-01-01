import Darwin
import Foundation
import os

/// One cache per set of menu sources. Only the three summaries survive a refresh.
final class BackupLogTail: Sendable {
    struct Summary: Sendable {
        var run: BackupRunReceipt?
        var incomplete: BackupIncompleteAttempt?
        var readable = false
        private var attemptDecided = false

        /// Visit a whole line, newest first. A completed pass with a bad timestamp
        /// still rules out older incomplete attempts, even though it cannot date a run.
        mutating func consume(_ data: Data, kind: BackupLogReader.Kind) -> Bool {
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return false }
            if kind == .weeklyMaintenance, !readable {
                readable = text.split(whereSeparator: \.isNewline).contains {
                    (try? JSONSerialization.jsonObject(with: Data($0.utf8))) is [String: Any]
                }
            }
            if run == nil, let row = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
                if kind == .weeklyMaintenance, !attemptDecided,
                   row["mode"] as? String == "full", row["dry_run"] as? Bool == false {
                    if BackupLogReader.isCompletedFullPass(row) {
                        attemptDecided = true
                    } else if let attempt = BackupLogReader.incomplete(row) {
                        incomplete = attempt
                        attemptDecided = true
                    }
                }
                run = BackupLogReader.receipt(kind, row)
            }
            return run != nil && (kind != .weeklyMaintenance || readable)
        }
    }

    private struct Stamp: Equatable {
        let device: dev_t
        let inode: ino_t
        let size: off_t
        let seconds: Int
        let nanos: Int

        init?(_ fd: Int32) {
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            device = info.st_dev
            inode = info.st_ino
            size = info.st_size
            seconds = info.st_mtimespec.tv_sec
            nanos = info.st_mtimespec.tv_nsec
        }
    }

    private let cache = OSAllocatedUnfairLock(initialState: [BackupLogReader.Kind: (Stamp, Summary)]())
    private let blockSize: Int
    private let didRead: @Sendable (Int) -> Void

    init(blockSize: Int = 64 * 1024, didRead: @escaping @Sendable (Int) -> Void = { _ in }) {
        precondition(blockSize > 0)
        self.blockSize = blockSize
        self.didRead = didRead
    }

    func read(_ url: URL, kind: BackupLogReader.Kind) -> Summary {
        // Retry one unstable snapshot. Never cache a failed or partial read.
        snapshot(url, kind: kind) ?? snapshot(url, kind: kind) ?? Summary()
    }

    private func snapshot(_ url: URL, kind: BackupLogReader.Kind) -> Summary? {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        guard let before = Stamp(fd) else { return nil }
        if let (stamp, result) = cache.withLock({ $0[kind] }), stamp == before { return result }
        guard let result = scan(fd, size: before.size, kind: kind), Stamp(fd) == before else { return nil }
        cache.withLock { $0[kind] = (before, result) }
        return result
    }

    private func scan(_ fd: Int32, size: off_t, kind: BackupLogReader.Kind) -> Summary? {
        var result = Summary()
        var end = size
        var buffer = [UInt8](repeating: 0, count: min(blockSize, Int(size)))
        var reversedLine = [UInt8]()
        var pendingLF = false
        while end > 0 {
            let count = min(buffer.count, Int(end))
            end -= off_t(count)
            var filled = 0
            while filled < count {
                let n = buffer.withUnsafeMutableBytes {
                    pread(fd, $0.baseAddress! + filled, count - filled, end + off_t(filled))
                }
                if n < 0 && errno == EINTR { continue }
                guard n > 0 else { return nil }
                filled += n
                didRead(n)
            }
            for byte in buffer.prefix(count).reversed() {
                // Swift split(separator: "\n") treats CRLF as one distinct Character.
                // Wait for the preceding byte even if it is in the next block.
                if pendingLF {
                    if byte == 13 {
                        reversedLine.append(10)
                    } else {
                        if result.consume(Data(reversedLine.reversed()), kind: kind) { return result }
                        reversedLine.removeAll(keepingCapacity: true)
                    }
                }
                pendingLF = byte == 10
                if !pendingLF { reversedLine.append(byte) }
            }
        }
        _ = result.consume(Data(reversedLine.reversed()), kind: kind)
        return result
    }
}
