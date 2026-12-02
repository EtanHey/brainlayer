import Darwin
import Foundation
import os

final class BrainBarInstanceLock: @unchecked Sendable {
    enum AcquireError: Error, Equatable {
        case alreadyRunning
        case openFailed(String)
        case lockFailed(String)
    }

    private let fd: Int32
    private let lockPath: String
    private let releaseLock = OSAllocatedUnfairLock(initialState: false)

    private init(fd: Int32, lockPath: String) {
        self.fd = fd
        self.lockPath = lockPath
    }

    deinit {
        release()
    }

    static func acquire(lockPath: String) throws -> BrainBarInstanceLock {
        let directory = URL(fileURLWithPath: lockPath).deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let fd = open(lockPath, O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw AcquireError.openFailed(String(cString: strerror(errno)))
        }
        var transferred = false
        defer { if !transferred { close(fd) } }

        var info = stat()
        guard fstat(fd, &info) == 0 else {
            throw AcquireError.openFailed(String(cString: strerror(errno)))
        }
        guard info.st_mode & S_IFMT == S_IFREG,
              info.st_uid == geteuid(),
              info.st_nlink == 1,
              info.st_mode & 0o022 == 0 else {
            throw AcquireError.openFailed(
                "expected an owned, singly linked regular file without group or other write bits"
            )
        }

        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            let lockErrno = errno
            if lockErrno == EWOULDBLOCK {
                throw AcquireError.alreadyRunning
            }
            throw AcquireError.lockFailed(String(cString: strerror(lockErrno)))
        }

        var pidLine = "\(getpid())\n".data(using: .utf8) ?? Data()
        ftruncate(fd, 0)
        lseek(fd, 0, SEEK_SET)
        _ = pidLine.withUnsafeMutableBytes { ptr in
            write(fd, ptr.baseAddress, ptr.count)
        }
        fsync(fd)

        transferred = true
        return BrainBarInstanceLock(fd: fd, lockPath: lockPath)
    }

    func release() {
        let shouldRelease = releaseLock.withLock { released -> Bool in
            guard !released else { return false }
            released = true
            return true
        }
        guard shouldRelease else { return }
        flock(fd, LOCK_UN)
        close(fd)
    }
}
