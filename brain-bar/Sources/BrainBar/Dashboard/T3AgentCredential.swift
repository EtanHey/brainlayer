import Darwin
import Foundation
import os

/// Reads and writes only BrainBar's own read-only bearer credential.
struct T3AgentCredential: Sendable {
    let t3Home: URL
    let file: URL

    func issue(executable: String? = nil, timeout: TimeInterval = 60) async throws {
        guard let executable = executable ?? ["/opt/homebrew/bin/t3", "/usr/local/bin/t3"]
            .first(where: FileManager.default.isExecutableFile(atPath:)) else {
            throw Failure.unavailable
        }
        let issued = try await Self.issue(executable: executable, base: t3Home.path, timeout: timeout)
        try save(issued)
    }

    func read() throws -> String? {
        let fd = open(file.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        if fd < 0, errno == ENOENT { return nil }
        guard fd >= 0 else { throw Failure.unavailable }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var attributes = stat()
        guard fstat(fd, &attributes) == 0, attributes.st_uid == geteuid(),
              attributes.st_mode & S_IFMT == S_IFREG, attributes.st_mode & 0o777 == 0o600,
              (1...4096).contains(attributes.st_size) else {
            throw Failure.unavailable
        }
        return try Self.parse(handle.read(upToCount: 4096) ?? Data())
    }

    private func save(_ token: String) throws {
        let directory = file.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temp = directory.appendingPathComponent(".t3-session-\(UUID().uuidString)")
        let fd = open(temp.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw Failure.unavailable }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer {
            try? handle.close()
            _ = unlink(temp.path)
        }
        guard fchmod(fd, 0o600) == 0 else { throw Failure.unavailable }
        try handle.write(contentsOf: Data(token.utf8))
        guard rename(temp.path, file.path) == 0 else { throw Failure.unavailable }
    }

    private static func issue(executable: String, base: String, timeout: TimeInterval) async throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = [
            "auth", "session", "issue", "--base-dir", base, "--subject", "mcp-client",
            "--scope", "orchestration:read", "--label", "BrainBar", "--ttl", "30d", "--token-only",
        ]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        return try await withCheckedThrowingContinuation { continuation in
            let pending = OSAllocatedUnfairLock(initialState: Optional(continuation))
            @Sendable func takeContinuation(ifRunning process: Process? = nil) -> CheckedContinuation<String, any Error>? {
                pending.withLock { continuation in
                    guard process?.isRunning != false else { return nil }
                    defer { continuation = nil }
                    return continuation
                }
            }

            process.terminationHandler = { process in
                let result = Result {
                    guard process.terminationStatus == 0 else { throw Failure.unavailable }
                    let data = try output.fileHandleForReading.read(upToCount: 4096) ?? Data()
                    return try parse(data)
                }
                takeContinuation()?.resume(with: result)
            }
            do {
                try process.run()
            } catch {
                process.terminationHandler = nil
                takeContinuation()?.resume(throwing: Failure.unavailable)
                return
            }

            let queue = DispatchQueue.global(qos: .utility)
            queue.asyncAfter(deadline: .now() + timeout) {
                guard let continuation = takeContinuation(ifRunning: process) else { return }
                if process.isRunning {
                    process.terminate()
                    queue.asyncAfter(deadline: .now() + .seconds(1)) {
                        if process.isRunning { _ = kill(process.processIdentifier, SIGKILL) }
                    }
                }
                continuation.resume(throwing: Failure.timedOut)
            }
        }
    }

    private static func parse(_ data: Data) throws -> String {
        guard let token = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .newlines),
              !token.isEmpty, token.utf8.allSatisfy({
                  (65...90).contains($0) || (97...122).contains($0) || (48...57).contains($0)
                      || "-._~+/=".utf8.contains($0)
              }) else {
            throw Failure.unavailable
        }
        return token
    }

    private enum Failure: Error { case unavailable, timedOut }
}
