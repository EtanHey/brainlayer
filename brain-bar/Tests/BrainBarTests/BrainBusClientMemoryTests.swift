import Darwin
import Foundation
import XCTest
@testable import BrainBar

/// Memory audit, 10 Dec 2026: the installed M4 BrainBar held 23,729 `_NSJSONWriter`/`_NSJSONReader` pairs and as many
/// 4 KB `NSConcreteData` buffers (~110 MB) after 33 h, one per 5 s bus health tick. `BrainBusClientRun` wrapped a
/// single autorelease pool around a connection that lives for days, so every line's JSON temporaries waited for the
/// connection to end. This drives the real client over one long connection and measures what the lines leave behind.
final class BrainBusClientMemoryTests: XCTestCase {
    private var socketPath = ""
    private var listenFD: Int32 = -1

    override func setUpWithError() throws {
        let dir = ProcessInfo.processInfo.environment["BRAINBAR_TEST_SOCKET_DIR"] ?? "/tmp"
        socketPath = dir + "/brainbus-mem-\(getpid())-\(UInt32.random(in: 0..<UInt32.max)).sock"
        unlink(socketPath)
        listenFD = socket(AF_UNIX, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(listenFD, 0)
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = socketPath.utf8CString
        try XCTSkipIf(bytes.count > MemoryLayout.size(ofValue: addr.sun_path), "socket path too long")
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: bytes.count) { dest in
                bytes.withUnsafeBufferPointer { _ = memcpy(dest, $0.baseAddress!, $0.count) }
            }
        }
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(listenFD, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        XCTAssertEqual(bound, 0)
        XCTAssertEqual(Darwin.listen(listenFD, 4), 0)
    }

    override func tearDown() {
        if listenFD >= 0 { close(listenFD) }
        unlink(socketPath)
    }

    private static func mallocInUse() -> Int {
        var stats = malloc_statistics_t()
        malloc_zone_statistics(nil, &stats)
        return stats.size_in_use
    }

    /// One `notifications/brain-bus` line, as BrainBar's own bus writes a health tick.
    private static func healthTickLine(_ sequence: Int) throws -> Data {
        let params = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(BrainBusEvent.healthTick(openConnections: 1).withSequence(sequence)))
        var line = try JSONSerialization.data(withJSONObject: [
            "jsonrpc": "2.0", "method": "notifications/brain-bus", "params": params,
        ])
        line.append(0x0A)
        return line
    }

    private static func writeAll(_ fd: Int32, _ data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            var sent = 0
            while sent < raw.count {
                let n = write(fd, raw.baseAddress!.advanced(by: sent), raw.count - sent)
                if n > 0 { sent += n } else if n < 0 && errno == EINTR { continue } else { return false }
            }
            return true
        }
    }

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var value = 0
        func increment() { lock.withLock { value += 1 } }
        var count: Int { lock.withLock { value } }
    }

    private func waitFor(_ counter: Counter, toReach target: Int, file: StaticString = #filePath, line: UInt = #line) {
        let deadline = Date().addingTimeInterval(30)
        while counter.count < target, Date() < deadline { Thread.sleep(forTimeInterval: 0.01) }
        XCTAssertEqual(counter.count, target, "the client delivered every line", file: file, line: line)
    }

    func testLongConnectionDoesNotAccumulateEachLinesJSONTemporaries() throws {
        let warmup = 200
        let measured = 3_000
        let lines = try (0..<(warmup + measured)).map(Self.healthTickLine)

        // The fake bus: accept the client, read its watch command, then stream lines on demand over one connection.
        let accepted = DispatchSemaphore(value: 0)
        let sendMeasured = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        let serverClosed = DispatchSemaphore(value: 0)
        let listener = listenFD
        Thread.detachNewThread {
            let fd = accept(listener, nil, nil)
            guard fd >= 0 else { accepted.signal(); serverClosed.signal(); return }
            var byte: UInt8 = 0
            while read(fd, &byte, 1) == 1, byte != 0x0A {}
            accepted.signal()
            _ = Self.writeAll(fd, lines[0..<warmup].reduce(Data(), +))
            sendMeasured.wait()
            _ = Self.writeAll(fd, lines[warmup...].reduce(Data(), +))
            finished.wait()
            close(fd)
            serverClosed.signal()
        }

        let received = Counter()
        let client = BrainBusClient(socketPath: socketPath, reconnectDelay: 60)
        let clientClosed = DispatchSemaphore(value: 0)
        let consumer = Task.detached {
            for await _ in client.events() { received.increment() }
            clientClosed.signal()
        }
        // Both ends are closed before the test returns, so no descriptor is freed under a later test (socket tests
        // assert descriptor numbers).
        defer {
            consumer.cancel()
            finished.signal()
            XCTAssertEqual(clientClosed.wait(timeout: .now() + 10), .success, "the client stream finished")
            XCTAssertEqual(serverClosed.wait(timeout: .now() + 10), .success, "the fake bus closed its end")
        }

        XCTAssertEqual(accepted.wait(timeout: .now() + 10), .success, "the client connected")
        waitFor(received, toReach: warmup)
        let before = Self.mallocInUse()

        sendMeasured.signal()
        waitFor(received, toReach: warmup + measured)
        // Still on the same connection: anything a line autoreleased into the connection's pool is counted here.
        let grown = Self.mallocInUse() - before

        // Before the fix each line left a 4 KB buffer, its writer's 256 B buffer, the writer, the reader and the
        // parsed dictionaries behind: about 5 KB a line, ~15 MB for 3,000. After it, a line's temporaries free with
        // the read that carried it.
        let perLine = Double(grown) / Double(measured)
        print("brainbus-client-growth bytes=\(grown) per_line=\(String(format: "%.0f", perLine)) lines=\(measured)")
        XCTAssertLessThan(grown, 3 * 1_024 * 1_024,
                          "\(measured) lines on one connection grew the heap by \(grown) bytes (\(Int(perLine)) B a line)")
    }
}
