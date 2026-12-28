import Darwin
import Foundation
import XCTest
import os
@testable import BrainBar
@testable import BrainBarLifecycle

final class SocketPeerTests: XCTestCase {
    private let refused = [SocketPeer { _ in getuid() &+ 1 }, SocketPeer { _ in nil }]

    func testReportsOnlyPeerChangesPerPath() {
        let lines = OSAllocatedUnfairLock(initialState: [String]())
        let uid = getuid()
        let peer = SocketPeer(report: { line in lines.withLock { $0.append(line) } }) { fd in
            fd < 0 ? nil : uid &+ uid_t(fd)
        }
        DispatchQueue.concurrentPerform(iterations: 2) { _ in
            XCTAssertFalse(peer.matchesUser(fd: 1, path: "a"))
        }
        XCTAssertFalse(peer.matchesUser(fd: 1, path: "b"))
        XCTAssertFalse(peer.matchesUser(fd: 2, path: "a"))
        XCTAssertFalse(peer.matchesUser(fd: -1, path: "a"))
        XCTAssertFalse(peer.matchesUser(fd: -1, path: "a"))
        XCTAssertTrue(peer.matchesUser(fd: 0, path: "a"))
        XCTAssertTrue(peer.matchesUser(fd: 0, path: "a"))
        XCTAssertTrue(peer.matchesUser(fd: 0, path: "b"))
        XCTAssertEqual(lines.withLock { $0 }, [
            "Socket peer refused path=\"a\" uid=\(uid) peer_uid=\(uid &+ 1)",
            "Socket peer refused path=\"b\" uid=\(uid) peer_uid=\(uid &+ 1)",
            "Socket peer refused path=\"a\" uid=\(uid) peer_uid=\(uid &+ 2)",
            "Socket peer refused path=\"a\" uid=\(uid) peer_uid=unknown",
            "Socket peer verified path=\"a\" uid=\(uid) peer_uid=\(uid)",
            "Socket peer verified path=\"b\" uid=\(uid) peer_uid=\(uid)",
        ])
    }

    func testRealPeerOnSameUserSocket() throws {
        var pair: [Int32] = [-1, -1]
        guard socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0 else { throw POSIXError(.EIO) }
        defer { close(pair[0]); close(pair[1]) }
        XCTAssertTrue(SocketPeer.system.matchesUser(fd: pair[0], path: "pair"))
    }

    func testWatchdogRejectsBeforePing() throws {
        for peer in refused {
            try withListener { path, listener in
                XCTAssertFalse(BrainBarLifecycleWatchdog.socketAnswersPing(path: path, timeout: 1, peer: peer))
                try assertClosedWithoutBytes(listener)
            }
        }
    }

    func testHelperRejectsBeforeSearch() throws {
        for peer in refused {
            try withListener { path, listener in
                let client = HybridSearchHelperClient(socketPath: path, dbPath: ":memory:", peer: peer)
                XCTAssertThrowsError(try client.sendRequest(method: "brain_search", arguments: ["query": "fixture"], timeout: 1)) {
                    guard case HybridSearchHelperError.connect(ECONNREFUSED) = $0 else {
                        return XCTFail("Expected a refused connection, got \($0)")
                    }
                }
                try assertClosedWithoutBytes(listener)
            }
        }
    }

    func testBusRejectsBeforeWatchAndReconnects() throws {
        for peer in refused {
            try withListener { path, listener in
                let client = BrainBusClient(socketPath: path, reconnectDelay: 0.1, peer: peer)
                let consumer = Task.detached {
                    for await _ in client.events() {}
                }
                defer { consumer.cancel() }
                try assertClosedWithoutBytes(listener)
                try assertClosedWithoutBytes(listener)
            }
        }
    }

    private func withListener(_ body: (String, Int32) throws -> Void) throws {
        let dir = ProcessInfo.processInfo.environment["BRAINBAR_TEST_SOCKET_DIR"] ?? "/tmp"
        let path = dir + "/peer-\(UUID().uuidString.prefix(12)).sock"
        let listener = socket(AF_UNIX, SOCK_STREAM, 0)
        guard listener >= 0 else { throw POSIXError(.EIO) }
        defer { close(listener) }
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: addr.sun_path) else { throw POSIXError(.ENAMETOOLONG) }
        withUnsafeMutableBytes(of: &addr.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(listener, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bound == 0 else { throw POSIXError(.EADDRINUSE) }
        defer { unlink(path) }
        guard listen(listener, 4) == 0 else { throw POSIXError(.EIO) }
        try body(path, listener)
    }

    private func assertClosedWithoutBytes(_ listener: Int32) throws {
        var waiting = pollfd(fd: listener, events: Int16(POLLIN), revents: 0)
        guard poll(&waiting, 1, 2000) == 1 else { throw POSIXError(.ETIMEDOUT) }
        let fd = accept(listener, nil, nil)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        defer { close(fd) }
        var closed = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        guard poll(&closed, 1, 2000) == 1 else { throw POSIXError(.ETIMEDOUT) }
        var byte: UInt8 = 0
        XCTAssertEqual(read(fd, &byte, 1), 0, "Expected EOF before any client bytes")
    }
}
