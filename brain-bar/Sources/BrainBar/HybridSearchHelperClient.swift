import Foundation
import OSLog
import BrainBarLifecycle

struct HybridSearchResponse {
    let text: String
    let metadata: [String: Any]

    init(text: String, metadata: [String: Any] = [:]) {
        self.text = text
        self.metadata = metadata
    }
}

protocol HybridSearchClientProtocol: AnyObject, Sendable {
    func search(arguments: [String: Any]) throws -> HybridSearchResponse
}

protocol HybridSearchReadinessProviding: AnyObject, Sendable {
    var isReady: Bool { get }
    func startWarming()
}

final class HybridSearchHelperClient: HybridSearchClientProtocol, HybridSearchReadinessProviding, @unchecked Sendable {
    private static let logger = BrainBarLog.logger("hybrid-helper")
    private static let maxResponseBytes = 10 * 1024 * 1024
    private static let defaultSocketIOTimeout: TimeInterval = 60
    private static let defaultReadinessTimeout: TimeInterval = 180
    private static let defaultReadinessProbeInterval: TimeInterval = 0.25
    private static let defaultReadinessProbeTimeout: TimeInterval = 1
    private static let queueKey = DispatchSpecificKey<UUID>()
    private let socketPath: String
    private let peer: SocketPeer
    private let dbPath: String
    private let pythonExecutable: String
    private let environment: [String: String]
    private let updateRoot: String
    private let socketIOTimeout: TimeInterval
    private let readinessTimeout: TimeInterval
    private let readinessProbeInterval: TimeInterval
    private let readinessProbeTimeout: TimeInterval
    private let queue = DispatchQueue(label: "com.brainlayer.brainbar.hybrid-helper")
    private let queueID = UUID()
    private let stateLock = NSLock()
    private var process: Process?
    /// Set on `queue` by `stop()` and never cleared: a restarted server has its own client, and
    /// both use the same socket path.
    private var stopped = false
    private var ready = false
    private var lostHelper = false
    private var warming = false
    private let scheduleWarmupRetry: (DispatchQueue, TimeInterval, DispatchWorkItem) -> Void
    private let scheduleExitCheck: (DispatchQueue, TimeInterval, DispatchWorkItem) -> Void
    // Owned by queue. A search may warm immediately while the delayed item is pending.
    private var warmupRetry: DispatchWorkItem?
    private var fastRetryDeadline: DispatchTime?
    private var fastRetries = 0
    // Unlike update custody, an exit pause cannot be shortened by a search.
    private var restart: DispatchWorkItem?
    // Count consecutive short lives, including failed requests and replacement
    // timeouts. A handshake clears the loss signal, but only 300s clears this count.
    private var exitCount = 0
    private static let restartDelays: [TimeInterval] = [1, 5, 30, 60]
    private var retiring = false
    private var startedAt: TimeInterval = 0
    private let uptime: () -> TimeInterval
    private let logExit: (String) -> Void

    init(
        socketPath: String? = nil,
        dbPath: String,
        pythonExecutable: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        socketIOTimeout: TimeInterval = defaultSocketIOTimeout,
        readinessTimeout: TimeInterval = defaultReadinessTimeout,
        readinessProbeInterval: TimeInterval = defaultReadinessProbeInterval,
        readinessProbeTimeout: TimeInterval = defaultReadinessProbeTimeout,
        updateRoot: String = BrainBarKegLaunch.root,
        scheduleWarmupRetry: @escaping (DispatchQueue, TimeInterval, DispatchWorkItem) -> Void = {
            queue, delay, item in queue.asyncAfter(deadline: .now() + delay, execute: item)
        },
        scheduleExitCheck: @escaping (DispatchQueue, TimeInterval, DispatchWorkItem) -> Void = {
            queue, delay, item in queue.asyncAfter(deadline: .now() + delay, execute: item)
        },
        uptime: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
        logExit: @escaping (String) -> Void = { message in
            HybridSearchHelperClient.logger.error("\(message, privacy: .public)")
        },
        peer: SocketPeer = .system
    ) {
        self.socketPath = socketPath ?? Self.defaultSocketPath()
        self.peer = peer
        self.dbPath = dbPath
        self.pythonExecutable = pythonExecutable ?? Self.resolvePythonExecutable(environment: environment)
        self.environment = environment
        self.updateRoot = updateRoot
        self.scheduleWarmupRetry = scheduleWarmupRetry
        self.scheduleExitCheck = scheduleExitCheck
        self.uptime = uptime
        self.logExit = logExit
        self.socketIOTimeout = socketIOTimeout
        self.readinessTimeout = max(0.001, readinessTimeout)
        self.readinessProbeInterval = max(0.001, readinessProbeInterval)
        self.readinessProbeTimeout = max(0.001, readinessProbeTimeout)
        queue.setSpecific(key: Self.queueKey, value: queueID)
    }

    deinit {
        stop()
    }

    static func defaultSocketPath() -> String {
        "/tmp/brainbar-hybrid-\(ProcessInfo.processInfo.processIdentifier).sock"
    }

    static func resolvePythonExecutable(environment: [String: String]) -> String {
        if let explicit = environment["BRAINBAR_PYTHON"], !explicit.isEmpty {
            return explicit
        }
        if let virtualEnv = environment["VIRTUAL_ENV"], !virtualEnv.isEmpty {
            let candidate = "\(virtualEnv)/bin/python"
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        if let repoRoot = normalizedRepoRoot(environment: environment) {
            let candidate = "\(repoRoot)/.venv/bin/python"
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        // On a Homebrew install with no repo checkout, the bare `python3`/`python`
        // on PATH is the system interpreter (e.g. python3.14) that lacks the
        // `brainlayer` module — using it yields ModuleNotFoundError at warmup.
        // Prefer the formula venv, which has the package installed.
        if let venvPython = resolveHomebrewVenvPython(environment: environment) {
            return venvPython
        }
        if let python3 = findExecutable(named: "python3", path: environment["PATH"]) {
            return python3
        }
        if let python = findExecutable(named: "python", path: environment["PATH"]) {
            return python
        }
        return "/usr/bin/env"
    }

    static func resolvePythonPath(environment: [String: String]) -> String? {
        if let existing = environment["PYTHONPATH"], !existing.isEmpty {
            return existing
        }
        guard environment["BRAINLAYER_SOURCE_FALLBACK"] == "1" else {
            return nil
        }
        guard let repoRoot = normalizedRepoRoot(environment: environment) else {
            return nil
        }
        let sourcePath = "\(repoRoot)/src"
        guard FileManager.default.fileExists(atPath: sourcePath) else {
            return nil
        }
        return sourcePath
    }

    /// Resolve the brainlayer Homebrew formula venv python, which has the
    /// `brainlayer` package installed. Probes `$HOMEBREW_PREFIX` first (set in
    /// Homebrew shells / launchd plists), then the canonical Apple-Silicon and
    /// Intel prefixes so a clone works even when HOMEBREW_PREFIX is unset.
    static func resolveHomebrewVenvPython(environment: [String: String]) -> String? {
        var prefixes: [String] = []
        if let prefix = environment["HOMEBREW_PREFIX"],
           !prefix.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            prefixes.append(prefix)
        }
        prefixes.append(contentsOf: ["/opt/homebrew", "/usr/local"])
        for prefix in prefixes {
            let candidate = "\(prefix)/opt/brainlayer/libexec/venv/bin/python"
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    private static func normalizedRepoRoot(environment: [String: String]) -> String? {
        guard let raw = environment["BRAINLAYER_REPO_ROOT"],
              !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: raw).standardizedFileURL.path
    }

    private static func findExecutable(named name: String, path: String?) -> String? {
        let searchPath = path?.split(separator: ":").map(String.init) ?? []
        for dir in searchPath where !dir.isEmpty {
            let candidate = "\(dir)/\(name)"
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    // Tests can hold the termination callback until a search or stop has won the race.
    var processForTesting: Process? { queue.sync { process } }

    var isRunning: Bool {
        if DispatchQueue.getSpecific(key: Self.queueKey) == queueID {
            return process?.isRunning == true
        }
        return queue.sync {
            process?.isRunning == true
        }
    }

    var isReady: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return ready
    }

    func checkLaunchCustody() throws {
        try BrainBarKegLaunch.whileIdle(root: updateRoot) {}
    }

    var recoveryError: HybridSearchHelperError? {
        stateLock.withLock { lostHelper ? .notReady : nil }
    }

    private func markHelperLost() {
        stateLock.withLock {
            ready = false
            warming = true
            lostHelper = true
        }
    }

    func start() throws {
        try queue.sync {
            try startLocked()
        }
    }

    func startWarming() {
        guard markWarmingIfNeeded() else { return }
        queue.async { self.warmLocked() }
    }

    private func warmLocked(retrying: Bool = false) {
        guard !stopped else { setWarming(false); return }
        guard restart == nil else { return }
        do {
            try startLocked()
            pollReadinessLocked(until: .now() + readinessTimeout, yielding: retrying)
        } catch HybridSearchHelperError.notReady {
            // startLocked discovered an exit and already arranged the next warmup.
            return
        } catch let blocked as BrainBarKegLaunch.Blocked {
            Self.logger.notice("[BrainBar] Hybrid search warmup deferred: \(blocked.localizedDescription, privacy: .public)")
            setWarming(false)
            if blocked == .updating {
                scheduleRetryLocked()
            } else {
                cancelRetryLocked()
            }
        } catch {
            let reason = HybridSearchHelperError.loggable(error)
            Self.logger.error("[BrainBar] Hybrid search helper warmup failed: \(reason, privacy: .public)")
            stopLocked()
        }
    }

    private func scheduleRetryLocked() {
        guard warmupRetry == nil else { return }
        let now = DispatchTime.now()
        let deadline = fastRetryDeadline ?? (now + 600)
        fastRetryDeadline = deadline
        let fast = fastRetries < 300 && now < deadline
        if fast { fastRetries += 1 }
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.warmupRetry = nil
            guard !self.stopped, self.process?.isRunning != true, self.markWarmingIfNeeded() else { return }
            self.warmLocked(retrying: true)
        }
        warmupRetry = item
        scheduleWarmupRetry(queue, fast ? 2 : 60, item)
    }

    private func cancelRetryLocked() {
        warmupRetry?.cancel()
        warmupRetry = nil
        fastRetryDeadline = nil
        fastRetries = 0
    }

    /// Final: a second stop does nothing, and a start after it is refused.
    func stop() {
        if DispatchQueue.getSpecific(key: Self.queueKey) == queueID {
            stopForGoodLocked()
            return
        }
        queue.sync {
            stopForGoodLocked()
        }
    }

    private func stopForGoodLocked() {
        guard !stopped else { return }
        stopped = true
        stopLocked()
    }

    func search(arguments: [String: Any]) throws -> HybridSearchResponse {
        let profileQueryID = SearchProfileLogger.acceptedQueryID(arguments["_profile_query_id"])
            ?? (SearchProfileLogger.isEnabled ? SearchProfileLogger.newQueryID() : nil)
        let profileStartedAt = SearchProfileLogger.now()
        SearchProfileLogger.log(scope: "search.brainbar", step: "helper_rpc_start", queryID: profileQueryID)
        do {
            let response = try queue.sync {
                do {
                    try startLocked()
                } catch BrainBarKegLaunch.Blocked.updating {
                    scheduleRetryLocked()
                    throw BrainBarKegLaunch.Blocked.updating
                }
                guard isReady else {
                    throw HybridSearchHelperError.notReady
                }
                do {
                    return try send(arguments: arguments)
                } catch {
                    if let process, !process.isRunning {
                        exitedLocked(process)
                    } else if let process, Self.shouldRestartHelper(after: error) {
                        // EOF can beat Foundation's exit notification. Return the search
                        // error immediately, but give an exiting child time to report status.
                        markHelperLost()
                        let reason = HybridSearchHelperError.loggable(error)
                        let check = DispatchWorkItem { [weak self] in
                            guard let self, self.process === process else { return }
                            if process.isRunning {
                                self.retireAndRestartLocked(process, reason: reason)
                            } else {
                                self.exitedLocked(process)
                            }
                        }
                        scheduleExitCheck(queue, 0.1, check)
                    }
                    throw error
                }
            }
            SearchProfileLogger.log(
                scope: "search.brainbar",
                step: "helper_rpc_done",
                queryID: profileQueryID,
                durMS: SearchProfileLogger.durationMS(since: profileStartedAt)
            )
            return response
        } catch {
            SearchProfileLogger.log(
                scope: "search.brainbar",
                step: "helper_rpc_done",
                queryID: profileQueryID,
                durMS: SearchProfileLogger.durationMS(since: profileStartedAt),
                fields: ["error": HybridSearchHelperError.loggable(error)]
            )
            throw error
        }
    }

    private func stopLocked() {
        restart?.cancel()
        restart = nil
        cancelRetryLocked()
        setReady(false)
        setWarming(false)
        terminateLocked()
        process = nil
        retiring = false
        unlink(socketPath)
    }

    private func terminateLocked() {
        if let process, process.isRunning {
            process.terminate()
            Self.waitForProcessExit(process, timeout: 2.0)
            if process.isRunning {
                kill(process.processIdentifier, SIGKILL)
                Self.waitForProcessExit(process, timeout: 1.0)
            }
        }
    }

    private static func waitForProcessExit(_ process: Process, timeout: TimeInterval) {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if !process.isRunning {
                return
            }
            if kill(process.processIdentifier, 0) == -1 && errno == ESRCH {
                return
            }
            Thread.sleep(forTimeInterval: 0.01)
        }
    }

    private func retireAndRestartLocked(_ child: Process, reason: String) {
        let seconds = Int(max(0, uptime() - startedAt))
        logExit("[BrainBar] Hybrid search helper retired: \(reason) lived=\(seconds)s")
        retiring = true
        terminateLocked()
        // Keep ownership if termination outlasts both waits. The callback finishes retirement.
        if !child.isRunning { exitedLocked(child) }
    }

    private func exitedLocked(_ ended: Process) {
        guard !stopped, process === ended else { return }
        process = nil
        markHelperLost()
        let seconds = Int(max(0, uptime() - startedAt))
        if retiring {
            retiring = false
            unlink(socketPath)
        } else if ended.terminationReason == .exit && ended.terminationStatus == 75 {
            logExit("[BrainBar] Hybrid search helper stopped itself after a request that hung: exit=75 lived=\(seconds)s")
        } else {
            let kind = ended.terminationReason == .exit ? "exit" : "signal"
            logExit("[BrainBar] Hybrid search helper ended unexpectedly: \(kind)=\(ended.terminationStatus) lived=\(seconds)s")
        }

        exitCount = seconds >= 300 ? 0 : exitCount + 1
        guard exitCount <= Self.restartDelays.count else {
            if exitCount == Self.restartDelays.count + 1 {
                logExit("[BrainBar] Hybrid search helper stopped automatic restarts: count=\(exitCount)")
            }
            setWarming(false)
            return
        }
        let delay = Self.restartDelays[max(0, exitCount - 1)]
        let item = DispatchWorkItem { [weak self] in
            guard let self, !self.stopped else { return }
            self.restart = nil
            self.warmLocked(retrying: true)
        }
        restart = item
        scheduleWarmupRetry(queue, delay, item)
    }

    private func startLocked() throws {
        guard !stopped else { throw HybridSearchHelperError.stopped }
        guard restart == nil else { throw HybridSearchHelperError.notReady }
        if let process {
            if process.isRunning { return }
            exitedLocked(process)
            throw HybridSearchHelperError.notReady
        }

        setReady(false)
        try Self.validateSocketPath(socketPath)

        let proc = Process()
        if pythonExecutable == "/usr/bin/env" {
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            proc.arguments = [
                "python3",
                "-m",
                "brainlayer.brainbar_hybrid_helper",
                "--socket-path",
                socketPath,
                "--db-path",
                dbPath
            ]
        } else {
            proc.executableURL = URL(fileURLWithPath: pythonExecutable)
            proc.arguments = [
                "-m",
                "brainlayer.brainbar_hybrid_helper",
                "--socket-path",
                socketPath,
                "--db-path",
                dbPath
            ]
        }

        var env = environment
        // resolvePythonPath reads only PYTHONPATH, BRAINLAYER_SOURCE_FALLBACK, and BRAINLAYER_REPO_ROOT.
        env["BRAINLAYER_DB"] = dbPath
        if let pythonPath = Self.resolvePythonPath(environment: env) {
            env["PYTHONPATH"] = pythonPath
        }
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env
        proc.standardInput = Pipe()
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.standardError
        proc.terminationHandler = { [weak self] ended in
            self?.queue.async { [weak self] in self?.exitedLocked(ended) }
        }

        do {
            try BrainBarKegLaunch.whileIdle(root: updateRoot) {
                unlink(socketPath)
                try proc.run()
            }
            process = proc
            startedAt = uptime()
            cancelRetryLocked()
            NSLog("[BrainBar] Hybrid search helper started pid=%d socket=%@", proc.processIdentifier, socketPath)
        } catch let blocked as BrainBarKegLaunch.Blocked {
            throw blocked
        } catch {
            NSLog("[BrainBar] Failed to start hybrid search helper: %@", HybridSearchHelperError.loggable(error))
            process = nil
            throw HybridSearchHelperError.launch(String(describing: error))
        }
    }

    private func send(arguments: [String: Any]) throws -> HybridSearchResponse {
        let decoded = try sendRequest(method: "brain_search", arguments: arguments, timeout: socketIOTimeout)
        if let ok = decoded["ok"] as? Bool, !ok {
            throw HybridSearchHelperError.helperError(HybridSearchHelperError.helperErrorClass(fromResponse: decoded["error"]))
        }
        // A successful RPC can carry a failed search. NSNumber also bridges 1 to Bool.
        if let flag = decoded["isError"] as? NSNumber, CFGetTypeID(flag) == CFBooleanGetTypeID(), flag.boolValue {
            throw HybridSearchHelperError.helperError("SearchError")
        }
        guard let text = decoded["text"] as? String else {
            throw HybridSearchHelperError.invalidResponse
        }
        let metadata = decoded["metadata"] as? [String: Any] ?? [:]
        return HybridSearchResponse(text: text, metadata: metadata)
    }

    private func sendStatusProbeLocked() throws -> Bool {
        let decoded = try sendRequest(method: "status", arguments: nil, timeout: readinessProbeTimeout)
        guard let ok = decoded["ok"] as? Bool, ok else {
            return false
        }
        return decoded["ready"] as? Bool == true
    }

    func sendRequest(method: String, arguments: [String: Any]?, timeout: TimeInterval) throws -> [String: Any] {
        let fd = try connectWithRetry(timeout: timeout)
        defer { close(fd) }

        var payload: [String: Any] = ["method": method]
        if let arguments {
            payload["arguments"] = arguments
        }
        let data = try JSONSerialization.data(withJSONObject: payload)
        var framed = data
        framed.append(0x0A)
        try writeAll(fd: fd, data: framed)
        let responseData = try readLine(fd: fd)
        guard let decoded = try JSONSerialization.jsonObject(with: responseData) as? [String: Any] else {
            throw HybridSearchHelperError.invalidResponse
        }
        return decoded
    }

    private func pollReadinessLocked(until deadline: DispatchTime, yielding: Bool) {
        while DispatchTime.now() < deadline, let polled = process, polled.isRunning {
            // The socket may exist before accept is ready.
            if FileManager.default.fileExists(atPath: socketPath), (try? sendStatusProbeLocked()) == true {
                setReady(true)
                setWarming(false)
                Self.logger.notice("[BrainBar] Hybrid search helper ready: status handshake succeeded")
                return
            }
            if yielding {
                // An automatic retry must let stop and search through between probes.
                queue.asyncAfter(deadline: .now() + readinessProbeInterval) { [weak self] in
                    guard let self, !self.stopped else { return }
                    guard self.process === polled else { return }
                    self.pollReadinessLocked(until: deadline, yielding: true)
                }
                return
            }
            Thread.sleep(forTimeInterval: readinessProbeInterval)
        }
        if let process, !process.isRunning {
            exitedLocked(process)
            return
        }
        // A custody retry alone does not turn a first launch into a replacement.
        if recoveryError != nil, let process {
            retireAndRestartLocked(process, reason: "notReady")
        } else {
            Self.logger.error("[BrainBar] Hybrid search helper warmup failed: notReady")
            stopLocked()
        }
    }

    private func setReady(_ isReady: Bool) {
        stateLock.lock()
        ready = isReady
        if isReady { lostHelper = false }
        stateLock.unlock()
    }

    private func markWarmingIfNeeded() -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        if ready || warming {
            return false
        }
        warming = true
        return true
    }

    private func setWarming(_ isWarming: Bool) {
        stateLock.lock()
        warming = isWarming
        stateLock.unlock()
    }

    private func connectWithRetry(timeout: TimeInterval? = nil) throws -> Int32 {
        var lastErrno: Int32 = 0
        for attempt in 0..<50 {
            let fd = socket(AF_UNIX, SOCK_STREAM, 0)
            guard fd >= 0 else {
                throw HybridSearchHelperError.socket(errno)
            }
            do {
                try Self.configureNoSigpipe(fd: fd)
            } catch {
                close(fd)
                throw error
            }

            var addr = sockaddr_un()
            addr.sun_family = sa_family_t(AF_UNIX)
            let pathBytes = try Self.validateSocketPath(socketPath)
            withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: pathBytes.count) { dest in
                    for (index, byte) in pathBytes.enumerated() { dest[index] = byte }
                }
            }

            let rc = withUnsafePointer(to: &addr) { addrPtr in
                addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                    connect(fd, ptr, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            if rc == 0 {
                do {
                    guard peer.matchesUser(fd: fd, path: socketPath) else {
                        throw HybridSearchHelperError.connect(ECONNREFUSED)
                    }
                    try Self.configureSocketTimeouts(fd: fd, timeout: timeout ?? socketIOTimeout)
                    return fd
                } catch {
                    close(fd)
                    throw error
                }
            }
            lastErrno = errno
            close(fd)
            usleep(useconds_t(min(50_000 + attempt * 10_000, 250_000)))
        }
        throw HybridSearchHelperError.connect(lastErrno)
    }

    @discardableResult
    static func validateSocketPath(_ path: String) throws -> ContiguousArray<CChar> {
        let pathBytes = path.utf8CString
        let addr = sockaddr_un()
        guard pathBytes.count <= MemoryLayout.size(ofValue: addr.sun_path) else {
            throw HybridSearchHelperError.socketPathTooLong(path)
        }
        return ContiguousArray(pathBytes)
    }

    static func configureNoSigpipe(fd: Int32) throws {
        var nosigpipe: Int32 = 1
        if setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, socklen_t(MemoryLayout<Int32>.size)) != 0 {
            throw HybridSearchHelperError.configureSocket(errno)
        }
    }

    static func configureSocketTimeouts(fd: Int32, timeout: TimeInterval) throws {
        let boundedTimeout = max(timeout, 0.001)
        let seconds = Int(boundedTimeout)
        let microseconds = Int((boundedTimeout - Double(seconds)) * 1_000_000)
        var timeval = timeval(tv_sec: seconds, tv_usec: Int32(microseconds))
        let size = socklen_t(MemoryLayout<timeval>.size)

        if setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeval, size) != 0 {
            throw HybridSearchHelperError.configureSocket(errno)
        }
        if setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeval, size) != 0 {
            throw HybridSearchHelperError.configureSocket(errno)
        }
    }

    private static func shouldRestartHelper(after error: Error) -> Bool {
        guard let helperError = error as? HybridSearchHelperError else {
            return false
        }
        switch helperError {
        case .connect, .configureSocket, .write, .read, .responseTooLarge, .invalidResponse:
            return true
        case .socket, .socketPathTooLong, .launch, .helperError, .notReady, .stopped:
            return false
        }
    }

    private func writeAll(fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return }
            var written = 0
            while written < data.count {
                let count = write(fd, base.advanced(by: written), data.count - written)
                switch count {
                case ..<0:
                    if errno == EINTR { continue }
                    throw HybridSearchHelperError.write(errno)
                case 0:
                    throw HybridSearchHelperError.write(EPIPE)
                default:
                    written += count
                }
            }
        }
    }

    private func readLine(fd: Int32) throws -> Data {
        var result = Data()
        let bufferSize = 8192
        var buffer = [UInt8](repeating: 0, count: bufferSize)
        while true {
            let count = buffer.withUnsafeMutableBytes { rawBuffer in
                read(fd, rawBuffer.baseAddress, bufferSize)
            }
            if count <= Int.zero {
                if count == Int.zero { break }
                if errno == EINTR { continue }
                throw HybridSearchHelperError.read(errno)
            }

            let chunk = buffer[..<count]
            let newlineIndex = chunk.firstIndex(of: 0x0A)
            let endIndex = newlineIndex ?? count
            if endIndex > 0 {
                if result.count + endIndex > Self.maxResponseBytes {
                    throw HybridSearchHelperError.responseTooLarge(Self.maxResponseBytes)
                }
                result.append(contentsOf: buffer[..<endIndex])
            }
            if newlineIndex != nil {
                break
            }
        }
        guard !result.isEmpty else {
            throw HybridSearchHelperError.invalidResponse
        }
        return result
    }
}

enum HybridSearchHelperError: LocalizedError {
    case socket(Int32)
    case socketPathTooLong(String)
    case connect(Int32)
    case configureSocket(Int32)
    case write(Int32)
    case read(Int32)
    case launch(String)
    case responseTooLarge(Int)
    case invalidResponse
    case helperError(String)
    case notReady
    case stopped

    var errorDescription: String? {
        switch self {
        case .socket(let code):
            return "hybrid helper socket failed: errno \(code)"
        case .socketPathTooLong(let path):
            return "hybrid helper socket path too long: \(path)"
        case .connect(let code):
            return "hybrid helper connect failed: errno \(code)"
        case .configureSocket(let code):
            return "hybrid helper socket timeout configuration failed: errno \(code)"
        case .write(let code):
            return "hybrid helper write failed: errno \(code)"
        case .read(let code):
            return "hybrid helper read failed: errno \(code)"
        case .launch(let message):
            return "hybrid helper launch failed: \(message)"
        case .responseTooLarge(let limit):
            return "hybrid helper response exceeded \(limit) bytes"
        case .invalidResponse:
            return "hybrid helper returned an invalid response"
        case .helperError(let message):
            return "hybrid helper error: \(message)"
        case .notReady:
            return "hybrid helper is not ready"
        case .stopped:
            return "hybrid helper was stopped"
        }
    }

    /// The helper reports a failure as its Python exception class name. Anything
    /// that is not shaped like one (`ValueError`, `JSONDecodeError`) is replaced,
    /// because older helpers sent `str(exc)`, which can carry the query.
    static func helperErrorClass(fromResponse raw: Any?) -> String {
        guard let raw = raw as? String else { return "<missing>" }
        let scalars = Array(raw.unicodeScalars)
        let isASCIIAlnum: (Unicode.Scalar) -> Bool = { scalar in
            ("a"..."z").contains(scalar) || ("A"..."Z").contains(scalar) || ("0"..."9").contains(scalar)
        }
        guard (1...64).contains(scalars.count),
              let first = scalars.first, ("A"..."Z").contains(first),
              scalars.allSatisfy(isASCIIAlnum),
              raw.hasSuffix("Error") || raw.hasSuffix("Exception")
        else {
            return "<unrecognized>"
        }
        return raw
    }

    /// A fixed description for log sinks: the case name plus errno or size, never
    /// a message, path or foreign error's text. Non-helper errors log their type.
    static func loggable(_ error: Error) -> String {
        guard let helperError = error as? HybridSearchHelperError else {
            return String(describing: type(of: error))
        }
        switch helperError {
        case .socket(let code): return "socket(errno \(code))"
        case .socketPathTooLong: return "socketPathTooLong"
        case .connect(let code): return "connect(errno \(code))"
        case .configureSocket(let code): return "configureSocket(errno \(code))"
        case .write(let code): return "write(errno \(code))"
        case .read(let code): return "read(errno \(code))"
        case .launch: return "launch"
        case .responseTooLarge(let limit): return "responseTooLarge(\(limit))"
        case .invalidResponse: return "invalidResponse"
        case .helperError(let errorClass): return "helperError(\(helperErrorClass(fromResponse: errorClass)))"
        case .notReady: return "notReady"
        case .stopped: return "stopped"
        }
    }
}
