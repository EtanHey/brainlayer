// BrainBarServer.swift — Integrated socket server + MCP router + database.
//
// Owns:
// - Unix domain socket on /tmp/brainbar.sock
// - MCP Content-Length framing parser
// - JSON-RPC router
// - SQLite database (single-writer)

import BrainBarLifecycle
import Foundation
import SQLite3

#if DEBUG
enum FixtureShutdownResult: Equatable, Sendable {
    case finished
    case timedOut
}

func drainFixtureQueueForTesting(
    _ queue: DispatchQueue, deadline: DispatchTime,
    flags: DispatchWorkItemFlags = [], work: @escaping @Sendable () -> Void = {}
) -> FixtureShutdownResult {
    guard DispatchTime.now() < deadline else { return .timedOut }
    let completion = DispatchGroup()
    queue.async(group: completion, flags: flags, execute: work)
    return completion.wait(timeout: deadline) == .success ? .finished : .timedOut
}
#endif

final class BrainBarServer: @unchecked Sendable {
    static let requestQueueLabel = "com.brainlayer.brainbar.server"
    static let daemonHeartbeatQueueLabel = "com.brainlayer.brainbar.daemon-heartbeat"

    struct DatabaseRecoveryPolicy: Sendable, Equatable {
        let busyTimeoutMillis: Int32
        let initialRetryDelayMillis: UInt64
        let maximumRetryDelayMillis: UInt64

        init(
            busyTimeoutMillis: Int32 = 30_000,
            initialRetryDelayMillis: UInt64 = 1_000,
            maximumRetryDelayMillis: UInt64 = 30_000
        ) {
            self.busyTimeoutMillis = max(1, busyTimeoutMillis)
            self.initialRetryDelayMillis = max(1, initialRetryDelayMillis)
            self.maximumRetryDelayMillis = max(self.initialRetryDelayMillis, maximumRetryDelayMillis)
        }

        func nextDelay(after previousDelayMillis: UInt64?) -> UInt64 {
            guard let previousDelayMillis else { return initialRetryDelayMillis }
            return min(previousDelayMillis * 2, maximumRetryDelayMillis)
        }
    }

    private struct SubscriptionPayload: Encodable {
        let status: String
        let agentID: String
        let generation: Int
        let tags: [String]
        let lastDeliveredSeq: Int64
        let lastAckedSeq: Int64
        let unreadCount: Int

        enum CodingKeys: String, CodingKey {
            case status
            case agentID = "agent_id"
            case generation
            case tags
            case lastDeliveredSeq = "last_delivered_seq"
            case lastAckedSeq = "last_acked_seq"
            case unreadCount = "unread_count"
        }
    }

    private struct ChannelNotification: Encodable {
        let jsonrpc = "2.0"
        let method = "notifications/claude/channel"
        let params: Params

        struct Params: Encodable {
            let content: String
            let meta: Meta
        }

        struct Meta: Encodable {
            let chunkID: String
            let rowID: String
            let agentID: String
            let tags: String
            let importance: String

            enum CodingKeys: String, CodingKey {
                case chunkID = "chunk_id"
                case rowID = "rowid"
                case agentID = "agent_id"
                case tags
                case importance
            }
        }
    }

    private struct StoreResultPayload: Decodable {
        let chunkID: String
        let rowID: Int64

        enum CodingKeys: String, CodingKey {
            case chunkID = "chunk_id"
            case rowID = "rowid"
        }
    }

    private let socketPath: String
    private let dbPath: String
    private let providedDatabase: BrainDatabase?
    private let databaseRecoveryPolicy: DatabaseRecoveryPolicy
    private let instanceLockPath: String
    private static let queueKey = DispatchSpecificKey<UUID>()
    private let queue = DispatchQueue(label: BrainBarServer.requestQueueLabel, qos: .userInitiated)
    private let appendQueue = DispatchQueue(label: "com.brainlayer.brainbar.append", qos: .userInitiated)
    // Only the request queue counts submissions and takes completions. The file
    // writer can publish a result even while stop() occupies the request queue.
    private var pendingAppends = 0
    private let appendReady = NSCondition()
    private var completedAppends: [(Bool) -> Void] = [] // protected by appendReady
    private let pushDeliveryQueue = DispatchQueue(label: "com.brainlayer.brainbar.push-delivery", qos: .utility)
    // Pending marks belong to one server run, even when tests reuse the same database object.
    private final class DeliveryLifetime: Sendable {}
    private var deliveryLifetime: DeliveryLifetime?
    private let backupToolQueue = DispatchQueue(
        label: "com.brainlayer.brainbar.backup-tool",
        qos: .utility
    )
    /// brain_search runs here, one at a time as before. It can wait seconds for the helper and
    /// then for the fallback, and `queue` also accepts connections and answers `initialize`.
    private let searchQueue = DispatchQueue(label: "com.brainlayer.brainbar.search", qos: .userInitiated)
    private let daemonHeartbeatQueue = DispatchQueue(
        label: BrainBarServer.daemonHeartbeatQueueLabel,
        qos: .utility
    )
    private let queueID = UUID()
    private var listenFD: Int32 = -1
    private var listenSource: DispatchSourceRead?
    private var clients: [Int32: ClientState] = [:]
    private var router: MCPRouter!
    private var database: BrainDatabase!
    private var readDatabase: BrainDatabase?
    private var searchDatabase: BrainDatabase?
    private var hybridSearchHelperClient: HybridSearchHelperClient?
    private let providedHybridSearchClient: HybridSearchClientProtocol?
    private let enableHybridSearchHelper: Bool
    private let brainBus = BrainBusEventHub()
    private var brainBusQueueDepthEstimate = 0
    private var databaseRetryWorkItem: DispatchWorkItem?
    private var lastDatabaseRetryDelayMillis: UInt64?
    private var databaseOpenInProgress = false
    private var waitingForStore = false
    private var instanceLock: BrainBarInstanceLock?
    private var daemonHeartbeatTimer: DispatchSourceTimer?
    private var transportHealth: MCPTransportHealth?
    private let transportClock: MCPTransportClock
    private var transportHealthTimer: DispatchSourceTimer?
    private var backupToolCallInProgress = false
    private var deferredDisconnectedAgentIDs = Set<String>()
    var onDatabaseReady: (@Sendable (BrainDatabase) -> Void)?
    var onStartRejected: (@Sendable (String) -> Void)?
    var onDeferredBackupResponseDropped: (@Sendable (_ descriptorWasReused: Bool) -> Void)?
    var onClientAccepted: (@Sendable (Int32) -> Void)?
    var onClientDescriptorClosed: (@Sendable (Int32) -> Void)?
    /// How long shutdown waits for an in-flight pending-store drain. Read on `queue`.
    var pendingStoreDrainJoinTimeout: TimeInterval = MCPRouter.pendingStoreDrainJoinTimeout
#if DEBUG
    private let fixtureWork = DispatchGroup()
    private var fixtureStopping = false
    var beforeBackgroundPushForTesting: (@Sendable () -> Void)?
    var onPushBusyForTesting: (@Sendable () -> Void)?
    var beforeDatabaseOpenForTesting: (@Sendable () -> Void)?
    var onFixtureDrainStartedForTesting: (@Sendable () -> Void)?
    var onDisconnectedStoreLogForTesting: (@Sendable (String) -> Void)?
    /// The connection that answers brain_search, before any search can use it.
    var onSearchDatabaseOpenedForTesting: (@Sendable (BrainDatabase) -> Void)?

    func enqueueStoreDrainForTesting(_ work: @escaping @Sendable () -> Void) {
        queue.sync { router.enqueueStoreDrainForTesting(work) }
    }

    /// A timeout retains every unfinished DB owner; callers must not remove files.
    func stopAndDrainForTesting(deadline: DispatchTime = .now() + 5) -> FixtureShutdownResult {
        guard drainFixtureQueueForTesting(queue, deadline: deadline, work: {
            self.fixtureStopping = true
            self.onFixtureDrainStartedForTesting?()
            self.finishAppendsAndStopSources()
        }) == .finished else { return .timedOut }
        guard drainFixtureQueueForTesting(appendQueue, deadline: deadline) == .finished,
              drainFixtureQueueForTesting(backupToolQueue, deadline: deadline) == .finished,
              drainFixtureQueueForTesting(searchQueue, deadline: deadline) == .finished,
              drainFixtureQueueForTesting(pushDeliveryQueue, deadline: deadline) == .finished,
              (router?.finishOwnedWorkForTesting(deadline: deadline) ?? .finished) == .finished,
              fixtureWork.wait(timeout: deadline) == .success else { return .timedOut }
        // Only drained owners can reach handle closure. A timed-out caller still
        // retains its files if this finalizer finishes after the caller returns.
        guard drainFixtureQueueForTesting(queue, deadline: deadline, work: {
            self.finishCleanup()
            self.router = nil
        }) == .finished else { return .timedOut }
        // finishCleanup() only queues the search connection's close().
        return drainFixtureQueueForTesting(searchQueue, deadline: deadline)
    }
#endif
    /// Maximum EAGAIN retries before disconnecting a stalled client.
    /// Each retry sleeps 1ms; 50 retries keeps false-positive disconnects
    /// below the UI budget while still bounding serial-queue stalls.
    static let maxWriteRetries = 50
    /// Sent once, to the expanding connection only, after `expand_palette` widens its
    /// palette. `initialize` advertises `tools.listChanged`, so clients wait for this.
    static var toolsListChangedNotification: [String: Any] {
        ["jsonrpc": "2.0", "method": "notifications/tools/list_changed"]
    }
    private static let readOnlyBusyTimeoutMillis: Int32 = 250
    /// The router's measured budget (#1725). A separate literal here (0.8s since #416) silently
    /// overrode it: installed 1.5.94 served 0/20 live agent searches through hybrid.
    static let hybridSearchBudgetSeconds: TimeInterval = MCPRouter.defaultHybridSearchBudget
    static let hybridHelperSocketIOTimeoutSeconds: TimeInterval = 120
    /// Where this server's lifecycle and trace lines go besides unified logging.
    /// `.none` (tests, the UI target) writes no file at all; the daemon passes
    /// `.daemon()`. Neither file ever carries a request or response payload.
    struct Diagnostics {
        /// Flag-gated connection/framing trace (`BRAINBAR_DEBUG_LOG=1`).
        let debugLog: BrainBarLogFile?
        /// Always-on lifecycle trail: server starts.
        let lifecycleLog: BrainBarLogFile?
        /// The debug log path, tightened to 0600 at start even when the flag is
        /// off, because older builds left it 0644 with request bytes in it.
        let staleDebugLog: BrainBarLogFile?
        let transportHealthPath: String?
        let exportsTransportHealth: Bool

        static let none = Diagnostics(debugLog: nil, lifecycleLog: nil, staleDebugLog: nil, transportHealthPath: nil, exportsTransportHealth: false)

        static func daemon(
            environment: [String: String] = ProcessInfo.processInfo.environment,
            debugLogPath: String = BrainBarLog.debugLogPath,
            lifecycleLogPath: String = BrainBarLog.lifecycleLogPath
        ) -> Diagnostics {
            Diagnostics(
                debugLog: BrainBarLog.debugLogFile(environment: environment, path: debugLogPath),
                lifecycleLog: BrainBarLog.lifecycleLogFile(path: lifecycleLogPath),
                staleDebugLog: BrainBarLogFile(path: debugLogPath, maxBytes: BrainBarLog.debugLogMaxBytes),
                transportHealthPath: environment["BRAINLAYER_TRANSPORT_HEALTH_PATH"],
                exportsTransportHealth: true
            )
        }
    }

    private static let logger = BrainBarLog.logger("server")
    private let diagnostics: Diagnostics

    /// Appends to the debug log only when the flag is set. Callers pass fds,
    /// counts, framing states and `loggableMethod` names, never message content.
    private func trace(_ message: @autoclosure () -> String) {
        diagnostics.debugLog?.append(message())
    }

    private static let loggableMethods: Set<String> = [
        "initialize",
        "notifications/initialized",
        "notifications/cancelled",
        "tools/list",
        "tools/call",
        "resources/list",
        "prompts/list",
        "ping",
    ]

    /// A JSON-RPC method is client-chosen text, so only known protocol method
    /// names are ever logged.
    static func loggableMethod(_ request: [String: Any]) -> String {
        guard let method = request["method"] as? String else { return "<no method>" }
        return loggableMethods.contains(method) ? method : "<other>"
    }

    // Queue-confined. A ping can finish ahead of an earlier search. Keep IDs only until
    // delivery, and withhold timing if duplicate or invalid IDs make matching ambiguous.
    final class PendingAnswers {
        private var arrivals: [AnyHashable: TimeInterval] = [:]
        private var ambiguous = false
        private(set) var count = 0

        func receive(_ id: Any, at time: TimeInterval) {
            count += 1
            guard id is String || id is NSNumber, let key = id as? AnyHashable,
                  arrivals.updateValue(time, forKey: key) == nil else {
                ambiguous = true
                return
            }
        }

        func answered(_ id: Any) {
            count -= 1
            if let key = id as? AnyHashable, arrivals.removeValue(forKey: key) == nil { ambiguous = true }
            if count == 0 {
                arrivals.removeAll()
                ambiguous = false
            }
        }

        func longestMS(at time: TimeInterval) -> Int? {
            guard !ambiguous, arrivals.count == count, let first = arrivals.values.min() else { return nil }
            return Int(max(0, time - first) * 1000)
        }
    }

    struct ClientState {
        let connectedAt: TimeInterval
        let pending = PendingAnswers()
        var pendingRequests: Int { pending.count }
        var streamPeerClosed = false
        var searchesInFlight = 0
        var appending = false
        /// The client closed its sending side but still waits for search answers. `source` is
        /// suspended then, because end-of-file would fire it without pause.
        var finishedSending = false
        var source: DispatchSourceRead
        var framing: MCPFraming
        let paletteSession: MCPRouter.PaletteSession
        /// Whether this client uses Content-Length framing (LSP-style).
        /// false = newline-delimited JSON-RPC (Claude Code v2.1+).
        var usesContentLengthFraming: Bool = true
        var agentID: String?
        var subscriptionGeneration: Int?
        var subscribedTags: Set<String> = []
        var brainBusSubscriptionID: BrainBusEventHub.SubscriptionID?
    }

    private final class SendableBox<Value>: @unchecked Sendable {
        let value: Value

        init(_ value: Value) {
            self.value = value
        }
    }

    init(
        socketPath: String? = nil,
        dbPath: String? = nil,
        database: BrainDatabase? = nil,
        hybridSearchClient: HybridSearchClientProtocol? = nil,
        enableHybridSearchHelper: Bool = true,
        databaseRecoveryPolicy: DatabaseRecoveryPolicy = DatabaseRecoveryPolicy(),
        instanceLockPath: String? = nil,
        diagnostics: Diagnostics = .none,
        transportClock: MCPTransportClock = MCPTransportClock()
    ) {
        self.socketPath = socketPath ?? Self.defaultSocketPath()
        self.dbPath = dbPath ?? Self.defaultDBPath()
        providedDatabase = database
        providedHybridSearchClient = hybridSearchClient
        self.enableHybridSearchHelper = enableHybridSearchHelper
        self.databaseRecoveryPolicy = databaseRecoveryPolicy
        self.instanceLockPath = instanceLockPath ?? Self.defaultInstanceLockPath(socketPath: self.socketPath)
        self.diagnostics = diagnostics
        self.transportClock = transportClock
        queue.setSpecific(key: Self.queueKey, value: queueID)
    }

    static func defaultSocketPath() -> String {
        if let override = ProcessInfo.processInfo.environment["BRAINBAR_SOCKET_PATH"],
           !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return override
        }
        return "/tmp/brainbar.sock"
    }

    static func defaultDBPath() -> String {
        for key in ["BRAINBAR_DB_PATH", "BRAINLAYER_DB"] {
            if let override = ProcessInfo.processInfo.environment[key],
               !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return (override as NSString).expandingTildeInPath
            }
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return "\(home)/.local/share/brainlayer/brainlayer.db"
    }

    static func defaultInstanceLockPath(socketPath: String = defaultSocketPath()) -> String {
        "\(socketPath).lock"
    }

    func start() {
        queue.async { [weak self] in
            self?.startOnQueue()
        }
    }

    func stop() {
        queue.sync {
            self.cleanup()
        }
    }

    /// Without a socket no agent can reach the server, so the daemon must not stay up.
    /// `error` is the errno the caller read before any cleanup could change it.
    private func rejectStart(step: String, error: Int32) {
        let reason = "\(step) failed with errno \(error) (\(String(cString: strerror(error)))): \(socketPath)"
        NSLog("[BrainBar] Refusing to start: %@", reason)
        onStartRejected?(reason)
    }

    private func startOnQueue() {
        // First, before any early return: a stale debug log from an older build
        // is 0644 and holds request bytes, whether or not this start succeeds.
        diagnostics.staleDebugLog?.tightenExisting()
        do {
            instanceLock = try BrainBarInstanceLock.acquire(lockPath: instanceLockPath)
        } catch BrainBarInstanceLock.AcquireError.alreadyRunning {
            NSLog("[BrainBar] Another BrainBar instance owns %@. Exiting this server.", instanceLockPath)
            onStartRejected?("another BrainBar instance owns \(instanceLockPath)")
            return
        } catch {
            NSLog("[BrainBar] Failed to acquire single-instance lock %@: %@", instanceLockPath, String(describing: error))
            onStartRejected?("failed to acquire single-instance lock \(instanceLockPath): \(error)")
            return
        }
        startDaemonHeartbeatOnQueue()

        let ownedHybridClient: HybridSearchHelperClient?
        let hybridClient: HybridSearchClientProtocol?
        if let providedHybridSearchClient {
            ownedHybridClient = nil
            hybridClient = providedHybridSearchClient
        } else if providedDatabase == nil && enableHybridSearchHelper {
            let client = HybridSearchHelperClient(
                dbPath: dbPath,
                socketIOTimeout: Self.hybridHelperSocketIOTimeoutSeconds
            )
            ownedHybridClient = client
            hybridClient = client
        } else {
            ownedHybridClient = nil
            hybridClient = nil
        }

        // 1. Create router FIRST (no DB dependency).
        //    initialize + tools/list work without a database.
        router = MCPRouter(
            hybridSearchClient: hybridClient,
            hybridSearchBudget: Self.hybridSearchBudgetSeconds,
            dbPath: dbPath,
            onPendingStoresFlushed: { [weak self] flushedStores in
                guard let self else { return }
                self.queue.async { [weak self] in
#if DEBUG
                    self?.beforeBackgroundPushForTesting?()
#endif
                    self?.publishReplayedStores(flushedStores)
                }
            },
            receiptStore: BrainBarOperationReceipts(url: BrainBarOperationReceipts.fileURL(dbPath: dbPath))
        )

        // 2. Bind socket BEFORE database init.
        //    After a restart the socket must exist before Claude Code tries
        //    to connect via socat.  Connections queue in the listen backlog
        //    while the DB opens.
        unlink(socketPath)

        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            rejectStart(step: "socket()", error: errno)
            return
        }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = socketPath.utf8CString
        guard pathBytes.count <= MemoryLayout.size(ofValue: addr.sun_path) else {
            // Both numbers without the terminating NUL.
            let reason = "socket path is \(pathBytes.count - 1) bytes long, "
                + "the limit is \(MemoryLayout.size(ofValue: addr.sun_path) - 1): \(socketPath)"
            NSLog("[BrainBar] Refusing to start: %@", reason)
            close(fd)
            onStartRejected?(reason)
            return
        }
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: pathBytes.count) { dest in
                pathBytes.withUnsafeBufferPointer { src in
                    _ = memcpy(dest, src.baseAddress!, src.count)
                }
            }
        }

        let bindResult = withUnsafePointer(to: &addr) { addrPtr in
            addrPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { ptr in
                bind(fd, ptr, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bindResult == 0 else {
            let error = errno
            close(fd)
            rejectStart(step: "bind()", error: error)
            return
        }

        chmod(socketPath, 0o600)

        guard listen(fd, 16) == 0 else {
            let error = errno
            close(fd)
            unlink(socketPath)
            rejectStart(step: "listen()", error: error)
            return
        }

        listenFD = fd

        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
#if DEBUG
        let fixtureWork = self.fixtureWork
        fixtureWork.enter()
#endif
        source.setEventHandler { [weak self] in
            self?.acceptClient()
        }
        source.setCancelHandler { [weak self] in
#if DEBUG
            defer { fixtureWork.leave() }
#endif
            guard let self else { return }
            close(fd)
            listenFD = -1
        }
        source.resume()
        listenSource = source
        if diagnostics.exportsTransportHealth {
            let path = diagnostics.transportHealthPath ?? URL(fileURLWithPath: dbPath)
                .deletingLastPathComponent().appendingPathComponent("transport-health.json").path
            transportHealth = MCPTransportHealth(path: path, now: transportClock.now, uptime: transportClock.uptime)
            let timer = DispatchSource.makeTimerSource(queue: queue)
            timer.schedule(deadline: .now(), repeating: transportClock.publishInterval)
            timer.setEventHandler { [weak self] in
                guard let self else { return }
                transportHealth?.publish(dbPath: dbPath, inFlight: clients.values.reduce(0) { $0 + $1.pendingRequests },
                    persistentConnections: persistentConnectionCount)
            }
            timer.resume()
            transportHealthTimer = timer
        }

        NSLog("[BrainBar] Server listening on %@", socketPath)
        Self.logger.notice("SERVER STARTED pid=\(getpid(), privacy: .public) socket=\(self.socketPath, privacy: .private)")
        diagnostics.lifecycleLog?.append("SERVER STARTED — listening on \(socketPath) pid=\(getpid())")
        trace("SERVER STARTED — listening on \(socketPath)")

        if let ownedHybridClient {
            hybridSearchHelperClient = ownedHybridClient
        }

        // 3. NOW open the database (may take time on cold start with 8 GB file).
        //    Connections accepted above queue in the listen backlog.
        //    initialize / tools/list already work; tools/call returns a
        //    graceful error until the DB is ready.
        attemptDatabaseOpen()
    }

    private func attemptDatabaseOpen() {
#if DEBUG
        guard !fixtureStopping else { return }
#endif
        guard database == nil, !databaseOpenInProgress else { return }

        if let providedDatabase {
            finishDatabaseOpen(providedDatabase, readDatabase: providedDatabase, searchDatabase: providedDatabase)
            return
        }

        databaseOpenInProgress = true
        let dbPath = self.dbPath
        let busyTimeoutMillis = databaseRecoveryPolicy.busyTimeoutMillis
#if DEBUG
        let fixtureWork = self.fixtureWork
        fixtureWork.enter()
#endif
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
#if DEBUG
            self?.beforeDatabaseOpenForTesting?()
#endif
            let db = BrainDatabase(
                path: dbPath,
                openConfiguration: .init(
                    busyTimeoutMillis: busyTimeoutMillis,
                    runMigrations: false
                )
            )
            func openReader() -> BrainDatabase? {
                guard db.isOpen else { return nil }
                return BrainDatabase(
                    path: dbPath,
                    openConfiguration: .init(
                        busyTimeoutMillis: Self.readOnlyBusyTimeoutMillis,
                        readOnly: true
                    )
                )
            }
            let readDB = openReader()
            let searchDB = openReader()
#if DEBUG
            if let searchDB { self?.onSearchDatabaseOpenedForTesting?(searchDB) }
#endif
            self?.queue.async { [weak self] in
#if DEBUG
                defer { fixtureWork.leave() }
#endif
                self?.databaseOpenInProgress = false
                self?.finishDatabaseOpen(db, readDatabase: readDB, searchDatabase: searchDB)
            }
        }
    }

    private func finishDatabaseOpen(
        _ db: BrainDatabase,
        readDatabase readDB: BrainDatabase?,
        searchDatabase searchDB: BrainDatabase?
    ) {
        func closeOwned() {
            guard providedDatabase == nil else { return }
            searchDB?.close()
            readDB?.close()
            db.close()
        }
        guard listenSource != nil else {
            closeOwned()
            return
        }

        if db.isOpen, let readDB, readDB.isOpen, let searchDB, searchDB.isOpen {
            databaseRetryWorkItem?.cancel()
            databaseRetryWorkItem = nil
            lastDatabaseRetryDelayMillis = nil
            waitingForStore = false
            database = db
            deliveryLifetime = DeliveryLifetime()
            readDatabase = readDB
            searchDatabase = searchDB
            router.setDatabases(write: db, read: readDB, search: searchDB)
            hybridSearchHelperClient?.startWarming()
            onDatabaseReady?(db)
            brainBus.publish(.dbBusy(false))
            brainBus.publish(.queueDepth(brainBusQueueDepthEstimate))
            brainBus.publish(.enrichStatus("idle"))
            NSLog("[BrainBar] Database ready (%@)", dbPath)
            return
        }

        let lastOpenError = db.lastOpenError ?? readDB?.lastOpenError ?? searchDB?.lastOpenError
        waitingForStore = lastOpenError is BrainDatabase.MissingStore
        closeOwned()
        NSLog("[BrainBar] ⚠️ DATABASE FAILED TO OPEN — tools/call will return errors (%@)", dbPath)
        brainBus.publish(.dbBusy(true))
        scheduleDatabaseRetry(lastError: lastOpenError)
    }

    private func scheduleDatabaseRetry(lastError: Error?) {
        guard providedDatabase == nil, listenSource != nil, database == nil else { return }
        let delayMillis = databaseRecoveryPolicy.nextDelay(after: lastDatabaseRetryDelayMillis)
        lastDatabaseRetryDelayMillis = delayMillis
        databaseRetryWorkItem?.cancel()

        let workItem = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.databaseRetryWorkItem = nil
            self.attemptDatabaseOpen()
        }
        databaseRetryWorkItem = workItem

        let delaySeconds = Double(delayMillis) / 1_000
        NSLog(
            "[BrainBar] Scheduling database reopen retry in %.3fs after startup failure: %@",
            delaySeconds,
            String(describing: lastError)
        )
        queue.asyncAfter(deadline: .now() + delaySeconds, execute: workItem)
    }

    private func acceptClient() {
#if DEBUG
        guard !fixtureStopping else { return }
#endif
        let clientFD = accept(listenFD, nil, nil)
        guard clientFD >= 0 else {
            if errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR { transportHealth?.record(.acceptErrors) }
            return
        }
        transportHealth?.record(.connectionsAccepted)

        let flags = fcntl(clientFD, F_GETFL)
        _ = fcntl(clientFD, F_SETFL, flags | O_NONBLOCK)

        var nosigpipe: Int32 = 1
        if setsockopt(clientFD, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, socklen_t(MemoryLayout<Int32>.size)) != 0 {
            NSLog("[BrainBar] SO_NOSIGPIPE unavailable on accepted fd %d (errno %d)", clientFD, errno)
        }

        let readSource = DispatchSource.makeReadSource(fileDescriptor: clientFD, queue: queue)
#if DEBUG
        let fixtureWork = self.fixtureWork
        fixtureWork.enter()
#endif
        readSource.setEventHandler { [weak self] in
            self?.readFromClient(fd: clientFD)
        }
        readSource.setCancelHandler { [weak self] in
#if DEBUG
            defer { fixtureWork.leave() }
#endif
            close(clientFD)
            self?.onClientDescriptorClosed?(clientFD)
        }
        readSource.resume()

        clients[clientFD] = ClientState(
            connectedAt: transportClock.uptime(),
            source: readSource,
            framing: MCPFraming(),
            paletteSession: router.makePaletteSession()
        )
        onClientAccepted?(clientFD)
        NSLog("[BrainBar] Client connected (fd: %d)", clientFD)
        Self.logger.debug("client connected fd=\(clientFD, privacy: .public) clients=\(self.clients.count, privacy: .public)")
        trace("CLIENT CONNECTED fd=\(clientFD) (total clients: \(clients.count))")
    }

    private func readFromClient(fd: Int32) {
#if DEBUG
        guard !fixtureStopping else { return }
#endif
        guard clients[fd]?.appending == false else { return }
        var buf = [UInt8](repeating: 0, count: 65536)
        let n = read(fd, &buf, buf.count)

        if n <= 0 {
            if n == -1, errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR {
                return
            }
            let peerClosed = n == 0 ? !Self.peerIsStillOpen(fd) : errno == ECONNRESET
            if n < 0 { transportHealth?.record(.readErrors) }
            if n == 0, let state = clients[fd], state.searchesInFlight > 0, !peerClosed {
                clients[fd]?.finishedSending = true
                state.source.suspend()
                return
            }
            disconnectClient(fd: fd, peerClosed: peerClosed)
            return
        }

        guard var state = clients[fd] else { return }
        let arrival = transportClock.uptime()
        let incoming = Data(buf[0..<n])
        trace("RECV fd=\(fd) (\(incoming.count) bytes)")
        state.framing.append(incoming)

        let messages = state.framing.extractMessages()
        // BrainBus opens a notification stream; it has no JSON-RPC answer lifecycle.
        let before = state.pendingRequests
        for message in messages {
            guard let id = message["id"], !(id is NSNull), message["method"] as? String != "watch-brain-bus" else { continue }
            state.pending.receive(id, at: arrival)
        }
        let requests = state.pendingRequests - before
        if requests > 0 { transportHealth?.record(.requestsReceived, count: requests) }
        // Detect framing mode from first message extraction
        if !messages.isEmpty {
            state.usesContentLengthFraming = state.framing.lastExtractUsedContentLength
        }
        clients[fd] = state
        trace("EXTRACTED \(messages.count) messages from fd=\(fd) (framing=\(state.usesContentLengthFraming ? "content-length" : "newline-json"), buffer remaining: \(state.framing.bufferCount) bytes)")
        processMessages(messages[...], fd: fd)
    }

    private func processMessages(_ messages: ArraySlice<[String: Any]>, fd: Int32) {
        guard let state = clients[fd] else { return }
        for index in messages.indices {
            let msg = messages[index]
            let method = Self.loggableMethod(msg)
            trace("  MSG fd=\(fd): method=\(method)")
            // Include calls racing the first open, before the separate search,
            // backup and subscription routes. Keep initialize and tools/list live.
            if let call = parseToolCall(msg), call.name != "expand_palette" {
                let missing = database == nil && (waitingForStore ||
                    BrainDatabase.hasStoreMarker(dbPath) && BrainDatabase.storeFileMissing(dbPath))
                if call.name == "brain_store" {
                    let tail = messages[(index + 1)...]
                    handleStore(msg, arguments: call.arguments, fd: fd, missing: missing, tail: tail)
                    guard clients[fd]?.appending == false else { return }
                    continue
                }
                if missing {
                    guard let id = msg["id"], !(id is NSNull) else { continue }
                    let message = BrainDatabase.MissingStore(path: dbPath).localizedDescription
                    sendResponse(fd: fd, response: toolErrorResponse(id: id, message: message),
                                 useContentLength: state.usesContentLengthFraming)
                    if clients[fd] == nil { return }
                    continue
                }
            }
            if parseToolCall(msg)?.name == "brain_backup_vacuum_into" {
                handleBackupToolCallAsync(
                    fd: fd,
                    request: msg,
                    useContentLength: state.usesContentLengthFraming
                )
                trace("  DEFERRED response for method=\(method) to backup queue")
                continue
            }
            // During a backup snapshot handleMessage refuses searches, as it always has.
            if !backupToolCallInProgress, parseToolCall(msg)?.name == "brain_search" {
                handleSearchAsync(fd: fd, request: msg, useContentLength: state.usesContentLengthFraming)
                trace("  DEFERRED response for method=\(method) to search queue")
                continue
            }
            let paletteBeforeCall = parseToolCall(msg)?.name == "expand_palette"
                ? clients[fd]?.paletteSession
                : nil
            let paletteWasExpanded = paletteBeforeCall?.isExpanded() ?? true
            let response = handleMessage(fd: fd, request: msg)
            if !response.isEmpty {
                sendResponse(fd: fd, response: response, useContentLength: state.usesContentLengthFraming)
                trace("  SENT response for method=\(method)")
            } else {
                trace("  NO RESPONSE for method=\(method) (notification)")
            }
            // sendResponse may have called disconnectClient — stop processing
            if clients[fd] == nil { return }
            // The palette is connection-local, so only this client's tools/list changed.
            // Without this the client keeps its boot list and never sees gated tools.
            if !paletteWasExpanded,
               let paletteBeforeCall,
               clients[fd]?.paletteSession === paletteBeforeCall,
               paletteBeforeCall.isExpanded() {
                sendResponse(
                    fd: fd,
                    response: Self.toolsListChangedNotification,
                    useContentLength: state.usesContentLengthFraming
                )
                trace("  SENT notifications/tools/list_changed to fd=\(fd)")
                if clients[fd] == nil { return }
            }
        }
    }

    private func handleStore(
        _ request: [String: Any], arguments: [String: Any], fd: Int32, missing: Bool,
        tail: ArraySlice<[String: Any]>
    ) {
        guard let state = clients[fd] else { return }
        let session = state.paletteSession
        let notification = request["id"] == nil || request["id"] is NSNull
        guard !notification || missing else { return }
        var save = request
        if notification { save["id"] = 0 } // Save missing-store notifications without a wire reply.
        func deliver(_ receipt: [String: Any]) {
            if !self.isToolError(receipt) {
                self.publishStoredChunk(from: receipt, arguments: arguments)
            }
            if notification {
                if self.isToolError(receipt) { NSLog("[BrainBar] Could not queue store notification") }
                return
            }
            var response = receipt
            if missing, var result = response["result"] as? [String: Any], result["status"] as? String == "DEFERRED",
               var content = result["content"] as? [[String: String]], let text = content.first?["text"] {
                content[0]["text"] = text + " " + BrainDatabase.MissingStore(path: self.dbPath).localizedDescription
                result["content"] = content
                response["result"] = result
            }
            self.sendResponse(fd: fd, response: response, useContentLength: state.usesContentLengthFraming)
        }

        let submit: MCPRouter.SubmitAppend = { [self] write, finish in
            // Stop just this reader. Keep the already decoded tail ahead of any
            // later bytes, including EOF from a client that half-closed.
            clients[fd]?.appending = true
            state.source.suspend()
            pendingAppends += 1
            let completion = SendableBox { [self] (result: Result<BrainDatabase.QueueReceipt, Error>, stopping: Bool) in
                // The router records the outcome and schedules replay independently
                // of the socket. Only the original session can receive the reply.
                let receipt = finish(result)
                guard clients[fd]?.paletteSession === session else {
                    if case .failure = result {
                        let message = "brain_store append failed after client disconnected"
                        Self.logger.error("\(message, privacy: .public)")
#if DEBUG
                        onDisconnectedStoreLogForTesting?(message)
#endif
                    }
                    return
                }
                clients[fd]?.appending = false
                state.source.resume()
                deliver(receipt)
                if !stopping, clients[fd]?.paletteSession === session { processMessages(tail, fd: fd) }
            }
            appendQueue.async { [self] in
                let result = Result { try write() }
                appendReady.lock()
                completedAppends.append { stopping in completion.value(result, stopping) }
                appendReady.signal()
                appendReady.unlock()
                queue.async { [self] in finishAppend(stopping: false) }
            }
        }
        let response = router.handle(
            save, session: session, deferStoreForBackup: backupToolCallInProgress && !missing, submitAppend: submit
        )
        if !response.isEmpty { deliver(response) }
    }

    private func handleMessage(fd: Int32, request: [String: Any]) -> [String: Any] {
        let paletteSession = clients[fd]?.paletteSession
        if let toolCall = parseToolCall(request) {
            if backupToolCallInProgress, !canHandleDuringBackup(toolCall.name) {
                return [
                    "jsonrpc": "2.0",
                    "id": request["id"] as Any,
                    "error": [
                        "code": -32000,
                        "message": "BrainBar backup snapshot is in progress; retry this tool call shortly.",
                    ] as [String: Any],
                ]
            }
            switch toolCall.name {
            case "brain_subscribe":
                guard let paletteSession,
                      router.isToolExposed(toolCall.name, session: paletteSession) else {
                    return router.handle(request, session: paletteSession)
                }
                return handleSubscribeTool(fd: fd, id: request["id"], arguments: toolCall.arguments)
            case "brain_unsubscribe":
                guard let paletteSession,
                      router.isToolExposed(toolCall.name, session: paletteSession) else {
                    return router.handle(request, session: paletteSession)
                }
                return handleUnsubscribeTool(id: request["id"], arguments: toolCall.arguments)
            case "brain_ack":
                guard let paletteSession,
                      router.isToolExposed(toolCall.name, session: paletteSession) else {
                    return router.handle(request, session: paletteSession)
                }
                return handleAckTool(id: request["id"], arguments: toolCall.arguments)
            default:
                return router.handle(request, session: paletteSession)
            }
        }
        if let method = request["method"] as? String {
            switch method {
            case "watch-brain-bus":
                return handleWatchBrainBus(fd: fd)
            default:
                break
            }
        }
        return router.handle(request, session: paletteSession)
    }

    private func canHandleDuringBackup(_ toolName: String) -> Bool {
        if toolName == "expand_palette" { return true }
        // Production keeps reads on a separate SQLite connection. Do not allow
        // recall concurrently in injected/single-connection test topologies.
        return toolName == "brain_recall"
            && readDatabase != nil
            && database != nil
            && readDatabase !== database
    }

    /// Runs one search off the request queue and answers when it is done. JSON-RPC matches
    /// replies by id, so this client's later calls may be answered first.
    private func handleSearchAsync(fd: Int32, request: [String: Any], useContentLength: Bool) {
        guard let router, let session = clients[fd]?.paletteSession else { return }
        clients[fd]?.searchesInFlight += 1
        // Nothing on `searchQueue` touches the writable connection: a backup holds it for minutes.
        let unread = router.unreadSearch(arguments: parseToolCall(request)?.arguments ?? [:])
        let requestBox = SendableBox(request)
        searchQueue.async { [weak self] in
            // Nobody is waiting for it any more; the next client's search should not have to. The peer
            // comes first: if the descriptor was closed or reused, this session is already marked.
            guard Self.peerIsStillOpen(fd), !session.isDisconnected else {
                self?.queue.async { self?.dropSearch(of: session, on: fd) }
                return
            }
            let responseBox = SendableBox(router.handle(requestBox.value, session: session, unread: unread))
            self?.queue.async { [weak self] in
                // The descriptor may already belong to another client.
                guard let self, clients[fd]?.paletteSession === session else { return }
                clients[fd]?.searchesInFlight -= 1
                if !responseBox.value.isEmpty,
                   sendResponse(fd: fd, response: responseBox.value, useContentLength: useContentLength) {
                    trace("  SENT async response for brain_search")
                    if let unread { recordDelivery(of: unread, to: fd) }
                }
                if let state = clients[fd], state.finishedSending, state.searchesInFlight == 0 {
                    disconnectClient(fd: fd)
                }
            }
        }
    }

    /// A client that stopped sending has its source suspended, so nothing else reports that it left.
    /// Any other client is left to its source, which may still have input to read.
    private func dropSearch(of session: MCPRouter.PaletteSession, on fd: Int32) {
        guard clients[fd]?.paletteSession === session else { return }
        clients[fd]?.searchesInFlight -= 1
        if clients[fd]?.finishedSending == true { disconnectClient(fd: fd, peerClosed: true) }
    }

    /// Records what an unread search delivered, if the subscriber still belongs to this connection.
    /// The mark is left out during a backup, and when another writer is in the way: this queue
    /// must not wait for either.
    private func recordDelivery(of unread: MCPRouter.UnreadSearch, to fd: Int32) {
        guard unread.deliveredThrough > 0, !backupToolCallInProgress,
              clients[fd]?.agentID == unread.agentID,
              let subscriber = try? unread.subscriber.get() else { return }
        do {
            try database?.recordDelivery(
                agentID: unread.agentID,
                generation: subscriber.generation,
                seq: unread.deliveredThrough
            )
        } catch {
            NSLog("[BrainBar] Delivered mark not recorded: %@", error.localizedDescription)
        }
    }

    /// Tells a client that only stopped sending (a one-shot call through a pipe) from one that is
    /// gone: a read returns end-of-file for both, but a closed peer no longer has a pid.
    private static func peerIsStillOpen(_ fd: Int32) -> Bool {
        var pid: pid_t = 0
        var size = socklen_t(MemoryLayout<pid_t>.size)
        return getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &size) == 0
    }

    private static func cancelSource(of state: ClientState) {
        state.source.cancel()
        // A suspended source never runs its cancel handler, which closes the descriptor.
        if state.finishedSending || state.appending { state.source.resume() }
    }

    /// VACUUM INTO can run for minutes on the production database. It must not
    /// occupy the serial socket queue: initialize, tools/list, and lightweight
    /// protocol calls are fleet liveness, even while a scheduled backup runs.
    private func handleBackupToolCallAsync(
        fd: Int32,
        request: [String: Any],
        useContentLength: Bool
    ) {
        guard !backupToolCallInProgress else {
            let response: [String: Any] = [
                "jsonrpc": "2.0",
                "id": request["id"] as Any,
                "error": [
                    "code": -32000,
                    "message": "A BrainBar backup snapshot is already in progress.",
                    // #1413 structured busy contract: rejected before admission, so
                    // nothing was written and the running snapshot was not stopped.
                    "data": [
                        "brainlayer_error_code": "backup_snapshot_busy",
                        "admitted": false,
                    ] as [String: Any],
                ] as [String: Any],
            ]
            sendResponse(fd: fd, response: response, useContentLength: useContentLength)
            return
        }
        guard let paletteSession = clients[fd]?.paletteSession else { return }

        router.backupSnapshotStarted()
        backupToolCallInProgress = true
        let requestBox = SendableBox(request)
        backupToolQueue.async { [weak self] in
            guard let self else { return }
            let responseBox = SendableBox(
                self.router.handle(requestBox.value, session: paletteSession)
            )
            self.queue.async { [weak self] in
                guard let self else { return }
                self.backupToolCallInProgress = false
                self.router.backupSnapshotFinished()
                self.router.scheduleDrainAfterBackup()
                self.flushDeferredSubscriberDisconnects()
                guard self.clients[fd]?.paletteSession === paletteSession else {
                    self.onDeferredBackupResponseDropped?(self.clients[fd] != nil)
                    return
                }
                self.sendResponse(fd: fd, response: responseBox.value, useContentLength: useContentLength)
                self.trace("  SENT async response for brain_backup_vacuum_into")
            }
        }
    }

    @discardableResult
    private func sendResponse(fd: Int32, response: [String: Any], useContentLength: Bool = true) -> Bool {
        let framed: Data
        if useContentLength {
            guard let data = try? MCPFraming.encode(response) else { return false }
            framed = data
        } else {
            // Newline-delimited JSON-RPC (Claude Code v2.1+ / MCP 2025-11-25)
            guard let jsonData = Self.encodeRawJSONResponse(response) else { return false }
            var data = jsonData
            data.append(0x0A) // trailing \n
            framed = data
        }
        let delivered = framed.withUnsafeBytes { ptr in
            var totalWritten = 0
            var eagainRetries = 0
            while totalWritten < framed.count {
                let n = write(fd, ptr.baseAddress!.advanced(by: totalWritten), framed.count - totalWritten)
                if n < 0 {
                    if errno == EAGAIN || errno == EWOULDBLOCK {
                        eagainRetries += 1
                        if eagainRetries > Self.maxWriteRetries {
                            NSLog("[BrainBar] ⚠️ Write stalled on fd %d after %d EAGAIN retries (%d ms) — disconnecting dead client", fd, eagainRetries, eagainRetries - 1)
                            transportHealth?.record(.writeErrors)
                            disconnectClient(fd: fd)
                            return false
                        }
                        usleep(1000) // 1 ms
                        continue
                    }
                    let error = errno
                    NSLog("[BrainBar] Write error on fd %d: errno %d", fd, error)
                    transportHealth?.record(.writeErrors)
                    disconnectClient(fd: fd, peerClosed: error == EPIPE || error == ECONNRESET)
                    return false
                }
                if n == 0 {
                    NSLog("[BrainBar] Write returned 0 on fd %d — peer closed", fd)
                    transportHealth?.record(.writeErrors)
                    disconnectClient(fd: fd)
                    return false
                }
                totalWritten += n
                eagainRetries = 0 // reset on successful partial write
            }
            return true
        }
        if delivered, let id = response["id"], !(id is NSNull),
           let state = clients[fd], state.pendingRequests > 0 {
            state.pending.answered(id)
            transportHealth?.record(.requestsAnswered)
        }
        return delivered
    }

    private func writeFramedData(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { ptr in
            var totalWritten = 0
            var eagainRetries = 0
            while totalWritten < data.count {
                let n = write(fd, ptr.baseAddress!.advanced(by: totalWritten), data.count - totalWritten)
                if n < 0 {
                    if errno == EAGAIN || errno == EWOULDBLOCK {
                        eagainRetries += 1
                        if eagainRetries > Self.maxWriteRetries {
                            transportHealth?.record(.writeErrors)
                            return false
                        }
                        usleep(1000)
                        continue
                    }
                    clients[fd]?.streamPeerClosed = errno == EPIPE || errno == ECONNRESET
                    transportHealth?.record(.writeErrors)
                    return false
                }
                if n == 0 {
                    transportHealth?.record(.writeErrors)
                    return false
                }
                totalWritten += n
                eagainRetries = 0
            }
            return true
        }
    }

    private func sendBrainBusFrame(fd: Int32, data: Data) -> Bool {
        if DispatchQueue.getSpecific(key: Self.queueKey) == queueID {
            guard clients[fd] != nil else { return false }
            return writeFramedData(fd: fd, data: data)
        }
        return queue.sync {
            guard clients[fd] != nil else { return false }
            return writeFramedData(fd: fd, data: data)
        }
    }

    private func handleWatchBrainBus(fd: Int32) -> [String: Any] {
        guard var client = clients[fd] else { return [:] }
        if let existing = client.brainBusSubscriptionID {
            brainBus.unsubscribeSynchronously(existing)
        }

        let useContentLength = client.usesContentLengthFraming
        let subscription = brainBus.subscribe { [weak self] event in
            guard let self else { return false }
            guard let response = self.brainBusNotification(event: event) else { return true }
            let framed: Data
            do {
                if useContentLength {
                    framed = try MCPFraming.encode(response)
                } else {
                    var data = try MCPFraming.encodeJSONResponse(response)
                    data.append(0x0A)
                    framed = data
                }
            } catch {
                return true
            }

            let delivered = self.sendBrainBusFrame(fd: fd, data: framed)
            if !delivered {
                self.queue.async { [weak self] in
                    self?.disconnectClient(fd: fd)
                }
            }
            return delivered
        }

        client.brainBusSubscriptionID = subscription
        clients[fd] = client
        brainBus.publish(.dbBusy(database == nil))
        brainBus.publish(.queueDepth(brainBusQueueDepthEstimate))
        brainBus.publish(.enrichStatus("idle"))
        brainBus.publish(.healthTick(openConnections: clients.count))
        return [:]
    }

    private static let claudeExtensionRawChunkLimit = 8192

    /// Floor for a truncated tool description. A description is the tool's
    /// contract with the agent ("The rules for agents USING it live in the tool
    /// descriptions" — AGENTS.md), so it is the LAST thing the raw-line encoder
    /// gives up: annotations and inputSchema prose go first, and a description is
    /// truncated-with-notice rather than removed. Issue #726.
    private static let minimumRawToolDescriptionLength = 48

    /// Marker appended to a description the raw-line encoder had to shorten, so a
    /// truncated contract never reads as a complete one.
    private static let rawToolDescriptionTruncationMarker = "…[truncated]"

    /// Internal (not private) so the compaction ladder can be exercised directly on
    /// payloads larger than the real palette — the wire tests cover the shipped
    /// palettes, this covers the rung a future tool addition would hit.
    static func encodeRawJSONResponse(_ response: [String: Any]) -> Data? {
        guard let jsonData = try? MCPFraming.encodeJSONResponse(response) else { return nil }
        guard jsonData.count >= claudeExtensionRawChunkLimit else { return jsonData }
        guard let compacted = compactRawJSONResponseIfNeeded(response),
              let compactData = try? MCPFraming.encodeJSONResponse(compacted) else {
            return jsonData
        }
        guard compactData.count >= claudeExtensionRawChunkLimit else { return compactData }
        // Rung 2: still over budget with annotations and schema prose gone. Shorten
        // the descriptions — never delete them — and say so in the response.
        let finalData = truncatedRawJSONResponse(compacted) ?? compactData
        if finalData.count >= claudeExtensionRawChunkLimit {
            NSLog(
                "[BrainBar] ⚠️ raw tools/list exceeds %d bytes even at a %d-char description budget; sending it over-limit rather than dropping the tool contract (issue #726)",
                claudeExtensionRawChunkLimit,
                minimumRawToolDescriptionLength
            )
        }
        return finalData
    }

    private static func compactRawJSONResponseIfNeeded(_ response: [String: Any]) -> [String: Any]? {
        guard let result = response["result"] as? [String: Any],
              let tools = result["tools"] as? [[String: Any]] else {
            return nil
        }

        // Claude Desktop's MCPB utility process currently parses raw extension
        // stdout in 8192-byte chunks. Rung 1 of the compaction ladder drops only
        // what an agent needs neither to PICK a tool nor to CALL it: optional
        // annotations and the per-property inputSchema prose. The top-level tool
        // `description` — the contract that tells the agent what the tool is for —
        // survives this rung unconditionally (issue #726: it used to be dropped
        // here, which silently downgraded every expanded palette to 0/17
        // descriptions). The Content-Length transport keeps the canonical,
        // fully described tools/list.
        var compactResult = result
        compactResult["tools"] = tools.map { tool in
            var compact = tool
            compact.removeValue(forKey: "annotations")
            if let schema = compact["inputSchema"] as? [String: Any] {
                compact["inputSchema"] = stripSchemaDescriptions(schema)
            }
            return compact
        }

        var compactResponse = response
        compactResponse["result"] = compactResult
        return compactResponse
    }

    /// Rung 2: binary-search the largest per-tool description budget whose encoded
    /// response still fits the chunk limit, and attach an explicit `_meta` notice
    /// naming every tool that was shortened. If even the floor budget does not fit,
    /// the floor payload is returned anyway — an over-limit response that still
    /// carries its contract beats an under-limit one that silently lost it.
    private static func truncatedRawJSONResponse(_ response: [String: Any]) -> Data? {
        guard let result = response["result"] as? [String: Any],
              let tools = result["tools"] as? [[String: Any]] else {
            return nil
        }
        let longest = tools.compactMap { ($0["description"] as? String)?.count }.max() ?? 0

        var low = minimumRawToolDescriptionLength
        var high = longest
        var best: Data?
        while low <= high {
            let budget = (low + high) / 2
            guard let candidate = try? MCPFraming.encodeJSONResponse(
                responseTruncatingDescriptions(response, result: result, tools: tools, budget: budget)
            ) else {
                break
            }
            if candidate.count < claudeExtensionRawChunkLimit {
                best = candidate
                low = budget + 1
            } else {
                high = budget - 1
            }
        }

        if best == nil {
            best = try? MCPFraming.encodeJSONResponse(
                responseTruncatingDescriptions(
                    response,
                    result: result,
                    tools: tools,
                    budget: minimumRawToolDescriptionLength,
                    forceNotice: true
                )
            )
        }
        return best
    }

    private static func responseTruncatingDescriptions(
        _ response: [String: Any],
        result: [String: Any],
        tools: [[String: Any]],
        budget: Int,
        forceNotice: Bool = false
    ) -> [String: Any] {
        var truncatedNames: [String] = []
        let truncatedTools = tools.map { tool -> [String: Any] in
            guard let description = tool["description"] as? String,
                  description.count > budget else {
                return tool
            }
            var shortened = tool
            shortened["description"] = truncate(description, to: budget)
            truncatedNames.append((tool["name"] as? String) ?? "unknown")
            return shortened
        }

        var truncatedResult = result
        truncatedResult["tools"] = truncatedTools
        if !truncatedNames.isEmpty || forceNotice {
            var meta = (result["_meta"] as? [String: Any]) ?? [:]
            meta["brainlayer/descriptionsTruncated"] = [
                "reason": forceNotice && truncatedNames.isEmpty
                    ? "raw newline tools/list exceeds the client's \(claudeExtensionRawChunkLimit)-byte chunk limit even though every description is already at or below the \(minimumRawToolDescriptionLength)-char floor"
                    : "raw newline tools/list must fit the client's \(claudeExtensionRawChunkLimit)-byte chunk limit",
                "limitBytes": claudeExtensionRawChunkLimit,
                "budgetChars": budget,
                "tools": truncatedNames,
                "fullDescriptionsAvailableOver": "Content-Length framing",
            ] as [String: Any]
            truncatedResult["_meta"] = meta
        }

        var truncatedResponse = response
        truncatedResponse["result"] = truncatedResult
        return truncatedResponse
    }

    private static func truncate(_ description: String, to budget: Int) -> String {
        let keep = max(1, budget - rawToolDescriptionTruncationMarker.count)
        let head = String(description.prefix(keep))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return head + rawToolDescriptionTruncationMarker
    }

    /// Recursively removes human-readable `description` keys from a JSON schema
    /// so the raw-line tools/list stays under Claude Desktop's MCPB chunk limit.
    /// Structural keys (type, properties, required, enum, items, maxLength, …)
    /// are preserved so the tool remains callable.
    private static func stripSchemaDescriptions(_ schema: [String: Any]) -> [String: Any] {
        var stripped = schema
        stripped.removeValue(forKey: "description")
        if let properties = stripped["properties"] as? [String: Any] {
            var newProperties: [String: Any] = [:]
            for (key, value) in properties {
                if let nested = value as? [String: Any] {
                    newProperties[key] = stripSchemaDescriptions(nested)
                } else {
                    newProperties[key] = value
                }
            }
            stripped["properties"] = newProperties
        }
        if let items = stripped["items"] as? [String: Any] {
            stripped["items"] = stripSchemaDescriptions(items)
        }
        return stripped
    }

    private func recordClose(_ state: ClientState, peerClosed: Bool) {
        transportHealth?.record(.connectionsClosed)
        guard state.pendingRequests > 0 else { return }
        transportHealth?.record(.disconnectsWithInFlight)
        let wait = state.pending.longestMS(at: transportClock.uptime())
        transportHealth?.record(.requestsDropped, count: state.pendingRequests,
                                peerClosed: wait == nil ? nil : peerClosed, longestMS: wait ?? 0)
    }

    private func disconnectClient(fd: Int32, peerClosed: Bool = false) {
        guard let state = clients[fd] else { return }
        recordClose(state, peerClosed: peerClosed || state.streamPeerClosed)
        if let subscriptionID = clients[fd]?.brainBusSubscriptionID {
            brainBus.unsubscribeSynchronously(subscriptionID)
        }
        if let agentID = clients[fd]?.agentID {
            if backupToolCallInProgress {
                deferredDisconnectedAgentIDs.insert(agentID)
            } else {
                try? database?.markSubscriberDisconnected(agentID: agentID)
            }
        }
        state.paletteSession.markDisconnected()
        Self.cancelSource(of: state)
        clients.removeValue(forKey: fd)
        NSLog("[BrainBar] Client disconnected (fd: %d)", fd)
    }

    private func flushDeferredSubscriberDisconnects() {
        let agentIDs = deferredDisconnectedAgentIDs
        deferredDisconnectedAgentIDs.removeAll()
        for agentID in agentIDs {
            try? database?.markSubscriberDisconnected(agentID: agentID)
        }
    }

    private var persistentConnectionCount: Int {
        let now = transportClock.uptime()
        return clients.values.filter { now - $0.connectedAt >= MCPTransportHealth.minimumConnectionAgeSeconds }.count
    }

    private func finishAppend(stopping: Bool) {
        dispatchPrecondition(condition: .onQueue(queue))
        appendReady.lock()
        while stopping && completedAppends.isEmpty { appendReady.wait() }
        // A queued callback can run after shutdown already delivered its result.
        let completion = completedAppends.isEmpty ? nil : completedAppends.removeFirst()
        appendReady.unlock()
        guard let completion else { return }
        pendingAppends -= 1
        completion(stopping)
    }

    private func finishAppendsAndStopSources() {
        router?.stopSchedulingPendingStores()
        // Send each receipt as soon as its own write finishes. A later blocked
        // append must not cost it the daemon's 1.5 s SIGTERM/SIGINT grace period.
        // No new requests can enter here, and completions skip their buffered tail.
        while pendingAppends > 0 { finishAppend(stopping: true) }
        stopSources()
    }

    private func cleanup() {
        finishAppendsAndStopSources()
        backupToolQueue.sync {}
        finishCleanup()
    }

    private func stopSources() {
        deliveryLifetime = nil
        let persistent = persistentConnectionCount
        transportHealthTimer?.cancel()
        transportHealthTimer = nil
        daemonHeartbeatTimer?.cancel()
        daemonHeartbeatTimer = nil
        databaseRetryWorkItem?.cancel()
        databaseRetryWorkItem = nil
        listenSource?.cancel()
        listenSource = nil
        for (_, state) in clients {
            recordClose(state, peerClosed: false)
            if let subscriptionID = state.brainBusSubscriptionID {
                brainBus.unsubscribeSynchronously(subscriptionID)
            }
            state.paletteSession.markDisconnected()
            Self.cancelSource(of: state)
        }
        clients.removeAll()
        transportHealth?.publish(dbPath: dbPath, inFlight: 0, stopped: true, persistentConnections: persistent)
        transportHealth = nil
        if listenFD >= 0 { listenFD = -1 }
        unlink(socketPath)
    }

    private func finishCleanup() {
        let drainsJoined = router?.stopPendingStoreDrains(
            deadline: .now() + pendingStoreDrainJoinTimeout
        ) ?? true
        flushDeferredSubscriberDisconnects()
        let writeDatabase = database
        if providedDatabase == nil {
            if let searchDatabase {
                // Behind a search that is still running, so shutdown does not wait for it.
                searchQueue.async { searchDatabase.close() }
            }
            if let readDatabase, let writeDatabase, readDatabase !== writeDatabase {
                readDatabase.close()
            }
            if drainsJoined {
                writeDatabase?.close()
            } else if writeDatabase != nil {
                // A drain can block without limit in the pending-store flock, which
                // the Python side also takes. Closing under it is the crash the join
                // exists to prevent, so leave the write handle open (the router still
                // holds it) and let process exit release it.
                NSLog("[BrainBar] Pending-store drain still running after %.1fs at shutdown; leaving the write database open", pendingStoreDrainJoinTimeout)
            }
        }
        readDatabase = nil
        searchDatabase = nil
        database = nil
        hybridSearchHelperClient?.stop()
        hybridSearchHelperClient = nil
        databaseOpenInProgress = false
        instanceLock?.release()
        instanceLock = nil
        NSLog("[BrainBar] Server stopped")
    }

    func enqueueOnRequestQueue(_ work: @escaping @Sendable () -> Void) {
        queue.async(execute: work)
    }

    func startDaemonHeartbeatOnQueue(
        path: String = BrainBarLifecycleWatchdog.daemonHeartbeatPath,
        interval: TimeInterval = 5
    ) {
        daemonHeartbeatTimer?.cancel()
        let timer = BrainBarLifecycleWatchdog.makeHeartbeatTimer(
            path: path,
            interval: interval,
            queue: daemonHeartbeatQueue
        )
        daemonHeartbeatTimer = timer
    }

    private func handleSubscribeTool(fd: Int32, id: Any?, arguments: [String: Any]) -> [String: Any] {
        guard let agentID = (arguments["agent_id"] as? String) ?? (arguments["subscriber_id"] as? String),
              let tags = arguments["tags"] as? [String],
              let database else {
            return toolErrorResponse(id: id, message: "Database not available")
        }
        guard database.currentFileIdentity != nil else {
            return toolErrorResponse(id: id, message: BrainDatabase.storeChangedMessage)
        }

        do {
            let existing = try database.subscription(agentID: agentID)
            let incrementGeneration = prepareAgentTakeover(fd: fd, agentID: agentID, recordExists: existing != nil)
            let record = try database.upsertSubscription(agentID: agentID, tags: tags, incrementGeneration: incrementGeneration)
            if var client = clients[fd] {
                client.agentID = agentID
                client.subscriptionGeneration = record.generation
                client.subscribedTags = Set(record.tags)
                clients[fd] = client
            }
            let unreadCount = try database.unreadCount(agentID: agentID, tags: record.tags)
            let payload = SubscriptionPayload(
                status: "subscribed",
                agentID: agentID,
                generation: record.generation,
                tags: record.tags,
                lastDeliveredSeq: record.lastDeliveredSeq,
                lastAckedSeq: record.lastAckedSeq,
                unreadCount: unreadCount
            )
            return jsonRPCTextResult(id: id, text: jsonString(payload))
        } catch {
            return toolErrorResponse(id: id, message: error.localizedDescription)
        }
    }

    private func handleUnsubscribeTool(id: Any?, arguments: [String: Any]) -> [String: Any] {
        guard let agentID = (arguments["agent_id"] as? String) ?? (arguments["subscriber_id"] as? String),
              let database else {
            return toolErrorResponse(id: id, message: "Database not available")
        }
        guard database.currentFileIdentity != nil else {
            return toolErrorResponse(id: id, message: BrainDatabase.storeChangedMessage)
        }

        do {
            let tags = arguments["tags"] as? [String]
            let record = try database.removeSubscription(agentID: agentID, tags: tags)
            // Anyone may change the stored tags, but only `brain_subscribe` makes a connection the
            // agent's owner. The owner, if it is connected, gets the new tags whoever asked.
            for (ownerFD, owner) in Array(clients) where owner.agentID == agentID {
                clients[ownerFD]?.subscribedTags = Set(record.tags)
            }
            let payload = SubscriptionPayload(
                status: "unsubscribed",
                agentID: agentID,
                generation: record.generation,
                tags: record.tags,
                lastDeliveredSeq: record.lastDeliveredSeq,
                lastAckedSeq: record.lastAckedSeq,
                unreadCount: try database.unreadCount(agentID: agentID, tags: record.tags)
            )
            return jsonRPCTextResult(id: id, text: jsonString(payload))
        } catch {
            return toolErrorResponse(id: id, message: error.localizedDescription)
        }
    }

    private func handleAckTool(id: Any?, arguments: [String: Any]) -> [String: Any] {
        guard let agentID = (arguments["agent_id"] as? String) ?? (arguments["subscriber_id"] as? String),
              let database else {
            return toolErrorResponse(id: id, message: "Database not available")
        }
        guard database.currentFileIdentity != nil else {
            return toolErrorResponse(id: id, message: BrainDatabase.storeChangedMessage)
        }

        let seq: Int64
        if let intSeq = arguments["seq"] as? Int {
            seq = Int64(intSeq)
        } else if let int64Seq = arguments["seq"] as? Int64 {
            seq = int64Seq
        } else {
            return toolErrorResponse(id: id, message: "Missing or invalid seq")
        }

        do {
            guard try database.subscription(agentID: agentID) != nil else {
                return toolErrorResponse(id: id, message: "No BrainBar subscription for agent: \(agentID)")
            }
            try database.acknowledge(agentID: agentID, seq: seq)
            return jsonRPCTextResult(id: id, text: #"{"status":"acked"}"#)
        } catch {
            return toolErrorResponse(id: id, message: error.localizedDescription)
        }
    }

    private func prepareAgentTakeover(fd: Int32, agentID: String, recordExists: Bool) -> Bool {
        var incrementGeneration = recordExists
        for (otherFD, otherClient) in Array(clients) where otherFD != fd && otherClient.agentID == agentID {
            incrementGeneration = true
            disconnectClient(fd: otherFD)
        }
        if clients[fd]?.agentID == agentID {
            return false
        }
        return incrementGeneration
    }

    private func toolErrorResponse(id: Any?, message: String) -> [String: Any] {
        var response: [String: Any] = [
            "jsonrpc": "2.0",
            "result": [
                "content": [
                    ["type": "text", "text": "Error: \(message)"]
                ],
                "isError": true
            ] as [String: Any]
        ]
        if let id {
            response["id"] = id
        }
        return response
    }

    private func jsonRPCTextResult(id: Any?, text: String) -> [String: Any] {
        var response: [String: Any] = [
            "jsonrpc": "2.0",
            "result": [
                "content": [
                    ["type": "text", "text": text]
                ]
            ] as [String: Any]
        ]
        if let id {
            response["id"] = id
        }
        return response
    }

    private func jsonRPCResult(id: Any?, result: [String: Any]) -> [String: Any] {
        var response: [String: Any] = [
            "jsonrpc": "2.0",
            "result": result
        ]
        if let id {
            response["id"] = id
        }
        return response
    }

    private func jsonRPCError(id: Any?, code: Int, message: String) -> [String: Any] {
        var response: [String: Any] = [
            "jsonrpc": "2.0",
            "error": [
                "code": code,
                "message": message
            ]
        ]
        if let id {
            response["id"] = id
        }
        return response
    }

    private func isToolError(_ response: [String: Any]) -> Bool {
        let result = response["result"] as? [String: Any]
        return result?["isError"] as? Bool == true
    }

    private func parseToolCall(_ request: [String: Any]) -> (name: String, arguments: [String: Any])? {
        guard let method = request["method"] as? String, method == "tools/call",
              let params = request["params"] as? [String: Any],
              let name = params["name"] as? String else {
            return nil
        }
        let arguments = params["arguments"] as? [String: Any] ?? [:]
        return (name, arguments)
    }

    private func publishStoredChunk(from response: [String: Any], arguments: [String: Any]) {
        if let stored = extractStoredChunk(from: response),
           arguments["content"] is String,
           let typedTags = arguments["tags"] as? [String] {
            publishStoredChunk(stored, addressedTo: SecretScrubber.tagsForStorage(typedTags))
        }
    }

    private func publishReplayedStores(_ replayed: [BrainDatabase.FlushedPendingStore]) {
        // A retry of one note is told once; the same text under other tags is for others.
        // Compared as sets, because delivery goes by the set: the order addresses nobody else.
        var publishedTags: [Int64: Set<Set<String>>] = [:]
        for item in replayed {
            let rowID = item.storedChunk.rowID
            guard publishedTags[rowID, default: []].insert(Set(item.tags)).inserted else { continue }
            publishStoredChunk(
                StoreResultPayload(chunkID: item.storedChunk.chunkID, rowID: rowID),
                addressedTo: item.tags
            )
        }
    }

    /// Tells subscribers about a stored note. The text and importance come from the row, which was
    /// scrubbed of credentials and masked. `tags` are the caller's own, as the store would write them:
    /// a repeated note has no row of its own, and it is for whoever it was addressed to this time.
    private func publishStoredChunk(_ stored: StoreResultPayload, addressedTo tags: [String]) {
        brainBusQueueDepthEstimate += 1
        brainBus.publish(.queueDepth(brainBusQueueDepthEstimate))
        brainBus.publish(.lastChunkID(stored.chunkID))
        guard !tags.isEmpty else { return }
        let row: BrainDatabase.StoredChunkDetails
        do {
            // The independent reader stays available while the writer copies a backup.
            guard let found = try (readDatabase ?? database)?.storedChunkDetails(
                chunkID: stored.chunkID, rowID: stored.rowID
            ) else {
                NSLog("[BrainBar] Note %@ not pushed: its row was not found", stored.chunkID)
                return
            }
            row = found
        } catch {
            let code = (error as? BrainDatabase.DBError)?.sqliteCode.map(String.init) ?? "none"
            NSLog("[BrainBar] Note %@ not pushed: its row could not be read, SQLite code %@", stored.chunkID, code)
            return
        }
        let tagSet = Set(tags)
        for (clientFD, client) in Array(clients) {
            if let agentID = client.agentID,
               !client.subscribedTags.isDisjoint(with: tagSet) {
                let notification = ChannelNotification(
                    params: .init(
                        content: row.content,
                        meta: .init(
                            chunkID: stored.chunkID,
                            rowID: String(stored.rowID),
                            agentID: agentID,
                            tags: tags.joined(separator: ","),
                            importance: String(row.importance)
                        )
                    )
                )
                guard let notificationObject = jsonObject(notification) else {
                    continue
                }

                let delivered = sendResponse(
                    fd: clientFD,
                    response: notificationObject,
                    useContentLength: client.usesContentLengthFraming
                )
                if delivered, let generation = client.subscriptionGeneration {
                    recordPushDelivery(agentID: agentID, generation: generation, seq: stored.rowID)
                }
            }
        }
    }

    /// Sends stay on the request queue. Retry marks in send order off that queue, using the
    /// generation at send time. Only an explicit ack advances the unread floor across restarts.
    private func recordPushDelivery(agentID: String, generation: Int, seq: Int64) {
        guard let database, let deliveryLifetime else { return }
#if DEBUG
        let onBusy = onPushBusyForTesting
#endif
        pushDeliveryQueue.async { [weak deliveryLifetime] in
            while deliveryLifetime != nil {
                do {
                    try database.recordDelivery(agentID: agentID, generation: generation, seq: seq)
                    return
                } catch {
                    guard let code = (error as? BrainDatabase.DBError)?.sqliteCode,
                          (code & 0xFF) == SQLITE_BUSY || (code & 0xFF) == SQLITE_LOCKED else {
                        NSLog("[BrainBar] Push delivery mark not recorded: %@", error.localizedDescription)
                        return
                    }
#if DEBUG
                    onBusy?()
#endif
                    // SQLITE_LOCKED can return immediately without running SQLite's busy handler.
                    Thread.sleep(forTimeInterval: 0.1)
                }
            }
        }
    }

    private func extractStoredChunk(from response: [String: Any]) -> StoreResultPayload? {
        guard let result = response["result"] as? [String: Any] else {
            return nil
        }
        if let stored = result["_brainbarStoredChunk"] as? [String: Any],
           let payload = storedChunkPayload(from: stored) {
            return payload
        }
        guard let content = result["content"] as? [[String: Any]],
              let text = content.first?["text"] as? String,
              let data = text.data(using: .utf8),
              let payload = try? JSONDecoder().decode(StoreResultPayload.self, from: data) else {
            return nil
        }
        return payload
    }

    private func storedChunkPayload(from payload: [String: Any]) -> StoreResultPayload? {
        guard let chunkID = payload["chunk_id"] as? String else {
            return nil
        }
        let rowID: Int64
        if let intRowID = payload["rowid"] as? Int64 {
            rowID = intRowID
        } else if let intRowID = payload["rowid"] as? Int {
            rowID = Int64(intRowID)
        } else {
            return nil
        }
        return StoreResultPayload(chunkID: chunkID, rowID: rowID)
    }

    private func jsonString<T: Encodable>(_ payload: T) -> String {
        guard let data = try? JSONEncoder().encode(payload),
              let text = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return text
    }

    private func jsonObject<T: Encodable>(_ payload: T) -> [String: Any]? {
        guard let data = try? JSONEncoder().encode(payload),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return object
    }

    private func brainBusNotification(event: BrainBusEvent) -> [String: Any]? {
        guard let params = jsonObject(event) else { return nil }
        return [
            "jsonrpc": "2.0",
            "method": "notifications/brain-bus",
            "params": params
        ]
    }
}
