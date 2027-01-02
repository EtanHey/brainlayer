// MCPRouter.swift — MCP JSON-RPC method router.
//
// Routes the 3 core MCP methods:
// - initialize: handshake, return capabilities
// - tools/list: enumerate all 8 BrainLayer tools with schemas
// - tools/call: dispatch to tool handler by name
//
// Also handles notifications (no response) and unknown methods (error).

import Foundation
import BrainBarLifecycle
import os

final class MCPRouter: @unchecked Sendable {
    private enum ToolProfile {
        case core
        case full
    }

    private static let profileEnvironmentKey = "BRAINLAYER_MCP_PROFILE"
    private let backupWriterStartedAtUnix: TimeInterval
    private static let coreToolNames: Set<String> = [
        "brain_search",
        "brain_store",
        "brain_recall",
        "brain_expand",
    ]
    // BrainBar's Unix socket is owner-only (chmod 0600), which is the trust
    // boundary for local callers including scheduled backup. Keep backup
    // callable without connection-local palette state, but out of the
    // advertised core inventory while the stateless redesign is owned elsewhere.
    private static let profileIndependentCallToolNames: Set<String> = [
        "brain_backup_vacuum_into",
    ]
    private static let coreToolDescriptions: [String: String] = [
        "brain_search": "Lookup facts.",
        // The core palette is token-terse, but it is also the ONLY description a
        // default agent sees (the full text needs expand_palette), so it has to
        // carry the outcome contract Etan asked for on 2026-08-19 -- compressed to
        // the six words plus the one rule that stops the re-store loop.
        //
        // This costs ~100 bytes of the core tools/list boot payload, which sat at
        // 1499/1500 with no headroom. Etan RATIFIED the guard move to 1600 on
        // 2026-08-19: the bytes buy outcome disambiguation, because agents were
        // re-storing on ambiguous responses. The guard is now 1600 EXACTLY and is
        // not headroom to spend -- see testCoreToolsListStaysWithinBootBudget.
        "brain_store": "Store directly. status: STORED|DUPLICATE|MERGED|DEFERRED all = success, "
            + "do NOT re-store; REJECTED|ERROR = nothing stored, no chunk_id.",
        "brain_recall": "Session context.",
        "brain_expand": "Open chunk.",
    ]
    nonisolated(unsafe) private static let expandPaletteToolDefinition: [String: Any] = [
        "name": "expand_palette",
        "description": "Expose all tools.",
        "inputSchema": [
            "type": "object",
        ] as [String: Any],
    ]

    // Keep contested MCP writes interactive: make one short attempt, then queue
    // for replay so brain_store returns well under the 1s prompt-queue budget.
    // Longer contention handling belongs in the deferred single-writer/backpressure
    // path, not in the synchronous MCP response.
    //
    // Budget math: a contended BEGIN IMMEDIATE blocks up to the busy timeout, and
    // each extra retry adds another busy-timeout block plus a retry sleep. To stay
    // under the 200ms queue budget the synchronous path makes exactly one short
    // attempt (retries == 0) with a sub-budget busy timeout, then queues on busy.
    private static let mcpStoreBusyTimeoutMillis: Int32 = 25
    private static let mcpStoreRetries = 0
    private static let pendingStoreDrainInitialDelay: TimeInterval = 0.25
    private static let pendingStoreDrainMaxDelay: TimeInterval = 30.0

    final class PaletteSession: @unchecked Sendable {
        private let lock = NSLock()
        private var expanded = false
        private var disconnected = false
        let conversationID: String

        init(conversationID: String = "mcp-\(UUID().uuidString.lowercased())") {
            self.conversationID = conversationID
        }

        /// Its client is gone, so work still waiting for it can be dropped.
        var isDisconnected: Bool { lock.withLock { disconnected } }

        func markDisconnected() { lock.withLock { disconnected = true } }

        func isExpanded() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            return expanded
        }

        func expand() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            guard !expanded else { return false }
            expanded = true
            return true
        }
    }

    private struct ToolOutput {
        let text: String
        let metadata: [String: Any]

        init(text: String, metadata: [String: Any] = [:]) {
            self.text = text
            self.metadata = metadata
        }
    }

    private struct BackupVacuumResult: Encodable {
        let status: String
        let targetPath: String
        let bytes: Int64
        let dbPath: String
        let dbDevice: Int64?
        let dbInode: Int64?

        enum CodingKeys: String, CodingKey {
            case status
            case targetPath = "target_path"
            case bytes
            case dbPath = "db_path"
            case dbDevice = "db_dev"
            case dbInode = "db_ino"
        }
    }

    private struct HybridSearchArgumentBox: @unchecked Sendable {
        let arguments: [String: Any]
    }

    private final class HybridSearchResultBox: @unchecked Sendable {
        private let lock = NSLock()
        private var result: Result<HybridSearchResponse, Error>?

        func set(_ result: Result<HybridSearchResponse, Error>) {
            lock.lock()
            self.result = result
            lock.unlock()
        }

        func get() -> Result<HybridSearchResponse, Error>? {
            lock.lock()
            defer { lock.unlock() }
            return result
        }
    }

    private final class PendingStoreDrainRegistry: @unchecked Sendable {
        private let lock = NSLock()
        private var activeKeys = Set<String>()

        func insert(_ key: String) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            return activeKeys.insert(key).inserted
        }

        func remove(_ key: String) {
            lock.lock()
            activeKeys.remove(key)
            lock.unlock()
        }
    }

    private final class PendingStoreDrainScheduler: @unchecked Sendable {
        let queue: DispatchQueue
        let registry = PendingStoreDrainRegistry()
        let backupGate = PendingStoreBackupGate()
        let onFlushed: (@Sendable ([BrainDatabase.FlushedPendingStore]) -> Void)?
        private let stopLock = NSLock()
        private var stopping = false
        var stopped: Bool { stopLock.withLock { stopping } }
        func stop() { stopLock.withLock { stopping = true } }
#if DEBUG
        var onScanScheduledForTesting: (@Sendable (Bool) -> Void)?
        var onUnreadableTargetRetryForTesting: (@Sendable (String) -> Void)?
#endif

        init(
            queue: DispatchQueue,
            onFlushed: (@Sendable ([BrainDatabase.FlushedPendingStore]) -> Void)?
        ) {
            self.queue = queue
            self.onFlushed = onFlushed
        }
    }

    /// Keeps a background replay from holding the pending-file lock while
    /// VACUUM owns the write connection. Waiting here never blocks the socket.
    private final class PendingStoreBackupGate: @unchecked Sendable {
        private let condition = NSCondition()
        private var backupRequested = false
        private var activeDrains = 0

        func requestBackup() {
            condition.lock()
            backupRequested = true
            condition.unlock()
        }

        var isBackupRequested: Bool {
            condition.lock()
            defer { condition.unlock() }
            return backupRequested
        }

        func waitForDrains() {
            condition.lock()
            while activeDrains > 0 { condition.wait() }
            condition.unlock()
        }

        func finishBackup() {
            condition.lock()
            backupRequested = false
            condition.broadcast()
            condition.unlock()
        }

        func withDrain<T>(_ body: () -> T) -> T {
            condition.lock()
            while backupRequested { condition.wait() }
            activeDrains += 1
            condition.unlock()
            defer {
                condition.lock()
                activeDrains -= 1
                condition.broadcast()
                condition.unlock()
            }
            return body()
        }
    }

    /// The part of an unread search that belongs to the server's request queue. The server looks
    /// the subscriber up, on the read connection, before it hands the search to another queue, and
    /// records the delivery, on the writable one, after the answer is sent.
    final class UnreadSearch: @unchecked Sendable {
        let agentID: String
        let subscriber: Result<BrainDatabase.SubscriberRecord?, Error>
        /// Highest rowid a finished search found, else 0. Read it only after `handle` has returned.
        fileprivate(set) var deliveredThrough: Int64 = 0

        fileprivate let readerIdentity: BrainDatabase.FileIdentity?

        fileprivate init(agentID: String, reader: BrainDatabase?) {
            self.agentID = agentID
            // Capture the subscriber and its generation together. The search queue does
            // the one pathname check, after any wait, before using this subscriber.
            var identity: BrainDatabase.FileIdentity?
            subscriber = Result {
                guard let reader else { throw ToolError.noDatabase }
                return try reader.withSQLiteHandle { _ in
                    identity = reader.openedFileIdentity
                    return try reader.subscriber(agentID: agentID)
                }
            }
            readerIdentity = identity
        }
    }

    private static let logger = BrainBarLog.logger("router")
    /// Searches and backups run off the request queue, so the handles are read from several threads.
    private let handleLock = NSLock()
    private var database: BrainDatabase?
    private var readDatabase: BrainDatabase?
    private var searchDatabase: BrainDatabase?
    private let hybridSearchClient: HybridSearchClientProtocol?
    private let dbPath: String?
    private let hybridFlightLock = NSLock()
    private var hybridFlights: Set<UUID> = []
    private var stuckHybridFlights: Set<UUID> = []
    private enum HybridBudgetFailure: Error { case timedOut, busy }
    private let hybridSearchExecutor: @Sendable (@escaping @Sendable () -> Void) -> Void
    private let hybridSearchBudget: TimeInterval
    /// Live M4 retrieval includes entity-scoped KNN plus a generic retry. A cold request exceeded
    /// 4s and cascaded into busy fallbacks; leave scheduling/I/O headroom over the measured 4.4s
    /// tail, with a bounded wait. BrainBarServer passes this same value; do not fork it.
    static let defaultHybridSearchBudget: TimeInterval = 6.0
    /// How long the local fallback may run. Measured 2026-12-24 on the 16 GB store at load 36:
    /// common-word queries took 3.1 to 6.6 s, so 8 s lets those finish and stops a runaway.
    static let defaultLocalSearchTimeLimit: TimeInterval = 8.0
    private let localSearchTimeLimit: TimeInterval
    private let receiptStore: BrainBarOperationReceipts
    private let toolProfile: ToolProfile
    private let pendingStoreDrainScheduler: PendingStoreDrainScheduler
    private let defaultPaletteSession = PaletteSession()
    let entityCache = EntityCache()
    private static let defaultStringMaxLength = 256
    private static let defaultStringArrayMaxItems = 100
    // Legacy index_new IDs contain the full source path plus a numeric position.
    // Budget for a 4096-character path + suffix, with opaque-ID headroom; retain
    // a finite protocol cap rather than truncating or rewriting persisted IDs.
    private static let chunkIdentifierMaxLength = 8_192
    private static let stringMaxLengths: [String: Int] = [
        "action": 64,
        "agent_id": 128,
        "caller_model": BrainDatabase.callerModelMaxLength,
        "chunk_id": chunkIdentifierMaxLength,
        "content": 200_000,
        "date_from": 40,
        "date_to": 40,
        "detail": 16,
        "mode": 32,
        "name": 256,
        "new_chunk_id": chunkIdentifierMaxLength,
        "old_chunk_id": chunkIdentifierMaxLength,
        "project": 256,
        "query": 4_096,
        "reason": 1_024,
        "session_id": 128,
        "source": 32,
        "tag": 128,
        "target_path": 4_096,
        "expected_db_path": 4_096
    ]
    private static let stringArrayLimits: [String: (maxItems: Int, itemMaxLength: Int)] = [
        "chunk_ids": (maxItems: 500, itemMaxLength: chunkIdentifierMaxLength),
        "tags": (maxItems: 100, itemMaxLength: 128)
    ]

    private let serverVersion: String

    init(
        profile: String? = nil,
        hybridSearchClient: HybridSearchClientProtocol? = nil,
        hybridSearchBudget: TimeInterval = MCPRouter.defaultHybridSearchBudget,
        localSearchTimeLimit: TimeInterval = MCPRouter.defaultLocalSearchTimeLimit,
        hybridSearchExecutor: @escaping @Sendable (@escaping @Sendable () -> Void) -> Void = { work in DispatchQueue.global(qos: .userInitiated).async(execute: work) },
        dbPath: String? = nil,
        pendingStoreDrainQueue: DispatchQueue? = nil,
        onPendingStoresFlushed: (@Sendable ([BrainDatabase.FlushedPendingStore]) -> Void)? = nil,
        backupWriterStartedAtUnix: TimeInterval = Date().timeIntervalSince1970,
        receiptStore: BrainBarOperationReceipts = BrainBarOperationReceipts(),
        serverVersion: String = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "unknown"
    ) {
        self.serverVersion = serverVersion
        self.toolProfile = Self.resolveToolProfile(profile)
        self.hybridSearchExecutor = hybridSearchExecutor
        self.hybridSearchClient = hybridSearchClient
        self.hybridSearchBudget = max(0.001, hybridSearchBudget)
        self.localSearchTimeLimit = max(0.001, localSearchTimeLimit)
        self.receiptStore = receiptStore
        self.dbPath = dbPath
        self.pendingStoreDrainScheduler = PendingStoreDrainScheduler(
            queue: pendingStoreDrainQueue ?? DispatchQueue(
                label: "com.brainlayer.brainbar.pending-store-drain",
                qos: .utility
            ),
            onFlushed: onPendingStoresFlushed
        )
        self.backupWriterStartedAtUnix = backupWriterStartedAtUnix
    }

#if DEBUG
    var receiptPersistenceEnabledForTesting: Bool { receiptStore.isPersistent }

    func enqueueStoreDrainForTesting(
        beforeDrain: (@Sendable () -> Void)? = nil,
        _ work: @escaping @Sendable () -> Void
    ) {
        let scheduler = pendingStoreDrainScheduler
        scheduler.queue.async {
            beforeDrain?()
            scheduler.backupGate.withDrain(work)
        }
    }

    func finishOwnedWorkForTesting(deadline: DispatchTime) -> FixtureShutdownResult {
        let scheduler = pendingStoreDrainScheduler
        guard drainFixtureQueueForTesting(scheduler.queue, deadline: deadline, work: {
            scheduler.stop()
        }) == .finished else { return .timedOut }
        return entityCache.stopAndDrainForTesting(deadline: deadline)
    }

    // Configure before releasing the injected drain queue in a synthetic test.
    func observeScanScheduledForTesting(_ observer: @escaping @Sendable (Bool) -> Void) {
        pendingStoreDrainScheduler.onScanScheduledForTesting = observer
    }

    func observeUnreadablePendingStoreRetryForTesting(_ observer: @escaping @Sendable (String) -> Void) {
        pendingStoreDrainScheduler.onUnreadableTargetRetryForTesting = observer
    }
#endif

    private static func resolveToolProfile(_ explicitProfile: String?) -> ToolProfile {
        let environmentProfile = ProcessInfo.processInfo.environment[profileEnvironmentKey]
        let rawProfile = explicitProfile ?? environmentProfile
        let normalized = rawProfile?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""

        switch normalized {
        case "full", "operator":
            return .full
        case "", "core":
            return .core
        default:
            if explicitProfile == nil, let rawProfile = environmentProfile {
                let message = "BrainBar: unknown \(profileEnvironmentKey)=\(rawProfile); using core profile\n"
                BrainBarSignalSafety.write(Data(message.utf8), to: .standardError, context: "tool profile warning")
            }
            return .core
        }
    }

    func makePaletteSession() -> PaletteSession {
        PaletteSession()
    }

    private func exposedToolDefinitions(for session: PaletteSession) -> [[String: Any]] {
        if toolProfile == .full || session.isExpanded() {
            return Self.toolDefinitions
        }

        let coreDefinitions = Self.toolDefinitions.filter { definition in
            guard let name = definition["name"] as? String else { return false }
            return Self.coreToolNames.contains(name)
        }.map(Self.compactCoreToolDefinition)
        return coreDefinitions + [Self.expandPaletteToolDefinition]
    }

    func isToolExposed(_ name: String, session: PaletteSession) -> Bool {
        exposedToolDefinitions(for: session).contains { ($0["name"] as? String) == name }
    }

    static func compactCoreToolDefinition(_ definition: [String: Any]) -> [String: Any] {
        guard let name = definition["name"] as? String else { return definition }
        guard let description = coreToolDescriptions[name]
            ?? (definition["description"] as? String),
              !description.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            preconditionFailure("Core tool '\(name)' has no usable description")
        }

        var compact: [String: Any] = [
            "name": name,
            "description": description,
        ]
        if var inputSchema = definition["inputSchema"] as? [String: Any] {
            if let hidden = fullPaletteOnlyProperties[name],
               var properties = inputSchema["properties"] as? [String: Any] {
                for property in hidden { properties.removeValue(forKey: property) }
                inputSchema["properties"] = properties
            }
            compact["inputSchema"] = coreSchema(inputSchema)
        }
        return compact
    }

    /// Optional properties advertised only once the palette is expanded. They are still
    /// accepted and validated against the full schema from a core session. The core boot
    /// payload has a ratified 1600-byte budget that main already fills (#655 Part B:
    /// advertising caller_model in core costs 49 bytes and is an owner decision).
    private static let fullPaletteOnlyProperties: [String: Set<String>] = [
        "brain_store": ["caller_model"],
    ]

    /// The core schema without what an agent does not need in order to call the tool. `maxLength` is still
    /// enforced from the full schema, with an error that names the limit; leaving it out here pays for the two
    /// dates inside the ratified budget. Names and types say the rest, except how a date is read.
    private static func coreSchema(_ value: Any, keepsDescription: Bool = false) -> Any {
        if let dictionary = value as? [String: Any] {
            return dictionary.reduce(into: [String: Any]()) { result, entry in
                guard entry.key != "maxLength", entry.key != "description" || keepsDescription else { return }
                result[entry.key] = coreSchema(entry.value, keepsDescription: entry.key == "date_from")
            }
        }
        if let array = value as? [Any] {
            return array.map { coreSchema($0) }
        }
        return value
    }

    private func expandPalette(session: PaletteSession) -> ToolOutput {
        guard session.expand() else {
            return ToolOutput(
                text: "BrainLayer tool palette is already expanded.",
                metadata: [
                    "expanded": false,
                    "already_expanded": true,
                    "registered_tools": [String](),
                ]
            )
        }

        let deferredNames = Self.toolDefinitions.compactMap { definition -> String? in
            guard let name = definition["name"] as? String else { return nil }
            return Self.coreToolNames.contains(name) ? nil : name
        }
        return ToolOutput(
            text: "Expanded BrainLayer tool palette.",
            metadata: [
                "expanded": true,
                "already_expanded": false,
                "registered_tools": deferredNames,
            ]
        )
    }

    /// Inject database for tool handlers + load entity cache.
    func setDatabase(_ db: BrainDatabase) {
        setDatabases(write: db, read: db)
    }

    /// Inject separate write and read handles. Read tools use the read handle so
    /// WAL readers do not inherit write-handle busy_timeout or transaction state.
    /// Searches get a third handle: a running search holds its connection's lock, and
    /// the other read tools answer on the request queue.
    func setDatabases(write writeDB: BrainDatabase, read readDB: BrainDatabase, search searchDB: BrainDatabase? = nil) {
        handleLock.withLock {
            database = writeDB
            readDatabase = readDB
            searchDatabase = searchDB ?? readDB
        }
        entityCache.load(from: readDB)
        entityCache.startRefreshTimer(db: readDB)
        scheduleDrainForExistingPendingStores(db: writeDB)
    }

    /// Stores acknowledged before the database was injected (DB_NOT_OPEN queue path)
    /// have no drain scheduled; without this, they persist only if a later store
    /// happens to run. Schedule their drains as soon as a write handle exists.
    private func scheduleDrainForExistingPendingStores(db: BrainDatabase) {
        // The snapshot takes the cross-process queue LOCK_EX; a concurrent MCP
        // replay can hold it across DB writes, so never block the caller
        // (setDatabases runs on BrainBarServer.queue during initialization).
        let scheduler = pendingStoreDrainScheduler
        Self.scheduleExistingPendingStoreScan(scheduler: scheduler, db: db)
    }

    /// Resume durable stores queued while the socket's VACUUM INTO was running.
    /// A restart also scans the same queue in setDatabases.
    func scheduleDrainAfterBackup() {
        guard let database = handleLock.withLock({ self.database }) else { return }
        scheduleDrainForExistingPendingStores(db: database)
    }

    func backupSnapshotStarted() {
        pendingStoreDrainScheduler.backupGate.requestBackup()
    }

    func backupSnapshotFinished() {
        pendingStoreDrainScheduler.backupGate.finishBackup()
    }

    static let pendingStoreDrainJoinTimeout: TimeInterval = 5

    /// Close admission before shutdown waits for append receipts. A delayed pass
    /// can otherwise take the queue lock while those receipts are still outstanding.
    func stopSchedulingPendingStores() {
        pendingStoreDrainScheduler.stop()
    }

    /// Join active work before closing the writer. A cross-process lock can
    /// outlive the deadline, in which case the caller must leave the handle open.
    @discardableResult
    func stopPendingStoreDrains(
        deadline: DispatchTime = .now() + MCPRouter.pendingStoreDrainJoinTimeout
    ) -> Bool {
        let scheduler = pendingStoreDrainScheduler
        // Cleanup already joined the backup worker. Its normal gate-release
        // callback is queued behind cleanup on the server queue, so release here
        // before joining a drain that may be waiting at that gate.
        scheduler.stop()
        scheduler.backupGate.finishBackup()
        let joined = DispatchGroup()
        scheduler.queue.async(group: joined) {}
        let finished = joined.wait(timeout: deadline) == .success
        entityCache.stopRefreshTimer()
        return finished
    }

    private let vacuumActivity = NSLock()
    private var activeVacuumCount = 0

    /// #1413 snapshot status: true from socket admission (or handler entry) until the
    /// snapshot answers. Reported in initialize so a backup client can tell an aged,
    /// unmarked attempt in this writer epoch from a still-running one.
    var backupSnapshotInProgress: Bool {
        vacuumActivity.lock()
        let active = activeVacuumCount > 0
        vacuumActivity.unlock()
        return active || pendingStoreDrainScheduler.backupGate.isBackupRequested
    }

    private static func scheduleExistingPendingStoreScan(
        scheduler: PendingStoreDrainScheduler,
        db: BrainDatabase
    ) {
        scheduler.queue.async { [weak scheduler, weak db] in
            guard let scheduler, let db, db.isOpen else { return }
            guard !scheduler.stopped else { return }
            scheduler.backupGate.withDrain {
                guard db.pendingStoreQueueSnapshotIfReadable()?.depth != 0 else { return }
                // New requests still get a prompt pass during backoff. Only one pass owns retries.
                let key = "scan:\(ObjectIdentifier(db))"
                scheduleScannedQueueFlush(
                    scheduler: scheduler, db: db, delay: pendingStoreDrainInitialDelay,
                    retryKey: scheduler.registry.insert(key) ? key : nil
                )
            }
        }
    }

    private static func scheduleScannedQueueFlush(
        scheduler: PendingStoreDrainScheduler,
        db: BrainDatabase,
        delay: TimeInterval,
        retryKey: String?
    ) {
#if DEBUG
        scheduler.onScanScheduledForTesting?(retryKey != nil)
#endif
        scheduler.queue.asyncAfter(deadline: .now() + delay) { [weak scheduler, weak db] in
            guard let scheduler else { return }
            var rescheduled = false
            defer {
                if let retryKey, !rescheduled { scheduler.registry.remove(retryKey) }
            }
            guard let db, db.isOpen, !scheduler.stopped else { return }
            scheduler.backupGate.withDrain {
                let flushedStores = db.flushPendingStores(
                    busyTimeoutMillis: mcpStoreBusyTimeoutMillis,
                    retries: mcpStoreRetries,
                    shouldReplay: { !scheduler.stopped && !scheduler.backupGate.isBackupRequested }
                )
                if !flushedStores.isEmpty {
                    scheduler.onFlushed?(flushedStores)
                }
                guard !scheduler.stopped, let retryKey, db.isOpen, db.pendingStoreQueueSnapshotIfReadable()?.depth != 0 else { return }
                scheduleScannedQueueFlush(
                    scheduler: scheduler, db: db,
                    delay: flushedStores.isEmpty ? min(delay * 2, 60) : pendingStoreDrainInitialDelay,
                    retryKey: retryKey
                )
                rescheduled = true
            }
        }
    }

    private func readDB() throws -> BrainDatabase {
        guard let db = handleLock.withLock({ readDatabase ?? database }) else {
            throw ToolError.noDatabase
        }
        guard db.currentFileIdentity != nil else { throw ToolError.storeChanged }
        return db
    }

    private func searchDB() throws -> BrainDatabase {
        guard let db = handleLock.withLock({ searchDatabase }) else {
            throw ToolError.noDatabase
        }
        return db
    }

    private func writeDB() throws -> BrainDatabase {
        let db = try uncheckedWriteDB()
        guard db.currentFileIdentity != nil else { throw ToolError.storeChanged }
        return db
    }

    private func uncheckedWriteDB() throws -> BrainDatabase {
        guard let db = handleLock.withLock({ database }) else {
            throw ToolError.noDatabase
        }
        return db
    }

    /// Nil for a search that is not an unread one, or that names no agent and will be rejected.
    func unreadSearch(arguments: [String: Any]) -> UnreadSearch? {
        guard arguments["unread_only"] as? Bool == true,
              let agentID = (arguments["agent_id"] as? String) ?? (arguments["subscriber_id"] as? String) else { return nil }
        return UnreadSearch(agentID: agentID, reader: handleLock.withLock { readDatabase ?? database })
    }

    // Run only write on the append queue. Finish belongs back on the request
    // queue, where it can schedule replay and format the normal receipt.
    typealias AppendFinish = (Result<BrainDatabase.QueueReceipt, Error>) -> [String: Any]
    typealias SubmitAppend = (@escaping BrainDatabase.AppendWork, @escaping AppendFinish) -> Void

    /// Handle a parsed JSON-RPC request and return a response.
    /// Returns empty dict for notifications (no id).
    func handle(
        _ request: [String: Any],
        session: PaletteSession? = nil,
        deferStoreForBackup: Bool = false,
        submitAppend: SubmitAppend? = nil,
        unread: UnreadSearch? = nil
    ) -> [String: Any] {
        let paletteSession = session ?? defaultPaletteSession
        guard let method = request["method"] as? String else {
            return jsonRPCError(id: request["id"], code: -32600, message: "Invalid request: missing method")
        }

        // Notifications have no id — don't respond.
        // Check both missing key AND explicit JSON null (NSNull from JSONSerialization).
        guard let id = request["id"], !(id is NSNull) else { return [:] }

        switch method {
        case "initialize":
            return handleInitialize(id: id, params: request["params"] as? [String: Any] ?? [:])
        case "notifications/initialized":
            // If a client sends this with an id, ack it so it doesn't hang.
            return jsonRPCResult(id: id, result: [:] as [String: Any])
        case "tools/list":
            return handleToolsList(id: id, session: paletteSession)
        case "tools/call":
            return handleToolsCall(
                id: id,
                params: request["params"] as? [String: Any] ?? [:],
                session: paletteSession,
                deferStoreForBackup: deferStoreForBackup,
                submitAppend: submitAppend,
                unread: unread
            )
        case "resources/list":
            return handleResourcesList(id: id)
        case "prompts/list":
            return jsonRPCResult(id: id, result: ["prompts": [Any]()])
        case "ping":
            return jsonRPCResult(id: id, result: [:] as [String: Any])
        default:
            return jsonRPCError(id: id, code: -32601, message: "Method not found: \(method)")
        }
    }

    // MARK: - initialize

    private func handleInitialize(id: Any, params: [String: Any]) -> [String: Any] {
        return [
            "jsonrpc": "2.0",
            "id": id,
            "result": [
                "protocolVersion": "2024-11-05",
                "capabilities": [
                    "tools": ["listChanged": true],
                    "experimental": [
                        "claude/channel": [:] as [String: Any]
                    ]
                ],
                "serverInfo": [
                    "name": "brainbar",
                    "version": serverVersion,
                    "gitCommit": Bundle.main.object(forInfoDictionaryKey: "GitCommit") as? String ?? "unknown",
                    "title": "BrainLayer",
                    "description": "Persistent local memory: semantic search, knowledge graph, SQLite, and 16 BrainBar MCP tools.",
                    "websiteUrl": "https://brainlayer.etanheyman.com",
                    "icons": [[
                        "src": "https://brainlayer.etanheyman.com/logos/brainlayer.svg",
                        "mimeType": "image/svg+xml",
                        "sizes": ["any"],
                    ]],
                    "backupWriterStartedAtUnix": backupWriterStartedAtUnix,
                    "backupSnapshotInProgress": backupSnapshotInProgress,
                ] as [String: Any]
            ] as [String: Any]
        ]
    }

    // MARK: - tools/list

    private func handleToolsList(id: Any, session: PaletteSession) -> [String: Any] {
        return [
            "jsonrpc": "2.0",
            "id": id,
            "result": [
                "tools": exposedToolDefinitions(for: session)
            ]
        ]
    }

    private func handleResourcesList(id: Any) -> [String: Any] {
        // Tags are available on-demand via brain_tags; do not preload them into session context.
        return jsonRPCResult(id: id, result: ["resources": [Any]()])
    }

    // MARK: - tools/call

    private func handleToolsCall(
        id: Any,
        params: [String: Any],
        session: PaletteSession,
        deferStoreForBackup: Bool = false,
        submitAppend: SubmitAppend? = nil,
        unread: UnreadSearch? = nil
    ) -> [String: Any] {
        guard let toolName = params["name"] as? String else {
            return jsonRPCError(id: id, code: -32602, message: "Missing tool name")
        }

        let arguments = params["arguments"] as? [String: Any] ?? [:]

        if toolName == "expand_palette" {
            guard toolProfile == .core else {
                return jsonRPCError(id: id, code: -32601, message: "Unknown tool: \(toolName)")
            }
            return toolCallResult(id: id, output: expandPalette(session: session))
        }

        guard Self.toolDefinitions.contains(where: { ($0["name"] as? String) == toolName }) else {
            return jsonRPCError(id: id, code: -32601, message: "Unknown tool: \(toolName)")
        }

        guard isToolExposed(toolName, session: session)
                || Self.profileIndependentCallToolNames.contains(toolName) else {
            let message = "Tool '\(toolName)' is gated by the core MCP profile. "
                + "Call expand_palette, or set BRAINLAYER_MCP_PROFILE=full on the MCP server."
            return jsonRPCError(id: id, code: -32601, message: message)
        }

        let startedAt = ProcessInfo.processInfo.systemUptime
        if toolName == "brain_recall" { receiptStore.recordAgentRead(toolName: toolName) }
        func success(_ output: ToolOutput) -> [String: Any] {
            if toolName == "brain_search" || toolName == "brain_store" {
                let elapsed = Int(max(0, (ProcessInfo.processInfo.systemUptime - startedAt) * 1_000).rounded())
                let kind: BrainBarOperationReceipt.Kind = toolName == "brain_search" ? .search : .ingest
                let count = toolName == "brain_search"
                    ? BrainBarOperationReceipt.searchCount(in: output.text)
                    : (output.metadata["stored_new"] as? Bool).map { $0 ? 1 : 0 }
                self.receiptStore.record(BrainBarOperationReceipt(kind: kind, durationMillis: elapsed, count: count))
            }
            return self.toolCallResult(id: id, output: output)
        }
        func failure(_ error: Error) -> [String: Any] {
            if toolName == "brain_search" || toolName == "brain_store" {
                let elapsed = Int(max(0, (ProcessInfo.processInfo.systemUptime - startedAt) * 1_000).rounded())
                let kind: BrainBarOperationReceipt.Kind = toolName == "brain_search" ? .search : .ingest
                self.receiptStore.record(BrainBarOperationReceipt(
                    kind: kind, durationMillis: elapsed, count: nil, failed: true
                ))
            }
            return [
                "jsonrpc": "2.0",
                "id": id,
                "result": [
                    "content": [
                        ["type": "text", "text": Self.failureText(for: toolName, error: error)]
                    ],
                    "isError": true
                ] as [String: Any]
            ]
        }
        // Dispatch to handler
        do {
            try Self.validate(arguments: arguments, for: toolName)
            // NSNumber(1) also casts to Bool. Only a JSON boolean opts in.
            let meta = params["_meta"] as? [String: Any]
            func isTrue(_ key: String) -> Bool {
                (meta?[key] as? NSNumber).map { CFGetTypeID($0) == CFBooleanGetTypeID() && $0.boolValue } ?? false
            }
            let includeTiming = isTrue("brainlayer/timing")
            if toolName == "brain_store" {
                switch try handleBrainStore(arguments, session: session, deferForBackup: deferStoreForBackup) {
                case .ready(let output): return success(output)
                case .append(let write, let finish):
                    guard let submitAppend else { return success(finish(try write())) }
                    submitAppend(write) { result in
                        switch result {
                        case .success(let receipt): return success(finish(receipt))
                        case .failure(let error): return failure(error)
                        }
                    }
                    return [:]
                }
            }
            let output = try dispatchTool(
                name: toolName,
                arguments: arguments,
                includeTiming: includeTiming,
                // A bench or a test: `question_record.py` leaves it out of the record of agents'
                // questions. The answer is the same. Whoever asks for timing is measuring too.
                unrecorded: includeTiming || isTrue("brainlayer/unrecorded"),
                unread: unread
            )
            return success(output)
        } catch {
            return failure(error)
        }
    }

    /// brain_store failures speak the store outcome vocabulary, so an agent can
    /// tell "nothing was stored, and nothing is queued either" from a DEFERRED
    /// receipt. A bad request is REJECTED (resending it cannot succeed); anything
    /// else is ERROR (worth one retry). Other tools keep the generic wording.
    private static func failureText(for toolName: String, error: Error) -> String {
        guard toolName == "brain_store" else {
            return "Error: \(error.localizedDescription)"
        }
        let outcome: StoreOutcome
        switch error as? ToolError {
        case .missingParameter, .schemaValidation, .unknownTool:
            outcome = .rejected
        default:
            outcome = .error
        }
        return Formatters.formatStoreFailure(
            outcome: outcome,
            reason: error.localizedDescription,
            useColor: false
        )
    }

    private func toolCallResult(id: Any, output: ToolOutput) -> [String: Any] {
        var result: [String: Any] = [
            "content": [
                ["type": "text", "text": output.text]
            ]
        ]
        for (key, value) in output.metadata {
            result[key] = value
        }
        return [
            "jsonrpc": "2.0",
            "id": id,
            "result": result,
        ]
    }

    private func dispatchTool(
        name: String,
        arguments: [String: Any],
        includeTiming: Bool,
        unrecorded: Bool,
        unread: UnreadSearch? = nil
    ) throws -> ToolOutput {
        switch name {
        case "brain_search":
            return try handleBrainSearch(
                arguments, includeTiming: includeTiming, unrecorded: unrecorded, unread: unread
            )
        case "brain_get_person":
            return try handleBrainGetPerson(arguments)
        case "brain_recall":
            return try handleBrainRecall(arguments)
        case "brain_entity":
            return try handleBrainEntity(arguments)
        case "brain_digest":
            return try handleBrainDigest(arguments)
        case "brain_update":
            return try handleBrainUpdate(arguments)
        case "brain_expand":
            return try handleBrainExpand(arguments)
        case "brain_tags":
            return try handleBrainTags(arguments)
        case "brain_supersede":
            return try handleBrainSupersede(arguments)
        case "brain_archive":
            return try handleBrainArchive(arguments)
        case "brain_subscribe":
            return try handleBrainSubscribe(arguments)
        case "brain_unsubscribe":
            return try handleBrainUnsubscribe(arguments)
        case "brain_ack":
            return try handleBrainAck(arguments)
        case "brain_maintenance_rebuild_trigram":
            return try handleBrainMaintenanceRebuildTrigram(arguments)
        case "brain_backup_vacuum_into":
            return try handleBrainBackupVacuumInto(arguments)
        default:
            throw ToolError.unknownTool(name)
        }
    }

    // MARK: - Tool Handlers

    private func handleBrainSearch(
        _ args: [String: Any],
        includeTiming: Bool,
        unrecorded: Bool,
        unread preparedUnread: UnreadSearch?
    ) throws -> ToolOutput {
        let profileStartedAt = SearchProfileLogger.now()
        // This router is the trusted boundary: the profile id is always its own.
        // A client `_profile_query_id` is ignored, never echoed, forwarded or logged;
        // a valid shape does not make it server-chosen (#993 round 2, B1).
        let profileQueryID = SearchProfileLogger.isEnabled ? SearchProfileLogger.newQueryID() : nil
        guard let query = args["query"] as? String else {
            throw ToolError.missingParameter("query")
        }
        let requested = args["num_results"] as? Int ?? 5
        guard requested >= 0 else {
            throw ToolError.schemaValidation("num_results=\(requested) must be between 1 and 100")
        }
        // Match the Python helper's zero default even when searching locally.
        let limit = requested == 0 ? 5 : min(requested, 100)
        let project = args["project"] as? String
        let source = args["source"] as? String
        let tag = (args["tag"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        let subscriberID = (args["agent_id"] as? String) ?? (args["subscriber_id"] as? String)
        let unreadOnly = args["unread_only"] as? Bool ?? false
        // Unadvertised opt-in (Etan's letter: hidden classes are "opt-in only, and the opt-in
        // switch stays unadvertised"): reveals agents' thinking and desktop rows, never
        // brain-workers. Same name as the Python path's flag. Deliberately absent from the
        // tool's inputSchema and description. Answered by BrainBar's own search, as
        // agent_id/unread_only searches already are.
        let includeHiddenSourceClasses = args["include_hidden_source_classes"] as? Bool ?? false
        let sourceCountsAsFilter: Bool
        if let source {
            let trimmed = source.trimmingCharacters(in: .whitespacesAndNewlines)
            sourceCountsAsFilter = !trimmed.isEmpty && trimmed != "all"
        } else {
            sourceCountsAsFilter = false
        }
        // importance_min may arrive as Int or Double from JSON
        let importanceMin: Double? = if let d = args["importance_min"] as? Double { d }
            else if let i = args["importance_min"] as? Int { Double(i) }
            else { nil }
        let created: SearchDateRange?
        do {
            created = try SearchDateRange(from: args["date_from"] as? String, to: args["date_to"] as? String)
        } catch let invalid as SearchDateRange.Invalid {
            throw ToolError.operationFailed(invalid.message)
        }
        if unreadOnly && subscriberID == nil {
            throw ToolError.missingParameter("agent_id")
        }
        // Every search reads on the search connection. The server passes `preparedUnread`, so a
        // search it runs never touches the writable connection; a direct caller's does, right here.
        let db = try searchDB()
        let unread = unreadOnly ? preparedUnread ?? unreadSearch(arguments: args) : nil
        SearchProfileLogger.log(
            scope: "search.brainbar",
            step: "router_dispatch",
            queryID: profileQueryID,
            durMS: SearchProfileLogger.durationMS(since: profileStartedAt)
        )

        let timing = SearchTiming()
        func localKGSection() throws -> String {
            let start = SearchProfileLogger.now()
            defer { timing.kgMS = SearchProfileLogger.durationMS(since: start) }
            guard args["include_kg"] as? Bool == true else { return "" }
            let hasActiveFilters = project != nil || sourceCountsAsFilter || tag != nil || subscriberID != nil || importanceMin != nil
                || created != nil
            if hasActiveFilters {
                return ""
            }
            let detected = entityCache.detectEntities(in: query)
            guard let first = detected.first else {
                return ""
            }
            let facts = try db.lookupEntityFacts(entityIDs: first.ids)
            if facts.isEmpty {
                return ""
            }
            return TextFormatter.formatKGFacts(entity: first.name, facts: facts)
        }

        var partialFilter: [String: Any]?
        func searchViaBrainBarDatabase(reason: String) throws -> (text: String, metadata: [String: Any], timedOut: Bool) {
            let localStart = SearchProfileLogger.now()
            let subscriber = try unread?.subscriber.get()
            let found = try db.search(
                query: query,
                limit: limit,
                project: project,
                source: source,
                tag: tag,
                importanceMin: importanceMin,
                created: created,
                subscriber: subscriber,
                unreadOnly: unreadOnly,
                includeHiddenSourceClasses: includeHiddenSourceClasses,
                timeLimit: localSearchTimeLimit
            )
            // `brain_subscribe` reports the delivered mark, so a search that was cut off does not
            // move it. Which messages count as unread depends only on what the agent acknowledged.
            if let unread, found.incomplete == nil, found.maxRowID > 0 {
                unread.deliveredThrough = found.maxRowID
                if preparedUnread == nil {
                    try writeDB().markDelivered(agentID: unread.agentID, seq: found.maxRowID)
                }
            }
            let localMS = SearchProfileLogger.durationMS(since: localStart)
            timing.localMS = localMS
            let cut = found.incomplete.map(Self.cutCode)
            // Public on purpose (fixed codes and numbers only): NSLog text is redacted in the
            // unified log, which left the 2026-12-24 stall without a recorded reason.
            Self.logger.notice("search fallback reason=\(reason, privacy: .public) ms=\(Int(localMS), privacy: .public) cut=\(cut ?? "none", privacy: .public)")
            let start = SearchProfileLogger.now()
            defer { timing.formatMS = SearchProfileLogger.durationMS(since: start) }
            let typedResults = found.rows.map(SearchResult.init(payload:))
            var text = ""
            // "No results found" would be a lie about a search that did not finish.
            if found.incomplete == nil || !typedResults.isEmpty {
                text = TextFormatter.formatSearchResults(
                    query: query,
                    results: typedResults,
                    total: typedResults.count,
                    detail: args["detail"] as? String ?? "compact",
                    scopedProject: project
                )
            }
            var route = ["s": "l", "why": reason]
            if let incomplete = found.incomplete {
                let notice = Self.incompleteSearchNotice(incomplete, shown: typedResults.count, timeLimit: localSearchTimeLimit)
                text += text.isEmpty ? notice : "\n" + notice
                route["cut"] = cut
            }
            var metadata: [String: Any] = ["_meta": route]
            // The local retry can fill an empty helper answer. Never attach the helper's
            // empty rows to notes found here, or warn when the retry filled the page.
            if found.incomplete == nil, typedResults.count < limit,
               var partialFilter, let notice = partialFilter["notice"] as? String {
                text += text.isEmpty ? notice : "\n" + notice
                if typedResults.isEmpty {
                    partialFilter.removeValue(forKey: "query")
                    metadata["structuredContent"] = partialFilter
                }
            }
            return (text, metadata, found.incomplete == .timeLimit)
        }

        // Decide first, search second: an error in the local search is not a helper failure, and
        // must not start a second local search.
        var helperAnswer: HybridSearchResponse?
        var fallback: (reason: String, note: String) = ("helper_not_eligible", "")
        if hybridSearchClient != nil, subscriberID == nil, !unreadOnly, !includeHiddenSourceClasses {
            do {
                let response = try timing.waiting {
                    try hybridSearchWithinBudget(arguments: hybridSearchArguments(
                        query: query,
                        limit: limit,
                        project: project,
                        source: source,
                        tag: tag,
                        importanceMin: importanceMin,
                        created: created,
                        detail: args["detail"] as? String,
                        unrecorded: unrecorded,
                        profileQueryID: profileQueryID
                    ))
                }
                if let response {
                    timing.helper = response.metadata["ms"] as? [String: Any] ?? [:]
                    if !Self.confirmsLimits(
                        response.metadata, tag: tag, created: created,
                        source: sourceCountsAsFilter ? source : nil, importanceMin: importanceMin
                    ) {
                        NSLog("[BrainBar] Hybrid search helper did not confirm the search filters, falling back to BrainBar database search")
                        fallback = ("helper_no_limits", "")
                    } else {
                        if let fields = response.metadata["structuredContent"] as? [String: Any],
                           fields["degrade_reason"] as? String == "incomplete_filter" {
                            partialFilter = fields
                        }
                        if hybridSearchResponseIsEmpty(response) {
                            NSLog("[BrainBar] Hybrid search helper returned empty results, falling back to BrainBar database search")
                            fallback = ("empty_results", "")
                        } else {
                            helperAnswer = response
                        }
                    }
                } else {
                    NSLog("[BrainBar] Hybrid search helper exceeded %.3fs budget, falling back to BrainBar database search", hybridSearchBudget)
                    fallback = ("not_ready", "")
                }
            } catch let blocked as BrainBarKegLaunch.Blocked {
                fallback = ("helper_updating", "\nSearch mode: BrainBar database fallback (\(blocked.localizedDescription))")
            } catch let failure as HybridBudgetFailure {
                let reason = failure == .busy ? "hybrid helper busy past budget" : "hybrid helper exceeded budget"
                NSLog("[BrainBar] Search mode: BrainBar database fallback (%@)", reason)
                fallback = (failure == .busy ? "helper_busy" : "budget_exceeded", "\nSearch mode: BrainBar database fallback (\(reason))")
            } catch {
                NSLog("[BrainBar] Hybrid search helper failed, falling back to BrainBar database search: %@", HybridSearchHelperError.loggable(error))
                fallback = ("helper_error", "")
            }
        }

        // A restore can land while the helper is running. Check at the point where either
        // fallback or the optional local knowledge lookup would start using this handle.
        guard let identity = db.currentFileIdentity else { throw ToolError.storeChanged }
        if let unread, unread.readerIdentity != identity { throw ToolError.storeChanged }
        let textSection: String
        let metadata: [String: Any]
        let kgSection: String
        if let response = helperAnswer {
            let start = SearchProfileLogger.now()
            var helperMetadata = response.metadata
            let structured = helperMetadata["structuredContent"] as? [String: Any]
            let rendered: String
            if args["detail"] as? String != "full", var structured,
               let results = structured["results"] as? [[String: Any]] {
                let lookup = try? localKGSection()
                kgSection = lookup ?? ""
                if lookup == nil || !kgSection.isEmpty, structured.removeValue(forKey: "weak_match") != nil {
                    helperMetadata["structuredContent"] = structured
                }
                rendered = TextFormatter.formatSearchResults(
                    query: query, results: results.map(SearchResult.init(payload:)),
                    total: structured["total"] as? Int ?? results.count,
                    scopedProject: project
                ) + hybridSearchNotices(structured)
            } else {
                rendered = hybridFullText(response, includeKG: args["include_kg"] as? Bool == true)
                kgSection = ""
            }
            let notice: String?
            if let partial = partialFilter?["notice"] as? String {
                notice = partial
            } else if response.metadata["fts_incomplete"] as? Bool == true || structured?["fts_incomplete"] as? Bool == true {
                let warning = "Word search stopped early. Results may be incomplete."
                let advice = structured?["results"] is [Any] ? " Try again with fewer, rarer words." : ""
                notice = warning + advice
            } else {
                notice = nil
            }
            // Full helper text already includes the warning. Compact text is rebuilt above.
            if let notice, !rendered.hasSuffix("\n" + notice) {
                textSection = rendered + (rendered.isEmpty ? "" : "\n") + notice
            } else {
                textSection = rendered
            }
            timing.formatMS = SearchProfileLogger.durationMS(since: start) - timing.kgMS
            metadata = sanitizedHybridMetadata(helperMetadata, notice: notice)
        } else {
            let local = try searchViaBrainBarDatabase(reason: fallback.reason)
            textSection = local.text + fallback.note
            metadata = local.metadata
            // The time is up, so the facts lookup does not start either.
            kgSection = local.timedOut ? "" : (try? localKGSection()) ?? ""
        }

        let text = kgSection.isEmpty ? textSection : kgSection + "\n\n" + textSection
        guard includeTiming else { return ToolOutput(text: text, metadata: metadata) }
        var output = metadata
        var route = metadata["_meta"] as? [String: Any] ?? [:]
        route["ms"] = timing.wire(totalMS: SearchProfileLogger.durationMS(since: profileStartedAt))
        // Keep observations separate from the additive durations. Never forward arbitrary helper fields.
        if let device = timing.helper["device"] as? String, ["cpu", "mps"].contains(device) {
            route["d"] = device
        }
        if let presence = timing.helper["presence"] as? String, ["present", "away"].contains(presence) {
            route["i"] = presence
        }
        if let retry = timing.helper["retry"] as? Int, (0...1).contains(retry) { route["b"] = retry }
        if timing.helper["ftsInterrupted"] as? Int == 1 { route["x"] = 1 }
        // A request can include multiple passes. Never expose the helper's fallback reason.
        if let fallback = timing.helper["flatFallback"] {
            if let reason = fallback as? String, !reason.isEmpty { route["f"] = "fallback" }
        } else if let scan = timing.helper["flat"] as? String, ["load", "reuse"].contains(scan) {
            route["f"] = scan
        }
        output["_meta"] = route
        return ToolOutput(text: text, metadata: output)
    }

    private static func cutCode(_ incomplete: BrainDatabase.SearchOutcome.Incomplete) -> String {
        switch incomplete {
        case .timeLimit: return "time_limit"
        case .databaseError: return "database_error"
        }
    }

    static func incompleteSearchNotice(
        _ incomplete: BrainDatabase.SearchOutcome.Incomplete,
        shown: Int,
        timeLimit: TimeInterval
    ) -> String {
        let cause: String
        switch incomplete {
        case .timeLimit: cause = "Search stopped at its \(String(format: "%g", timeLimit)) s limit"
        case .databaseError(let code): cause = "Search stopped on a database error (SQLite \(code))"
        }
        return shown == 0
            ? cause + " before it found anything. This does not mean nothing matches: try again, or use fewer, rarer words."
            : cause + ", so this list is incomplete: try again, or use fewer, rarer words."
    }

    /// Older helpers can drop source and importance when routing history questions to recall.
    private static func confirmsLimits(
        _ metadata: [String: Any], tag: String?, created: SearchDateRange?, source: String?, importanceMin: Double?
    ) -> Bool {
        let asked = [tag, created?.first, created?.last]
        let extended = source != nil || importanceMin != nil
        if !extended && asked.allSatisfy({ $0 == nil }) { return true }
        guard let limits = metadata["limits"] as? [Any], limits.count == (extended ? 5 : 3),
              limits.prefix(3).map({ $0 as? String }) == asked else { return false }
        guard extended else { return true }
        guard (limits[3] as? String) == source else { return false }
        if let importanceMin {
            guard let value = limits[4] as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID() else { return false }
            return value.doubleValue == importanceMin
        }
        return limits[4] is NSNull
    }

    private func hybridSearchResponseIsEmpty(_ response: HybridSearchResponse) -> Bool {
        if let structured = response.metadata["structuredContent"] as? [String: Any] {
            if let total = structured["total"] as? Int {
                return total == 0
            }
            if let total = structured["total"] as? NSNumber {
                return total.intValue == 0
            }
            if let results = structured["results"] as? [Any] {
                return results.isEmpty
            }
        }

        return response.text.contains(" - 0 of 0 shown")
    }

    func hybridSearchWithinBudget(arguments: [String: Any]) throws -> HybridSearchResponse? {
        guard let hybridSearchClient else { return nil }
        if let readinessProvider = hybridSearchClient as? HybridSearchReadinessProviding,
           !readinessProvider.isReady {
            let helper = hybridSearchClient as? HybridSearchHelperClient
            try helper?.checkLaunchCustody()
            let recoveryError = helper?.recoveryError
            readinessProvider.startWarming()
            if let recoveryError { throw recoveryError }
            return nil
        }

        let flight = UUID()
        let admitted = hybridFlightLock.withLock {
            guard stuckHybridFlights.isEmpty else { return false }
            hybridFlights.insert(flight)
            return true
        }
        guard admitted else { throw HybridBudgetFailure.busy }
        let group = DispatchGroup()
        let argumentBox = HybridSearchArgumentBox(arguments: arguments)
        let resultBox = HybridSearchResultBox()
        group.enter()
        hybridSearchExecutor {
            defer {
                self.hybridFlightLock.withLock {
                    self.hybridFlights.remove(flight)
                    self.stuckHybridFlights.remove(flight)
                }
                group.leave()
            }
            let outcome = Result { try hybridSearchClient.search(arguments: argumentBox.arguments) }
            resultBox.set(outcome)
        }

        let timeout = DispatchTime.now() + .nanoseconds(Int(hybridSearchBudget * 1_000_000_000))
        guard group.wait(timeout: timeout) == .success else {
            hybridFlightLock.withLock {
                // Completion shares this lock so it cannot leave a stale stuck marker.
                if hybridFlights.contains(flight) { stuckHybridFlights.insert(flight) }
            }
            throw HybridBudgetFailure.timedOut
        }

        return try resultBox.get()?.get()
    }

    private func hybridFullText(_ response: HybridSearchResponse, includeKG: Bool) -> String {
        guard !includeKG,
              let structured = response.metadata["structuredContent"] as? [String: Any],
              let entity = structured["entity"] as? String,
              let facts = structured["facts"] as? [[String: Any]], !facts.isEmpty,
              let preamble = response.text.range(of: "\n### KG Facts for \(entity)\n"),
              let firstResult = response.text.range(of: "\n### 1.", range: preamble.upperBound..<response.text.endIndex)
        else { return response.text }
        // The helper's known KG framing precedes result 1. Preserve the complete
        // result body, including any headings inside the retrieved document.
        return String(response.text[..<preamble.lowerBound]) + String(response.text[firstResult.lowerBound...])
    }

    private func hybridSearchNotices(_ structured: [String: Any]) -> String {
        var notices: [String] = []
        if structured["weak_match"] as? Bool == true {
            notices.append("No strong match: none of these notes looks like an answer, so it may not be in the memory.")
        }
        if structured["search_mode"] as? String == "fts_fallback" {
            notices.append("Search mode: FTS fallback (\(structured["fallback_reason"] as? String ?? "unknown")); vector embedding was skipped.")
        }
        if structured["kg_degraded"] as? Bool == true {
            notices.append("KG search degraded: \(structured["kg_degrade_reason"] as? String ?? "unknown")")
        }
        if structured["order"] as? String == "origin" {
            notices.append("Order: origin (\(structured["order_scope"] as? String ?? "unknown"))")
        }
        return notices.isEmpty ? "" : "\n" + notices.joined(separator: "\n")
    }

    // Wire contract: _meta.s is h (hybrid helper) or l (local lexical fallback).
    // Only fallback includes why; these route values are stable for share measurements.
    // _meta.cut appears only on a fallback that did not finish: time_limit or database_error.
    private func sanitizedHybridMetadata(_ metadata: [String: Any], notice: String?) -> [String: Any] {
        var allowed: [String: Any] = [:]
        if var structuredContent = metadata["structuredContent"] as? [String: Any] {
            // The query already appears in the text envelope; send it only once.
            structuredContent.removeValue(forKey: "query")
            if let notice { structuredContent["notice"] = notice }
            allowed["structuredContent"] = structuredContent
        }
        allowed["_meta"] = ["s": "h"]
        return allowed
    }

    private func hybridSearchArguments(
        query: String,
        limit: Int,
        project: String?,
        source: String?,
        tag: String?,
        importanceMin: Double?,
        created: SearchDateRange?,
        detail: String?,
        unrecorded: Bool,
        profileQueryID: String?
    ) -> [String: Any] {
        var arguments: [String: Any] = [
            "query": query,
            "num_results": limit,
            "source": source ?? "all",
            // Native unscoped search already spans the corpus (including its
            // lexical fallback). The service has no project CWD; Python's
            // implicit worker policy would otherwise deny every result.
            "consumer": project == nil ? "orchestrator" : "worker",
            "detail": detail ?? "compact"
        ]
        if let project {
            arguments["project"] = project
        }
        if let tag {
            arguments["tag"] = tag
        }
        if let importanceMin {
            arguments["importance_min"] = importanceMin
        }
        if let first = created?.first {
            arguments["date_from"] = first
        }
        if let last = created?.last {
            arguments["date_to"] = last
        }
        if unrecorded {
            arguments["_unrecorded"] = true
        }
        if let profileQueryID {
            arguments["_profile_query_id"] = profileQueryID
        }
        return arguments
    }

    private enum StorePlan {
        case ready(ToolOutput)
        case append(BrainDatabase.AppendWork, (BrainDatabase.QueueReceipt) -> ToolOutput)
    }

    private func handleBrainStore(
        _ args: [String: Any],
        session: PaletteSession,
        deferForBackup: Bool = false
    ) throws -> StorePlan {
        guard let content = args["content"] as? String else {
            throw ToolError.missingParameter("content")
        }
        guard !content.utf8.contains(0) else {
            throw ToolError.schemaValidation("content contains an embedded NUL (U+0000)")
        }
        guard !content.allSatisfy(\.isWhitespace) else {
            throw ToolError.schemaValidation("content must contain non-whitespace text")
        }
        let tags = args["tags"] as? [String] ?? []
        let importance = args["importance"] as? Int ?? 5
        let project = args["project"] as? String
        // Self-reported by the caller (MCP cannot see who is calling). Never inferred
        // from agent_id or the session; an invalid value is dropped, not stored.
        let callerModel = args["caller_model"] as? String
        if deferForBackup {
            return try queueBrainStore(
                content: content,
                tags: tags,
                importance: importance,
                source: "mcp",
                project: project,
                conversationID: session.conversationID,
                reason: "BACKUP_SNAPSHOT",
                callerModel: callerModel
            )
        }
        guard let db = handleLock.withLock({ database }) else {
            return try queueBrainStore(
                content: content,
                tags: tags,
                importance: importance,
                source: "mcp",
                project: project,
                conversationID: session.conversationID,
                reason: "DB_NOT_OPEN",
                callerModel: callerModel
            )
        }
        do {
            switch try db.prepareStoreWithinBudget(
                content: content,
                tags: tags,
                importance: importance,
                source: "mcp",
                project: project,
                conversationID: session.conversationID,
                callerModel: callerModel,
                busyTimeoutMillis: Self.mcpStoreBusyTimeoutMillis,
                retries: Self.mcpStoreRetries
            ) {
            case .stored(let stored):
                // Even inspecting the queue takes its exclusive lock. Let the serial
                // scheduler inspect it and own all replay, including during backoff.
                scheduleDrainForExistingPendingStores(db: db)
                return .ready(ToolOutput(
                    text: Formatters.formatStoreResult(
                        chunkId: stored.chunkID,
                        // Echo what was stored, not what was sent (#962 review N3):
                        // the receipt lands in the agent transcript.
                        tags: SecretScrubber.tagsForStorage(tags),
                        outcome: stored.outcome,
                        useColor: false
                    ),
                    metadata: [
                        "queued": false,
                        // STORED vs DUPLICATE: both resolve to chunk_id and both are
                        // success, but only one of them wrote a row. An agent that
                        // cannot tell them apart re-stores.
                        "status": stored.outcome.status,
                        "stored_new": stored.outcome.storedNew,
                        "chunk_id": stored.chunkID,
                        "flushed_count": 0,
                        "_brainbarStoredChunk": [
                            "chunk_id": stored.chunkID,
                            "rowid": stored.rowID
                        ],
                        "_brainbarFlushedQueuedChunks": [] as [[String: Any]]
                    ]
                ))
            case .append(let reason, let write):
                return .append(write) { [self] receipt in
                    let (queueID, queuedAt, chunkID) = receipt
                    schedulePendingStoreDrain(db: db, chunkID: chunkID)
                    // A target retry ends when its own ID disappears. Keep older
                    // failed lines on the shared scan even if this append succeeds.
                    scheduleDrainForExistingPendingStores(db: db)
                    return queuedBrainStoreOutput(
                        queueID: queueID,
                        queuedAt: queuedAt,
                        chunkID: chunkID,
                        queuePath: db.pendingStoreQueuePathForReceipt(),
                        reason: reason
                    )
                }
            }
        } catch BrainDatabase.DBError.notOpen {
            return try queueBrainStore(
                content: content,
                tags: tags,
                importance: importance,
                source: "mcp",
                project: project,
                conversationID: session.conversationID,
                reason: "DB_NOT_OPEN",
                callerModel: callerModel
            )
        }
    }

    private func schedulePendingStoreDrain(db: BrainDatabase, chunkID: String) {
        Self.schedulePendingStoreDrain(
            scheduler: pendingStoreDrainScheduler,
            db: db,
            chunkID: chunkID,
            delay: Self.pendingStoreDrainInitialDelay
        )
    }

    private static func schedulePendingStoreDrain(
        scheduler: PendingStoreDrainScheduler,
        db: BrainDatabase,
        chunkID: String,
        delay: TimeInterval
    ) {
        guard !scheduler.stopped else { return }
        let drainKey = "\(ObjectIdentifier(db).hashValue):\(chunkID)"
        guard scheduler.registry.insert(drainKey) else { return }

        scheduler.queue.asyncAfter(deadline: .now() + delay) { [weak scheduler, weak db] in
            guard let scheduler, let db else { return }
            guard !scheduler.stopped else { return }
            scheduler.backupGate.withDrain {
                drainPendingStoreTarget(
                    scheduler: scheduler,
                    db: db,
                    chunkID: chunkID,
                    drainKey: drainKey,
                    delay: delay
                )
            }
        }
    }

    private static func drainPendingStoreTarget(
        scheduler: PendingStoreDrainScheduler,
        db: BrainDatabase,
        chunkID: String,
        drainKey: String,
        delay: TimeInterval
    ) {
        guard db.isOpen else {
            finishPendingStoreDrain(scheduler: scheduler, drainKey: drainKey)
            return
        }

        let targetIdentity = "chunk:\(chunkID)"
        guard let before = db.pendingStoreQueueSnapshotIfReadable() else {
            reschedulePendingStoreDrain(
                scheduler: scheduler,
                db: db,
                chunkID: chunkID,
                drainKey: drainKey,
                delay: delay,
                flushedAny: false
            )
#if DEBUG
            scheduler.onUnreadableTargetRetryForTesting?(chunkID)
#endif
            return
        }
        guard before.identityKeys.contains(targetIdentity) else {
            finishPendingStoreDrain(scheduler: scheduler, drainKey: drainKey)
            return
        }

        let flushedStores = db.flushPendingStores(
            busyTimeoutMillis: mcpStoreBusyTimeoutMillis,
            retries: mcpStoreRetries,
            shouldReplay: { !scheduler.stopped && !scheduler.backupGate.isBackupRequested }
        )
        if !flushedStores.isEmpty {
            scheduler.onFlushed?(flushedStores)
        }
        guard !scheduler.stopped else { return }
        guard let after = db.pendingStoreQueueSnapshotIfReadable() else {
            reschedulePendingStoreDrain(
                scheduler: scheduler,
                db: db,
                chunkID: chunkID,
                drainKey: drainKey,
                delay: delay,
                flushedAny: !flushedStores.isEmpty
            )
            return
        }
        guard after.identityKeys.contains(targetIdentity) else {
            finishPendingStoreDrain(scheduler: scheduler, drainKey: drainKey)
            return
        }

        reschedulePendingStoreDrain(
            scheduler: scheduler,
            db: db,
            chunkID: chunkID,
            drainKey: drainKey,
            delay: delay,
            flushedAny: !flushedStores.isEmpty
        )
    }

    private static func reschedulePendingStoreDrain(
        scheduler: PendingStoreDrainScheduler,
        db: BrainDatabase,
        chunkID: String,
        drainKey: String,
        delay: TimeInterval,
        flushedAny: Bool
    ) {
        let nextDelay = flushedAny
            ? pendingStoreDrainInitialDelay
            : min(pendingStoreDrainMaxDelay, max(pendingStoreDrainInitialDelay, delay * 2.0))
        scheduler.queue.asyncAfter(deadline: .now() + nextDelay) { [weak scheduler, weak db] in
            guard let scheduler, let db else { return }
            guard !scheduler.stopped else { return }
            scheduler.backupGate.withDrain {
                drainPendingStoreTarget(
                    scheduler: scheduler,
                    db: db,
                    chunkID: chunkID,
                    drainKey: drainKey,
                    delay: nextDelay
                )
            }
        }
    }

    private static func finishPendingStoreDrain(
        scheduler: PendingStoreDrainScheduler,
        drainKey: String
    ) {
        scheduler.registry.remove(drainKey)
    }

    private func queueBrainStore(
        content: String,
        tags: [String],
        importance: Int,
        source: String,
        project: String?,
        conversationID: String,
        reason: String,
        callerModel: String? = nil
    ) throws -> StorePlan {
        guard let dbPath else {
            throw ToolError.noDatabase
        }
        return .append({
            try BrainDatabase.queuePendingStore(
                dbPath: dbPath, content: content, tags: tags, importance: importance, source: source,
                project: project, conversationID: conversationID, callerModel: callerModel,
                reason: reason, lockTimeout: BrainDatabase.appendLockTimeout
            )
        }) { [self] queued in
            // Opening the DB or ending the backup may have scanned before this write.
            if !backupSnapshotInProgress, let db = handleLock.withLock({ database }) {
                schedulePendingStoreDrain(db: db, chunkID: queued.chunkID)
            }
            return queuedBrainStoreOutput(
                queueID: queued.queueID, queuedAt: queued.queuedAt, chunkID: queued.chunkID,
                queuePath: BrainDatabase.pendingStoreQueuePathForReceipt(dbPath: dbPath), reason: reason
            )
        }
    }

    private func queuedBrainStoreOutput(
        queueID: String,
        queuedAt: String,
        chunkID: String,
        queuePath: URL,
        reason: String = "DB_BUSY"
    ) -> ToolOutput {
        let action = Self.deferredQueueAction(for: queuePath)
        return ToolOutput(
            text: Formatters.formatStoreResult(chunkId: chunkID, queued: true, queuedReason: reason, useColor: false),
            metadata: [
                "queued": true,
                "status": "DEFERRED",
                "queue_id": queueID,
                "queued_at": queuedAt,
                "chunk_id": chunkID,
                "related": [] as [String],
                "deferred": [
                    "status": "DEFERRED",
                    "reason": reason,
                    "chunk_id": chunkID,
                    "queue_id": queueID,
                    "queued_at": queuedAt,
                    "queue_path": queuePath.path,
                    "action": action
                ] as [String: Any],
                "flushed_count": 0,
                "_brainbarFlushedQueuedChunks": [] as [[String: Any]]
            ]
        )
    }

    private static func deferredQueueAction(for queuePath: URL) -> String {
        queuePath.lastPathComponent == "pending-stores.jsonl" ? "queued_for_replay" : "queued_for_drain"
    }

    private func handleBrainGetPerson(_ args: [String: Any]) throws -> ToolOutput {
        guard let name = args["name"] as? String else {
            throw ToolError.missingParameter("name")
        }
        let context = args["context"] as? String
        let numMemories = min(args["num_memories"] as? Int ?? 10, 50)
        let db = try readDB()
        guard let person = try db.getPersonContext(name: name, context: context, numMemories: numMemories) else {
            return ToolOutput(text: "No person entity found matching '\(name)'.")
        }
        return ToolOutput(text: Formatters.formatEntityCard(entity: person, useColor: false))
    }

    private func handleBrainRecall(_ args: [String: Any]) throws -> ToolOutput {
        let db = try readDB()
        let mode = args["mode"] as? String ?? "stats"
        let limit = min(100, max(1, args["limit"] as? Int ?? 8))
        if mode == "injections" {
            let sessionId = args["session_id"] as? String
            let events = try db.listInjectionEvents(sessionID: sessionId, limit: limit)
            if events.isEmpty {
                return ToolOutput(text: "│ No injection events found")
            }
            var lines: [String] = []
            lines.append("┌─ brain_recall injections (\(events.count) events)")
            for event in events {
                lines.append("│  [\(event.timestamp.prefix(19))] \(event.sessionID)")
                lines.append("│    \(event.summaryLine)")
                if !event.chunkIDs.isEmpty {
                    lines.append("│    " + event.chunkIDs.joined(separator: ", "))
                }
            }
            lines.append("└─")
            return ToolOutput(text: lines.joined(separator: "\n"))
        }
        if mode == "context" {
            let sessionId = args["session_id"] as? String ?? ""
            if !sessionId.isEmpty {
                let results = try db.recallSession(sessionId: sessionId, limit: limit)
                let typedResults = results.map(SearchResult.init(payload:))
                return ToolOutput(text: TextFormatter.formatRecalledContext(query: "session:\(sessionId)", results: typedResults))
            }
        }
        let stats = try db.recallStats(summaryOnly: true)
        let statsText = TextFormatter.formatStats(StatsResult(payload: stats))
        guard mode != "stats" else {
            return ToolOutput(text: statsText)
        }
        let notice = mode == "context"
            ? "brain_recall mode \"context\" requires session_id; returned stats instead."
            : "brain_recall mode \"\(mode)\" is not implemented by the served BrainBar handler; returned stats instead."
        return ToolOutput(text: statsText + "\n\n" + notice)
    }

    private func handleBrainEntity(_ args: [String: Any]) throws -> ToolOutput {
        guard let query = args["query"] as? String else {
            throw ToolError.missingParameter("query")
        }
        let db = try readDB()
        guard let entity = try db.lookupEntity(query: query) else {
            return ToolOutput(text: "\u{2502} No entity found for \"\(query)\"")
        }
        return ToolOutput(text: TextFormatter.formatEntitySimple(
            EntityCard(lookupPayload: entity), archived: entity["archived"] as? Bool == true
        ))
    }

    private func handleBrainDigest(_ args: [String: Any]) throws -> ToolOutput {
        guard let content = args["content"] as? String else {
            throw ToolError.missingParameter("content")
        }
        let project = (args["project"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        let title = (args["title"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        let db = try writeDB()
        let result = try db.digest(content: content, project: project, title: title)
        if let error = result["error"] as? String {
            throw ToolError.operationFailed(error)
        }
        let integrityKeys = [
            "content_integrity",
            "expected_characters",
            "stored_characters",
            "expected_bytes",
            "stored_bytes"
        ]
        var metadata: [String: Any] = [:]
        for key in integrityKeys {
            metadata[key] = result[key]
        }
        return ToolOutput(
            text: TextFormatter.formatDigestResult(DigestResult(payload: result)),
            metadata: metadata
        )
    }

    private func handleBrainUpdate(_ args: [String: Any]) throws -> ToolOutput {
        let db = try writeDB()
        let chunkId = args["chunk_id"] as? String ?? ""
        if chunkId.isEmpty {
            throw ToolError.missingParameter("chunk_id")
        }
        let importance = args["importance"] as? Int
        let tags = args["tags"] as? [String]
        if importance == nil && tags == nil {
            throw ToolError.missingParameter("importance or tags")
        }
        // Echo what was stored, not what was sent: the answer lands in the agent transcript.
        let storedTags = try db.updateChunk(id: chunkId, importance: importance, tags: tags)
        let updatedImportance = importance.map { " imp:\($0)" } ?? ""
        let updatedTags = storedTags.map { " tags:\($0.joined(separator: ","))" } ?? ""
        return ToolOutput(text: "\u{2714} Updated \(chunkId)" + updatedImportance + updatedTags)
    }

    private func handleBrainExpand(_ args: [String: Any]) throws -> ToolOutput {
        guard let chunkId = args["chunk_id"] as? String else {
            throw ToolError.missingParameter("chunk_id")
        }
        let db = try readDB()
        let before = args["before"] as? Int ?? 3
        let after = args["after"] as? Int ?? 3
        let expanded = try db.expandChunk(
            id: chunkId,
            before: before,
            after: after,
            includeFullTargetContent: true
        )
        let target = expanded["target"] as? [String: Any] ?? [:]
        let context = expanded["context"] as? [[String: Any]] ?? []
        var lines: [String] = []
        lines.append("\u{250c}\u{2500} brain_expand: \(chunkId)")
        // Thinking rows are shown here, as desktop rows always were, but labelled so an agent
        // never reads an agent's thinking as something it said.
        func isThinking(_ row: [String: Any]) -> Bool {
            (row["source_class"] as? String) == SearchResult.thinkingSourceClass
        }
        if let thread = expanded["t3_thread"] as? [String: Any],
           let link = thread["link"] as? String {
            let title = (thread["title"] as? String) ?? ""
            let project = (thread["project"] as? String).map { " \u{00b7} \($0)" } ?? ""
            lines.append("\u{251c}\u{2500} T3 thread: \(title)\(project) \u{00b7} \(link)")
        }
        if let reason = target["archive_reason"] as? String {
            lines.append("\u{251c}\u{2500} Archive reason: \(reason)")
        }
        let targetContent = (target["content"] as? String) ?? ""
        if !targetContent.isEmpty {
            lines.append(isThinking(target)
                ? "\u{251c}\u{2500} Target (\(SearchResult.thinkingLabel))"
                : "\u{251c}\u{2500} Target")
            lines.append("\u{2502} \(targetContent)")
        }
        if !context.isEmpty {
            lines.append("\u{251c}\u{2500} Context (\(context.count) chunks)")
            for c in context {
                let cid = c["chunk_id"] as? String ?? ""
                let snippet = String(((c["content"] as? String) ?? "").prefix(80))
                let label = isThinking(c) ? "(\(SearchResult.thinkingLabel)) " : ""
                lines.append("\u{2502}  [\(cid)] \(label)\(snippet)")
            }
        }
        lines.append("\u{2514}\u{2500}")
        return ToolOutput(text: lines.joined(separator: "\n"))
    }

    private func handleBrainTags(_ args: [String: Any]) throws -> ToolOutput {
        let db = try readDB()
        let query = args["query"] as? String
        let limit = min(max(1, args["limit"] as? Int ?? 50), Int(Int32.max) - 1)
        do {
            let list = try db.tagList(query: query, limit: limit + 1)
            return ToolOutput(text: Self.tagListText(list, query: query, limit: limit))
        } catch BrainDatabase.TagListError.timeLimit {
            return ToolOutput(text: "Tag listing stopped at its 4 s limit. Results are incomplete. Try a more specific tag query.")
        }
    }

    static func tagListText(_ list: BrainDatabase.TagList, query: String?, limit: Int = .max) -> String {
        let tags = list.rows
        if tags.isEmpty {
            let matchingQuery = query.map { " matching \"\($0)\"" } ?? ""
            return "\u{2502} No tags found" + matchingQuery
        }
        var lines: [String] = []
        let shown = tags.prefix(limit)
        lines.append("\u{250c}\u{2500} brain_tags (\(shown.count) tags)")
        if list.raw {
            let hint = query == nil ? "Filter by a word" : "Filter by a rarer word"
            lines.append("│ Index counts include retired and hidden notes. \(hint) for exact counts.")
        }
        if list.cut { lines.append("│ List incomplete at the 4 s limit.") }
        for t in shown {
            let name = t["tag"] as? String ?? ""
            let count = t["count"] as? Int ?? 0
            lines.append("\u{2502}  \(name) (\(count))")
        }
        if tags.count > shown.count {
            lines.append("\u{2502}  There are more tags. Use a narrower query.")
        }
        lines.append("\u{2514}\u{2500}")
        return lines.joined(separator: "\n")
    }

    private func handleBrainSupersede(_ args: [String: Any]) throws -> ToolOutput {
        guard let oldChunkID = args["old_chunk_id"] as? String else {
            throw ToolError.missingParameter("old_chunk_id")
        }
        guard let newChunkID = args["new_chunk_id"] as? String else {
            throw ToolError.missingParameter("new_chunk_id")
        }
        let safetyCheck = args["safety_check"] as? String ?? "auto"
        let confirm = args["confirm"] as? Bool ?? false
        let db = try writeDB()

        guard let oldChunk = try db.getChunk(id: oldChunkID) else {
            throw ToolError.notFound("Old chunk not found: \(oldChunkID)")
        }
        guard try db.getChunk(id: newChunkID) != nil else {
            throw ToolError.notFound("New chunk not found: \(newChunkID)")
        }

        if safetyCheck == "auto", BrainDatabase.requiresSupersedeConfirmation(chunk: oldChunk) {
            return ToolOutput(text: jsonEncode([
                "action": "confirm_required",
                "reason": "Old chunk contains personal data — requires safety_check='confirm' and confirm=true",
                "old_chunk_id": oldChunkID,
                "old_preview": String((oldChunk["content"] as? String ?? "").prefix(200)),
                "new_chunk_id": newChunkID,
            ] as [String: String]))
        }

        if safetyCheck == "confirm", !confirm {
            return ToolOutput(text: jsonEncode([
                "action": "confirm_required",
                "old_chunk_id": oldChunkID,
                "old_preview": String((oldChunk["content"] as? String ?? "").prefix(200)),
                "new_chunk_id": newChunkID,
                "instruction": "Re-call with confirm=true to proceed",
            ] as [String: String]))
        }

        guard try db.supersedeChunk(oldChunkID: oldChunkID, newChunkID: newChunkID) else {
            throw ToolError.notFound("Supersede failed for: \(oldChunkID)")
        }
        return ToolOutput(text: jsonEncode([
            "action": "superseded",
            "old_chunk_id": oldChunkID,
            "new_chunk_id": newChunkID,
        ] as [String: String]))
    }

    private func handleBrainArchive(_ args: [String: Any]) throws -> ToolOutput {
        guard let chunkID = args["chunk_id"] as? String else {
            throw ToolError.missingParameter("chunk_id")
        }
        let reason = args["reason"] as? String
        let db = try writeDB()
        guard let payload = try db.archiveChunkWithReceipt(id: chunkID, reason: reason) else {
            throw ToolError.notFound("Chunk not found: \(chunkID)")
        }
        return ToolOutput(text: jsonEncode(payload))
    }

    private func handleBrainSubscribe(_ args: [String: Any]) throws -> ToolOutput {
        guard let _ = (args["agent_id"] as? String) ?? (args["subscriber_id"] as? String) else {
            throw ToolError.missingParameter("agent_id")
        }
        guard let _ = args["tags"] as? [String] else {
            throw ToolError.missingParameter("tags")
        }
        throw ToolError.notImplemented("brain_subscribe")
    }

    private func handleBrainUnsubscribe(_ args: [String: Any]) throws -> ToolOutput {
        guard let _ = (args["agent_id"] as? String) ?? (args["subscriber_id"] as? String) else {
            throw ToolError.missingParameter("agent_id")
        }
        throw ToolError.notImplemented("brain_unsubscribe")
    }

    private func handleBrainAck(_ args: [String: Any]) throws -> ToolOutput {
        guard let _ = (args["agent_id"] as? String) ?? (args["subscriber_id"] as? String) else {
            throw ToolError.missingParameter("agent_id")
        }
        guard args["seq"] is Int || args["seq"] is Int64 else {
            throw ToolError.missingParameter("seq")
        }
        throw ToolError.notImplemented("brain_ack")
    }

    private func handleBrainMaintenanceRebuildTrigram(_ args: [String: Any]) throws -> ToolOutput {
        let cancelRequested = args["cancel"] as? Bool ?? false
        if cancelRequested {
            let final = BrainDatabase.TrigramMaintenanceProgress(
                state: .cancelled,
                processed: 0,
                total: 0,
                etaSeconds: nil
            )
            return ToolOutput(
                text: "brain_maintenance_rebuild_trigram: cancelled 0/0",
                metadata: [
                    "progress": final.metadata,
                    "events": [final.metadata]
                ]
            )
        }

        let db = try writeDB()
        let batchSize = args["batch_size"] as? Int ?? 1_000
        let maxReturnedEvents = 25
        var events: [BrainDatabase.TrigramMaintenanceProgress] = []
        let final = try db.triggerTrigramRebuild(
            batchSize: batchSize,
            // Preflight-only: cancellation never reaches the inner rebuild loop here.
            shouldCancel: { false },
            progress: { event in
                events.append(event)
                if events.count > maxReturnedEvents {
                    events.removeFirst(events.count - maxReturnedEvents)
                }
            }
        )
        let text = "brain_maintenance_rebuild_trigram: \(final.state.rawValue) \(final.processed)/\(final.total)"
        return ToolOutput(
            text: text,
            metadata: [
                "progress": final.metadata,
                "events": events.map(\.metadata)
            ]
        )
    }

    private func handleBrainBackupVacuumInto(_ args: [String: Any]) throws -> ToolOutput {
        guard let targetPath = args["target_path"] as? String else {
            throw ToolError.missingParameter("target_path")
        }
        vacuumActivity.lock()
        activeVacuumCount += 1
        vacuumActivity.unlock()
        defer {
            vacuumActivity.lock()
            activeVacuumCount -= 1
            vacuumActivity.unlock()
        }
        let db = try uncheckedWriteDB()
        // A caller aimed at a different database must never receive this one (2026-10-19:
        // a temp-DB run got a 20 GB production copy). Identity is the OPEN file's dev/inode, so a
        // pathname moved or replaced under the live connection is refused too. Checked before the
        // drain wait, and again inside vacuumInto right before VACUUM INTO.
        let expected = args["expected_db_path"] as? String
        if let expected, let mismatch = db.openDatabaseIdentityMismatch(expectedPath: expected) {
            throw ToolError.operationFailed("\(BrainDatabase.backupIdentityMismatchPrefix): \(mismatch)")
        }
        pendingStoreDrainScheduler.backupGate.waitForDrains()
        let bytes = try db.vacuumInto(targetPath: targetPath, expectedDatabasePath: expected)
        let opened = db.openedFileIdentity
        let payload = BackupVacuumResult(
            status: "ok", targetPath: targetPath, bytes: bytes, dbPath: db.databasePath,
            dbDevice: opened?.device, dbInode: opened?.inode
        )
        var metadata: [String: Any] = ["target_path": targetPath, "bytes": bytes, "db_path": db.databasePath]
        if let opened {
            metadata["db_dev"] = opened.device
            metadata["db_ino"] = opened.inode
        }
        return ToolOutput(text: jsonEncode(payload), metadata: metadata)
    }

    /// Safe JSON encoding — never use string interpolation with user data.
    private func jsonEncode<T: Encodable>(_ value: T) -> String {
        guard let data = try? JSONEncoder().encode(value),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    // MARK: - Error helpers

    private func jsonRPCResult(id: Any, result: [String: Any]) -> [String: Any] {
        return [
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        ]
    }

    private func jsonRPCError(id: Any?, code: Int, message: String) -> [String: Any] {
        var response: [String: Any] = [
            "jsonrpc": "2.0",
            "error": [
                "code": code,
                "message": message
            ]
        ]
        if let id { response["id"] = id }
        return response
    }

    private static func limitedInputSchema(_ schema: [String: Any]) -> [String: Any] {
        return applyInputLimits(to: schema, fieldName: nil)
    }

    private static func applyInputLimits(to schema: [String: Any], fieldName: String?) -> [String: Any] {
        var schema = schema
        guard let type = schema["type"] as? String else {
            return schema
        }

        switch type {
        case "string":
            if schema["maxLength"] == nil {
                schema["maxLength"] = stringMaxLengths[fieldName ?? ""] ?? defaultStringMaxLength
            }
        case "array":
            if var items = schema["items"] as? [String: Any] {
                if (items["type"] as? String) == "string" {
                    let limits = stringArrayLimits[fieldName ?? ""] ??
                        (maxItems: defaultStringArrayMaxItems, itemMaxLength: defaultStringMaxLength)
                    if schema["maxItems"] == nil {
                        schema["maxItems"] = limits.maxItems
                    }
                    if items["maxLength"] == nil {
                        items["maxLength"] = limits.itemMaxLength
                    }
                }
                schema["items"] = applyInputLimits(to: items, fieldName: fieldName)
            }
        case "object":
            if var properties = schema["properties"] as? [String: Any] {
                for (propertyName, value) in properties {
                    guard let propertySchema = value as? [String: Any] else { continue }
                    properties[propertyName] = applyInputLimits(to: propertySchema, fieldName: propertyName)
                }
                schema["properties"] = properties
            }
        default:
            break
        }

        return schema
    }

    static func validate(arguments: [String: Any], for toolName: String) throws {
        guard
            let tool = toolDefinitions.first(where: { ($0["name"] as? String) == toolName }),
            let schema = tool["inputSchema"] as? [String: Any]
        else {
            return
        }

        try validate(value: arguments, against: schema, fieldPath: "arguments")
        // Optional nulls normally count as absent, but only omission requests removal of all tags.
        if toolName == "brain_unsubscribe", arguments["tags"] is NSNull {
            throw ToolError.schemaValidation("tags must be an array")
        }
        if toolName == "brain_ack" {
            guard let seq = arguments["seq"] as? NSNumber, CFGetTypeID(seq) != CFBooleanGetTypeID(),
                  seq is Int64 else { throw ToolError.schemaValidation("seq must be an integer") }
        }
    }

    private static func validate(value: Any, against schema: [String: Any], fieldPath: String) throws {
        guard let type = schema["type"] as? String else {
            return
        }

        switch type {
        case "object":
            guard let object = value as? [String: Any] else {
                throw ToolError.schemaValidation("\(fieldPath) must be an object")
            }
            let required = schema["required"] as? [String] ?? []
            for key in required where object[key] == nil || object[key] is NSNull {
                throw ToolError.schemaValidation("\(key) is required")
            }
            if let properties = schema["properties"] as? [String: Any] {
                for (propertyName, propertyValue) in object {
                    guard
                        !(propertyValue is NSNull),
                        let propertySchema = properties[propertyName] as? [String: Any]
                    else { continue }
                    try validate(value: propertyValue, against: propertySchema, fieldPath: propertyName)
                }
            }
        case "string":
            guard let stringValue = value as? String else {
                throw ToolError.schemaValidation("\(fieldPath) must be a string")
            }
            if let enumValues = schema["enum"] as? [String], !enumValues.contains(stringValue) {
                throw ToolError.schemaValidation("\(fieldPath) must be one of \(enumValues.joined(separator: ", "))")
            }
            if let maxLength = schema["maxLength"] as? Int, stringValue.count > maxLength {
                throw ToolError.schemaValidation(
                    "\(fieldPath) length \(stringValue.count) exceeds maxLength \(maxLength)"
                )
            }
        case "array":
            guard let arrayValue = value as? [Any] else {
                throw ToolError.schemaValidation("\(fieldPath) must be an array")
            }
            if let maxItems = schema["maxItems"] as? Int, arrayValue.count > maxItems {
                throw ToolError.schemaValidation("\(fieldPath) item count \(arrayValue.count) exceeds maxItems \(maxItems)")
            }
            if let itemSchema = schema["items"] as? [String: Any] {
                for (index, item) in arrayValue.enumerated() {
                    try validate(value: item, against: itemSchema, fieldPath: "\(fieldPath)[\(index)]")
                }
            }
        default:
            break
        }
    }

    enum ToolError: LocalizedError {
        case unknownTool(String)
        case missingParameter(String)
        case noDatabase
        case storeChanged
        case notFound(String)
        case notImplemented(String)
        case schemaValidation(String)
        case operationFailed(String)

        var errorDescription: String? {
            switch self {
            case .unknownTool(let name): return "Unknown tool: \(name)"
            case .missingParameter(let param): return "Missing required parameter: \(param)"
            case .storeChanged: return BrainDatabase.storeChangedMessage
            case .noDatabase: return "Database not available"
            case .notFound(let message): return message
            case .notImplemented(let tool): return "\(tool) not yet implemented in BrainBar (use Python MCP server)"
            case .schemaValidation(let message): return "Schema validation error: \(message)"
            case .operationFailed(let message): return message
            }
        }
    }

    // MARK: - Tool Definitions

    private static func toolAnnotations(
        readOnly: Bool,
        destructive: Bool,
        idempotent: Bool,
        openWorld: Bool = false
    ) -> [String: Any] {
        [
            "readOnlyHint": readOnly,
            "destructiveHint": destructive,
            "idempotentHint": idempotent,
            "openWorldHint": openWorld,
        ]
    }

    nonisolated(unsafe) static let readOnlyAnnotations = toolAnnotations(
        readOnly: true,
        destructive: false,
        idempotent: true
    )

    nonisolated(unsafe) static let recallAnnotations: [String: Any] = {
        var annotations = MCPRouter.readOnlyAnnotations
        annotations["anthropic/maxResultSizeChars"] = 250_000
        return annotations
    }()

    nonisolated(unsafe) static let expandAnnotations: [String: Any] = {
        var annotations = MCPRouter.readOnlyAnnotations
        annotations["anthropic/maxResultSizeChars"] = 250_000
        return annotations
    }()

    nonisolated(unsafe) static let writeAnnotations = toolAnnotations(
        readOnly: false,
        destructive: false,
        idempotent: false
    )

    nonisolated(unsafe) static let writeIdempotentAnnotations = toolAnnotations(
        readOnly: false,
        destructive: false,
        idempotent: true
    )

    nonisolated(unsafe) static let toolDefinitions: [[String: Any]] = [
        [
            "name": "brain_search",
            "description": "Search memory for past decisions, bugs, notes, and project history by topic. Use when asked \"have we done this\", \"what did we decide\", \"how did I implement X\". For session context, not topics, use brain_recall.",
            "annotations": MCPRouter.readOnlyAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "query": ["type": "string", "description": "Natural language search query"],
                    "num_results": ["type": "integer", "description": "Number of results (default: 5, max: 100)"],
                    "project": ["type": "string", "description": "Filter by project name"],
                    "source": ["type": "string", "enum": ["claude_code", "whatsapp", "youtube", "mcp", "all"], "description": "Filter by data source. Omit or use 'all' to search everything."],
                    "tag": ["type": "string", "description": "Filter by tag"],
                    "importance_min": ["type": "number", "description": "Minimum importance score (1-10)"],
                    "date_from": ["type": "string", "description": "Day (2026-12-20) or time on this Mac's clock; both ends included"],
                    "date_to": ["type": "string"],
                    "agent_id": ["type": "string", "description": "Optional stable agent id for unread filtering"],
                    "unread_only": ["type": "boolean", "description": "Return only chunks not yet acknowledged by agent_id"],
                    "detail": ["type": "string", "enum": ["compact", "full"], "description": "Result detail level"],
                ] as [String: Any],
                "required": ["query"]
            ] as [String: Any])
        ],
        [
            "name": "brain_store",
            "description": "Store a decision, correction, bug cause or learning so future sessions find it. STORED|DUPLICATE|MERGED|DEFERRED = success, do NOT re-store (DEFERRED is queued and will be stored). REJECTED|ERROR store nothing, no `status` or chunk_id. Append lock timeout means ERROR. Use brain_digest for long text.",
            "annotations": MCPRouter.writeAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "content": ["type": "string", "description": "Content to store"],
                    "tags": ["type": "array", "items": ["type": "string"], "description": "Tags for categorization"],
                    "importance": ["type": "integer", "description": "Importance score (1-10)"],
                    "project": ["type": "string", "description": "Project context for the stored memory"],
                    "caller_model": ["type": "string", "description": "Optional: your own model ID, self-reported. Stored as metadata.model; never inferred."],
                ] as [String: Any],
                "required": ["content"]
            ] as [String: Any])
        ],
        [
            "name": "brain_recall",
            "description": "Recall one session's context (requires session_id), injection events, "
                + "or knowledge-base stats (default). For topic lookup use brain_search.",
            "annotations": MCPRouter.recallAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "mode": [
                        "type": "string",
                        "enum": ["context", "stats", "injections"],
                        "description": "Recall mode"
                    ],
                    "session_id": [
                        "type": "string",
                        "description": "Session ID for context mode; optional filter for injections"
                    ],
                    "limit": ["type": "integer", "maximum": 100,
                              "description": "Result cap (default: 8)"]
                ] as [String: Any],
            ] as [String: Any])
        ],
        [
            "name": "brain_entity",
            "description": "Look up a named person, project, company, or tool in the knowledge graph and return its relations. For fuzzy topical recall use brain_search.",
            "annotations": MCPRouter.readOnlyAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "query": ["type": "string", "description": "Entity name to look up"],
                ] as [String: Any],
                "required": ["query"]
            ] as [String: Any])
        ],
        [
            "name": "brain_get_person",
            "description": "Get one person's profile, relations, and linked memories in a single call.",
            "annotations": MCPRouter.readOnlyAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "name": ["type": "string", "description": "Person name to look up"],
                    "context": ["type": "string", "description": "Optional context to rank memories by relevance"],
                    "num_memories": ["type": "integer", "description": "Number of memory chunks to return (default: 10, max: 50)"],
                ] as [String: Any],
                "required": ["name"]
            ] as [String: Any])
        ],
        [
            "name": "brain_digest",
            "description": "Digest a large block of raw text (transcript, doc, article) into one searchable memory chunk: it enriches the text and connects the entities it extracts into the knowledge graph. For a short note use brain_store.",
            "annotations": MCPRouter.writeAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "content": ["type": "string", "description": "Raw text to digest into memory"],
                    "project": ["type": "string", "description": "Project context for the digested chunk (enables brain_search project scoping)"],
                    "title": ["type": "string", "description": "Optional short title/label for the digest"],
                ] as [String: Any],
                "required": ["content"]
            ] as [String: Any])
        ],
        [
            "name": "brain_update",
            "description": "Change an existing chunk's importance or tags. Does not edit content: store new content with brain_store, hide a chunk with brain_archive.",
            "annotations": MCPRouter.writeIdempotentAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "chunk_id": ["type": "string", "description": "ID of the chunk to update (from a brain_search or brain_store result)"],
                    "importance": ["type": "integer", "description": "New importance score, 1-10"],
                    "tags": ["type": "array", "items": ["type": "string"], "description": "New tag list — replaces the chunk's existing tags"],
                ] as [String: Any],
                "required": ["chunk_id"]
            ] as [String: Any])
        ],
        [
            "name": "brain_expand",
            "description": "Open one search result in full, with the chunks around it.",
            "annotations": MCPRouter.expandAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "chunk_id": ["type": "string", "description": "Chunk ID to expand"],
                    "before": ["type": "integer", "description": "Context chunks before (default: 3)"],
                    "after": ["type": "integer", "description": "Context chunks after (default: 3)"],
                ] as [String: Any],
                "required": ["chunk_id"]
            ] as [String: Any])
        ],
        [
            "name": "brain_tags",
            "description": "List tags as stored with separate counts for each spelling. Filter by substring ignoring ASCII case. Use the exact spelling in brain_search.",
            "annotations": MCPRouter.readOnlyAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "query": ["type": "string", "description": "Optional search query to filter tags"],
                ] as [String: Any],
            ] as [String: Any])
        ],
        [
            "name": "brain_supersede",
            "description": "Mark an old chunk as replaced by a newer one and hide it from search. To hide with no replacement use brain_archive.",
            "annotations": MCPRouter.toolAnnotations(readOnly: false, destructive: true, idempotent: false),
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "old_chunk_id": ["type": "string", "description": "The chunk ID to mark as superseded"],
                    "new_chunk_id": ["type": "string", "description": "The chunk ID that replaces the old one"],
                    "safety_check": ["type": "string", "enum": ["auto", "confirm"], "description": "Safety mode: auto or confirm"],
                    "confirm": ["type": "boolean", "description": "Confirm superseding personal data when required"],
                ] as [String: Any],
                "required": ["old_chunk_id", "new_chunk_id"]
            ] as [String: Any])
        ],
        [
            "name": "brain_archive",
            "description": "Hide a chunk from default search, recoverably. To point at a replacement instead use brain_supersede.",
            "annotations": MCPRouter.toolAnnotations(readOnly: false, destructive: true, idempotent: false),
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "chunk_id": ["type": "string", "description": "The chunk ID to archive"],
                    "reason": ["type": "string", "description": "Optional reason, scrubbed and saved for brain_expand"],
                ] as [String: Any],
                "required": ["chunk_id"]
            ] as [String: Any])
        ],
        [
            "name": "brain_subscribe",
            "description": "Subscribe an agent to live notifications for the given tags.",
            "annotations": MCPRouter.writeAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "agent_id": ["type": "string", "description": "Stable agent identifier"],
                    "tags": ["type": "array", "items": ["type": "string"], "description": "Tags to receive live notifications for"],
                ] as [String: Any],
                "required": ["agent_id", "tags"]
            ] as [String: Any])
        ],
        [
            "name": "brain_unsubscribe",
            "description": "Remove the listed tag subscriptions. Omit tags to remove all. An empty list removes none.",
            "annotations": MCPRouter.writeIdempotentAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "agent_id": ["type": "string", "description": "Stable agent identifier"],
                    "tags": ["type": "array", "items": ["type": "string"], "description": "Optional subset of tags to remove"],
                ] as [String: Any],
                "required": ["agent_id"]
            ] as [String: Any])
        ],
        [
            "name": "brain_ack",
            "description": "Acknowledge that an agent processed messages up to a chunk rowid.",
            "annotations": MCPRouter.writeIdempotentAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "agent_id": ["type": "string", "description": "Stable agent identifier"],
                    "seq": ["type": "integer", "description": "Highest chunk rowid acknowledged by the agent"],
                ] as [String: Any],
                "required": ["agent_id", "seq"]
            ] as [String: Any])
        ],
        [
            "name": "brain_backup_vacuum_into",
            "description": "Write a SQLite backup snapshot (VACUUM INTO) to a target path.",
            "annotations": MCPRouter.writeIdempotentAnnotations,
            "inputSchema": MCPRouter.limitedInputSchema([
                "type": "object",
                "properties": [
                    "target_path": ["type": "string", "description": "Absolute path for the new SQLite backup file"],
                    "expected_db_path": ["type": "string", "description": "Refuse unless this is the open database file"],
                ] as [String: Any],
                "required": ["target_path"]
            ] as [String: Any])
        ],
        [
            "name": "brain_maintenance_rebuild_trigram",
            "description": "Operator-triggered maintenance command to rebuild the trigram FTS table in lock-aware batches.",
            "annotations": MCPRouter.writeIdempotentAnnotations,
            "inputSchema": [
                "type": "object",
                "properties": [
                    "batch_size": ["type": "integer", "description": "Rows to backfill per write transaction (default: 1000)"],
                    "cancel": ["type": "boolean", "description": "Return a cancelled state before starting work"],
                ] as [String: Any]
            ] as [String: Any]
        ],
    ]
}
