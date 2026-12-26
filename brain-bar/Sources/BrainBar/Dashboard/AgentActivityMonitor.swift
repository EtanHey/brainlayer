import AppKit
import Foundation

enum AgentFamily: String, CaseIterable, Sendable {
    case claude
    case codex
    case cursor
    case gemini

    var label: String {
        switch self {
        case .claude:
            return "Claude"
        case .codex:
            return "Codex"
        case .cursor:
            return "Grok Build"
        case .gemini:
            return "Gemini"
        }
    }

    var accentColor: NSColor {
        switch self {
        case .claude:
            return .systemIndigo
        case .codex:
            return .systemBlue
        case .cursor:
            return .systemGreen
        case .gemini:
            return .systemTeal
        }
    }
}

/// #1899 R1: the harnesses whose agents can be running now. Antigravity (`agy`, whatever model it runs) and the Gemini CLI
/// are different harnesses; the session buckets above fold both into `.gemini` and drop a non-Gemini `agy`.
enum AgentHarness: String, CaseIterable, Sendable {
    case claude
    case codex
    case cursor
    case antigravity
    case geminiCLI
}

/// #1899 R1/R2: running agents per harness, from live session state only. A session is running while its own process
/// lives (each Claude, Cursor, Gemini CLI and `agy` CLI session has one, and nested CLIs fold into the outer session), or,
/// for a Codex thread hosted by an app server, while a live app server holds its rollout open and that rollout says a turn
/// is under way (`AgentTranscriptActivity.CodexTurnTracker`). A transcript written recently is NOT running: that is
/// `presences`, which counts finished sessions for 10 minutes. Where liveness cannot be proven the count is nil (unknown):
/// no measurement, an Antigravity ACP server whose conversations BrainBar cannot see into, or hosted threads not measured.
struct AgentRunning: Sendable, Equatable {
    /// Top-level live session processes per harness.
    var processes: [AgentHarness: Int] = [:]
    /// The live `codex app-server` processes: their threads have no process of their own.
    var codexHosts: [Int32] = []
    /// A Codex role is unknown when a configured kernel argv probe fails.
    var codexArgumentsReadable = true
    var codexHostAlive: Bool { !codexHosts.isEmpty }
    /// Their threads that are mid-turn, proven by the host holding the rollout; nil when not measured.
    var hostedCodexThreads: Int? = nil
    /// An Antigravity ACP server (`agy_acp_server`) is alive: its conversations' liveness is not readable.
    var antigravityHostAlive = false
    var measured = true

    static let unmeasured = AgentRunning(measured: false)

    func count(_ harness: AgentHarness) -> Int? {
        guard measured else { return nil }
        let own = processes[harness] ?? 0
        switch harness {
        case .antigravity: return antigravityHostAlive ? nil : own
        case .codex:
            guard codexArgumentsReadable else { return nil }
            return codexHostAlive ? hostedCodexThreads.map { own + $0 } : own
        default: return own
        }
    }
}

struct AgentPresence: Sendable, Equatable {
    let family: AgentFamily
    let count: Int

    var isActive: Bool { count > 0 }

    var liveSessionLabel: String {
        count == 1 ? "1 live agent session" : "\(DashboardMetricFormatter.integerString(count)) live agent sessions"
    }

    var accessibilityLabel: String {
        "\(family.label): \(liveSessionLabel) from processes and transcripts"
    }
}

struct AgentActivitySnapshot: Sendable, Equatable {
    let presences: [AgentPresence]
    let measurement: MetricEvidenceReadability
    /// #1899 R1: running agents per harness (live sessions only), apart from the session counts above.
    let running: AgentRunning

    init(
        presences: [AgentPresence],
        measurement: MetricEvidenceReadability = .readable,
        running: AgentRunning = .unmeasured
    ) {
        self.presences = presences
        self.measurement = measurement
        self.running = measurement.isReadable ? running : .unmeasured
    }

    static let empty = AgentActivitySnapshot(
        presences: AgentFamily.allCases.map { AgentPresence(family: $0, count: 0) },
        running: AgentRunning()
    )

    static func unavailable(_ reason: String) -> AgentActivitySnapshot {
        AgentActivitySnapshot(
            presences: AgentFamily.allCases.map { AgentPresence(family: $0, count: 0) },
            measurement: .unreadable(reason)
        )
    }

    /// The hosted Codex threads that are mid-turn, read only while an app server runs.
    func withHostedCodexThreads(_ threads: Int?) -> AgentActivitySnapshot {
        var next = running
        next.hostedCodexThreads = threads
        return AgentActivitySnapshot(presences: presences, measurement: measurement, running: next)
    }

    var isMeasured: Bool { measurement.isReadable }

    var totalActiveAgents: Int {
        presences.reduce(0) { $0 + $1.count }
    }

    func count(for family: AgentFamily) -> Int {
        presences.first(where: { $0.family == family })?.count ?? 0
    }

    /// Each family's count is the larger of its `ps` sessions and its sessions with a transcript
    /// written in the last 10 minutes: both are lower bounds. `ps` misses threads hosted by a
    /// shared server (`codex app-server`); transcripts miss an idle session.
    func merging(transcriptSessions: [AgentFamily: Int]) -> AgentActivitySnapshot {
        AgentActivitySnapshot(
            presences: presences.map {
                AgentPresence(family: $0.family, count: max($0.count, transcriptSessions[$0.family] ?? 0))
            },
            measurement: measurement,
            running: running
        )
    }

    var summaryText: String {
        if case let .unreadable(reason) = measurement {
            return "Agent activity unavailable: \(reason)"
        }
        switch totalActiveAgents {
        case 0:
            return "No agent sessions live"
        case 1:
            return "1 agent session live"
        default:
            return "\(DashboardMetricFormatter.integerString(totalActiveAgents)) agent sessions live"
        }
    }

    /// Per-CLI counts in a fixed order, zeros included, so the row never reflows.
    var breakdownText: String {
        Self.breakdownOrder
            .map { "\(DashboardMetricFormatter.integerString(count(for: $0))) \($0.label)" }
            .joined(separator: " · ")
    }

    /// The Runtime card's "Agents" value (#971).
    var runtimeRowText: String {
        guard isMeasured else { return summaryText }
        let total = DashboardMetricFormatter.integerString(totalActiveAgents)
        let sessions = totalActiveAgents == 1 ? "1 session" : "\(total) sessions"
        return "\(sessions) · \(breakdownText)"
    }

    static let breakdownOrder: [AgentFamily] = [.claude, .codex, .gemini, .cursor]

    static let countingDefinition =
        "Agents = per CLI, the larger of its top-level Claude, Codex, Gemini or \(AgentFamily.cursor.label) sessions in ps and its sessions with a transcript written in the last 10 minutes (Codex threads inside app-server have no process of their own; Antigravity is counted from ps only); app helpers, MCP bridges, sub-agents and each session's child processes are not counted."
}

final class AgentActivityMonitor: Sendable {
    private let snapshotProvider: @Sendable () -> String?
    private let executablePathResolver: @Sendable (Int32) -> String?
    enum ProcessStatus: Sendable, Equatable { case sameUser, otherUser, gone, unknown }
    private let processStatusResolver: @Sendable (Int32) -> ProcessStatus
    private let argumentsResolver: (@Sendable (Int32) -> [String]?)?
    private let argv0Resolver: @Sendable (Int32) -> String?
    private let transcriptSessions: @Sendable () -> [AgentFamily: Int]
    private let hostedCodexThreads: @Sendable ([Int32]) -> Int?

    /// The live process probes are named explicitly (`.live`) where production builds a
    /// monitor; tests inject synthetic process rows, path/argv resolvers and transcript counts.
    init(
        snapshotProvider: @escaping @Sendable () -> String?,
        executablePathResolver: @escaping @Sendable (Int32) -> String?,
        processStatusResolver: @escaping @Sendable (Int32) -> ProcessStatus = { _ in .sameUser },
        argumentsResolver: (@Sendable (Int32) -> [String]?)? = nil,
        argv0Resolver: @escaping @Sendable (Int32) -> String? = { _ in nil },
        transcriptSessions: @escaping @Sendable () -> [AgentFamily: Int] = { [:] },
        hostedCodexThreads: @escaping @Sendable ([Int32]) -> Int? = { _ in nil }
    ) {
        self.snapshotProvider = snapshotProvider
        self.executablePathResolver = executablePathResolver
        self.processStatusResolver = processStatusResolver
        self.argumentsResolver = argumentsResolver
        self.argv0Resolver = argv0Resolver
        self.transcriptSessions = transcriptSessions
        self.hostedCodexThreads = hostedCodexThreads
    }

    /// The live process table: `ps` rows, and the kernel's executable path per candidate PID;
    /// and the live transcript roots under the user's home.
    static let live = AgentActivityMonitor(
        snapshotProvider: AgentActivityMonitor.captureProcessSnapshot,
        executablePathResolver: AgentActivityMonitor.kernelExecutablePath,
        processStatusResolver: AgentActivityMonitor.kernelProcessStatus,
        argumentsResolver: AgentActivityMonitor.kernelArguments,
        transcriptSessions: { liveTranscriptSessions.counts() },
        hostedCodexThreads: { liveCodexTurns.runningThreads(hosts: $0) }
    )

    private static let liveTranscriptSessions = AgentTranscriptActivity.Cache { now in
        AgentTranscriptActivity.count(home: FileManager.default.homeDirectoryForCurrentUser, now: now)
    }

    /// #1899 R2: read on every sample (no cache): the hosts' open files, then only what each held rollout appended since.
    private static let liveCodexTurns = AgentTranscriptActivity.CodexTurnTracker(openFiles: { AgentTranscriptActivity.openFilePaths($0) })

    func sample() -> AgentActivitySnapshot {
        guard let snapshot = snapshotProvider() else { return .unavailable("ps capture failed") }
        let parsed = Self.parse(snapshot, executablePath: executablePathResolver, argv0: argv0Resolver, argv: argumentsResolver, processStatus: processStatusResolver)
            .merging(transcriptSessions: transcriptSessions())
        // An unreadable host census cannot establish which cached files should be evicted.
        guard parsed.running.codexArgumentsReadable else { return parsed }
        // An empty host list evicts the previous hosts' cached records without listing any fd.
        let hosted = hostedCodexThreads(parsed.running.codexHosts)
        return parsed.running.codexHostAlive ? parsed.withHostedCodexThreads(hosted) : parsed
    }

    struct ProcessRow: Equatable {
        let pid: Int32
        let parentPID: Int32
        /// Lowercased `ucomm` (16-character short name, may contain spaces).
        let executable: String
        /// Lowercased `args`.
        let command: String
        /// The kernel's path for this PID's executable, resolved for a row that names an agent
        /// CLI, before it is classified. Nil when unresolved.
        var executablePath: String? = nil
    }

    /// `ucomm` is printed left-justified in a fixed MAXCOMLEN (16) column, so it can be
    /// split off by width even when it contains spaces ("Codex (Service)").
    static let ucommColumnWidth = 16

    /// Counts agent SESSIONS (#971): a row is a candidate when it looks like an agent
    /// CLI and is not an app-bundled helper, bridge/proxy, or non-session mode; a
    /// candidate counts only when none of its ancestors is itself a candidate, so a
    /// session's wrappers, MCP children and nested CLIs fold into that one session.
    /// `executablePath` answers where a PID's executable lives (#987); it alone decides app
    /// bundling (#990), because args text cannot say where a spaced argv[0] ends and a later
    /// argument may name any bundle.
    static func parse(
        _ snapshot: String,
        executablePath: (Int32) -> String? = { _ in nil },
        argv0: (Int32) -> String? = { _ in nil },
        argv: ((Int32) -> [String]?)? = nil,
        processStatus: (Int32) -> ProcessStatus = { _ in .sameUser }
    ) -> AgentActivitySnapshot {
        var parentByPID: [Int32: Int32] = [:]
        var candidates: [Int32: AgentFamily] = [:]
        var harnesses: [Int32: AgentHarness] = [:]
        var running = AgentRunning()
        for line in snapshot.split(whereSeparator: \.isNewline) {
            let possibleAgent = mayMentionAgent(line)
            // A shell between two agents still connects them in the process tree.
            guard let (pid, parentPID, fields) = processFields(line) else { continue }
            parentByPID[pid] = parentPID
            guard possibleAgent else { continue }
            var row = parseRow(pid: pid, parentPID: parentPID, fields: fields)
            guard mentionsAnAgent(row) else { continue }
            // The kernel path is resolved BEFORE classification (#1019 R1): it marks where a
            // spaced argv[0] ends, so the binary, its role and its flags are read correctly.
            row.executablePath = executablePath(row.pid)
            let arguments = argv?(row.pid)
            let invocation = Invocation(command: row.command, kernelPath: row.executablePath,
                                        actualArgv0: argv0(row.pid), actualArguments: arguments)
            if argv != nil, arguments == nil, invocation.binary == "codex" || row.executable == "codex" {
                switch processStatus(row.pid) {
                case .gone, .otherUser: continue
                case .sameUser, .unknown: running.codexArgumentsReadable = false
                }
                continue  // only an unreadable relevant process makes our count unknown
            }
            // A Codex app server (T3 Code's, or the Codex app's own bundled one) hosts threads without processes.
            if invocation.binary == "codex", codexRole(invocation) == "app-server" { running.codexHosts.append(row.pid) }
            guard !isAppOrSystemExecutable(row.executablePath) else { continue }
            if isAntigravityHost(row, invocation) {
                running.antigravityHostAlive = true
                continue
            }
            let family = candidateFamily(row, invocation)
            if let family { candidates[row.pid] = family }
            if let harness = runningHarness(row, invocation, family: family) { harnesses[row.pid] = harness }
        }

        var counts = Dictionary(uniqueKeysWithValues: AgentFamily.allCases.map { ($0, 0) })
        for (pid, family) in candidates where !hasCandidateAncestor(pid, parentByPID: parentByPID, isCandidate: { candidates[$0] != nil }) {
            counts[family, default: 0] += 1
        }
        for (pid, harness) in harnesses where !hasCandidateAncestor(pid, parentByPID: parentByPID, isCandidate: { harnesses[$0] != nil }) {
            running.processes[harness, default: 0] += 1
        }

        return AgentActivitySnapshot(
            presences: AgentFamily.allCases.map { AgentPresence(family: $0, count: counts[$0, default: 0]) },
            running: running
        )
    }

    /// argv[0] and the arguments after it. ps prints argv joined by spaces, so a path with a space
    /// ("AI Tools") would split into two tokens. KERN_PROCARGS2 supplies the actual argv[0],
    /// which can differ from proc_pidpath when launched through a symlink (#1022).
    struct Invocation: Equatable {
        let argv0: String
        let arguments: [String]

        init(command: String, kernelPath: String?, actualArgv0: String? = nil, actualArguments: [String]? = nil) {
            if let actualArguments, let first = actualArguments.first {
                argv0 = (first.isEmpty ? kernelPath ?? "" : first).lowercased()
                arguments = actualArguments.dropFirst().map { $0.lowercased() }
                return
            }
            let path = kernelPath?.lowercased() ?? ""
            let actual = actualArgv0?.lowercased() ?? ""
            let rest: Substring
            if !actual.isEmpty, command == actual || command.hasPrefix(actual + " ") {
                argv0 = actual
                rest = command.dropFirst(actual.count)
            } else if !path.isEmpty, command == path || command.hasPrefix(path + " ") {
                argv0 = path
                rest = command.dropFirst(path.count)
            } else {
                let first = command.split(maxSplits: 1, omittingEmptySubsequences: true, whereSeparator: \.isWhitespace)
                argv0 = first.first.map(String.init) ?? ""
                rest = first.count > 1 ? first[1] : ""
            }
            arguments = rest.split(whereSeparator: \.isWhitespace).map(String.init)
        }

        /// The executable's file name, e.g. `claude` for `/Users/u/AI Tools/claude`.
        var binary: String { argv0.split(separator: "/").last.map(String.init) ?? argv0 }
    }

    // A rolling suffix of up to six ASCII bytes. Fold capitals with bit 5.
    // Let the original field check decide Unicode case mapping and grapheme boundaries.
    private static let claude = packed("claude")
    private static let codex = packed("codex")
    private static let gemini = packed("gemini")
    private static let cursor = packed("cursor")
    private static let agy = packed("agy")

    private static func packed(_ name: String) -> UInt64 {
        name.utf8.reduce(0) { ($0 << 8) | UInt64($1) }
    }

    static func mayMentionAgent(_ line: Substring) -> Bool {
        var suffix: UInt64 = 0
        for byte in line.utf8 {
            if byte >= 128 { return true }
            suffix = ((suffix << 8) | UInt64(byte | 0x20)) & 0xffff_ffff_ffff
            if suffix == claude || suffix == gemini || suffix == cursor
                || suffix & 0xff_ffff_ffff == codex || suffix & 0xff_ffff == agy {
                return true
            }
        }
        return false
    }

    /// Only rows that name an agent CLI somewhere are classified, and only those pay for a
    /// kernel path lookup.
    private static func mentionsAnAgent(_ row: ProcessRow) -> Bool {
        ["claude", "codex", "gemini", "cursor", "agy"].contains { row.command.contains($0) || row.executable.contains($0) }
    }

    static func processFields(_ rawLine: Substring) -> (Int32, Int32, Substring)? {
        var rest = rawLine.drop(while: \.isWhitespace)
        guard let pidEnd = rest.firstIndex(where: \.isWhitespace),
              let pid = Int32(rest[..<pidEnd]) else { return nil }
        rest = rest[pidEnd...].drop(while: \.isWhitespace)
        guard let parentEnd = rest.firstIndex(where: \.isWhitespace),
              let parentPID = Int32(rest[..<parentEnd]) else { return nil }
        return (pid, parentPID, rest[rest.index(after: parentEnd)...])
    }

    static func parseRow(pid: Int32, parentPID: Int32, fields rest: Substring) -> ProcessRow {
        let executable: Substring
        let command: Substring
        if rest.count > ucommColumnWidth,
           rest[rest.index(rest.startIndex, offsetBy: ucommColumnWidth)] == " " {
            executable = rest.prefix(ucommColumnWidth)
            command = rest.dropFirst(ucommColumnWidth + 1)
        } else {
            let parts = rest.split(maxSplits: 1, omittingEmptySubsequences: true, whereSeparator: \.isWhitespace)
            executable = parts.first ?? ""
            command = parts.count > 1 ? parts[1] : ""
        }
        return ProcessRow(
            pid: pid,
            parentPID: parentPID,
            executable: executable.trimmingCharacters(in: .whitespaces).lowercased(),
            command: command.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        )
    }

    private static func candidateFamily(_ row: ProcessRow, _ invocation: Invocation) -> AgentFamily? {
        let executable = row.executable
        let command = row.command
        guard !command.isEmpty,
              !nonSessionExecutables.contains(executable),
              !isBridgeOrProxy(executable: executable, invocation: invocation),
              !isNonSessionMode(invocation),
              !isIgnoredProcess(executable: executable, invocation: invocation)
        else { return nil }
        return detectActualFamily(executable: executable, command: command)
            ?? bareCLIFamilies[invocation.binary]
            ?? detectWrapperFamily(executable: executable, command: command)
    }

    /// A CLI named by its argv[0] file name (`claude`, `/Users/u/AI Tools/claude`), including one
    /// started with no arguments, which the "claude " detectors miss.
    private static let bareCLIFamilies: [String: AgentFamily] = [
        "claude": .claude,
        "codex": .codex,
        "gemini": .gemini,
        "cursor-agent": .cursor,
    ]

    /// #1899 R1: the harness a live session process runs. An `agy` CLI session is Antigravity whatever model it runs (the
    /// session buckets only take a Gemini-model `agy`); every other Gemini session is the Gemini CLI.
    private static func runningHarness(_ row: ProcessRow, _ invocation: Invocation, family: AgentFamily?) -> AgentHarness? {
        if row.executable == "agy" || invocation.binary == "agy" {
            guard !isNonSessionMode(invocation), !isIgnoredProcess(executable: row.executable, invocation: invocation),
                  !isBridgeOrProxy(executable: row.executable, invocation: invocation) else { return nil }
            return .antigravity
        }
        switch family {
        case .claude: return .claude
        case .codex: return .codex
        case .cursor: return .cursor
        case .gemini: return .geminiCLI
        case nil: return nil
        }
    }

    /// T3 Code's Antigravity ACP server (`agy_acp_server.par`; `ucomm` truncates it to 16 characters).
    private static func isAntigravityHost(_ row: ProcessRow, _ invocation: Invocation) -> Bool {
        invocation.binary.hasPrefix("agy_acp_server") || row.executable.hasPrefix("agy_acp_server")
    }

    private static func hasCandidateAncestor(
        _ pid: Int32,
        parentByPID: [Int32: Int32],
        isCandidate: (Int32) -> Bool
    ) -> Bool {
        var visited: Set<Int32> = [pid]
        var current = parentByPID[pid]
        while let ancestor = current, ancestor > 1, visited.insert(ancestor).inserted {
            if isCandidate(ancestor) { return true }
            current = parentByPID[ancestor]
        }
        return false
    }

    /// Helpers shipped inside a desktop app bundle (ChatGPT.app's Codex framework and bundled
    /// `codex`, Claude.app, Cursor.app) and system executables are never CLI sessions. Only
    /// the kernel path decides (#990): a CLI under /Applications that is not in a bundle, or
    /// whose arguments name one, is a session.
    private static func isAppOrSystemExecutable(_ executablePath: String?) -> Bool {
        isInsideAppBundle(executablePath) || executablePath?.lowercased().hasPrefix("/system/") == true
    }

    /// An executable inside a `*.app/Contents/` bundle is an app helper wherever the bundle
    /// lives (#984: Codex's computer-use helper under `~/.codex/computer-use/`). That
    /// includes any Python.app-hosted process, framework or Homebrew (#987 N1); no agent CLI
    /// is Python-hosted today. An unresolved path is not app-bundled.
    private static func isInsideAppBundle(_ executablePath: String?) -> Bool {
        guard let executablePath else { return false }
        let directories = executablePath.lowercased().split(separator: "/").dropLast()
        return zip(directories, directories.dropFirst()).contains { $0.hasSuffix(".app") && $1 == "contents" }
    }

    /// The kernel's path for the executable `pid` is running (`proc_pidpath`, symlinks
    /// resolved). Unlike args text, a space in it is always part of the path. Nil when the
    /// process has exited or the kernel refuses; the caller then does not treat the row as
    /// app-bundled.
    static func kernelExecutablePath(_ pid: Int32) -> String? {
        var buffer = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN)) // PROC_PIDPATHINFO_MAXSIZE
        let length = proc_pidpath(pid, &buffer, UInt32(buffer.count))
        guard length > 0 else { return nil }
        return String(decoding: buffer.prefix(Int(length)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    /// A stale ps row or another user's process must not invalidate our Codex count.
    static func kernelProcessStatus(_ pid: Int32) -> ProcessStatus {
        if kill(pid, 0) != 0, errno == ESRCH { return .gone }
        var info = proc_bsdshortinfo()
        let size = Int32(MemoryLayout<proc_bsdshortinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDT_SHORTBSDINFO, 0, &info, size) == size else { return .unknown }
        return info.pbsi_uid == getuid() ? .sameUser : .otherUser
    }

    /// KERN_PROCARGS2 stores argc, then the exec path, NUL padding, and the original
    /// NUL-terminated argv strings. argv[0] preserves a symlink launcher path.
    static func kernelArgv0(_ pid: Int32) -> String? { kernelArguments(pid)?.first }

    static func kernelArguments(_ pid: Int32) -> [String]? {
        var argmax: Int32 = 0
        var argmaxSize = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.argmax", &argmax, &argmaxSize, nil, 0) == 0, argmax > 0 else { return nil }
        var bytes = [UInt8](repeating: 0, count: Int(argmax))
        var size = bytes.count
        var mib: [Int32] = [CTL_KERN, 49, pid] // KERN_PROCARGS2 is hidden behind __APPLE_API_UNSTABLE.
        let result = bytes.withUnsafeMutableBytes { buffer in
            sysctl(&mib, u_int(mib.count), buffer.baseAddress, &size, nil, 0)
        }
        guard result == 0,
              size > MemoryLayout<Int32>.size else { return nil }
        return arguments(fromProcessArgs: Array(bytes.prefix(size)))
    }

    static func argv0(fromProcessArgs bytes: [UInt8]) -> String? { arguments(fromProcessArgs: bytes)?.first }

    /// Read exactly argc NUL-terminated arguments, retaining spaces and empty values; never read the environment as argv.
    static func arguments(fromProcessArgs bytes: [UInt8]) -> [String]? {
        let size = bytes.count
        guard size > MemoryLayout<Int32>.size else { return nil }
        let argc = bytes.withUnsafeBytes { $0.loadUnaligned(as: Int32.self) }
        guard argc > 0, Int(argc) <= size - MemoryLayout<Int32>.size else { return nil }
        var offset = MemoryLayout<Int32>.size
        guard let execEnd = bytes[offset..<size].firstIndex(of: 0) else { return nil }
        offset = execEnd + 1
        // XNU exec_extract_strings aligns the string area (excluding argc) to the target
        // pointer width. Supported macOS processes are 64-bit. Scanning NULs would eat empty argv[0].
        let padding = (8 - (offset - MemoryLayout<Int32>.size) % 8) % 8
        guard offset + padding <= size, bytes[offset..<(offset + padding)].allSatisfy({ $0 == 0 }) else { return nil }
        offset += padding
        var result: [String] = []
        for _ in 0..<argc {
            guard offset < size, let end = bytes[offset..<size].firstIndex(of: 0),
                  let argument = String(bytes: bytes[offset..<end], encoding: .utf8) else { return nil }
            result.append(argument)
            offset = end + 1
        }
        return result
    }

    /// Shells, launch wrappers and text tools are never the session process: a real
    /// CLI session is always its own row (`ucomm` = the Claude version string, codex,
    /// node, gemini, agy …), so dropping these loses no session. It also drops a
    /// detached helper that rewrote `$0` (cmuxlayer's inbox tail), whose ps args then
    /// show its leftover environment, `CMUX_CLAUDE_WRAPPER_SHIM=…/claude` included.
    private static let nonSessionExecutables: Set<String> = [
        "sh", "bash", "zsh", "fish", "dash", "login", "env", "sudo", "nohup", "timeout",
        "caffeinate", "script", "tmux", "screen", "perl", "tail", "cat", "sed", "less",
    ]

    private static let bridgeExecutables: Set<String> = ["brainlayer-mcp-stdio-bridge", "socat", "mcplayer"]

    private static func isBridgeOrProxy(executable: String, invocation: Invocation) -> Bool {
        // `ucomm` is truncated to 16 characters ("brainlayer-mcp-s").
        return bridgeExecutables.contains(invocation.binary)
            || bridgeExecutables.contains { String($0.prefix(ucommColumnWidth)) == executable }
    }

    /// Agent binaries run in a role that is not an interactive or headless session.
    /// Each role belongs to the binary that defines it (#977 R2 B3) and is read from
    /// its argv POSITION, never from words anywhere in the args, where they may just be
    /// prompt text (#977 R1 B2):
    /// - `claude --chrome-native-host` (first argument), `claude mcp serve` and
    ///   `claude remote-control` (#982; the `--remote-control` FLAG is a session);
    /// - `codex app-server` / `mcp-server` / `remote-control` (#982), after every global flag.
    private static func isNonSessionMode(_ invocation: Invocation) -> Bool {
        let arguments = invocation.arguments
        switch invocation.binary {
        case "claude":
            if arguments.first == "--chrome-native-host" || arguments.first == "remote-control" { return true }
            return arguments.count >= 2 && arguments[0] == "mcp" && arguments[1] == "serve"
        case "codex":
            return codexRole(invocation).map(codexNonSessionRoles.contains) ?? false
        default:
            return false
        }
    }

    /// A `codex` invocation's subcommand, after every global flag; nil when it has none.
    private static func codexRole(_ invocation: Invocation) -> String? {
        let arguments = invocation.arguments
        var index = 0
        while index < arguments.count, arguments[index].hasPrefix("-") {
            // A value-taking flag written as two tokens consumes its value too; `--x=value`
            // and boolean flags are one token.
            index += codexValueFlags.contains(arguments[index]) ? 2 : 1
        }
        return index < arguments.count ? arguments[index] : nil
    }

    private static let codexNonSessionRoles: Set<String> = ["app-server", "mcp-server", "remote-control"]

    /// `codex --help` global options that take a value (#982), lowercased as ps args are read
    /// (`-C` is `-c`, which also takes a value). Every other flag is boolean.
    private static let codexValueFlags: Set<String> = [
        "-c", "--config", "--enable", "--disable", "--remote", "--remote-auth-token-env",
        "-i", "--image", "-m", "--model", "--local-provider", "-p", "--profile",
        "-s", "--sandbox", "--cd", "--add-dir", "-a", "--ask-for-approval",
    ]

    static func runSnapshotCommand(executableURL: URL, arguments: [String]) -> String? {
        let process = Process()
        process.executableURL = executableURL
        process.arguments = arguments

        let output = Pipe()
        process.standardOutput = output
        process.standardError = Pipe()

        do {
            try process.run()
        } catch {
            return nil
        }

        // Drain stdout before waiting so verbose process lists cannot fill the pipe and deadlock tests.
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static let psArguments = ["-axo", "pid=,ppid=,ucomm=,args="]

    private static func captureProcessSnapshot() -> String? {
        runSnapshotCommand(
            executableURL: URL(fileURLWithPath: "/bin/ps"),
            arguments: psArguments
        )
    }

    /// Helpers and text tools, recognised by the executable (`ucomm`) or argv[0] only (#990,
    /// #1019 R1 B2). A word like "grep" or "crashpad" later in the ARGUMENTS is just an argument:
    /// it never drops a real CLI. Claude.app's processes are also dropped by their kernel path.
    private static func isIgnoredProcess(executable: String, invocation: Invocation) -> Bool {
        let noiseNames = ["claude helper", "crashpad", "cursoruiviewservice"]
        if noiseNames.contains(where: { executable.contains($0) || invocation.argv0.contains($0) }) {
            return true
        }
        return ["rg", "awk", "grep", "ps"].contains(executable)
    }

    private static func detectActualFamily(executable: String, command: String) -> AgentFamily? {
        if executable == "agy" && commandHasModelToken(command, familyToken: "gemini") {
            return .gemini
        }
        if command.hasPrefix("claude ") || command.contains("/claude ") || command.contains(" brainlayerclaude") {
            return .claude
        }
        if command.hasPrefix("codex ")
            || command.contains("/codex/codex ")
            || (executable == "codex" && command.contains("/bin/codex "))
            || command.contains(" brainlayercodex") {
            return .codex
        }
        if commandHasCursorCLIEntryPoint(command)
            || commandHasCursorAgentSession(command)
            || command.contains(" brainlayercursor") {
            return .cursor
        }
        if command.hasPrefix("gemini ")
            || command.contains("/gemini ")
            || command.contains(" brainlayergemini") {
            return .gemini
        }
        return nil
    }

    private static func commandHasModelToken(_ command: String, familyToken: String) -> Bool {
        let tokens = command.split { character in
            character.isWhitespace || character == "="
        }
        let promptFlags = ["--prompt", "--prompt-interactive", "--message", "-p", "-i"]
        for index in tokens.indices {
            if promptFlags.contains(String(tokens[index])) {
                return false
            }
            guard tokens[index] == "--model" && index + 1 < tokens.endIndex else {
                continue
            }
            let model = tokens[index + 1]
            if model == familyToken || model.hasPrefix("\(familyToken)-") {
                return true
            }
        }
        return false
    }

    private static func detectWrapperFamily(executable: String, command: String) -> AgentFamily? {
        guard executable == "node" || executable == "bun" || executable == "python" || executable == "python3" else {
            return nil
        }
        if command.contains("/.bun/bin/codex") {
            return .codex
        }
        if commandHasCursorAgentSession(command) {
            return .cursor
        }
        if commandHasExecutableToken(command, executableName: "gemini") {
            return .gemini
        }
        return nil
    }

    private static func commandHasExecutableToken(_ command: String, executableName: String) -> Bool {
        let tokens = command.split(whereSeparator: \.isWhitespace).map(String.init)
        let promptFlags = ["--prompt", "--prompt-interactive", "--message", "-p", "-i"]
        for token in tokens {
            if promptFlags.contains(token) {
                return false
            }
            if token == executableName || token.hasSuffix("/\(executableName)") {
                return true
            }
        }
        return false
    }

    private static func commandHasCursorAgentSession(_ command: String) -> Bool {
        guard command.contains("cursor-agent") else { return false }

        let tokens = command.split(whereSeparator: \.isWhitespace).map(String.init)
        if tokens.contains("worker-server") {
            return false
        }
        if let launcher = tokens.first,
           launcher == "cursor-agent" || launcher.hasSuffix("/cursor-agent") {
            return true
        }
        for index in tokens.indices where tokens[index] == "agent" {
            guard index > tokens.startIndex else { continue }
            let launcher = tokens[tokens.index(before: index)]
            if launcher == "index.js"
                || launcher.hasSuffix("/index.js")
                || launcher == "cursor-agent"
                || launcher.hasSuffix("/cursor-agent") {
                return true
            }
        }
        return false
    }

    private static func commandHasCursorCLIEntryPoint(_ command: String) -> Bool {
        let tokens = command.split(whereSeparator: \.isWhitespace).map(String.init)
        guard tokens.count >= 2 else { return false }

        let launcher = tokens[0]
        return (launcher == "cursor" || launcher.hasSuffix("/cursor")) && tokens[1] == "agent"
    }
}
