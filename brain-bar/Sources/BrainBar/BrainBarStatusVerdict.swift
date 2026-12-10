import Foundation

/// The shared status verdict as the surfaces compiled into both BrainBar targets see it (S5).
/// `BrainBarStatusSnapshot` (app target) derives it; the menu, its icon and the Dashboard render it.
struct BrainBarStatusVerdict: Equatable, Sendable {
    /// Dot-worthy faults, most severe first. Non-empty means the menu-bar dot.
    let attention: [String]
    /// Visible neutral notices; never a dot.
    let notices: [String]
    /// Historical rows remain on the Dashboard/menu but do not count as current work.
    var oldNotices: [String] = []
    /// Nothing has been measured yet.
    let isChecking: Bool

    var dotOverride: BrainBarRenderedDot? = nil
    var healthVerdictIsStale = false
    var wakeCatchUpPending = false
    /// Active run failures are independent of the age of the last verified copy.
    var backupRunFailures: [BrainBarBackupRunFailure] = []
    var dot: BrainBarRenderedDot { dotOverride ?? (needsAttention ? .red : .green) }

    var needsAttention: Bool { !attention.isEmpty }

    /// Only attention rows count as things that need you. Notices remain neutral.
    var dashboardStatus: BrainBarOnePageStatus {
        if wakeCatchUpPending, !needsAttention {
            return .init(headline: "Checking after sleep…", reason: nil, tone: .neutral)
        }
        if let dotOverride {
            let headline = overrideHeadline(dotOverride)
            let details = attention + notices + oldNotices
            return .init(headline: headline, reason: details.isEmpty ? nil
                : details.joined(separator: "; "), tone: dotOverride == .green ? .green : .amber)
        }
        if !attention.isEmpty {
            return .init(headline: attentionRowCount == 1 ? "1 thing needs you" : "\(attentionRowCount) things need you",
                         reason: currentRows.joined(separator: "; "), tone: .amber)
        }
        if !notices.isEmpty || !oldNotices.isEmpty {
            return .init(headline: "Status notice", reason: (notices + oldNotices).joined(separator: "; "), tone: .neutral)
        }
        if isChecking { return .init(headline: "Checking…", reason: nil, tone: .neutral) }
        return .init(headline: "All good", reason: nil, tone: .green)
    }

    /// Every distinct current row; historical rows never count (compact headline, 2026-11-08).
    var currentRows: [String] {
        var seen = Set<String>()
        return (attention + notices).filter { seen.insert($0).inserted }
    }

    var currentRowCount: Int { currentRows.count }
    var attentionRowCount: Int { Set(attention).count }
    var currentItems: [BrainBarUIStatusItem] {
        currentRows.map { .init(text: $0, kind: attention.contains($0) ? .attention : .notice) }
    }

    /// A non-green dot without attention rows uses the dot's own words.
    func overrideHeadline(_ dot: BrainBarRenderedDot) -> String {
        let count = attentionRowCount
        switch dot {
        case .green: return safeHeadline
        case .red, .amber:
            guard count > 0 else { return dot == .red ? "Needs attention" : "Check soon" }
            return count == 1 ? "1 thing needs you" : "\(count) things need you"
        }
    }

    var safeHeadline: String {
        let count = currentRowCount
        return count == 0 ? "All good" : "Memory safe · \(count) \(count == 1 ? "thing" : "things") to look at"
    }

    var tooltip: String {
        if needsAttention { return "BrainBar — needs attention: " + attention.joined(separator: "; ") }
        return dot == .amber ? "BrainBar — notice: " + notices.joined(separator: "; ") : "BrainBar"
    }
}

enum BrainBarOnePageStatusTone: Sendable, Equatable {
    case green
    case amber
    case neutral
}

struct BrainBarOnePageStatus: Sendable, Equatable {
    let headline: String
    let reason: String?
    let tone: BrainBarOnePageStatusTone
}

struct BrainBarBackupRunFailure: Equatable, Sendable {
    enum Target: String, Sendable { case database, transcripts }
    let target: Target
    let text: String
}

/// The color actually drawn; green means no overlay on the sparkline.
enum BrainBarRenderedDot: String, Codable, Sendable { case green, amber, red }

struct BrainBarHealthVerdict: Codable, Equatable, Sendable {
    enum State: String, Codable, Sendable {
        case green, amber, red, unknown
        /// R31: shared by Classic/status receipts and menu row severity. Amber never asks for action.
        var uiKind: BrainBarUIStatusItem.Kind? {
            switch self { case .red: .attention; case .amber: .notice; default: nil }
        }
    }
    struct Check: Codable, Equatable, Sendable {
        let name: String
        let state: State
        var ageS: Double? = nil
        var thresholdS: Double? = nil
        var since: String? = nil
        let note: String
        // Seam PR-1 typed fields: optional, so a 1.5.98 file without them still decodes.
        var unknownTicks: Int? = nil
        var blind: Bool? = nil
        var clock: String? = nil
        var contextCodes: [String]? = nil
        var catchUpUntil: String? = nil
        var goodTicks: Int? = nil
        var goodTicksNeeded: Int? = nil
        var pausedByMaintenance: Bool? = nil
        var pauseEndsAt: String? = nil
        var fails: Int? = nil
        /// queue, round_trip, both, blind or none. A String so a future value cannot break the decode.
        var cause: String? = nil
        var blindCodes: [String]? = nil
        var text: String { "\(Self.labels[name] ?? name): \(note.isEmpty ? state.rawValue : note)" }
        static let labels = [
            "backup_local": "Database snapshot (verified)", "backup_offsite": "Offsite (Drive) database backup",
            "transcripts": "Transcript backup", "drive_auth": "Drive authorization", "integrity": "Database integrity",
            "ingest": "Transcript ingest", "embedding": "Embedding", "stores": "Memory stores",
            "search": "Memory search", "disk": "Disk space for backups", "monitor": "Health monitor",
        ]
    }
    struct Note: Codable, Equatable, Sendable { let code, message: String }
    let dot: State
    let checks: [Check]
    let notes: [Note]
    let evaluatedAt: Date
    var renderedDot: BrainBarRenderedDot {
        switch dot { case .green: .green; case .amber, .unknown: .amber; case .red: .red }
    }
    func isFresh(now: Date, sleepHistory: BrainBarSleepHistory = .shared) -> Bool { (0...900).contains(sleepHistory.elapsed(since: evaluatedAt, now: now)) }
    var staleRenderedDot: BrainBarRenderedDot { dot == .red ? .red : .amber }
    func fallbackNotice(now: Date, calendar: Calendar = .current, sleepHistory: BrainBarSleepHistory = .shared) -> String {
        let age = sleepHistory.elapsed(since: evaluatedAt, now: now)
        if age < 0 { return "Health check result is dated in the future" }
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.timeZone = calendar.timeZone
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "HH:mm"
        return "Health check stale since \(formatter.string(from: now.addingTimeInterval(-age)))"
    }
}

struct BrainBarUIStatusItem: Codable, Equatable, Sendable {
    enum Kind: String, Codable, Sendable { case attention, notice }
    let text: String
    let kind: Kind
}

struct BrainBarUIStatusReceipt: Codable, Equatable, Sendable {
    let renderedAt: Date
    let dot: BrainBarRenderedDot
    let source: String
    let verdictEvaluatedAt: Date?
    let reasons: [String]
    let appVersion: String
    let gitCommit: String
    var items: [BrainBarUIStatusItem] = []

    func hasSameContent(as other: Self) -> Bool {
        dot == other.dot && source == other.source && verdictEvaluatedAt == other.verdictEvaluatedAt
            && reasons == other.reasons && items == other.items && appVersion == other.appVersion && gitCommit == other.gitCommit
    }

    static func url(dbPath: String, environment: [String: String] = ProcessInfo.processInfo.environment) -> URL {
        BadgeStateReader.url(dbPath: dbPath, environment: environment).deletingLastPathComponent()
            .appendingPathComponent("brainbar-ui-status.json")
    }

    func write(to url: URL) throws {
        let iso = ISO8601DateFormatter()
        let document: [String: Any] = [
            "rendered_at": iso.string(from: renderedAt), "dot": dot.rawValue, "source": source,
            "verdict_evaluated_at": verdictEvaluatedAt.map { iso.string(from: $0) } as Any? ?? NSNull(),
            "reasons": reasons, "app_version": appVersion, "git_commit": gitCommit,
            "items": items.map { ["text": $0.text, "kind": $0.kind.rawValue] },
            "attention_count": items.filter { $0.kind == .attention }.count,
        ]
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: document, options: [.sortedKeys]).write(to: url, options: .atomic)
    }
}

/// All publication state and file I/O belong to this serial utility queue.
final class BrainBarUIStatusPublisher: @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.brainlayer.brainbar.ui-status", qos: .utility)
    private var lastReceipt: BrainBarUIStatusReceipt?
    private var lastURL: URL?
    private let writer: @Sendable (BrainBarUIStatusReceipt, URL) throws -> Void

    init(writer: @escaping @Sendable (BrainBarUIStatusReceipt, URL) throws -> Void = { try $0.write(to: $1) }) {
        self.writer = writer
    }

    func publish(_ receipt: BrainBarUIStatusReceipt, to url: URL) {
        queue.async { [self] in
            if let previous = lastReceipt, lastURL == url,
               previous.hasSameContent(as: receipt),
               (0..<300).contains(receipt.renderedAt.timeIntervalSince(previous.renderedAt)) { return }
            do {
                try writer(receipt, url)
                lastReceipt = receipt
                lastURL = url
            } catch {
                NSLog("BrainBar UI status receipt write failed: %@", error.localizedDescription)
            }
        }
    }

    /// Drain on shutdown so the final receipt cannot outlive its runtime directory.
    func flush() { queue.sync {} }
}

/// Catch-up always ends after bounded awake time, even if didWake never arrives.
struct BrainBarWakeCatchUp {
    private var deadline: Double? = nil
    mutating func sleeping(uptime: Double = Double(DispatchTime.now().uptimeNanoseconds) / 1e9) { deadline = uptime + 180 }
    mutating func woke(uptime: Double, grace: Double = 180) { deadline = uptime + grace }
    mutating func finished() { deadline = nil }
    func isPending(uptime: Double) -> Bool { deadline.map { uptime < $0 } ?? false }
}
