import Foundation

enum BrainBarBackupWaiting: Equatable, Sendable {
    case waiting(since: Date, reason: String)
    case unparsed(String)

    private static let prefix = BrainBarJobAlerts.observabilityPrefix + "backup waiting behind the heavy-work gate"

    init?(_ errorType: String?) {
        guard let errorType, errorType.hasPrefix(Self.prefix) else { return nil }
        let suffix = errorType.dropFirst(Self.prefix.count)
        let sincePrefix = " since "
        guard suffix.hasPrefix(sincePrefix) else {
            self = .unparsed(errorType)
            return
        }
        let payload = suffix.dropFirst(sincePrefix.count)
        guard let separator = payload.range(of: ": "),
              let since = Self.date(String(payload[..<separator.lowerBound])),
              let cause = DriveAuthJSON.sanitized(String(payload[separator.upperBound...])) else {
            self = .unparsed(errorType)
            return
        }
        self = .waiting(since: since, reason: Self.plainReason(cause))
    }

    func sentence(in timeZone: TimeZone) -> String {
        switch self {
        case let .waiting(since, reason):
            let clock = DateFormatter()
            clock.locale = Locale(identifier: "en_US_POSIX")
            clock.timeZone = timeZone
            clock.dateFormat = "HH:mm"
            return "Backup waiting: \(reason), since \(clock.string(from: since))"
        case let .unparsed(raw):
            let message = String(raw.dropFirst(BrainBarJobAlerts.observabilityPrefix.count))
            return DriveAuthJSON.sanitized(message) ?? message
        }
    }

    private static func date(_ timestamp: String) -> Date? {
        let formatter = ISO8601DateFormatter()
        if let date = formatter.date(from: timestamp) { return date }
        formatter.formatOptions.insert(.withFractionalSeconds)
        return formatter.date(from: timestamp)
    }

    private static func plainReason(_ cause: String) -> String {
        if let disk = cause.wholeMatch(of: /disk space needs ([0-9]+\.[0-9]+) GiB, has ([0-9]+\.[0-9]+) GiB \(peak plus [^)]+\)(?:; retained COW reserves: .*)?/),
           let required = Double(disk.1), let free = Double(disk.2), required.isFinite, free.isFinite {
            return "needs \(String(format: "%.0f", required.rounded())) GiB free, has \(String(format: "%.0f", free.rounded()))"
        }
        let heavyLock = "heavy lock held by another lane (never cleared by backup)"
        // Sanitization can truncate the second holder's details.
        if cause == heavyLock || cause.hasPrefix(heavyLock + ": .m4-heavy.lock: ") {
            return cause.contains("not running")
                ? "a stopped job still holds a heavy slot"
                : "another heavy job is running"
        }
        switch cause {
        case "M1 next slot reserved by another lane":
            return "another job has reserved the next slot"
        case "calendar admission deadline elapsed during resource probe", "pressure admission window elapsed":
            return "the backup window closed"
        default:
            if cause.wholeMatch(of: /swap [0-9.]+ GiB \(under [0-9.]+\), load [0-9.]+ \(under [0-9.]+\)/) != nil {
                return "this Mac is busy"
            }
            if cause.wholeMatch(of: /memory pressure level [0-9]+ \(under [0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?\), load [0-9]+\.[0-9]{2} \(under [0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?\)/) != nil {
                return "this Mac is busy"
            }
            return cause
        }
    }
}
