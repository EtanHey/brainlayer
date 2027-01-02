import Foundation

enum SearchProfileLogger {
    static var isEnabled: Bool {
        ProcessInfo.processInfo.environment["BRAINLAYER_SEARCH_PROFILE"] == "1"
    }

    static func newQueryID() -> String {
        "q-\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))"
    }

    /// The profiling sink. Tests swap it to capture lines; production uses NSLog.
    static let defaultSink: @Sendable (String) -> Void = { line in NSLog("%@", line) }
    nonisolated(unsafe) static var sink: @Sendable (String) -> Void = defaultSink

    /// Defense in depth for ids that cross an internal boundary (router → helper
    /// client → Python helper): only the exact shape `newQueryID()` (and Python's
    /// `search_profile.new_query_id()`) produces is accepted, `q-` plus 12 ASCII hex
    /// digits. A shape check cannot prove origin, so a client-supplied id is never
    /// read at all: `MCPRouter` always generates its own.
    static func acceptedQueryID(_ raw: Any?) -> String? {
        guard let raw = raw as? String else { return nil }
        let scalars = Array(raw.unicodeScalars)
        guard scalars.count == 14, raw.hasPrefix("q-") else { return nil }
        let hex = scalars.dropFirst(2)
        guard hex.allSatisfy({ ("0"..."9").contains($0) || ("a"..."f").contains($0) || ("A"..."F").contains($0) }) else {
            return nil
        }
        return raw
    }

    static func now() -> TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }

    static func durationMS(since startedAt: TimeInterval) -> Double {
        ((now() - startedAt) * 1000).rounded(toPlaces: 3)
    }

    static func log(
        scope: String,
        step: String,
        queryID: String?,
        durMS: Double? = nil,
        fields: [String: Any] = [:]
    ) {
        guard isEnabled else { return }

        var event: [String: Any] = [
            "ts": isoTimestamp(),
            "scope": scope,
            "step": step
        ]
        if let queryID {
            event["query_id"] = acceptedQueryID(queryID) ?? "<rejected>"
        }
        if let durMS {
            event["dur_ms"] = durMS
        }
        let reservedKeys: Set<String> = ["ts", "scope", "step", "query_id", "dur_ms"]
        for (key, value) in fields where !reservedKeys.contains(key) {
            event[key] = value
        }

        guard JSONSerialization.isValidJSONObject(event),
              let data = try? JSONSerialization.data(withJSONObject: event, options: [.sortedKeys]),
              let line = String(data: data, encoding: .utf8) else {
            return
        }
        sink(line)
    }

    private static func isoTimestamp() -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.string(from: Date())
    }
}

private extension Double {
    func rounded(toPlaces places: Int) -> Double {
        let divisor = pow(10.0, Double(places))
        return (self * divisor).rounded() / divisor
    }
}

/// Request-local. Only the calling router touches this, even after a worker times out.
final class SearchTiming {
    var waitMS = 0.0
    var localMS: Double?
    var kgMS = 0.0
    var formatMS = 0.0
    var helper: [String: Any] = [:]

    func waiting<T>(_ body: () throws -> T) rethrows -> T {
        let start = SearchProfileLogger.now()
        defer { waitMS = SearchProfileLogger.durationMS(since: start) }
        return try body()
    }

    func wire(totalMS: Double) -> [String: Decimal] {
        // Allocate in tenths, bounded by each parent interval. Never trust a
        // helper duration (or convert it to Int before checking its range).
        func ticks(_ value: Double) -> Int {
            guard value.isFinite, value >= 0, value < 1e12 else { return 0 }
            return Int((value * 10).rounded())
        }
        func reported(_ key: String) -> Double {
            let value = (helper[key] as? NSNumber)?.doubleValue ?? 0
            return value.isFinite && value >= 0 && value < 1e12 ? value : 0
        }
        let total = ticks(totalMS)
        let wait = min(total, ticks(waitMS))
        let inner = min(wait, ticks(reported("t")))
        var leafMS = 0.0
        var remaining = inner
        var values = ["t": total, "w": wait - inner]
        for key in ["s", "q", "e", "k", "v", "f", "r", "x", "n", "g", "p"] where helper[key] != nil {
            let duration = reported(key)
            leafMS += duration
            let part = min(remaining, ticks(duration))
            values[key] = part
            remaining -= part
        }
        if helper["t"] != nil { values["h"] = remaining }
        let kg = min(total - wait, ticks(kgMS))
        let format = min(total - wait - kg, ticks(formatMS))
        values["g", default: 0] += kg
        values["p", default: 0] += format
        let remainder = total - wait - kg - format
        if let localMS { values["l"] = min(remainder, ticks(localMS)) }
        values["u"] = remainder - (values["l"] ?? 0)
        var result = values.mapValues { Decimal($0) / 10 }
        // Compare at helper precision before rounding individual stages to tenths.
        if helper["t"] != nil && (leafMS * 1000).rounded() > (reported("t") * 1000).rounded() {
            result["o"] = 1
        }
        if (helper["c"] as? NSNumber)?.doubleValue == 1 { result["c"] = 1 }
        return result
    }
}
