import Foundation

/// The dates a search is limited to. A day is a day on this Mac's clock and both ends are included, so
/// `date_to` covers the whole day, minute, second or part of a second it names. `date_range.py` is the same rule
/// for the helper; the two share the cases in `tests/fixtures/date_range/cases.json`.
struct SearchDateRange: Equatable {
    struct Invalid: LocalizedError, Equatable {
        let message: String
        var errorDescription: String? { message }
    }

    /// Both ends as UTC text, with the part of a second that was written and no other. The helper gets this text,
    /// so it cannot read a day differently.
    let first: String?
    let last: String?

    /// Nil when neither end is given.
    init?(from: String?, to: String?, timeZone: TimeZone = .current) throws {
        guard from != nil || to != nil else { return nil }
        first = try from.map { try Self.instant("date_from", $0, isLast: false, timeZone: timeZone) }
        last = try to.map { try Self.instant("date_to", $0, isLast: true, timeZone: timeZone) }
        // `last` stands for all of the unit it names, so the range is empty only when `first` is past that.
        if let first, let last, !first.dropLast().utf8.lexicographicallyPrecedes("\(last.dropLast()):".utf8) {
            throw Invalid(message: "date_from (\(from ?? "")) is after date_to (\(to ?? ""))")
        }
    }

    /// The text of `created_at` cannot be compared as it is. Current writers store UTC ("...T10:00:00Z", with or
    /// without a fraction), older rows have an offset, SQLite's own default is UTC with a space, and rows of the
    /// old hooks and of WhatsApp hold this Mac's local time with a T and no zone. The whole seconds are compared as
    /// numbers. SQLite rounds a fraction, so that stays text: a zone after it sorts before every further digit, and
    /// ":" sorts after all of them. Only a dot starts one: without seconds the zone reaches this far. SQLite also
    /// reads 29 February of any year as a day; such a time is no time.
    func conditions(column c: String) -> [(sql: String, values: [String])] {
        let time = """
        (CASE WHEN substr(\(c), 5, 1) <> '-' OR (substr(\(c), 9, 2) > '28' \
        AND date(substr(\(c), 1, 10), '+0 days') <> substr(\(c), 1, 10)) THEN NULL \
        WHEN substr(\(c), -1) = 'Z' THEN julianday(substr(\(c), 1, 19)) \
        WHEN length(\(c)) > 10 AND substr(\(c), -6, 1) IN ('+', '-') \
        THEN julianday(substr(\(c), 1, min(19, length(\(c)) - 6)) || substr(\(c), -6)) \
        WHEN length(\(c)) > 10 AND substr(\(c), -5, 1) IN ('+', '-') \
        THEN julianday(substr(\(c), 1, min(19, length(\(c)) - 5)) || substr(\(c), -5, 3) || ':' || substr(\(c), -2)) \
        WHEN substr(\(c), 11, 1) = ' ' THEN julianday(substr(\(c), 1, 19)) \
        ELSE julianday(substr(\(c), 1, 19), 'utc') END, \
        CASE WHEN substr(\(c), 20, 1) = '.' THEN rtrim(substr(\(c), 20), 'Z') ELSE '' END)
        """
        let bounds = [(">=", first, ""), ("<", last, ":")]
        return bounds.compactMap { sign, end, after in
            end.map { text in
                ("\(time) \(sign) (julianday(?), ?)", [String(text.prefix(19)), String(text.dropFirst(19).dropLast()) + after])
            }
        }
    }

    private static let written = try? NSRegularExpression(pattern:
        #"\A([0-9]{4})-([0-9]{2})-([0-9]{2})"#
            + #"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]{1,9}))?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?\z"#)

    private static func instant(_ name: String, _ text: String, isLast: Bool, timeZone: TimeZone) throws -> String {
        guard let (seconds, fraction) = moment(text, isLast: isLast, timeZone: timeZone) else {
            throw Invalid(message: "\(name) must be a day (2026-12-20) or a time (2026-12-20T14:30), "
                + "not \"\(text.prefix(40))\"")
        }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        return formatter.string(from: Date(timeIntervalSince1970: TimeInterval(seconds))) + fraction + "Z"
    }

    /// The first or last second of what was written, since 1970 in UTC, and the part of a second if one was written.
    private static func moment(_ text: String, isLast: Bool, timeZone: TimeZone) -> (seconds: Int64, fraction: String)? {
        let whole = NSRange(text.startIndex..., in: text)
        guard let found = written?.firstMatch(in: text, range: whole) else { return nil }
        let parts = (1...8).map { Range(found.range(at: $0), in: text).map { String(text[$0]) } }
        let numbers = parts[0..<6].map { $0.flatMap(Int.init) ?? 0 }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0) ?? timeZone
        let components = DateComponents(
            year: numbers[0], month: numbers[1], day: numbers[2],
            hour: numbers[3], minute: numbers[4], second: numbers[5]
        )
        // Any other year is an unfinished or mistyped date. In UTC the first and last day can reach one year further.
        guard (parts[7] == "Z" ? 1899...3000 : 1900...2999).contains(numbers[0]), components.isValidDate(in: calendar),
              let clock = calendar.date(from: components) else { return nil }

        guard parts[3] != nil else {
            guard isLast else { return (seconds(clock, isLast: false, timeZone: timeZone), "") }
            return (seconds(clock.addingTimeInterval(86_400), isLast: false, timeZone: timeZone) - 1, "")
        }
        let start: Int64
        if let zone = parts[7] {
            let digits = zone.filter(\.isNumber)
            let hours = Int64(digits.prefix(2)) ?? 0, minutes = Int64(digits.suffix(2)) ?? 0
            // SQLite reads no larger offset in a stored time, and no clock has one.
            guard hours <= 14, minutes <= 59 else { return nil }
            let ahead = (hours * 60 + minutes) * 60
            start = Int64(clock.timeIntervalSince1970) - (zone.hasPrefix("-") ? -ahead : ahead)
        } else {
            start = seconds(clock, isLast: isLast, timeZone: timeZone)
        }
        guard var fraction = parts[6] else { return (start + (isLast && parts[5] == nil ? 59 : 0), "") }
        // ".5" and ".500" are one start. As an end, each covers what begins with the digits that were written.
        while !isLast, fraction.last == "0" { fraction.removeLast() }
        return (start, fraction.isEmpty ? "" : "." + fraction)
    }

    /// When this Mac's clock shows `clock`, which is written as if it were UTC. An hour that the clock shows twice
    /// starts with its first pass and ends with its second; one it skips is read with the offset before (or after) it.
    private static func seconds(_ clock: Date, isLast: Bool, timeZone: TimeZone) -> Int64 {
        let offsets = [-86_400.0, 86_400.0].map { timeZone.secondsFromGMT(for: clock.addingTimeInterval($0)) }
        let candidates = offsets.map { clock.addingTimeInterval(-TimeInterval($0)) }
        let shown = zip(offsets, candidates).filter { timeZone.secondsFromGMT(for: $1) == $0 }.map(\.1)
        let moment = isLast ? shown.max() ?? candidates[1] : shown.min() ?? candidates[0]
        return Int64(moment.timeIntervalSince1970)
    }
}
