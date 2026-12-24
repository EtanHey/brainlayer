import Foundation

/// Masks labelled ID and bank account numbers in text BrainBar stores. Off by default.
///
/// A port of `src/brainlayer/number_mask.py` and the labelled kinds of
/// `src/brainlayer/personal_numbers.py`: BrainBar writes memories without Python, so
/// `BRAINLAYER_MASK_PERSONAL_NUMBERS=labelled` has to mean the same thing here. Both sides
/// assert `tests/fixtures/personal_numbers/golden.json`. Change the rule in Python first.
///
/// Text is held as code points, like a Python string, so windows and lengths agree and a
/// lone surrogate decoded from a JSON escape survives.
enum PersonalNumberMask {
    static let setting = "BRAINLAYER_MASK_PERSONAL_NUMBERS"
    private static let labelled = "labelled"

    // MARK: Setting

#if DEBUG
    /// Tests turn the mask on without touching any configuration.
    nonisolated(unsafe) static var enabledForTesting: Bool?
#endif

    /// Read once per process, like the Python writers: a change needs a restart.
    private static let configured: Bool = {
        let environment = ProcessInfo.processInfo.environment
        let underTest = environment["XCTestConfigurationFilePath"] != nil || NSClassFromString("XCTestCase") != nil
        return isEnabled(environment: environment, home: FileManager.default.homeDirectoryForCurrentUser) { url in
            // A test run must not depend on the machine's own configuration.
            underTest ? nil : try? Data(contentsOf: url)
        }
    }()

    static var isEnabled: Bool {
#if DEBUG
        if let enabledForTesting { return enabledForTesting }
#endif
        return configured
    }

    /// launchd starts BrainBar without `brainlayer-env-run.sh`, so read the file it would read.
    static func isEnabled(environment: [String: String], home: URL, readFile: (URL) -> Data?) -> Bool {
        var value = environment[setting]
        if value == nil {
            let named = environment["BRAINLAYER_ENV_FILE"].flatMap { $0.isEmpty ? nil : $0 }
            let path = BrainLayerJobEnvironment.expandTilde(named ?? "~/.config/brainlayer/brainlayer.env", home: home)
            value = readFile(URL(fileURLWithPath: path))
                .map { BrainLayerJobEnvironment.envFileValues(String(decoding: $0, as: UTF8.self)) }?[setting]
        }
        let mode = (value ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !["", "0", "false", "no", "off", labelled].contains(mode) {
            // A stored number cannot be unmasked, so a typo must not switch this on.
            NSLog("[BrainBar] %@ has an unknown value; only '%@' turns the mask on", setting, labelled)
        }
        return mode == labelled
    }

    // MARK: Masking

    /// The one mask every BrainBar writer uses on text bound for the store.
    static func forStorage(_ text: String) -> String {
        isEnabled ? mask(text) : text
    }

    /// Mask a title and the text under it as one stream. An empty title is left alone.
    static func forStorage(title: String?, content: String) -> (title: String?, content: String) {
        guard let title, !title.isEmpty else { return (title, forStorage(content)) }
        guard isEnabled, mayHoldLabelledNumber("\(title)\n\n\(content)") else { return (title, content) }
        var stream = Stream()
        let maskedTitle = stream.mask(title)
        return (maskedTitle, stream.mask(content))
    }

    /// Mask labelled numbers, whatever the setting says.
    static func mask(_ text: String) -> String {
        guard mayHoldLabelledNumber(text) else { return text }
        var stream = Stream()
        return stream.mask(text)
    }

    /// A cheap superset of what the rules below can match.
    static func mayHoldLabelledNumber(_ text: String) -> Bool {
        var digits = 0
        var found = false
        for scalar in text.unicodeScalars {
            if isDigit(scalar.value) {
                digits += 1
                if digits == 4 { found = true; break }
            } else if scalar != " ", scalar != "-" {
                digits = 0
            }
        }
        return found && matches(labelHint, Array(text.unicodeScalars.map(\.value)))
    }

    /// One instance per stored field. A plain label carries to the next nonempty line, and
    /// a JSON document may span lines.
    struct Stream {
        private var label = ""
        private var nesting = 0
        private var recent: [String] = []

        mutating func mask(_ text: String) -> String {
            var output: CodePoints = []
            var line: CodePoints = []
            // Line by line on \n only: JSON lines inside prose stay valid JSON.
            for scalar in text.unicodeScalars {
                line.append(scalar.value)
                if scalar == "\n" {
                    output += maskLine(line, depth: 0)
                    line.removeAll(keepingCapacity: true)
                }
            }
            if !line.isEmpty { output += maskLine(line, depth: 0) }
            return string(output)
        }

        private mutating func maskLine(_ text: CodePoints, depth: Int) -> CodePoints {
            let stripped = strip(text)
            guard let first = stripped.first else { return text }
            if nesting > 0 || first == openBrace || first == openBracket || (depth < jsonDepth && first == quote) {
                if let masked = jsonLine(text, depth: depth) { return masked }
                // Log prefixes and backslash-escaped fragments are ordinary text.
                nesting = 0
                recent = []
            }
            let carried = label
            label = endLabel(text)
            return maskText(text, label: carried)
        }

        /// The line with its strings masked, or nil when it is not JSON after all.
        private mutating func jsonLine(_ text: CodePoints, depth: Int) -> CodePoints? {
            var position = 0
            var output: CodePoints = []
            while position < text.count {
                guard let end = tokenEnd(text, position) else { return nil }
                let raw = Array(text[position..<end])
                position = end
                if isSpace(raw[0]) {
                    output += raw
                    continue
                }
                if raw[0] == openBrace || raw[0] == openBracket {
                    nesting += 1
                } else if raw[0] == closeBrace || raw[0] == closeBracket {
                    nesting = max(0, nesting - 1)
                }
                guard let (category, masked) = jsonToken(raw, depth: depth) else { return nil }
                recent = recent.suffix(5) + [category]
                output += masked
            }
            label = ""
            if nesting == 0 { recent = [] }
            return output
        }

        private func jsonToken(_ raw: CodePoints, depth: Int) -> (String, CodePoints)? {
            if raw.count == 1, punctuation.contains(raw[0]) { return (string(raw), raw) }
            let context = jsonLabel(recent)
            if raw[0] == quote {
                guard let value = decodeJSONString(raw) else { return nil }
                let masked: CodePoints
                if depth == jsonDepth {
                    masked = maskText(value, label: context)
                } else {
                    var nested = Stream()
                    nested.label = context
                    masked = nested.maskLine(value, depth: depth + 1)
                }
                return (fieldLabel(value), masked == value ? raw : encodeJSONString(masked, like: raw))
            }
            let number = raw[0] == dash ? Array(raw.dropFirst()) : raw
            if number.allSatisfy(isDigit), maskText(number, label: context) == marker {
                return ("", [quote] + marker + [quote])
            }
            return ("", raw)
        }
    }

    // MARK: Labels

    private static func endLabel(_ text: CodePoints) -> String {
        let text = text.suffix(64).filter { !isDirection($0) }
        let source = nsString(text)
        let whole = NSRange(location: 0, length: source.length)
        for match in account.matches(in: source as String, range: whole)
        where isGap(source.substring(from: match.range.upperBound)) {
            if match.range(withName: "bare").location == NSNotFound
                || bank.firstMatch(in: source as String, range: whole) != nil {
                return "bank"
            }
            let before = source.substring(to: match.range.location)
            if login.firstMatch(in: before, range: NSRange(location: 0, length: (before as NSString).length)) == nil {
                return "account"
            }
        }
        for pattern in [identity, capitalID] {
            for match in pattern.matches(in: source as String, range: whole)
            where isGap(source.substring(from: match.range.upperBound)) {
                return "id"
            }
        }
        return ""
    }

    private static func isGap(_ text: String) -> Bool {
        gap.firstMatch(in: text, range: NSRange(location: 0, length: (text as NSString).length)) != nil
    }

    private static func fieldLabel(_ value: CodePoints) -> String {
        guard value.count <= 64 else { return "" }
        var key = strip(value.filter { !isDirection($0) })
        while let last = key.last, last == colon || last == hash || last == space { key.removeLast() }
        if key == [0x49, 0x44] { return "capital-id" }
        let folded = key.flatMap { point -> CodePoints in
            switch point {
            case 0xDF, 0x1E9E: return [0x73, 0x73]
            case 0x17F: return [0x73]
            default: return Unicode.Scalar(point)?.properties.lowercaseMapping.unicodeScalars.map(\.value) ?? [point]
            }
        }
        let name = string(folded)
        if ["type", "label", "value"].contains(name) { return name }
        if name == "tz" || matches(identity, folded) { return "id" }
        return endLabel(folded)
    }

    private static func jsonLabel(_ recent: [String]) -> String {
        let count = recent.count
        if count == 6, ["label", "type"].contains(recent[0]), recent[1] == ":", recent[3] == ",",
           recent[4] == "value", recent[5] == ":" {
            return recent[2] == "capital-id" ? "id" : recent[2]
        }
        if count >= 3, recent[count - 3] == "[", recent[count - 1] == "," {
            return recent[count - 2] == "capital-id" ? "id" : recent[count - 2]
        }
        return count >= 2 && recent[count - 1] == ":" ? recent[count - 2] : ""
    }

    private static func trailingID(_ after: CodePoints) -> Bool {
        let source = nsString(after)
        let whole = NSRange(location: 0, length: source.length)
        guard let match = identity.firstMatch(in: source as String, range: whole) else { return false }
        let between = codePoints(source.substring(to: match.range.location))
        return between.count <= 15 && !between.contains { isDigit($0) || sentenceEnds.contains($0) }
    }

    // MARK: Numbers

    private static func maskText(_ text: CodePoints, label: String) -> CodePoints {
        let labelStart = label.isEmpty ? -1 : text.firstIndex { !isSpace($0) && !isDirection($0) } ?? text.count
        return replacingRuns(text) { start, end in
            let raw = Array(text[start..<end])
            let before = Array(text[max(0, start - 64)..<start])
            let after = Array(text[end..<min(text.count, end + 40)])
            guard !touchesWord(before: before, after: after) else { return raw }
            let digits = raw.filter(isDigit)
            guard digits.count >= 4 else { return raw }
            let context = start == labelStart ? label : endLabel(before)
            if isPersonal(raw, digits, context, before, after) { return marker }
            return digits.count >= 13 ? maskAroundCards(raw, digits, context, before, after) : raw
        }
    }

    private static func touchesWord(before: CodePoints, after: CodePoints) -> Bool {
        if let last = before.last {
            if isWord(last) { return true }
            if before.count > 1 {
                let previous = before[before.count - 2]
                if last == dash && isWord(previous) || last == dot && isDigit(previous) { return true }
            }
        }
        if let next = after.first {
            if isWord(next) { return true }
            if after.count > 1, next == dash && isWord(after[1]) || next == dot && isDigit(after[1]) { return true }
        }
        return false
    }

    private static func isPersonal(
        _ raw: CodePoints, _ digits: CodePoints, _ context: String, _ before: CodePoints, _ after: CodePoints
    ) -> Bool {
        guard (4...19).contains(digits.count) else { return false }
        if context == "bank" {
            return digits.count != 4 || !(1900...2099).contains(digits.reduce(0) { $0 * 10 + digitValue($1) })
        }
        if context == "account", (6...10).contains(digits.count) || matches(fullAccount, raw) { return true }
        if context == "id", digits.count == 8 { return luhn(digits[...]) }
        guard digits.count == 9, luhn(digits[...]) else { return false }
        if context == "id" || trailingID(after) { return true }
        // The marker stands in for the previous number on a second pass.
        var prefix = Array(before.suffix(40))
        if let end = endOfLastMarker(prefix) { prefix.removeFirst(end) }
        if let digit = prefix.lastIndex(where: isDigit) { prefix.removeFirst(digit + 1) }
        return matches(identity, prefix)
    }

    private static func endOfLastMarker(_ text: CodePoints) -> Int? {
        guard text.count >= marker.count else { return nil }
        return stride(from: text.count, through: marker.count, by: -1).first {
            text[($0 - marker.count)..<$0].elementsEqual(marker)
        }
    }

    /// Cards are kept, but a card still separates the numbers on either side of it.
    private static func maskAroundCards(
        _ raw: CodePoints, _ digits: CodePoints, _ context: String, _ before: CodePoints, _ after: CodePoints
    ) -> CodePoints {
        var spans: [(start: Int, end: Int)] = []
        for span in cardSpans(raw, digits) {
            var start = span.start
            while let last = spans.last, start < last.end {
                start = min(start, last.start)
                spans.removeLast()
            }
            spans.append((start, span.end))
        }
        guard !spans.isEmpty else { return raw }

        func remainder(_ piece: CodePoints, first: Bool, last: Bool) -> CodePoints {
            // Only the outer edges of the run inherit a leading label or a trailing description.
            replacingRuns(piece) { start, end in
                let value = Array(piece[start..<end])
                let left = first && start == 0
                let right = last && end == piece.count
                let personal = isPersonal(
                    value, value.filter(isDigit), left ? context : "", left ? before : [], right ? after : []
                )
                return personal ? marker : value
            }
        }
        var output: CodePoints = []
        var position = 0
        for span in spans {
            output += remainder(Array(raw[position..<span.start]), first: position == 0, last: false)
            output += raw[span.start..<span.end]
            position = span.end
        }
        return output + remainder(Array(raw[position...]), first: false, last: true)
    }

    private static func cardSpans(_ raw: CodePoints, _ digits: CodePoints) -> [(start: Int, end: Int)] {
        var spans: [(start: Int, end: Int)] = []
        var starts: [(digit: Int, offset: Int)] = []
        var end = 0
        var index = 0
        while index < raw.count {
            guard isDigit(raw[index]) else { index += 1; continue }
            starts.append((end, index))
            if starts.count > 5 { starts.removeFirst() }
            let groupStart = index
            while index < raw.count, isDigit(raw[index]) { index += 1 }
            end += index - groupStart
            for (digit, offset) in starts {
                if end - digit < 13 { break }
                // The longest printed layout is 19 digits and 4 separators.
                guard end - digit <= 19, index - offset <= 23 else { continue }
                if matches(printedCard, Array(raw[offset..<index])), matches(card, Array(digits[digit..<end])),
                   luhn(digits[digit..<end]) {
                    spans.append((digit > 0 ? offset : 0, index))
                    break
                }
            }
        }
        return spans
    }

    /// Visit each run of digits (`\+?\d(?:[ -]*\d)*`). Scanned by hand: ICU's matcher
    /// exhausts its stack on a very long run.
    private static func replacingRuns(
        _ text: CodePoints, _ replace: (_ start: Int, _ end: Int) -> CodePoints
    ) -> CodePoints {
        var output: CodePoints = []
        output.reserveCapacity(text.count)
        var index = 0
        while index < text.count {
            let signed = text[index] == plus && index + 1 < text.count && isDigit(text[index + 1])
            guard signed || isDigit(text[index]) else {
                output.append(text[index])
                index += 1
                continue
            }
            var end = index + (signed ? 2 : 1)
            var next = end
            while next < text.count {
                if isDigit(text[next]) {
                    end = next + 1
                } else if text[next] != space, text[next] != dash {
                    break
                }
                next += 1
            }
            output += replace(index, end)
            index = end
        }
        return output
    }

    private static func luhn(_ digits: ArraySlice<UInt32>) -> Bool {
        var total = 0
        for (index, digit) in digits.reversed().enumerated() {
            let value = digitValue(digit) * (index % 2 == 1 ? 2 : 1)
            total += value > 9 ? value - 9 : value
        }
        return total % 10 == 0
    }

    // MARK: JSON, exactly as Python's json module reads and writes it

    private static func tokenEnd(_ text: CodePoints, _ start: Int) -> Int? {
        func skip(_ index: Int, while condition: (UInt32) -> Bool) -> Int {
            var index = index
            while index < text.count, condition(text[index]) { index += 1 }
            return index
        }
        let first = text[start]
        if isSpace(first) { return skip(start, while: isSpace) }
        if punctuation.contains(first) { return start + 1 }
        if first == quote {
            var index = start + 1
            while index < text.count {
                if text[index] == quote { return index + 1 }
                if text[index] == backslash {
                    guard index + 1 < text.count, text[index + 1] != newline else { return nil }
                    index += 1
                }
                index += 1
            }
            return nil
        }
        for word in jsonWords where text[start...].starts(with: word) { return start + word.count }
        let digits = first == dash ? start + 1 : start
        var end = skip(digits, while: isDigit)
        guard end > digits else { return nil }
        if end < text.count, text[end] == dot {
            let fraction = skip(end + 1, while: isDigit)
            if fraction > end + 1 { end = fraction }
        }
        if end < text.count, text[end] == 0x65 || text[end] == 0x45 {
            let sign = end + 1 < text.count && (text[end + 1] == plus || text[end + 1] == dash) ? 1 : 0
            let exponent = skip(end + 1 + sign, while: isDigit)
            if exponent > end + 1 + sign { end = exponent }
        }
        return end
    }

    private static func decodeJSONString(_ raw: CodePoints) -> CodePoints? {
        let end = raw.count - 1
        var output: CodePoints = []
        var index = 1
        func unit(at position: Int) -> UInt32? {
            guard position + 4 <= end else { return nil }
            var value: UInt32 = 0
            for point in raw[position..<(position + 4)] {
                switch point {
                case 0x30...0x39: value = value * 16 + point - 0x30
                case 0x41...0x46: value = value * 16 + point - 0x37
                case 0x61...0x66: value = value * 16 + point - 0x57
                default: return nil
                }
            }
            return value
        }
        while index < end {
            let point = raw[index]
            guard point >= 0x20 else { return nil }
            index += 1
            guard point == backslash else {
                output.append(point)
                continue
            }
            let escape = raw[index]
            index += 1
            if escape == 0x75 {
                guard var value = unit(at: index) else { return nil }
                index += 4
                if (0xD800...0xDBFF).contains(value), index + 6 <= end, raw[index] == backslash, raw[index + 1] == 0x75 {
                    guard let low = unit(at: index + 2) else { return nil }
                    if (0xDC00...0xDFFF).contains(low) {
                        value = 0x10000 + ((value - 0xD800) << 10) + (low - 0xDC00)
                        index += 6
                    }
                }
                output.append(value)
            } else if let plain = jsonEscapes[escape] {
                output.append(plain)
            } else {
                return nil
            }
        }
        return output
    }

    /// Letters that were literal stay literal, so search still finds the words beside a number.
    private static func encodeJSONString(_ value: CodePoints, like raw: CodePoints) -> CodePoints {
        let ascii = raw.allSatisfy { $0 < 0x80 }
        var output: CodePoints = [quote]
        func escape(_ unit: UInt32) {
            output += codePoints("\\u" + String(repeating: "0", count: 4 - String(unit, radix: 16).count)
                + String(unit, radix: 16))
        }
        for point in value {
            if let short = jsonShortEscapes[point] {
                output += [backslash, short]
            } else if point < 0x20 || (0xD800...0xDFFF).contains(point) || ascii && (0x7F...0xFFFF).contains(point) {
                escape(point)
            } else if ascii, point > 0xFFFF {
                escape(0xD800 + ((point - 0x10000) >> 10))
                escape(0xDC00 + ((point - 0x10000) & 0x3FF))
            } else {
                output.append(point)
            }
        }
        return output + [quote]
    }

    // MARK: Characters

    private typealias CodePoints = [UInt32]

    private static let marker = codePoints("[personal-number]")
    private static let jsonDepth = 6
    private static let quote: UInt32 = 0x22, backslash: UInt32 = 0x5C, newline: UInt32 = 0x0A
    private static let openBrace: UInt32 = 0x7B, closeBrace: UInt32 = 0x7D
    private static let openBracket: UInt32 = 0x5B, closeBracket: UInt32 = 0x5D
    private static let plus: UInt32 = 0x2B, dash: UInt32 = 0x2D, dot: UInt32 = 0x2E, space: UInt32 = 0x20
    private static let colon: UInt32 = 0x3A, hash: UInt32 = 0x23
    private static let punctuation = codePoints("[]{}:,")
    private static let sentenceEnds = codePoints(".!?。！？")
    private static let jsonWords = ["true", "false", "null"].map(codePoints)
    private static let jsonEscapes: [UInt32: UInt32] = [
        0x22: 0x22, 0x5C: 0x5C, 0x2F: 0x2F, 0x62: 0x08, 0x66: 0x0C, 0x6E: 0x0A, 0x72: 0x0D, 0x74: 0x09,
    ]
    private static let jsonShortEscapes: [UInt32: UInt32] = [
        0x22: 0x22, 0x5C: 0x5C, 0x08: 0x62, 0x0C: 0x66, 0x0A: 0x6E, 0x0D: 0x72, 0x09: 0x74,
    ]

    private static func codePoints(_ text: String) -> CodePoints {
        // Not unicodeScalars: bridging would replace a lone surrogate.
        var output: CodePoints = []
        let units = Array((text as NSString).utf16Units)
        var index = 0
        while index < units.count {
            let unit = UInt32(units[index])
            if (0xD800...0xDBFF).contains(unit), index + 1 < units.count,
               (0xDC00...0xDFFF).contains(UInt32(units[index + 1])) {
                output.append(0x10000 + ((unit - 0xD800) << 10) + (UInt32(units[index + 1]) - 0xDC00))
                index += 2
            } else {
                output.append(unit)
                index += 1
            }
        }
        return output
    }

    private static func nsString(_ text: some Sequence<UInt32>) -> NSString {
        var units: [UInt16] = []
        for point in text {
            if point > 0xFFFF {
                units.append(UInt16(0xD800 + ((point - 0x10000) >> 10)))
                units.append(UInt16(0xDC00 + ((point - 0x10000) & 0x3FF)))
            } else {
                units.append(UInt16(point))
            }
        }
        return NSString(characters: units, length: units.count)
    }

    private static func string(_ text: CodePoints) -> String {
        var output = String.UnicodeScalarView()
        for point in text { output.append(Unicode.Scalar(point) ?? "\u{FFFD}") }
        return String(output)
    }

    private static func strip(_ text: CodePoints) -> CodePoints {
        guard let start = text.firstIndex(where: { !isSpace($0) }),
              let end = text.lastIndex(where: { !isSpace($0) }) else { return [] }
        return Array(text[start...end])
    }

    private static func isDigit(_ point: UInt32) -> Bool {
        if point < 0x660 { return (0x30...0x39).contains(point) }
        return Unicode.Scalar(point)?.properties.generalCategory == .decimalNumber
    }

    private static func digitValue(_ point: UInt32) -> Int {
        point < 0x80 ? Int(point) - 0x30 : Int(Unicode.Scalar(point)?.properties.numericValue ?? 0)
    }

    private static func isWord(_ point: UInt32) -> Bool {
        if point < 0x80 {
            return (0x30...0x39).contains(point) || (0x41...0x5A).contains(point) || (0x61...0x7A).contains(point)
                || point == 0x5F
        }
        switch Unicode.Scalar(point)?.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
             .decimalNumber, .letterNumber, .otherNumber:
            return true
        default:
            return false
        }
    }

    private static func isSpace(_ point: UInt32) -> Bool {
        switch point {
        case 0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000:
            return true
        default:
            return false
        }
    }

    private static func isDirection(_ point: UInt32) -> Bool {
        switch point {
        case 0x61C, 0x200E, 0x200F, 0x202A...0x202E, 0x2066...0x2069: return true
        default: return false
        }
    }

    // MARK: Patterns

    private static func matches(_ pattern: NSRegularExpression, _ text: CodePoints) -> Bool {
        let source = nsString(text)
        return pattern.firstMatch(in: source as String, range: NSRange(location: 0, length: source.length)) != nil
    }

    /// `<words>` becomes the same word matched case-insensitively the way Python does, `\b`
    /// and `\s` take Python's meaning.
    private static func compile(_ pattern: String) -> NSRegularExpression {
        var output = ""
        var rest = Substring(pattern)
        while let open = rest.firstIndex(of: "<"), let close = rest[open...].firstIndex(of: ">") {
            output += rest[..<open] + SecretScrubber.pythonCaseless(String(rest[rest.index(after: open)..<close]))
            rest = rest[rest.index(after: close)...]
        }
        output = (output + rest)
            .replacingOccurrences(of: #"\b"#, with: SecretScrubber.pythonWordBoundary)
            .replacingOccurrences(of: #"\s"#, with: SecretScrubber.pythonWhitespace)
            .replacingOccurrences(of: "BARE", with: "?<bare>")
        // A constant pattern: a compile failure is a programming error the golden test catches.
        return try! NSRegularExpression(pattern: output)
    }

    private static let identity = compile(
        #"ת[."״׳'\\ ]{0,8}ז\b|תעודת\s+זהות|מספר\s+זהות"#
            + #"|\b(?:זהות|<israeli>[ _-]+<id>|<id>[ _-]*(?:<number>|<no>)|<identity>[ _-]+<number>"#
            + #"|<teudat>[ _-]+<zehut>|<passport>)\b"#
    )
    private static let capitalID = compile(#"\bID\b"#)
    private static let account = compile(
        #"חשבון(?:\s+בנק)?\b|\b(?:<bank>[ _-]+<account>(?:[ _-]*(?:<number>|<no>))?|<account>[ _-]*(?:<number>|<no>)"#
            + #"|<branch>[ &]+(?:<and> +)?<account>|(BARE<account>|<acct>))\b"#
    )
    private static let bank = compile(#"\b(?:<bank>|<branch>)\b|בנק|סניף"#)
    private static let login = compile(#"\b<login>\s+\z"#)
    private static let gap = compile(
        #"\A(?:\s|[#:.="'\\/-])*(?:\b<is>\b(?:\s|[#:.="'\\/-])*)?\z"#
    )
    private static let fullAccount = compile(#"\A(?:\p{Nd}{11}|\p{Nd}{2}[ -]\p{Nd}{3}[ -]\p{Nd}{4,9})\z"#)
    private static let card = compile(
        #"\A(?:4\p{Nd}{12}(?:\p{Nd}{3}(?:\p{Nd}{3})?)?"#
            + #"|5[1-5]\p{Nd}{14}|(?:222[1-9]|22[3-9]\p{Nd}|2[3-6]\p{Nd}\p{Nd}|27[01]\p{Nd}|2720)\p{Nd}{12}"#
            + #"|3[47]\p{Nd}{13}|(?:30[0-5]\p{Nd}|3[689]\p{Nd}\p{Nd})\p{Nd}{10}"#
            + #"|(?:6011|65\p{Nd}\p{Nd}|64[4-9]\p{Nd}|62\p{Nd}\p{Nd}|35(?:2[89]|[3-8]\p{Nd}))\p{Nd}{12,15})\z"#
    )
    private static let printedCard = compile(
        #"\A(?:\p{Nd}{13,19}|\p{Nd}{4}([ -])\p{Nd}{4}\1\p{Nd}{4}\1\p{Nd}{4}(?:\1\p{Nd}{3})?"#
            + #"|\p{Nd}{4}([ -])\p{Nd}{6}\2\p{Nd}{4,5}|4\p{Nd}{3}([ -])\p{Nd}{3}\3\p{Nd}{3}\3\p{Nd}{3}"#
            + #"|62\p{Nd}{4}[ -]\p{Nd}{13})\z"#
    )
    private static let labelHint = compile(
        #"ID|\\u|[\x{61C}\x{200E}\x{200F}\x{202A}-\x{202E}\x{2066}-\x{2069}ßẞ]|זהות|חשבון|ת[."״׳'\\ ]{0,64}ז"#
            + #"|<israeli>|<id>[ _-]*<n>|<identity>|<zehut>|<passport>|<account>|<acct>|<branch>|<tz>"#
    )
}

private extension NSString {
    var utf16Units: [unichar] {
        var units = [unichar](repeating: 0, count: length)
        getCharacters(&units, range: NSRange(location: 0, length: length))
        return units
    }
}
