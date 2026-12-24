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

    /// Metadata fields that point somewhere: ids, paths, links and hashes. They stay as they
    /// are, at any depth, so a memory still leads back to where it came from: one value or a list
    /// of them. An object under such a field is masked field by field. The same list as
    /// `number_mask.POINTER_FIELDS`; `pointer_fields.json` holds both to it.
    static let pointerFields: Set<String> = Set("""
        agent_id branch brainbar_queue_id call_id chunk_id claude_conversation_id codex_native_session_id
        commit_hash commit_sha commit_shas config_file content_hash conversation_id cwd entity_id
        fallback_source_path file_path files_changed id id_digest linkedin_url message_id origin_repo_path
        parents project repo repo_dir session_id sha256 skill_path source_chunk_id source_content_sha256
        source_file source_path source_uri stanza_id superseded_by supersedes t3_provider_session_id
        t3_thread_id thread_id url
        """.split(whereSeparator: \.isWhitespace).map(String.init))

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
            if underTest { throw CocoaError(.fileReadNoSuchFile) }
            return try Data(contentsOf: url)
        }
    }()

    static var isEnabled: Bool {
#if DEBUG
        if let enabledForTesting { return enabledForTesting }
#endif
        return configured
    }

    /// launchd starts BrainBar without `brainlayer-env-run.sh`, so read the file it would read.
    /// The file wins where it names the setting, because that script exports it over what a job
    /// inherited.
    static func isEnabled(environment: [String: String], home: URL, readFile: (URL) throws -> Data) -> Bool {
        let named = environment["BRAINLAYER_ENV_FILE"].flatMap { $0.isEmpty ? nil : $0 }
        let path = BrainLayerJobEnvironment.expandTilde(named ?? "~/.config/brainlayer/brainlayer.env", home: home)
        var value = environment[setting]
        do {
            value = envFileSetting(try readFile(URL(fileURLWithPath: path))) ?? value
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            // No file is the ordinary default.
        } catch {
            NSLog("[BrainBar] Could not read the env file for %@: code %ld", setting, (error as NSError).code)
        }
        let mode = (value ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !["", "0", "false", "no", "off", labelled].contains(mode) {
            // A stored number cannot be unmasked, so a typo must not switch this on.
            NSLog("[BrainBar] %@ has an unknown value; only '%@' turns the mask on", setting, labelled)
        }
        return mode == labelled
    }

    /// The setting's value in the env file, read as `brainlayer-env-run.sh` reads it, or nil when
    /// the file does not name it.
    private static func envFileSetting(_ file: Data) -> String? {
        let blank = CharacterSet(charactersIn: " \t\r\u{0B}\u{0C}")
        var found: String?
        for raw in file.split(separator: 0x0A) {
            var line = String(decoding: raw, as: UTF8.self).trimmingCharacters(in: blank)
            if line.hasPrefix("export ") { line.removeFirst("export ".count) }
            guard let equals = line.firstIndex(of: "=") else { continue }
            var key = String(line[..<equals])
            while let last = key.unicodeScalars.last, blank.contains(last) { key.unicodeScalars.removeLast() }
            var value = line[line.index(after: equals)...].trimmingCharacters(in: blank)
            // The script never runs a command substitution. It keeps the value it already had.
            guard key == setting, !value.contains("$("), !value.contains("`") else { continue }
            if value.count >= 2, let mark = value.first, mark == value.last, mark == "\"" || mark == "'" {
                value = String(value.dropFirst().dropLast())
            }
            found = value
        }
        return found
    }

    // MARK: Masking

    /// The one mask every BrainBar writer uses on text bound for the store.
    static func forStorage(_ text: String) -> String {
        isEnabled ? mask(text) : text
    }

    /// Mask a tag list as one list: a label in one tag covers the first line of the tag after it.
    /// The number of tags and their order stay.
    static func forStorage(tags: [String]) -> [String] {
        guard isEnabled, mayHoldLabelledNumber(tags.joined(separator: "\n")) else { return tags }
        var label = ""
        var last: [UInt32] = []
        return tags.map { tag in
            let value = codePoints(tag)
            let masked = Stream.mask(tag: value, label: label, labelText: last)
            label = fieldLabel(value)
            if label == "capital-id" { label = "id" }
            last = value
            return masked == value ? tag : string(masked)
        }
    }

    /// Mask the free text of a metadata document and leave its `pointerFields` alone.
    static func forStorage(metadata: [String: Any]) -> [String: Any] {
        guard isEnabled, JSONSerialization.isValidJSONObject(metadata),
              let data = try? JSONSerialization.data(withJSONObject: metadata) else { return metadata }
        let json = String(decoding: data, as: UTF8.self)
        let masked = maskMetadata(json)
        guard masked != json else { return metadata }
        // An empty document rather than the raw one, if masked JSON ever stopped being JSON.
        return (try? JSONSerialization.jsonObject(with: Data(masked.utf8))) as? [String: Any] ?? [:]
    }

    /// Mask a metadata document, whatever the setting says.
    static func maskMetadata(_ json: String) -> String {
        guard mayHoldLabelledNumber(json) else { return json }
        var stream = Stream(keptFields: pointerFields)
        return stream.mask(json)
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
    /// a JSON document may span lines. JSON keys are left alone, because two keys masked to the
    /// same text would lose a value. A field in `keptFields`, at any depth, keeps its value, or the
    /// plain values of its list.
    struct Stream {
        private let keptFields: Set<String>
        private var label = ""
        /// The tag that gave `label`, when that was a tag.
        private var labelText: [UInt32] = []
        /// Each open bracket, and whether it is the list of a kept field.
        private var open: [(bracket: UInt32, kept: Bool)] = []
        private var key = ""
        private var recent: [String] = []

        init(keptFields: Set<String> = []) {
            self.keptFields = keptFields
        }

        mutating func mask(_ text: String) -> String {
            string(maskLines(text.unicodeScalars.lazy.map(\.value)))
        }

        /// Mask one tag like a text of its own. Only its first line takes the label of the tag before.
        static func mask(tag: [UInt32], label: String, labelText: [UInt32]) -> [UInt32] {
            if label == "id", isDateTag(tag) { return tag }
            var lines = Stream()
            lines.label = label
            lines.labelText = label.isEmpty ? [] : labelText
            let masked = lines.maskLines(tag)
            guard tag.contains(newline) else { return masked }
            // A label and its number can also stand on two lines with words between.
            var whole = Stream()
            return whole.maskLine(masked, depth: 1)
        }

        private mutating func maskLines(_ text: some Sequence<UInt32>) -> CodePoints {
            var output: CodePoints = []
            var line: CodePoints = []
            // Line by line on \n only: JSON lines inside prose stay valid JSON.
            for point in text {
                line.append(point)
                if point == newline {
                    output += maskLine(line, depth: 0)
                    line.removeAll(keepingCapacity: true)
                }
            }
            return line.isEmpty ? output : output + maskLine(line, depth: 0)
        }

        private mutating func maskLine(_ text: CodePoints, depth: Int) -> CodePoints {
            let stripped = strip(text)
            guard let first = stripped.first else { return text }
            if !open.isEmpty || first == openBrace || first == openBracket || (depth < jsonDepth && first == quote) {
                if let masked = jsonLine(text, depth: depth) { return masked }
                // Log prefixes and backslash-escaped fragments are ordinary text.
                open = []
                key = ""
                recent = []
            }
            let carried = (label: label, text: labelText)
            label = endLabel(text)
            labelText = []
            let result = maskText(text, label: carried.label, labelText: carried.text)
            // The sign of a number alone on its line goes with the number.
            if first == dash, stripped.count > 1, stripped.dropFirst().allSatisfy(isDigit),
               strip(result) == [dash] + marker, let sign = result.firstIndex(of: dash) {
                return Array(result[..<sign] + result[(sign + 1)...])
            }
            return result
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
                    open.append((raw[0], raw[0] == openBracket && isKeptField))
                } else if raw[0] == closeBrace || raw[0] == closeBracket {
                    _ = open.popLast()
                }
                if raw[0] == quote, isKey(text, end: end) {
                    guard let name = decodeJSONString(raw) else { return nil }
                    key = string(name)
                    recent = recent.suffix(5) + [fieldLabel(name)]
                    output += raw
                    continue
                }
                guard let (category, masked) = jsonToken(raw, depth: depth) else { return nil }
                recent = recent.suffix(5) + [category]
                output += masked
            }
            label = ""
            labelText = []
            if open.isEmpty {
                key = ""
                recent = []
            }
            return output
        }

        /// The colon can be on the next line, so the place in the object counts as well.
        private func isKey(_ text: CodePoints, end: Int) -> Bool {
            if open.last?.bracket == openBrace, let last = recent.last, last == "{" || last == "," { return true }
            return text[end...].first { !isSpace($0) } == colon
        }

        private var isKeptField: Bool {
            open.last?.bracket != openBracket && keptFields.contains(key)
        }

        private var isKept: Bool {
            open.last?.kept == true || isKeptField
        }

        private func jsonToken(_ raw: CodePoints, depth: Int) -> (String, CodePoints)? {
            if raw.count == 1, punctuation.contains(raw[0]) { return (string(raw), raw) }
            var context = jsonLabel(recent)
            if raw[0] == quote {
                guard let value = decodeJSONString(raw) else { return nil }
                if isKept { return (fieldLabel(value), raw) }
                var contextText: CodePoints = []
                if !labelText.isEmpty, open.isEmpty, recent.isEmpty, !isDateTag(value) {
                    // A quoted value at the start of a tag takes the label like the bare one.
                    (context, contextText) = (label, labelText)
                }
                let masked: CodePoints
                if depth == jsonDepth {
                    masked = maskText(value, label: context, labelText: contextText)
                } else {
                    var nested = Stream(keptFields: keptFields)
                    nested.label = context
                    nested.labelText = contextText
                    masked = nested.maskLine(value, depth: depth + 1)
                }
                return (fieldLabel(value), masked == value ? raw : encodeJSONString(masked, like: raw))
            }
            if isKept { return ("", raw) }
            let number = raw[0] == dash ? Array(raw.dropFirst()) : raw
            if number.allSatisfy(isDigit), maskText(number, label: context) == marker {
                return ("", [quote] + marker + [quote])
            }
            return ("", raw)
        }
    }

    // MARK: Labels

    /// Whether a bank word stands shortly before the `site` offset, in the same sentence.
    private static func hasBankWord(in text: CodePoints, before site: Int, cut: Bool) -> Bool {
        var start = 0
        for index in 0..<site where endsSentence(text, at: index) {
            let lead = Array(text[..<index])
            // A word that is cut short before the dot may be an abbreviation.
            if text[index] == dot, matches(abbreviation, lead)
                || cut && lead.allSatisfy({ isWord($0) || $0 == quote || $0 == gershayim }) { continue }
            start = index + 1
        }
        let sentence = nsString(text[start..<site].filter { !isMark($0) })
        let words = word.matches(in: sentence as String, range: NSRange(location: 0, length: sentence.length))
        // When the start of the sentence is missing, a bank word may have been there. After a space the
        // first word in view is whole. Otherwise it can be the end of the bank word itself.
        if cut, start == 0, words.count <= wordsBetween + (isSpace(text[0]) ? 0 : 1) { return true }
        return words.suffix(wordsBetween + 1).contains { matches(bankWord, sentence.substring(with: $0.range)) }
    }

    /// A dot after a digit or inside a word does not end a sentence.
    private static func endsSentence(_ text: CodePoints, at index: Int) -> Bool {
        guard sentenceEnds.contains(text[index]) else { return false }
        guard text[index] == dot else { return true }
        return !(index > 0 && isDigit(text[index - 1])) && !(index + 1 < text.count && isWord(text[index + 1]))
    }

    private static func endLabel(_ text: CodePoints) -> String {
        let cut = text.count >= 64
        let text = text.suffix(64).filter { !isDirection($0) }
        let source = nsString(text)
        let whole = NSRange(location: 0, length: source.length)
        for match in account.matches(in: source as String, range: whole)
        where isGap(source.substring(from: match.range.upperBound)) {
            let before = source.substring(to: match.range.location)
            let label = NSRange(location: 0, length: match.range.location)
            if let site = publicSite.firstMatch(in: before, range: label) {
                let offset = codePoints(source.substring(to: site.range.location)).count
                guard hasBankWord(in: text, before: offset, cut: cut) else { continue }
                return "bank"
            }
            if match.range(withName: "bare").location == NSNotFound
                || matches(bank, text) || matches(bank, text.filter({ !isMark($0) })) {
                return "bank"
            }
            if !matches(login, before) { return "account" }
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
        matches(gap, text)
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

    /// Mask one line. `labelText` is the tag that gave `label`, for a number after a short lead-in.
    private static func maskText(_ text: CodePoints, label: String, labelText: CodePoints = []) -> CodePoints {
        let labelStart = label.isEmpty ? -1 : text.firstIndex { !isSpace($0) && !isDirection($0) } ?? text.count
        return replacingRuns(text) { start, end in
            let raw = Array(text[start..<end])
            let before = Array(text[max(0, start - 64)..<start])
            let after = Array(text[end..<min(text.count, end + 40)])
            guard !touchesWord(before: before, after: after) else { return raw }
            let digits = raw.filter(isDigit)
            guard digits.count >= 4 else { return raw }
            let context = start == labelStart ? label : endLabel(before)
            let masked = maskRun(raw, digits, context, before, after)
            guard masked == raw, !labelText.isEmpty, start < 64, matches(leadIn, before) else { return masked }
            // "#" or "no." can stand before the number. Read both tags as one text.
            let joined = endLabel(Array((labelText + [space] + before).suffix(64)))
            let carried = joined.isEmpty ? label : joined
            return carried == "id" && isDateTag(raw) ? raw : maskRun(raw, digits, carried, before, after)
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
        if context == "bank" || context == "account", isCalendar(raw, after) { return false }
        if context == "bank" { return digits.count != 4 || !(1900...2099).contains(number(digits)) }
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

    /// Mask one whole run of digits and separators, or the parts of it that are personal.
    private static func maskRun(
        _ raw: CodePoints, _ digits: CodePoints, _ context: String, _ before: CodePoints, _ after: CodePoints
    ) -> CodePoints {
        if digits.count >= 13 {
            // A kept card wins over the label before it.
            if matches(card, digits), luhn(digits[...]) { return raw }
            let spans = cards(raw, digits)
            if !spans.isEmpty { return maskAroundCards(raw, spans, context, before, after) }
        }
        return isPersonal(raw, digits, context, before, after) ? marker : raw
    }

    private static func cards(_ raw: CodePoints, _ digits: CodePoints) -> [(start: Int, end: Int)] {
        var spans: [(start: Int, end: Int)] = []
        for span in cardSpans(raw, digits) {
            var start = span.start
            while let last = spans.last, start < last.end {
                start = min(start, last.start)
                spans.removeLast()
            }
            spans.append((start, span.end))
        }
        return spans
    }

    /// Cards are kept, but a card still separates the numbers on either side of it.
    private static func maskAroundCards(
        _ raw: CodePoints, _ spans: [(start: Int, end: Int)], _ context: String, _ before: CodePoints,
        _ after: CodePoints
    ) -> CodePoints {
        func remainder(_ piece: CodePoints, first: Bool, last: Bool) -> CodePoints {
            // Only the outer edges of the run inherit a leading label or a trailing description.
            replacingRuns(piece) { start, end in
                let value = Array(piece[start..<end])
                let left = first && start == 0
                let right = last && end == piece.count
                return maskRun(
                    value, value.filter(isDigit), left ? context : "", left ? before : [], right ? after : []
                )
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

    private static func number(_ digits: some Sequence<UInt32>) -> Int {
        digits.reduce(0) { total, digit in total * 10 + digitValue(digit) }
    }

    /// A real date, with or without a time, or two of them: never an account number.
    private static func isCalendar(_ run: CodePoints, _ after: CodePoints) -> Bool {
        guard run.count <= 48 else { return false }
        var raw = run
        let separator = raw[raw.count - 2]
        if separator == space || separator == dash, matches(minutes, after) {
            // The run stops at a colon, so its last digit is the hour of a time such as 9:30.
            raw.removeLast()
            while raw.last == space || raw.last == dash { raw.removeLast() }
        }
        let source = nsString(raw)
        let whole = NSRange(location: 0, length: source.length)
        guard let match = calendar.firstMatch(in: source as String, range: whole) else { return false }
        return [1, 4].allSatisfy { group in
            let range = match.range(at: group)
            guard range.location != NSNotFound else { return true }
            let day = codePoints(source.substring(with: range))
            guard day[2] == space || day[2] == dash else { return isYearFirstDay(day) }
            let digits = day.filter(isDigit)
            let first = number(digits[..<2]), second = number(digits[2..<4]), year = number(digits[4...])
            return isDay(year, second, first) || isDay(year, first, second)
        }
    }

    private static func isYearFirstDay(_ raw: CodePoints) -> Bool {
        let digits = raw.filter(isDigit)
        return matches(yearFirst, raw) && isDay(number(digits[..<4]), number(digits[4..<6]), number(digits[6...]))
    }

    /// Only a year-first date, with separators. Eight digits together can be an old ID.
    private static func isDateTag(_ tag: CodePoints) -> Bool {
        let tag = strip(tag.filter { !isDirection($0) })
        return tag.count > 4 && (tag[4] == dash || tag[4] == space) && isYearFirstDay(tag)
    }

    private static func isDay(_ year: Int, _ month: Int, _ day: Int) -> Bool {
        guard year >= 1, (1...12).contains(month), day >= 1 else { return false }
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
        return day <= [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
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
    private static let colon: UInt32 = 0x3A, hash: UInt32 = 0x23, gershayim: UInt32 = 0x5F4
    private static let punctuation = codePoints("[]{}:,")
    private static let sentenceEnds = codePoints(".!?。！？")
    /// Python's json module reads and writes the last three too.
    private static let jsonWords = ["true", "false", "null", "NaN", "Infinity", "-Infinity"].map(codePoints)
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

    /// Accents and Hebrew vowel points. They are not word characters, so they would split a word.
    private static func isMark(_ point: UInt32) -> Bool {
        switch point {
        case 0x300...0x36F, 0x591...0x5BD, 0x5BF, 0x5C1, 0x5C2, 0x5C4, 0x5C5, 0x5C7: return true
        default: return false
        }
    }

    // MARK: Patterns

    private static func matches(_ pattern: NSRegularExpression, _ text: CodePoints) -> Bool {
        matches(pattern, nsString(text) as String)
    }

    private static func matches(_ pattern: NSRegularExpression, _ text: String) -> Bool {
        pattern.firstMatch(in: text, range: NSRange(location: 0, length: (text as NSString).length)) != nil
    }

    /// `<words>` becomes the same word matched case-insensitively the way Python does, `\b`
    /// and `\s` take Python's meaning. BARE stands for syntax that itself holds a `<`.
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
    /// An account named as one of these is a public profile, unless a bank word comes shortly before it.
    private static let publicSite = compile(
        #"\b(?:<github>|<gitlab>|<bitbucket>|<codeberg>|<x>|<twitter>|<mastodon>|<bluesky>"#
            + #"|<reddit>|<discord>|<telegram>|<facebook>|<instagram>|<linkedin>|<tiktok>|<youtube>|<steam>|<npm>"#
            + #"|<pypi>|<stack> ?<overflow>)(?:\.<com>)?(?:['’]<s>)?(?:\s|-)+(?:<user>(?:\s|-)+)?\z"#
    )
    /// How many words of the same sentence can stand between the bank word and the site.
    private static let wordsBetween = 3
    /// A dot after an initial or one of these short words does not end a sentence.
    private static let abbreviation = compile(
        #"(?:\b(?:<ltd>|<no>|<inc>|<co>|<corp>|<st>)|בע["״]מ|\.[\p{L}\p{N}_])\z"#
    )
    private static let word = compile(#"[\p{L}\p{N}_]+(?:["'’״׳־.-][\p{L}\p{N}_]+)*"#)
    /// Hebrew prefixes join the bank word. In English it has to start the word.
    private static let bankWord = compile(#"(?:\b(?:<bank>|<branch>)|בנק|סניף)(?:['’]?<s>)?(?![\p{L}\p{N}_])"#)
    private static let yearFirst = compile(#"\A(?:19|20)\p{Nd}{2}([ -]?)\p{Nd}{2}\1\p{Nd}{2}\z"#)
    /// A day (year first, or year last with separators), an optional time, and an optional second day.
    private static let calendar: NSRegularExpression = {
        func day(_ group: Int) -> String {
            #"(?:19|20)\p{Nd}{2}([ -]?)\p{Nd}{2}\\#(group)\p{Nd}{2}"#
                + #"|\p{Nd}{2}([ -])\p{Nd}{2}\\#(group + 1)(?:19|20)\p{Nd}{2}"#
        }
        let time = #"(?:[ -]*(?:[01]\p{Nd}|2[0-3])(?:[ -]?[0-5]\p{Nd}){0,2})?"#
        return compile(#"\A(\#(day(2)))\#(time)(?:[ -]+(\#(day(5)))\#(time))?\z"#)
    }()
    private static let minutes = compile(#"\A:[0-5]\p{Nd}(?!\p{Nd})"#)
    private static let bank = compile(#"\b(?:<bank>|<branch>)\b|בנק|סניף"#)
    private static let login = compile(#"\b<login>\s+\z"#)
    private static let gap = compile(
        #"\A(?:\s|[#:.="'\\/-])*(?:\b<is>\b(?:\s|[#:.="'\\/-])*)?\z"#
    )
    /// What can stand in a tag before the number that the tag before it labels.
    private static let leadIn = compile(
        #"\A(?:[^\p{L}\p{N}_]*\b(?:<no>|<num>|<number>|<is>|מס|מספר)\b)*[^\p{L}\p{N}_]*\z"#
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
