import Foundation

enum TextFormatter {
    static let compactSearchLegend = "ID|score|project|date|source; S=summary P=preview"
    /// Used only when at least one row's project column was blanked because it equals the
    /// caller's project filter (#1069). The note sits on the column it explains, so the
    /// served row shape (`- ID: id|score|project|date|source`) is unchanged.
    static let scopedCompactSearchLegend = "ID|score|project(blank=your filter)|date|source; S=summary P=preview"
    static let compactSearchLegends: Set<String> = [compactSearchLegend, scopedCompactSearchLegend]
    private enum Alignment {
        case left
        case right
        case center
    }

    static func formatSearchResults(query: String, results: [SearchResult], total: Int, detail: String = "compact", scopedProject: String? = nil) -> String {
        let truncatedQuery = truncate(query, maxLen: 50)

        if total == 0 {
            return [
                "## Search results for \"\(truncatedQuery)\" - 0 of 0 shown",
                "",
                "No results found.",
            ].joined(separator: "\n")
        }

        let compact = detail != "full"
        func impliedByScope(_ result: SearchResult) -> Bool {
            compact && scopedProject == result.project && !result.project.isEmpty
        }
        let legend = results.contains(where: impliedByScope) ? scopedCompactSearchLegend : compactSearchLegend
        var lines = compact
            ? ["## \"\(truncatedQuery)\" \(results.count)/\(total)", legend]
            : ["## Search results for \"\(truncatedQuery)\" - \(results.count) of \(total) shown"]
        for result in results {
            let source = sourceBasename(result.sourceFile.isEmpty ? result.project : result.sourceFile)
            let date = formattedDate(result.date)
            // A substring of an opaque ID is not evidence of matching provenance.
            let separateSource = !source.isEmpty && result.chunkID != source && result.chunkID != result.sourceFile
            let project = impliedByScope(result) ? "" : (result.project.isEmpty ? "unknown" : result.project)
            if compact {
                // Label the columns once; keep canonical IDs, score precision and dates intact.
                // An empty project column is implied by the caller's project filter.
                let fields = [scoreString(result.score), project, date.isEmpty ? "unknown" : date, separateSource ? source : ""]
                lines.append("- ID: \(result.chunkID)|" + fields.map(compactField).joined(separator: "|"))
            } else {
                lines.append("- ID: \(result.chunkID) | score: \(scoreString(result.score)) | project: \(project) | date: \(date.isEmpty ? "unknown" : date)")
                if separateSource { lines.append("  Source: \(source)") }
            }
            // Only an opted-in search returns thinking; never let it read as something said.
            if result.isThinking {
                lines.append("\(compact ? "K:" : "  Kind:") \(SearchResult.thinkingLabel)")
            }
            let preview = truncate(result.snippet.isEmpty ? result.displayText : result.snippet, maxLen: 200)
            let summary = truncate(result.summary, maxLen: 100)
            let summaryAlreadyVisible = compact && preview.contains(truncate(result.summary, maxLen: Int.max))
            if !summary.isEmpty && summary != truncate(preview, maxLen: 100) && !summaryAlreadyVisible {
                lines.append("\(compact ? "S:" : "  Summary:") \(summary)")
            }
            lines.append("\(compact ? "P:" : "  Preview:") \(preview)")
        }
        return lines.joined(separator: "\n")
    }

    static func formatKGFacts(entity: String, facts: [BrainDatabase.KGFact], now: Date = Date()) -> String {
        guard !facts.isEmpty else { return "" }
        var lines: [String] = []
        lines.append("## Entity: \(entity)")
        lines.append("")
        lines.append("### KG Facts")
        for fact in facts.prefix(20) {
            var line = relationFact(name: entity, type: fact.relationType, target: fact.relatedEntity,
                                    direction: fact.direction)
            line += relationTemporalSuffix(validUntil: fact.validUntil, expiredAt: fact.expiredAt, now: now)
            lines.append(line)
        }

        return lines.joined(separator: "\n")
    }

    static func formatEntityCard(_ entity: EntityCard, now: Date = Date()) -> String {
        var lines = ["## Entity: \(entity.name)"]

        if !entity.description.isEmpty {
            lines.append("")
            lines.append(truncate(entity.description, maxLen: 200))
        }

        appendEntitySections(entity, to: &lines, now: now)
        return lines.joined(separator: "\n")
    }

    static func formatEntitySimple(_ entity: EntityCard, archived: Bool = false, now: Date = Date()) -> String {
        let suffix = archived ? " (archived)" : ""
        var lines = ["## Entity: \(entity.name)\(suffix)"]

        if !entity.description.isEmpty {
            lines.append("")
            lines.append(truncate(entity.description, maxLen: 200))
        }

        appendEntitySections(entity, to: &lines, now: now)
        return lines.joined(separator: "\n")
    }

    static func formatRecalledContext(query: String, results: [SearchResult]) -> String {
        let truncatedQuery = truncate(query, maxLen: 80)
        if results.isEmpty {
            return "## Recalled context for \"\(truncatedQuery)\"\n\nNo context available."
        }

        var lines = ["## Recalled context for \"\(truncatedQuery)\""]
        for (index, result) in results.enumerated() {
            let source = sourceBasename(result.sourceFile.isEmpty ? result.project : result.sourceFile)
            lines.append("")
            lines.append("### Chunk \(index + 1) - \(source.isEmpty ? "unknown" : source)")
            lines.append("- ID: \(result.chunkID)")
            if result.isThinking {
                lines.append("- Kind: \(SearchResult.thinkingLabel)")
            }
            let content = result.snippet.isEmpty ? result.displayText : result.snippet
            let fullText = content.trimmingCharacters(in: .whitespacesAndNewlines)
            if fullText.count <= 1500 {
                lines.append(fullText)
            } else {
                lines.append(String(fullText.prefix(1500)) + "...")
            }
        }
        return lines.joined(separator: "\n")
    }

    static func formatDigestResult(_ result: DigestResult) -> String {
        if let attempted = result.attempted,
           let enriched = result.enriched,
           let skipped = result.skipped,
           let failed = result.failed {
            return [
                "┌─ brain_digest (enrich)",
                "│ Attempted: \(attempted)  Enriched: \(enriched)  Skipped: \(skipped)  Failed: \(failed)",
                "└─"
            ].joined(separator: "\n")
        }

        var lines = [
            "┌─ brain_digest (\(result.mode))",
            "│ Chunks: \(result.chunks)  Entities: \(result.entities)  Relations: \(result.relations)"
        ]

        if result.candidates > 0 {
            lines.append("│ Candidates pending review: \(result.candidates)")
        }

        if !result.actionItems.isEmpty {
            lines.append("├─ Action items (\(result.actionItems.count))")
            for item in result.actionItems.prefix(5) {
                lines.append("│   • \(truncate(item, maxLen: 60))")
            }
        }

        lines.append("└─")
        return lines.joined(separator: "\n")
    }

    static func formatStats(_ stats: StatsResult) -> String {
        let shown = stats.projects.prefix(12)
        let count = stats.totalProjects > shown.count ? " (\(shown.count) of \(stats.totalProjects))" : ""
        return [
            "┌─ BrainLayer Stats",
            "│ Chunks: \(formatNumber(stats.totalChunks))",
            "│ Projects: \(shown.joined(separator: ", "))\(count)",
            "│ Types: \(stats.contentTypes.joined(separator: ", "))",
            "└─"
        ].joined(separator: "\n")
    }

    static func formatKGSearch(_ result: KGSearchResult) -> String {
        var lines = ["## Search results for \"\(truncate(result.query, maxLen: 50))\" - \(result.results.count) of \(result.results.count) shown"]

        if !result.facts.isEmpty {
            lines.append("")
            lines.append("### KG Facts for \(result.entityName)")
            for fact in result.facts.prefix(5) {
                lines.append("- \(fact.source) \(fact.relation) \(fact.target)")
            }
        }

        for (index, memory) in result.results.enumerated() {
            let title = truncate(memory.snippet.isEmpty ? "Untitled result" : memory.snippet, maxLen: 100)
            let preview = truncate(memory.snippet, maxLen: 200)
            lines.append("")
            lines.append("### \(index + 1). \(title)")
            lines.append("- Source: unknown")
            lines.append("- Date: unknown")
            lines.append("- Preview: \(preview)")
        }

        return lines.joined(separator: "\n")
    }

    private static func truncate(_ text: String, maxLen: Int = 80) -> String {
        let clean = text.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        guard clean.count > maxLen else { return clean }
        return String(clean.prefix(maxLen - 1)) + "…"
    }

    private static func compactField(_ text: String) -> String {
        text.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "|", with: "\\|")
            .replacingOccurrences(of: "\n", with: "\\n")
            .replacingOccurrences(of: "\r", with: "\\r")
    }

    private static func pad(_ text: String, width: Int, align: Alignment = .left) -> String {
        let truncated = text.count > width ? String(text.prefix(width - 1)) + "…" : text
        switch align {
        case .left:
            return truncated.padding(toLength: width, withPad: " ", startingAt: 0)
        case .right:
            return String(repeating: " ", count: max(0, width - truncated.count)) + truncated
        case .center:
            let totalPadding = max(0, width - truncated.count)
            let leftPadding = totalPadding / 2
            let rightPadding = totalPadding - leftPadding
            return String(repeating: " ", count: leftPadding) + truncated + String(repeating: " ", count: rightPadding)
        }
    }

    private static func scoreString(_ score: Double) -> String {
        String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), score)
    }

    private static func sourceBasename(_ source: String) -> String {
        let trimmed = source.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "\\", with: "/")
        guard !trimmed.isEmpty else { return "" }
        return URL(fileURLWithPath: trimmed).lastPathComponent
    }

    private static func formattedDate(_ raw: String) -> String {
        String(raw.prefix(10))
    }

    private static func formattedDate(_ date: Date?) -> String? {
        guard let date else { return nil }
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.string(from: date)
    }

    static func relationFact(name: String, type: String, target: String, direction: String?) -> String {
        direction == "incoming" ? "- \(target) \(type) \(name)" : "- \(type): \(target)"
    }

    private static func relationLine(_ relation: EntityCard.Relation, name: String, now: Date) -> String {
        var line = relationFact(name: name, type: relation.relationType, target: relation.targetName,
                                direction: relation.direction)
        line += relationTemporalSuffix(validUntil: relation.validUntil, expiredAt: relation.expiredAt, now: now)
        return line
    }

    private static func relationTemporalSuffix(
        validUntil: Date?,
        expiredAt: Date?,
        now: Date = Date()
    ) -> String {
        if let expired = formattedDate(expiredAt) {
            return " (expired \(expired))"
        }
        if let validUntil, let date = formattedDate(validUntil) {
            return validUntil < now ? " (expired \(date))" : " (until \(date))"
        }
        return ""
    }

    private static func appendEntitySections(_ entity: EntityCard, to lines: inout [String], now: Date) {
        appendKeyValueSection("Profile", values: entity.profile, to: &lines)
        appendKeyValueSection("Constraints", values: entity.hardConstraints, to: &lines)
        appendKeyValueSection("Preferences", values: entity.preferences, to: &lines)
        appendKeyValueSection("Contact", values: entity.contactInfo, to: &lines)

        if !entity.relations.isEmpty {
            lines.append("")
            lines.append("### KG Facts")
            for relation in entity.relations.prefix(20) {
                lines.append(relationLine(relation, name: entity.name, now: now))
            }
        }
        let memoryLines = entity.memories.map(\.content) + entity.chunks
        if !memoryLines.isEmpty {
            lines.append("")
            lines.append("### Recent context")
            for memory in memoryLines.prefix(5) {
                lines.append("- \(truncate(memory, maxLen: 150))")
            }
        }
        let followUps = entity.relations.map(\.targetName).filter { !$0.isEmpty }
        if !followUps.isEmpty {
            lines.append("")
            lines.append("### Likely follow-ups")
            for target in followUps.prefix(5) {
                lines.append("- \(target)")
            }
        }
    }

    private static func appendKeyValueSection(_ title: String, values: [String: String], to lines: inout [String]) {
        let items = values
            .filter { !$0.value.isEmpty }
            .sorted { $0.key < $1.key }
        guard !items.isEmpty else { return }

        lines.append("")
        lines.append("### \(title)")
        for (key, value) in items.prefix(8) {
            lines.append("- \(key): \(value)")
        }
    }

    private static func formatNumber(_ number: Int) -> String {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.groupingSeparator = ","
        return formatter.string(from: NSNumber(value: number)) ?? "\(number)"
    }
}
