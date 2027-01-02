// SecretScrubberGoldenTests.swift — BrainBar's Swift scrubber must agree with the
// Python scrubber, case for case.
//
// Both suites assert the SAME file, tests/fixtures/secret_scrub/golden.json:
// tests/test_secret_scrub_golden.py for Python, this file for Swift. A rule change
// in one implementation without the other fails one of the two. Every token in the
// fixture is synthetic (zeros or an alphabet walk).

import Foundation
import XCTest
@testable import BrainBar

final class SecretScrubberGoldenTests: XCTestCase {
    private struct GoldenCase: Decodable {
        let name: String
        let input: String
        let expectedText: String
        let expectedProviders: [String]
        let expectedQuarantineCount: Int

        enum CodingKeys: String, CodingKey {
            case name
            case input
            case expectedText = "expected_text"
            case expectedProviders = "expected_providers"
            case expectedQuarantineCount = "expected_quarantine_count"
        }
    }

    private struct GoldenFile: Decodable {
        let cases: [GoldenCase]
    }

    private func goldenCases() throws -> [GoldenCase] {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tests/fixtures/secret_scrub/golden.json")
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(GoldenFile.self, from: data).cases.map { golden in
            GoldenCase(
                name: golden.name,
                input: Self.expand(golden.input),
                expectedText: Self.expand(golden.expectedText),
                expectedProviders: golden.expectedProviders,
                expectedQuarantineCount: golden.expectedQuarantineCount
            )
        }
    }

    // The fixture writes any run of 16+ identical characters as {{c*N}}, so no
    // token-shaped literal is committed, and the readable middle of a web token as
    // {{claims:issuer/role}}. A signer may also write it indented: Supabase's own key generator
    // does. tests/test_secret_scrub_golden.py expands them all the same way.
    private static let claimForms = [
        ("claims", #"{"iss":"ISSUER","role":"ROLE"}"#),
        ("claims-indented", "{\n    \"iss\": \"ISSUER\",\n    \"role\": \"ROLE\"\n}"),
        ("claims-spaced", "{  \n    \"iss\": \"ISSUER\",\n    \"role\": \"ROLE\"\n}"),
    ]

    private static func expand(_ text: String) -> String {
        var runs = text
        for (marker, form) in claimForms {
            runs = replacing(#"\{\{\#(marker):([a-z-]+)/([a-z_]+)\}\}"#, in: runs) { issuer, role in
                let body = form.replacingOccurrences(of: "ISSUER", with: issuer).replacingOccurrences(of: "ROLE", with: role)
                return Data(body.utf8).base64EncodedString()
                    .replacingOccurrences(of: "+", with: "-")
                    .replacingOccurrences(of: "/", with: "_")
                    .replacingOccurrences(of: "=", with: "")
            }
        }
        return replacing(#"\{\{([A-Za-z0-9])\*(\d+)\}\}"#, in: runs) { character, count in
            String(repeating: character, count: Int(count) ?? 0)
        }
    }

    private static func replacing(_ regex: String, in text: String, with make: (String, String) -> String) -> String {
        let pattern = try! NSRegularExpression(pattern: regex)
        let source = text as NSString
        var output = ""
        var cursor = 0
        for match in pattern.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            output += source.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
            output += make(source.substring(with: match.range(at: 1)), source.substring(with: match.range(at: 2)))
            cursor = match.range.location + match.range.length
        }
        output += source.substring(from: cursor)
        return output
    }

    func testSwiftScrubberMatchesEveryGoldenCase() throws {
        let cases = try goldenCases()
        XCTAssertGreaterThan(cases.count, 30)
        for golden in cases {
            let result = SecretScrubber.scrub(golden.input)
            // Compare scalars, not Strings: Swift String equality is canonical-
            // equivalence and grapheme aware, which can hide a combining mark.
            XCTAssertEqual(
                Array(result.text.unicodeScalars),
                Array(golden.expectedText.unicodeScalars),
                "text differs for \(golden.name)"
            )
            XCTAssertEqual(result.providers, golden.expectedProviders, "providers differ for \(golden.name)")
            XCTAssertEqual(
                result.quarantineCount,
                golden.expectedQuarantineCount,
                "quarantine count differs for \(golden.name)"
            )
        }
    }

    func testGoldenFixtureCoversEverySwiftProviderFamily() throws {
        let covered = Set(try goldenCases().flatMap(\.expectedProviders))
        let families = Set(SecretScrubber.providerNames).union(["assignment"])
        XCTAssertTrue(families.isSubset(of: covered), "golden misses \(families.subtracting(covered).sorted())")
    }

    func testRescrubbingIsIdempotent() throws {
        for golden in try goldenCases() {
            let once = SecretScrubber.scrub(golden.input).text
            XCTAssertEqual(
                Array(SecretScrubber.scrub(once).text.unicodeScalars),
                Array(once.unicodeScalars),
                "re-scrub changed \(golden.name)"
            )
        }
    }

    // The store path runs this on every brain_store, so it must stay fast on the
    // same adversarial shapes the Python suite pins (#960, #961).
    func testAdversarialLabelRunIsFast() {
        let text = String(String(repeating: "key-", count: 16_384).prefix(65_536))
        let started = Date()
        _ = SecretScrubber.scrub(text)
        XCTAssertLessThan(Date().timeIntervalSince(started), 2.0)
    }

    func testHexAssignmentRangePreservesLabelAndPunctuation() {
        let value = String(repeating: "a12cB78d", count: 5)
        let prefix = "🔒 Client Secret: "
        let result = SecretScrubber.scrub(prefix + value + ".")
        XCTAssertEqual(result.text, prefix + "[REDACTED:assignment].")
        XCTAssertEqual(result.redactions.first?.start, prefix.utf16.count)
        XCTAssertEqual(result.redactions.first?.end, prefix.utf16.count + value.utf16.count)
    }

    func testEscapedLabelRunsAreFast() {
        let units = [
            ("providers", "api_key=ntn_" + String(repeating: "0", count: 46) + ":token="),
            ("hyphens", "key-"), ("slashes", "\\"), ("quotes", "\\\""),
            ("labels", "key\\\""), ("separators", "k_key\\\": "),
            ("end-slash", "key\\"), ("three-slashes", "k_key" + String(repeating: "\\", count: 3)),
        ]
        let size = 128 * 1024
        for (name, unit) in units {
            let text = String(String(repeating: unit, count: size / unit.count + 1).prefix(size))
            let started = Date()
            _ = SecretScrubber.scrub(text)
            let elapsed = Date().timeIntervalSince(started)
            print("128 KiB scrub \(name) \(elapsed) seconds")
            XCTAssertLessThan(elapsed, 2.0, name)
        }
    }

    func testNamesCodeReferencesAndBotTokensAreFast() {
        let units = [
            ("", "stable_key=review:quiet-winter-garden:project-checklist "),
            ("", "stable_key=abcd1-efgh2-ijkl3-mnop4-qrst5 "),
            ("stable_key=", "quiet-winter-"),
            ("", "stable_key=" + String(repeating: "AbcDef", count: 13) + " "),
            ("api_key=process.env.", "ABCD_"),
            ("", "0123456789:"),
            ("", "0123456789:" + String(repeating: "A", count: 36)),
            ("", "0123456789:AA"),
            ("", "key=aB3dE5gH7jK9mN1p:0123456789:AA" + String(repeating: "0", count: 33) + " "),
        ]
        let size = 256 * 1024
        for (prefix, unit) in units {
            let text = String((prefix + String(repeating: unit, count: size / unit.count + 1)).prefix(size))
            let started = Date()
            _ = SecretScrubber.scrub(text)
            XCTAssertLessThan(Date().timeIntervalSince(started), 2.0, unit)
        }
    }

    func testWebTokenRunsAreFast() {
        let run = String(repeating: "eyJ", count: 170)
        let size = 128 * 1024
        for unit in ["eyJ", "eyJaaaaaaaa.eyJ", run + ".", run + "." + String(repeating: "eyJ", count: 680) + "!"] {
            let text = String(String(repeating: unit, count: size / unit.count + 1).prefix(size))
            let started = Date()
            _ = SecretScrubber.scrub(text)
            let elapsed = Date().timeIntervalSince(started)
            print("128 KiB web token runs of \(unit.count) \(elapsed) seconds")
            XCTAssertLessThan(elapsed, 2.0, "runs of \(unit.count)")
        }
        let token = "eyJhbGciOiJIUzI1NiJ9.eyJhYWFhYWFhYWFh." + String(repeating: "a", count: 1_048_576)
        XCTAssertEqual(SecretScrubber.scrub(token).providers, [])
    }

    func testLongAssignmentsAcrossWindows() {
        let unit = "abcdefghijklmnopqrstuvwxyzABCDEF"
        let value = String(repeating: unit, count: 32_768)
        let line = "api_key=\"" + String(repeating: unit, count: 40) + "\""
        let stride = SecretScrubber.maxScanUnits - SecretScrubber.windowOverlapUnits
        let gap = String(repeating: " ", count: stride - line.utf16.count)
        for count in [4, 8, 16] {
            let prefix = String(repeating: " ", count: 130_000)
            let input = prefix + Array(repeating: line, count: count).joined(separator: gap)
            let expected = prefix + Array(repeating: "api_key=\"[REDACTED:assignment]\"", count: count).joined(separator: gap)
            let started = Date()
            let result = SecretScrubber.scrub(input)
            print("scrub \(count) window edges \(Date().timeIntervalSince(started)) seconds")
            XCTAssertTrue(result.text == expected)
            XCTAssertEqual(result.redactions.count, count)
        }
        let started = Date()
        let result = SecretScrubber.scrub("api_key=" + value)
        print("scrub 1 MiB value \(Date().timeIntervalSince(started)) seconds")
        XCTAssertTrue(result.text == "api_key=[REDACTED:assignment]")
        XCTAssertEqual(SecretScrubber.scrub(result.text).text, result.text)
    }

    func testThousandsOfFindingsAreFast() {
        let value = "aB3dE5gH7jK9mN1pQ2rS4tU6vW8xY0zC"
        let line = "\"api_key\":\"\(value)\","
        let text = String(repeating: line, count: (1_048_576 / line.utf16.count) + 1)
        let started = Date()
        let result = SecretScrubber.scrub(text)
        XCTAssertGreaterThan(result.providers.count, 20_000)
        XCTAssertLessThan(Date().timeIntervalSince(started), 5.0)
    }
}
