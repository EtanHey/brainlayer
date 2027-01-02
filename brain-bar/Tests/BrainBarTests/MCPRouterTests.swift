// MCPRouterTests.swift — RED tests for MCP JSON-RPC routing.
//
// The router handles 3 core MCP methods:
// - initialize: handshake, return capabilities
// - tools/list: return all registered tools with schemas
// - tools/call: dispatch to tool handler by name

import Darwin
import XCTest
import SQLite3
@testable import BrainBar

private func collectStringFields(in schema: [String: Any], path: String = "") -> [(String, [String: Any])] {
    guard let type = schema["type"] as? String else {
        return []
    }

    switch type {
    case "string":
        return [(path, schema)]
    case "array":
        if let items = schema["items"] as? [String: Any], (items["type"] as? String) == "string" {
            return [("\(path)[]", items)]
        }
        return []
    case "object":
        let properties = schema["properties"] as? [String: Any] ?? [:]
        return properties.flatMap { propertyName, value -> [(String, [String: Any])] in
            guard let propertySchema = value as? [String: Any] else { return [] }
            let nextPath = path.isEmpty ? propertyName : "\(path).\(propertyName)"
            return collectStringFields(in: propertySchema, path: nextPath)
        }
    default:
        return []
    }
}

private func collectStringArrays(in schema: [String: Any], path: String = "") -> [(String, [String: Any], [String: Any])] {
    guard let type = schema["type"] as? String else {
        return []
    }

    switch type {
    case "array":
        if let items = schema["items"] as? [String: Any], (items["type"] as? String) == "string" {
            return [(path, schema, items)]
        }
        return []
    case "object":
        let properties = schema["properties"] as? [String: Any] ?? [:]
        return properties.flatMap { propertyName, value -> [(String, [String: Any], [String: Any])] in
            guard let propertySchema = value as? [String: Any] else { return [] }
            let nextPath = path.isEmpty ? propertyName : "\(path).\(propertyName)"
            return collectStringArrays(in: propertySchema, path: nextPath)
        }
    default:
        return []
    }
}

final class MCPRouterTests: XCTestCase {
    private static let coreToolNames = [
        "brain_search",
        "brain_store",
        "brain_recall",
        "brain_expand",
        "expand_palette",
    ]

    private func listedTools(_ router: MCPRouter) -> [[String: Any]] {
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ])
        return (response["result"] as? [String: Any])?["tools"] as? [[String: Any]] ?? []
    }

    private func listedToolNames(_ router: MCPRouter) -> [String] {
        listedTools(router).compactMap { $0["name"] as? String }
    }

    private func assertDeferredBrainStoreReceipt(
        _ result: [String: Any],
        chunkID: String,
        queueID: String,
        queuedAt: String,
        queuePath: URL,
        reason: String = "DB_BUSY",
        expectedAction: String = "queued_for_replay",
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(result["queued"] as? Bool, true, file: file, line: line)
        XCTAssertEqual(result["status"] as? String, "DEFERRED", file: file, line: line)
        XCTAssertEqual(result["chunk_id"] as? String, chunkID, file: file, line: line)
        XCTAssertEqual(result["queue_id"] as? String, queueID, file: file, line: line)
        XCTAssertEqual(result["queued_at"] as? String, queuedAt, file: file, line: line)

        let deferred = result["deferred"] as? [String: Any]
        XCTAssertEqual(deferred?["status"] as? String, "DEFERRED", file: file, line: line)
        XCTAssertEqual(deferred?["reason"] as? String, reason, file: file, line: line)
        XCTAssertEqual(deferred?["chunk_id"] as? String, chunkID, file: file, line: line)
        XCTAssertEqual(deferred?["queue_id"] as? String, queueID, file: file, line: line)
        XCTAssertEqual(deferred?["queued_at"] as? String, queuedAt, file: file, line: line)
        XCTAssertEqual(deferred?["queue_path"] as? String, queuePath.path, file: file, line: line)
        XCTAssertEqual(deferred?["action"] as? String, expectedAction, file: file, line: line)
    }

    // MARK: - Initialize

    func testInitializeReturnsProtocolVersion() throws {
        let router = MCPRouter(profile: "full", backupWriterStartedAtUnix: 1_234.5)
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": [
                "protocolVersion": "2024-11-05",
                "capabilities": [:] as [String: Any],
                "clientInfo": ["name": "test", "version": "1.0"]
            ]
        ]

        let response = router.handle(request)
        let result = response["result"] as? [String: Any]

        XCTAssertNotNil(result)
        XCTAssertEqual(result?["protocolVersion"] as? String, "2024-11-05")
        let serverInfo = try XCTUnwrap(result?["serverInfo"] as? [String: Any])
        XCTAssertEqual(serverInfo["backupWriterStartedAtUnix"] as? Double, 1_234.5)
        XCTAssertEqual(serverInfo["backupSnapshotInProgress"] as? Bool, false)
        XCTAssertEqual(response["id"] as? Int, 1)

        // #1413: the snapshot status follows socket admission, not file age.
        func snapshotInProgress() -> Bool? {
            let info = (router.handle(request)["result"] as? [String: Any])?["serverInfo"] as? [String: Any]
            return info?["backupSnapshotInProgress"] as? Bool
        }
        router.backupSnapshotStarted()
        XCTAssertEqual(snapshotInProgress(), true)
        router.backupSnapshotFinished()
        XCTAssertEqual(snapshotInProgress(), false)

        // Must declare tool capabilities
        let capabilities = result?["capabilities"] as? [String: Any]
        let tools = capabilities?["tools"] as? [String: Any]
        XCTAssertEqual(tools?["listChanged"] as? Bool, true)
        XCTAssertNil(capabilities?["resources"], "Tag resources should not be advertised during initialize")
        let experimental = capabilities?["experimental"] as? [String: Any]
        XCTAssertEqual((experimental?["claude/channel"] as? [String: Any])?.isEmpty, true)
    }

    func testInitializeReturnsBrainLayerIdentity() throws {
        let router = MCPRouter(profile: "full", backupWriterStartedAtUnix: 1_234.5,
                               serverVersion: "9.8.7")
        let response = router.handle(["jsonrpc": "2.0", "id": 1, "method": "initialize"])
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let info = try XCTUnwrap(result["serverInfo"] as? [String: Any])
        XCTAssertEqual(info["name"] as? String, "brainbar")
        XCTAssertEqual(info["version"] as? String, "9.8.7")
        XCTAssertEqual(info["title"] as? String, "BrainLayer")
        XCTAssertEqual(info["description"] as? String,
                       "Persistent local memory: semantic search, knowledge graph, SQLite, and 16 BrainBar MCP tools.")
        XCTAssertEqual(info["websiteUrl"] as? String, "https://brainlayer.etanheyman.com")
        let icons = try XCTUnwrap(info["icons"] as? [[String: Any]])
        XCTAssertEqual(icons.count, 1)
        XCTAssertEqual(icons.first?["src"] as? String, "https://brainlayer.etanheyman.com/logos/brainlayer.svg")
        XCTAssertEqual(icons.first?["mimeType"] as? String, "image/svg+xml")
        XCTAssertEqual(icons.first?["sizes"] as? [String], ["any"])
        XCTAssertEqual(info["backupWriterStartedAtUnix"] as? Double, 1_234.5)
        XCTAssertEqual(info["backupSnapshotInProgress"] as? Bool, false)
    }

    func testResourcesListReturnsNoPreloadedResources() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-resources-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "tagged-1", content: "Tagged chunk", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"agent-message\"]")

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 11,
            "method": "resources/list",
        ])

        let result = response["result"] as? [String: Any]
        let resources = result?["resources"] as? [[String: Any]]

        XCTAssertEqual(resources?.count, 0, "Tags should not be exposed as boot-time MCP resources")
    }

    // MARK: - Tools list

    func testCoreProfilesExposeOnlyCoreFourAndExpansionControl() throws {
        XCTAssertEqual(listedToolNames(MCPRouter(profile: "core")), Self.coreToolNames)
        for profile in ["", "   ", "core", "bogus"] {
            XCTAssertEqual(listedToolNames(MCPRouter(profile: profile)), Self.coreToolNames)
        }
    }

    func testCoreProfileExplainsGateAndBothRemedies() throws {
        let router = MCPRouter(profile: "core")
        let response = router.handle(toolCall(id: 19, name: "brain_digest", arguments: [:]))
        let error = try XCTUnwrap(response["error"] as? [String: Any])

        XCTAssertEqual(error["code"] as? Int, -32601)
        XCTAssertEqual(
            error["message"] as? String,
            "Tool 'brain_digest' is gated by the core MCP profile. "
                + "Call expand_palette, or set BRAINLAYER_MCP_PROFILE=full on the MCP server."
        )
    }

    func testCoreProfileAllowsBackupVacuumCallWithoutPaletteExpansion() throws {
        let router = MCPRouter(profile: "core")
        let response = router.handle(
            toolCall(
                id: 20,
                name: "brain_backup_vacuum_into",
                arguments: ["target_path": "/tmp/brainlayer-profile-gate-test.db"]
            )
        )

        XCTAssertNil(response["error"], "The scheduled backup path must not depend on palette session state")
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true, "The unconfigured test router should reach the DB handler")
    }

    func testEnvironmentProfileControlsDefaultRouter() throws {
        let environmentKey = "BRAINLAYER_MCP_PROFILE"
        let originalProfile = ProcessInfo.processInfo.environment[environmentKey]
        defer {
            if let originalProfile {
                setenv(environmentKey, originalProfile, 1)
            } else {
                unsetenv(environmentKey)
            }
        }

        setenv(environmentKey, "operator", 1)
        let canonicalNames = MCPRouter.toolDefinitions.compactMap { $0["name"] as? String }
        XCTAssertEqual(listedToolNames(MCPRouter()), canonicalNames)

        setenv(environmentKey, "core", 1)
        XCTAssertEqual(listedToolNames(MCPRouter()), Self.coreToolNames)
    }

    func testFullAndOperatorProfilesPreserveCanonicalInventory() throws {
        let canonicalNames = MCPRouter.toolDefinitions.compactMap { $0["name"] as? String }

        XCTAssertEqual(canonicalNames.count, 16)
        XCTAssertEqual(listedToolNames(MCPRouter(profile: "full")), canonicalNames)
        XCTAssertEqual(listedToolNames(MCPRouter(profile: "operator")), canonicalNames)
    }

    func testCoreToolsListStaysWithinBootBudget() throws {
        let tools = listedTools(MCPRouter(profile: "core"))
        let data = try JSONSerialization.data(withJSONObject: tools, options: [.sortedKeys])

        // RATIFIED 2026-08-19 (Etan): 1500 -> 1600. The +100 bytes buy outcome
        // disambiguation in the brain_store description -- agents were re-storing
        // on ambiguous responses, and the DEFAULT palette is the only description
        // they see without expand_palette.
        //
        // The guard did its job: it forced this to be a deliberate decision
        // instead of drift. So KEEP IT AT 1600 EXACTLY. It is not headroom to
        // spend -- the next description that does not fit is the next decision,
        // and it comes back here for the same conversation.
        XCTAssertLessThanOrEqual(data.count, 1_600)
    }

    func testCoreDescriptionsMatchDeepRecallRoutingHandoff() throws {
        let expected = [
            "brain_search": "Lookup facts.",
            "brain_store": "Store directly. status: STORED|DUPLICATE|MERGED|DEFERRED all = success, "
                + "do NOT re-store; REJECTED|ERROR = nothing stored, no chunk_id.",
            "brain_recall": "Session context.",
            "brain_expand": "Open chunk.",
            "expand_palette": "Expose all tools.",
        ]
        let tools = listedTools(MCPRouter(profile: "core"))
        XCTAssertEqual(tools.count, expected.count)
        for tool in tools {
            let name = try XCTUnwrap(tool["name"] as? String)
            XCTAssertEqual(tool["description"] as? String, expected[name], name)
        }
    }

    func testCoreCompactionFallsBackToTheCanonicalDescription() throws {
        let brainTags = try XCTUnwrap(
            MCPRouter.toolDefinitions.first { ($0["name"] as? String) == "brain_tags" }
        )

        let compacted = MCPRouter.compactCoreToolDefinition(brainTags)

        XCTAssertEqual(compacted["name"] as? String, "brain_tags")
        XCTAssertEqual(
            compacted["description"] as? String,
            brainTags["description"] as? String,
            "a core tool without a terse override must retain its canonical description"
        )
    }

    func testCorePaletteExpandsOnceAndDispatchesDeferredTools() throws {
        let router = MCPRouter(profile: "core")

        XCTAssertEqual(listedToolNames(router), Self.coreToolNames)
        let deferredBeforeExpansion = router.handle(toolCall(id: 20, name: "brain_tags", arguments: [:]))
        XCTAssertEqual((deferredBeforeExpansion["error"] as? [String: Any])?["code"] as? Int, -32601)

        let firstExpansion = router.handle(toolCall(id: 21, name: "expand_palette", arguments: [:]))
        let firstResult = try XCTUnwrap(firstExpansion["result"] as? [String: Any])
        XCTAssertEqual(firstResult["expanded"] as? Bool, true)
        XCTAssertEqual(firstResult["already_expanded"] as? Bool, false)
        XCTAssertEqual((firstResult["registered_tools"] as? [String])?.count, 12)
        XCTAssertEqual(listedToolNames(router), MCPRouter.toolDefinitions.compactMap { $0["name"] as? String })

        let deferredAfterExpansion = router.handle(toolCall(id: 22, name: "brain_tags", arguments: [:]))
        XCTAssertNil(deferredAfterExpansion["error"])
        XCTAssertNotNil(deferredAfterExpansion["result"])

        let secondExpansion = router.handle(toolCall(id: 23, name: "expand_palette", arguments: [:]))
        let secondResult = try XCTUnwrap(secondExpansion["result"] as? [String: Any])
        XCTAssertEqual(secondResult["expanded"] as? Bool, false)
        XCTAssertEqual(secondResult["already_expanded"] as? Bool, true)
        XCTAssertEqual(secondResult["registered_tools"] as? [String], [])
        XCTAssertEqual(listedToolNames(router).count, 16)
    }

    func testToolsListReturnsAllTools() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ]

        let response = router.handle(request)
        let result = response["result"] as? [String: Any]
        let tools = result?["tools"] as? [[String: Any]]

        XCTAssertNotNil(tools)
        XCTAssertEqual(tools?.count, 16, "Should have exactly 16 tools")

        let toolNames = Set(tools?.compactMap { $0["name"] as? String } ?? [])
        let expected: Set<String> = [
            "brain_search", "brain_store", "brain_recall", "brain_entity",
            "brain_digest", "brain_update", "brain_expand", "brain_tags",
            "brain_subscribe", "brain_unsubscribe", "brain_ack",
            "brain_get_person", "brain_supersede", "brain_archive",
            "brain_backup_vacuum_into", "brain_maintenance_rebuild_trigram",
        ]
        XCTAssertEqual(toolNames, expected)
    }

    func testEncodedToolsListEnvelopeStartsWithJSONRPC() throws {
        let router = MCPRouter(profile: "full")
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ])

        let framed = try MCPFraming.encode(response)
        let frame = try XCTUnwrap(String(data: framed, encoding: .utf8))
        let body = try XCTUnwrap(frame.components(separatedBy: "\r\n\r\n").last)

        XCTAssertTrue(
            body.hasPrefix(#"{"jsonrpc":"2.0","id":2,"result":"#),
            "Claude Desktop expects jsonrpc to be the first envelope key for tools/list; got: \(body.prefix(80))"
        )
    }

    func testToolsListPreservesCanonicalAnnotations() throws {
        let router = MCPRouter(profile: "full")
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
        ])

        let tools = (response["result"] as? [String: Any])?["tools"] as? [[String: Any]] ?? []

        XCTAssertEqual(tools.count, 16)
        for tool in tools {
            XCTAssertNotNil(
                tool["annotations"],
                "\(tool["name"] ?? "unknown") should keep annotations in the canonical tools/list response"
            )
        }
    }

    func testEachToolHasInputSchema() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list",
        ]

        let response = router.handle(request)
        let tools = (response["result"] as? [String: Any])?["tools"] as? [[String: Any]] ?? []

        for tool in tools {
            let name = tool["name"] as? String ?? "unknown"
            XCTAssertNotNil(tool["description"] as? String, "\(name) must have description")
            XCTAssertNotNil(tool["inputSchema"] as? [String: Any], "\(name) must have inputSchema")
        }
    }

    func testEachToolHasExpectedAnnotations() throws {
        let router = MCPRouter(profile: "full")
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list",
        ])
        let tools = (response["result"] as? [String: Any])?["tools"] as? [[String: Any]] ?? []
        let toolsByName = Dictionary(
            uniqueKeysWithValues: tools.compactMap { tool -> (String, [String: Any])? in
                guard let name = tool["name"] as? String else { return nil }
                return (name, tool)
            }
        )

        let expected: [String: (readOnly: Bool, destructive: Bool, idempotent: Bool, openWorld: Bool)] = [
            "brain_search": (true, false, true, false),
            "brain_store": (false, false, false, false),
            "brain_get_person": (true, false, true, false),
            "brain_recall": (true, false, true, false),
            "brain_entity": (true, false, true, false),
            "brain_digest": (false, false, false, false),
            "brain_update": (false, false, true, false),
            "brain_expand": (true, false, true, false),
            "brain_tags": (true, false, true, false),
            "brain_supersede": (false, true, false, false),
            "brain_archive": (false, true, false, false),
            "brain_subscribe": (false, false, false, false),
            "brain_unsubscribe": (false, false, true, false),
            "brain_ack": (false, false, true, false),
            "brain_backup_vacuum_into": (false, false, true, false),
            "brain_maintenance_rebuild_trigram": (false, false, true, false),
        ]

        XCTAssertEqual(toolsByName.count, expected.count)

        for (name, taxonomy) in expected {
            let annotations = toolsByName[name]?["annotations"] as? [String: Any]
            XCTAssertNotNil(annotations, "\(name) must expose MCP tool annotations")
            XCTAssertEqual(annotations?["readOnlyHint"] as? Bool, taxonomy.readOnly, "\(name) readOnlyHint mismatch")
            XCTAssertEqual(annotations?["destructiveHint"] as? Bool, taxonomy.destructive, "\(name) destructiveHint mismatch")
            XCTAssertEqual(annotations?["idempotentHint"] as? Bool, taxonomy.idempotent, "\(name) idempotentHint mismatch")
            XCTAssertEqual(annotations?["openWorldHint"] as? Bool, taxonomy.openWorld, "\(name) openWorldHint mismatch")
        }
    }

    func testFullContentToolsDeclareLargeResultBudget() throws {
        for toolName in ["brain_recall", "brain_expand"] {
            let tool = try XCTUnwrap(
                MCPRouter.toolDefinitions.first { ($0["name"] as? String) == toolName },
                "\(toolName) should be registered"
            )
            let annotations = try XCTUnwrap(tool["annotations"] as? [String: Any])

            XCTAssertGreaterThanOrEqual(
                annotations["anthropic/maxResultSizeChars"] as? Int ?? 0,
                250_000,
                "\(toolName) should declare enough result budget for full stored chunks"
            )
        }
    }

    func testEachToolSchemaBoundsStringInputs() throws {
        for tool in MCPRouter.toolDefinitions {
            let name = tool["name"] as? String ?? "unknown"
            let schema = try XCTUnwrap(tool["inputSchema"] as? [String: Any], "\(name) missing inputSchema")

            for (fieldPath, stringSchema) in collectStringFields(in: schema) {
                XCTAssertNotNil(stringSchema["maxLength"] as? Int, "\(name).\(fieldPath) must declare maxLength")
            }

            for (fieldPath, arraySchema, itemSchema) in collectStringArrays(in: schema) {
                XCTAssertNotNil(arraySchema["maxItems"] as? Int, "\(name).\(fieldPath) must declare maxItems")
                XCTAssertNotNil(itemSchema["maxLength"] as? Int, "\(name).\(fieldPath)[] must declare maxLength")
            }
        }
    }

    func testBrainSearchSchemaIncludesSourceParameter() throws {
        let tool = try XCTUnwrap(MCPRouter.toolDefinitions.first { ($0["name"] as? String) == "brain_search" })
        let schema = try XCTUnwrap(tool["inputSchema"] as? [String: Any])
        let properties = try XCTUnwrap(schema["properties"] as? [String: Any])
        let source = try XCTUnwrap(properties["source"] as? [String: Any])
        let values = try XCTUnwrap(source["enum"] as? [String])
        let description = try XCTUnwrap(source["description"] as? String)

        XCTAssertEqual(values, ["claude_code", "whatsapp", "youtube", "mcp", "all"])
        XCTAssertEqual(description, "Filter by data source. Omit or use 'all' to search everything.")
    }

    // MARK: - Tools call

    func testToolsCallDispatchesToHandler() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "test query"]
            ]
        ]

        let response = router.handle(request)

        // Should not be an error
        XCTAssertNil(response["error"], "brain_search should not return error")
        XCTAssertNotNil(response["result"], "brain_search should return result")
        XCTAssertEqual(response["id"] as? Int, 4)
    }

    func testBrainSearchDelegatesNormalQueriesToHybridHelper() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-helper-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertChunk(
            id: "fts-only-decoy",
            content: "techgym speakers workshop decoy from the old Swift FTS path",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 1
        )

        let helper = RecordingHybridSearchClient(
            response: HybridSearchResponse(
                text: #"""
┌─ brain_search: "techgym speakers workshop" ─ 1 result
├─ [1] manual-a0b8a  score:0.97  imp: 8  2026-05-16
│  brainlayer       │ Alex speakers workshop manual chunk
└─
"""#,
                metadata: [
                    "content": "helper must not overwrite MCP content",
                    "isError": true,
                    "structuredContent": ["query": "techgym speakers workshop"],
                    "limits": ["speakers-workshop", NSNull(), NSNull(), NSNull(), 8.0] as [Any]
                ]
            )
        )
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": [
                "_meta": ["brainlayer/timing": true],
                "name": "brain_search",
                "arguments": [
                    "query": "techgym speakers workshop",
                    "num_results": 3,
                    "project": "brainlayer",
                    "source": "all",
                    "tag": "speakers-workshop",
                    "importance_min": 8,
                    "detail": "compact"
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("manual-a0b8a"))
        XCTAssertFalse(text.contains("fts-only-decoy"), "Normal MCP brain_search must use the Python hybrid helper, not Swift FTS.")
        XCTAssertEqual(helper.requests.count, 1)
        XCTAssertEqual(helper.requests.first?["query"] as? String, "techgym speakers workshop")
        XCTAssertEqual(helper.requests.first?["num_results"] as? Int, 3)
        XCTAssertEqual(helper.requests.first?["project"] as? String, "brainlayer")
        XCTAssertEqual(helper.requests.first?["consumer"] as? String, "worker")
        XCTAssertEqual(helper.requests.first?["source"] as? String, "all")
        XCTAssertEqual(helper.requests.first?["tag"] as? String, "speakers-workshop")
        XCTAssertEqual(helper.requests.first?["importance_min"] as? Double, 8)
        XCTAssertEqual(helper.requests.first?["detail"] as? String, "compact")
        XCTAssertNotNil(result["structuredContent"])
        let route = try XCTUnwrap(result["_meta"] as? [String: Any])
        XCTAssertNotNil(route["ms"] as? [String: Decimal])
        XCTAssertEqual(route["s"] as? String, "h")
        XCTAssertNil((result["structuredContent"] as? [String: Any])?["query"])
        XCTAssertNil(result["isError"], "Hybrid helper metadata must not overwrite reserved MCP result keys.")
        XCTAssertNotNil(result["content"] as? [[String: Any]], "Hybrid helper metadata must not overwrite MCP content.")
    }

    func testUnscopedNativeSearchExplicitlyRequestsCorpusScope() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-corpus-scope-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(text: "hybrid fixture"))
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)
        let response = router.handle(toolCall(id: 180, name: "brain_search", arguments: ["query": "fixture"]))
        XCTAssertTrue(try toolText(response).contains("hybrid fixture"))
        XCTAssertNil(helper.requests.first?["project"])
        XCTAssertEqual(helper.requests.first?["consumer"] as? String, "orchestrator",
                       "The service runs without a project CWD; implicit worker scope denies every corpus result")
    }

    func testBrainSearchFullHybridGatesOnlyKGPreamble() throws {
        let path = NSTemporaryDirectory() + "diet-full-\(UUID().uuidString).db"
        let db = BrainDatabase(path: path)
        defer { db.close(); removeBrainBarTestDatabase(path) }
        let preamble = "## Search results for fixture\n\n### KG Facts for Fixture\n- fixture depends_on target\n"
        let body = "\n### 1. Fixture preview\n- ID: full-id\n- Preview: Body mentions KG Facts and must survive"
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(
            text: preamble + body,
            metadata: ["structuredContent": ["entity": "Fixture", "total": 1,
                       "facts": [["relation": "depends_on"]], "results": [["chunk_id": "full-id"]]]]
        ))
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)
        let text = try toolText(router.handle(toolCall(id: 176, name: "brain_search", arguments: [
            "query": "fixture", "detail": "full"
        ])))
        XCTAssertFalse(text.contains("### KG Facts for Fixture"), text)
        XCTAssertTrue(text.contains(body), text)
        let optedIn = try toolText(router.handle(toolCall(id: 177, name: "brain_search", arguments: [
            "query": "fixture", "detail": "full", "include_kg": true
        ])))
        XCTAssertEqual(optedIn, preamble + body)
    }

    func testBrainSearchHybridCompactUsesCanonicalPointersAndPreservesMetadata() throws {
        let path = NSTemporaryDirectory() + "diet-hybrid-\(UUID().uuidString).db"
        let db = BrainDatabase(path: path)
        defer { db.close(); removeBrainBarTestDatabase(path) }
        let structured: [String: Any] = [
            "total": 1, "results": [["chunk_id": "hybrid-canonical-id", "score": 0.9876,
                                     "project": "fixture", "date": "2026-10-01", "snippet": "Hybrid fixture preview",
                                     "summary": "Separate hybrid summary with different information"]],
            "search_mode": "fts_fallback", "fallback_reason": "fixture", "degraded": true
        ]
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(
            text: "## Entity: Fixture\n### KG Facts\n- old boilerplate",
            metadata: ["structuredContent": structured]
        ))
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)
        let compact = try toolText(router.handle(toolCall(id: 171, name: "brain_search", arguments: ["query": "fixture"])))
        XCTAssertTrue(compact.contains("hybrid-canonical-id"), compact)
        XCTAssertTrue(compact.contains("0.9876"), compact)
        XCTAssertTrue(compact.contains("P: Hybrid fixture preview"), compact)
        XCTAssertTrue(compact.contains("S: Separate hybrid summary with different information"), compact)
        XCTAssertTrue(compact.contains("FTS fallback"), compact)
        XCTAssertFalse(compact.contains("KG Facts"), compact)
        let full = try toolText(router.handle(toolCall(id: 172, name: "brain_search", arguments: ["query": "fixture", "detail": "full"])))
        XCTAssertEqual(full, "## Entity: Fixture\n### KG Facts\n- old boilerplate")
    }

    func testBrainSearchHybridSuccessDoesNotPrependSwiftKGFacts() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-no-duplicate-kg-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertEntity(id: "entity-noa", type: "person", name: "Noa")
        try db.insertEntity(id: "entity-brainlayer", type: "project", name: "BrainLayer")
        try db.insertRelation(sourceId: "entity-noa", targetId: "entity-brainlayer", relationType: "works_on")
        try db.insertChunk(
            id: "swift-fts-result",
            content: "Noa BrainLayer local fallback result",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )

        let helperText = "python helper canonical KG/search output"
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(text: helperText))
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 171,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "Noa BrainLayer", "num_results": 3]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.first?["text"] as? String ?? ""

        XCTAssertEqual(text, helperText)
        XCTAssertEqual(helper.requests.count, 1)
        XCTAssertFalse(text.contains("### ◆ Noa"), "Swift KG facts must not duplicate Python helper entity output.")
        XCTAssertFalse(text.contains("WORKS_ON"), "Swift KG facts must not be prepended on hybrid helper success.")
    }

    func testBrainSearchFallsBackToBrainBarDatabaseWhenHybridHelperFails() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-fallback-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertChunk(
            id: "fallback-fts-result",
            content: "techgym speakers workshop fallback result from BrainBar database search",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )

        let helper = RecordingHybridSearchClient()
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 177,
            "method": "tools/call",
            "params": [
                "_meta": ["brainlayer/timing": true],
                "name": "brain_search",
                "arguments": ["query": "fallback", "num_results": 3]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.first?["text"] as? String ?? ""

        XCTAssertEqual(helper.requests.count, 1)
        XCTAssertTrue(text.contains("fallback result from BrainBar database search"), text)
        XCTAssertTrue(text.contains("fallback-fts"), "Compact results retain canonical chunk IDs")
        XCTAssertNil(result["structuredContent"])
        let route = try XCTUnwrap(result["_meta"] as? [String: Any])
        XCTAssertNotNil(route["ms"] as? [String: Decimal])
        XCTAssertEqual(route["s"] as? String, "l")
        XCTAssertEqual(route["why"] as? String, "helper_error")
    }

    func testBrainSearchFallsBackToBrainBarDatabaseWhenHybridHelperReturnsEmptyResults() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-empty-fallback-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertChunk(
            id: "empty-helper-fallback-result",
            content: "brainlayer live search fallback result from Swift database",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 8
        )

        let helper = RecordingHybridSearchClient(
            response: HybridSearchResponse(
                text: """
## Search results for "brainlayer" - 0 of 0 shown

No results found.
"""
            )
        )
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let response = router.handle(toolCall(id: 179, name: "brain_search", arguments: [
            "query": "brainlayer",
            "num_results": 3,
            "project": "brainlayer"
        ]))

        XCTAssertEqual(helper.requests.count, 1)
        let text = try toolText(response)
        XCTAssertTrue(text.contains("brainlayer live search fallback result from Swift database"), text)
        XCTAssertFalse(text.contains("No results found."), text)

        // A correct empty helper answer must stay empty on the local retry.
        db.exec("UPDATE chunks SET tags = '[\"axb\"]' WHERE id = 'empty-helper-fallback-result'")
        let mismatch = try toolText(router.handle(toolCall(id: 180, name: "brain_search", arguments: [
            "query": "brainlayer", "tag": "a_b"
        ])))
        XCTAssertTrue(mismatch.contains("No results found."), mismatch)
        db.exec("ALTER TABLE chunks ADD COLUMN invalid_at TEXT")
        db.exec("UPDATE chunks SET invalid_at = '2026-01-01' WHERE id = 'empty-helper-fallback-result'")
        let retired = try toolText(router.handle(toolCall(id: 181, name: "brain_search", arguments: [
            "query": "empty-helper-fallback-result"
        ])))
        XCTAssertTrue(retired.contains("No results found."), retired)
        XCTAssertEqual(helper.requests.count, 3)
    }

    func testBrainTagsSpellingWorksInBrainSearch() throws {
        let path = brainBarTestTemporaryPath() + "tag-roundtrip-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertChunk(id: "public-note", content: "roundtrip needle", sessionId: "s1",
                           project: "p", contentType: "note", importance: 5, tags: #"["PR-2048"]"#)
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let listed = try toolText(router.handle(toolCall(id: 182, name: "brain_tags", arguments: ["query": "pr-"])))
        XCTAssertTrue(listed.contains("PR-2048 (1)"), listed)
        for tag in ["PR-2048", ""] {
            let text = try toolText(router.handle(toolCall(id: 183, name: "brain_search", arguments: [
                "query": "needle", "tag": tag
            ])))
            XCTAssertTrue(text.contains("public-note"), text)
        }
    }

    func testBrainStoreMCPResultIsPlainAndShowsTagsWithoutContent() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-store-output-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let fullContent = "Sensitive full content must not be echoed in the MCP store response"

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 178,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": fullContent,
                    "tags": ["correction", "orc", "phoenix"],
                    "importance": 8
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = try XCTUnwrap(content.first?["text"] as? String)
        let storedChunk = try XCTUnwrap(result["_brainbarStoredChunk"] as? [String: Any])
        let chunkID = try XCTUnwrap(storedChunk["chunk_id"] as? String)

        XCTAssertEqual(
            text,
            "\u{2714} STORED \u{2192} \(chunkID) \u{2500} new memory written "
                + "[tags: correction, orc, phoenix]. Nothing further to do."
        )
        XCTAssertFalse(text.contains("\u{1b}["))
        XCTAssertFalse(text.contains(fullContent))
    }

    func testBrainSearchFallbackGatesSwiftKGFactsByDefault() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-fallback-kg-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertEntity(id: "entity-noa", type: "person", name: "Noa")
        try db.insertEntity(id: "entity-brainlayer", type: "project", name: "BrainLayer")
        try db.insertRelation(sourceId: "entity-noa", targetId: "entity-brainlayer", relationType: "works_on")
        try db.insertChunk(
            id: "fallback-kg-result",
            content: "Noa BrainLayer fallback result from BrainBar database search",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )

        let helper = RecordingHybridSearchClient()
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 172,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "Noa BrainLayer", "num_results": 3]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = content.first?["text"] as? String ?? ""

        XCTAssertEqual(helper.requests.count, 1)
        XCTAssertFalse(text.contains("## Entity: Noa"), text)
        XCTAssertFalse(text.contains("### KG Facts"), text)
        XCTAssertFalse(text.contains("works_on: BrainLayer"), text)
        XCTAssertTrue(text.contains("fallback result from BrainBar database search"), text)
        let optedIn = try toolText(router.handle(toolCall(id: 175, name: "brain_search", arguments: [
            "query": "Noa BrainLayer", "include_kg": true
        ])))
        XCTAssertTrue(optedIn.contains("works_on: BrainLayer"), optedIn)
    }

    func testSearchFactsRespectRelationDirectionFromBothNames() throws {
        let path = brainBarTestTemporaryPath() + "fact-direction-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "a", type: "person", name: "Ada")
        try db.insertEntity(id: "b", type: "person", name: "Ben")
        try db.insertRelation(sourceId: "a", targetId: "b", relationType: "manages")
        try db.insertChunk(id: "hit", content: "Ada and Ben", sessionId: "s", project: "p",
                           contentType: "assistant_text", importance: 5)
        let router = MCPRouter(profile: "full", hybridSearchClient: RecordingHybridSearchClient())
        router.setDatabase(db)
        func search(_ name: String) throws -> String {
            try toolText(router.handle(toolCall(id: 1, name: "brain_search", arguments: [
                "query": name, "include_kg": true
            ])))
        }
        let outgoing = try search("Ada")
        XCTAssertTrue(outgoing.contains("## Entity: Ada"), outgoing)
        XCTAssertTrue(outgoing.contains("- manages: Ben"), outgoing)
        let incoming = try search("Ben")
        XCTAssertTrue(incoming.contains("- Ada manages Ben"), incoming)
        XCTAssertFalse(incoming.contains("- manages: Ada"), incoming)
    }

    func testNativeFactSameName() throws {
        let path = brainBarTestTemporaryPath() + "same-name-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "first", type: "company", name: "Quillon")
        try db.insertEntity(id: "second", type: "project", name: "Quillon")
        try db.insertEntity(id: "third", type: "tool", name: "Widget")
        for i in 1...5 {
            try db.insertRelation(sourceId: "second", targetId: "third", relationType: "uses_\(i)")
        }
        try db.insertChunk(id: "hit", content: "Quillon search result", sessionId: "s",
                           project: "test", contentType: "assistant_text", importance: 5)
        let router = MCPRouter(profile: "full", hybridSearchClient: RecordingHybridSearchClient())
        func check(_ hasFirstFact: Bool) throws {
            router.setDatabase(db)
            let text = try toolText(router.handle(toolCall(id: 176, name: "brain_search", arguments: [
                "query": "Quillon", "include_kg": true
            ])))
            for i in 1...5 {
                XCTAssertTrue(text.contains("uses_\(i): Widget"), "missing same-name fact \(i) in \(text)")
            }
            XCTAssertEqual(text.contains("Widget owned_by Quillon"), hasFirstFact, "wrong same-name facts \(text)")
        }
        try check(false)
        try db.insertRelation(sourceId: "third", targetId: "first", relationType: "owned_by")
        try check(true)
        XCTAssertEqual(sqlite3_exec(db.dbHandle, "UPDATE kg_entities SET expired_at='2000' WHERE id='first'",
                                    nil, nil, nil), SQLITE_OK)
        try check(false)
        let cache = EntityCache()
        cache.load(from: db)
        XCTAssertEqual(cache.detectEntities(in: "Quillon").map(\.id), ["second"], "expired namesake cached")
    }

    func testQuotedJSONRPCFactVisibility() throws {
        struct Example: Decodable {
            let text: String
            let tag: String?
            let hidden: Bool
        }
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../tests/fixtures/quoted_jsonrpc.json").standardizedFileURL
        let examples = try JSONDecoder().decode([Example].self, from: Data(contentsOf: url))
        let path = brainBarTestTemporaryPath() + "quoted-json-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let handle = try XCTUnwrap(db.dbHandle)
        func execute(_ sql: String) throws {
            guard sqlite3_exec(handle, sql, nil, nil, nil) == SQLITE_OK else {
                throw NSError(domain: String(cString: sqlite3_errmsg(handle)), code: 1)
            }
        }
        try execute("""
            ALTER TABLE kg_relations ADD COLUMN source_chunk_id TEXT;
            INSERT INTO kg_entities(id, entity_type, name) VALUES ('p','person','Zephyrine'), ('q','company','Quillon');
            INSERT INTO chunks(id, content, source_file, metadata) VALUES ('note','initial','fixture','{}');
            INSERT INTO kg_relations(id, source_id, target_id, relation_type, source_chunk_id)
                VALUES ('r','p','q','works_at','note');
            """)
        for example in examples {
            let text = example.text.replacingOccurrences(of: "@padding@", with: String(repeating: "x", count: 100_000))
            let tags = example.tag.map { "[\"\($0)\"]" } ?? "[]"
            try execute("""
                UPDATE chunks SET content='\(text.replacingOccurrences(of: "'", with: "''"))', tags='\(tags)' WHERE id='note'
                """)
            XCTAssertEqual(try db.lookupEntityFacts(entityIDs: ["p"]).isEmpty, example.hidden, example.text)
        }
    }

    func testNativeFactVisibilityBeforeLimit() throws {
        let path = brainBarTestTemporaryPath() + "native-facts-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let handle = try XCTUnwrap(db.dbHandle)
        func execute(_ sql: String) throws {
            guard sqlite3_exec(handle, sql, nil, nil, nil) == SQLITE_OK else {
                throw NSError(domain: String(cString: sqlite3_errmsg(handle)), code: 1)
            }
        }
        try execute("""
            ALTER TABLE chunks ADD COLUMN source_class TEXT;
            ALTER TABLE chunks ADD COLUMN invalid_at TEXT;
            ALTER TABLE kg_relations ADD COLUMN source_chunk_id TEXT;
            ALTER TABLE kg_relations ADD COLUMN confidence REAL DEFAULT 1;
            CREATE INDEX IF NOT EXISTS idx_kg_relations_target ON kg_relations(target_id);
            """)
        let fixture = try XCTUnwrap(Bundle.module.url(forResource: "native-facts", withExtension: "sql", subdirectory: "Fixtures"))
        try execute(String(contentsOf: fixture, encoding: .utf8))
        try db.insertChunk(id: "hit", content: "Zephyrine search result", sessionId: "s",
                           project: "test", contentType: "assistant_text", importance: 5)
        let router = MCPRouter(profile: "full", hybridSearchClient: RecordingHybridSearchClient())
        router.setDatabase(db)
        let structured: [String: Any] = [
            "total": 1, "results": [["chunk_id": "helper-hit", "snippet": "Hybrid fixture preview", "score": 0.9]]
        ]
        let helper = RecordingHybridSearchClient(response: HybridSearchResponse(
            text: "helper answer", metadata: ["structuredContent": structured]
        ))
        let hybrid = MCPRouter(profile: "full", hybridSearchClient: helper)
        hybrid.setDatabase(db)
        let calls: [(MCPRouter, String, [String: Any])] = [
            (router, "brain_search", ["query": "Zephyrine", "include_kg": true]),
            (hybrid, "brain_search", ["query": "Zephyrine", "include_kg": true]),
            (router, "brain_entity", ["query": "Zephyrine"]),
            (router, "brain_get_person", ["name": "Zephyrine"])
        ]
        for count in [0, 25] {
            for i in 0..<count {
                try execute("""
                    INSERT INTO kg_relations(id, source_id, target_id, relation_type, source_chunk_id)
                    VALUES ('crowd\(i)', 'p', 'q', 'omit_\(i)', 'private')
                    """)
            }
            for (client, name, args) in calls {
                let text = try toolText(client.handle(toolCall(id: 175, name: name, arguments: args)))
                if client === hybrid { XCTAssertTrue(text.contains("helper-hit"), text) }
                XCTAssertFalse(text.contains("omit_"), "hidden fact leaked via \(name) \(count) \(text)")
                for expected in ["show_kept", "show_direct", "show_none"] {
                    XCTAssertTrue(text.contains(expected), "\(name) \(count) \(text)")
                }
            }
        }
    }

    func testBrainSearchFallbackOmitsExpiredKGFactsInEntityHeader() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-fallback-expired-kg-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertEntity(id: "person-noa", type: "person", name: "Noa")
        try db.insertEntity(id: "company-domica", type: "company", name: "Domica")
        try db.insertRelation(sourceId: "person-noa", targetId: "company-domica", relationType: "cto_of")
        try db.insertChunk(
            id: "fallback-expired-kg-result",
            content: "Noa Domica fallback result from BrainBar database search",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )
        XCTAssertEqual(
            sqlite3_exec(
                db.dbHandle,
                """
                UPDATE kg_relations
                SET expired_at = '2026-05-24T00:00:00Z',
                    valid_until = '2026-05-24T00:00:00Z'
                WHERE source_id = 'person-noa' AND target_id = 'company-domica'
                """,
                nil,
                nil,
                nil
            ),
            SQLITE_OK
        )

        let helper = RecordingHybridSearchClient()
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let text = try toolText(router.handle(toolCall(id: 173, name: "brain_search", arguments: [
            "query": "Noa Domica", "include_kg": true,
            "num_results": 3
        ])))

        XCTAssertFalse(text.contains("## Entity: Noa"), text)
        XCTAssertFalse(text.contains("cto_of"), text)
        XCTAssertTrue(text.contains("fallback result"), text)
    }

    func testBrainSearchFallbackOmitsLapsedValidUntilWithoutExpiredStamp() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-fallback-lapsed-kg-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertEntity(id: "person-noa", type: "person", name: "Noa")
        try db.insertEntity(id: "company-domica", type: "company", name: "Domica")
        try db.insertRelation(sourceId: "person-noa", targetId: "company-domica", relationType: "cto_of")
        try db.insertChunk(
            id: "fallback-lapsed-kg-result",
            content: "Noa Domica fallback result from BrainBar database search",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )
        XCTAssertEqual(
            sqlite3_exec(
                db.dbHandle,
                """
                UPDATE kg_relations
                SET valid_until = '2025-05-24T00:00:00Z',
                    expired_at = NULL
                WHERE source_id = 'person-noa' AND target_id = 'company-domica'
                """,
                nil,
                nil,
                nil
            ),
            SQLITE_OK
        )

        let helper = RecordingHybridSearchClient()
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let text = try toolText(router.handle(toolCall(id: 174, name: "brain_search", arguments: [
            "query": "Noa Domica", "include_kg": true,
            "num_results": 3
        ])))

        XCTAssertFalse(text.contains("cto_of"), text)
        XCTAssertTrue(text.contains("fallback result"), text)
    }

    func testReadToolsUseReadonlyReadDatabaseWhenWriteHandleIsUnavailable() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-read-db-routing-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let setupDB = BrainDatabase(path: tempDB)
        try setupDB.insertChunk(
            id: "read-db-route-target",
            content: "Read database route target content",
            sessionId: "read-db-session",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 6,
            tags: "[\"readonly-route\"]"
        )
        try setupDB.insertEntity(id: "entity-readonly-person", type: "person", name: "ReadOnly Person")
        setupDB.close()

        let writeDB = BrainDatabase(path: tempDB)
        let readDB = BrainDatabase(
            path: tempDB,
            openConfiguration: .init(busyTimeoutMillis: 250, readOnly: true)
        )
        defer { readDB.close() }

        XCTAssertEqual(try sqlitePragma(handle: readDB.dbHandle, name: "query_only"), "1")
        XCTAssertEqual(try sqlitePragma(handle: readDB.dbHandle, name: "busy_timeout"), "250")
        writeDB.close()

        let router = MCPRouter(profile: "full")
        router.setDatabases(write: writeDB, read: readDB)

        let searchText = try toolText(router.handle(toolCall(id: 301, name: "brain_search", arguments: [
            "query": "read database route target",
            "num_results": 5,
            "agent_id": "force-swift-read-path"
        ])))
        XCTAssertTrue(searchText.contains("Read database route target content"), searchText)

        let recallText = try toolText(router.handle(toolCall(id: 302, name: "brain_recall", arguments: [
            "mode": "stats"
        ])))
        XCTAssertTrue(recallText.contains("Chunks: 1"), recallText)

        let entityText = try toolText(router.handle(toolCall(id: 303, name: "brain_entity", arguments: [
            "query": "ReadOnly Person"
        ])))
        XCTAssertTrue(entityText.contains("ReadOnly Person"), entityText)

        let personText = try toolText(router.handle(toolCall(id: 304, name: "brain_get_person", arguments: [
            "name": "ReadOnly Person"
        ])))
        XCTAssertTrue(personText.contains("ReadOnly Person"), personText)

        let expandText = try toolText(router.handle(toolCall(id: 305, name: "brain_expand", arguments: [
            "chunk_id": "read-db-route-target"
        ])))
        XCTAssertTrue(expandText.contains("brain_expand: read-db-route-target"), expandText)

        let tagsText = try toolText(router.handle(toolCall(id: 306, name: "brain_tags", arguments: [
            "query": "readonly"
        ])))
        XCTAssertTrue(tagsText.contains("readonly-route"), tagsText)
    }

    func testBrainExpandNeighbourIDsRoundTripWithoutPrefixCollisions() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-expand-ids-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let database = BrainDatabase(path: tempDB)
        defer { database.close() }
        let ids = ["0", "1", "2"].map { "rt-rollout--" + String(repeating: $0, count: 64) }
        for (index, id) in ids.enumerated() {
            try database.insertChunk(
                id: id, content: "Neighbour round-trip content \(index)",
                sessionId: "expand-neighbour-session", project: "brainlayer",
                contentType: "assistant_text", importance: 5
            )
        }
        let router = MCPRouter(profile: "full")
        router.setDatabase(database)
        let text = try toolText(router.handle(toolCall(id: 305, name: "brain_expand", arguments: [
            "chunk_id": ids[1], "before": 1, "after": 1
        ])))
        let renderedIDs = text.split(separator: "\n").compactMap { line -> String? in
            let prefix = "│  ["
            guard line.hasPrefix(prefix), let end = line.firstIndex(of: "]") else { return nil }
            return String(line.dropFirst(prefix.count).prefix(upTo: end))
        }
        XCTAssertEqual(renderedIDs, [ids[0], ids[2]])
        for (index, id) in renderedIDs.enumerated() {
            let expanded = try toolText(router.handle(toolCall(id: 306 + index, name: "brain_expand", arguments: [
                "chunk_id": id, "before": 0, "after": 0
            ])))
            XCTAssertTrue(expanded.contains("│ Neighbour round-trip content \(index * 2)"), expanded)
        }
    }

    /// #1824: agents' thinking is hidden from default brain_search, revealed only by an
    /// unadvertised opt-in (never brain-workers), and labelled wherever expand/recall show it.
    func testThinkingIsOptInOnBrainSearchAndLabelledInExpandAndRecall() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-thinking-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let database = BrainDatabase(path: tempDB)
        defer { database.close() }
        database.exec("ALTER TABLE chunks ADD COLUMN source_class TEXT")
        let rows = [
            ("thinking-said", "cli-agent"),
            ("thinking-thought", "agent-thinking"),
            ("thinking-worker", "brain-worker"),
        ]
        for (chunkID, sourceClass) in rows {
            try database.insertChunk(
                id: chunkID, content: "ThinkingOptInNeedle \(chunkID) body",
                sessionId: "thinking-session", project: "brainlayer",
                contentType: "assistant_text", importance: 5
            )
            database.exec("UPDATE chunks SET source_class = '\(sourceClass)' WHERE id = '\(chunkID)'")
        }
        let router = MCPRouter(profile: "full")
        router.setDatabase(database)
        func search(_ extra: [String: Any]) throws -> String {
            var arguments: [String: Any] = ["query": "ThinkingOptInNeedle", "num_results": 10]
            arguments.merge(extra) { _, new in new }
            return try toolText(router.handle(toolCall(id: 330, name: "brain_search", arguments: arguments)))
        }

        let byDefault = try search([:])
        XCTAssertTrue(byDefault.contains("thinking-said"), byDefault)
        XCTAssertFalse(byDefault.contains("thinking-thought"), byDefault)
        XCTAssertFalse(byDefault.contains("thinking-worker"), byDefault)

        let optedIn = try search(["include_hidden_source_classes": true])
        XCTAssertTrue(optedIn.contains("thinking-said"), optedIn)
        XCTAssertTrue(optedIn.contains("thinking-thought"), optedIn)
        XCTAssertFalse(optedIn.contains("thinking-worker"), optedIn)
        // Re-check R4: the opted-in thinking row is labelled; the said row is not.
        XCTAssertEqual(optedIn.components(separatedBy: "K: agent thinking, not said aloud").count, 2, optedIn)
        XCTAssertFalse(byDefault.contains("agent thinking"), byDefault)
        let exactThought = try search(["query": "thinking-thought", "include_hidden_source_classes": true])
        XCTAssertTrue(exactThought.contains("K: agent thinking, not said aloud"), exactThought)

        // Unadvertised: neither the schema nor the description names the switch.
        let tool = try XCTUnwrap(listedTools(router).first { ($0["name"] as? String) == "brain_search" })
        let schema = try XCTUnwrap(tool["inputSchema"] as? [String: Any])
        let properties = try XCTUnwrap(schema["properties"] as? [String: Any])
        XCTAssertNil(properties["include_hidden_source_classes"])
        XCTAssertFalse((tool["description"] as? String ?? "").contains("hidden"))

        let expanded = try toolText(router.handle(toolCall(id: 331, name: "brain_expand", arguments: [
            "chunk_id": "thinking-said", "before": 0, "after": 1
        ])))
        XCTAssertTrue(expanded.contains("[thinking-thought] (agent thinking, not said aloud) "), expanded)
        let expandedThought = try toolText(router.handle(toolCall(id: 332, name: "brain_expand", arguments: [
            "chunk_id": "thinking-thought", "before": 0, "after": 0
        ])))
        XCTAssertTrue(expandedThought.contains("Target (agent thinking, not said aloud)"), expandedThought)

        let recalled = try toolText(router.handle(toolCall(id: 333, name: "brain_recall", arguments: [
            "mode": "context", "session_id": "thinking-session"
        ])))
        XCTAssertEqual(recalled.components(separatedBy: "- Kind: agent thinking, not said aloud").count, 2, recalled)
    }

    func testBrainRecallAdvertisesOnlyImplementedModes() throws {
        let router = MCPRouter(profile: "full")
        let recall = try XCTUnwrap(listedTools(router).first { ($0["name"] as? String) == "brain_recall" })
        let schema = try XCTUnwrap(recall["inputSchema"] as? [String: Any])
        let properties = try XCTUnwrap(schema["properties"] as? [String: [String: Any]])
        XCTAssertEqual(properties["mode"]?["enum"] as? [String], ["context", "stats", "injections"])
        let description = try XCTUnwrap(recall["description"] as? String)
        XCTAssertTrue(description.contains("session_id"), description)
        XCTAssertTrue(description.contains("injection"), description)
        XCTAssertTrue(description.contains("stats"), description)
        XCTAssertFalse(description.contains("recent sessions"), description)
        let sessionDescription = try XCTUnwrap(properties["session_id"]?["description"] as? String)
        XCTAssertTrue(sessionDescription.contains("context"), sessionDescription)
        XCTAssertFalse(sessionDescription.contains("operations"), sessionDescription)
        XCTAssertFalse(sessionDescription.contains("summary"), sessionDescription)
    }

    func testBrainExpandReturnsFullTargetContentWhenSummaryExists() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-expand-full-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        let fullBody = "BEGIN-" + String(repeating: "complete target body ", count: 300) + "END-OF-FULL-CONTENT"
        XCTAssertGreaterThan(fullBody.count, 200)
        XCTAssertGreaterThan(fullBody.count, 4_000)

        try db.insertChunk(
            id: "expand-full-target",
            content: fullBody,
            sessionId: "expand-full-session",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )
        try sqliteExec(
            path: tempDB,
            sql: "UPDATE chunks SET summary = 'Short generated summary' WHERE id = 'expand-full-target'"
        )

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let expandText = try toolText(router.handle(toolCall(id: 307, name: "brain_expand", arguments: [
            "chunk_id": "expand-full-target"
        ])))

        XCTAssertTrue(expandText.contains(fullBody), expandText)
        XCTAssertTrue(expandText.contains("END-OF-FULL-CONTENT"), expandText)
        XCTAssertFalse(expandText.contains("\u{2502} Short generated summary"), expandText)
    }

    func testBrainStoreUsesServerSessionForExpandableOrderedContext() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-store-session-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let session = router.makePaletteSession()
        let contents = [
            "R1-C session context before",
            "R1-C session context target",
            "R1-C session context after",
        ]
        var chunkIDs: [String] = []

        for (index, content) in contents.enumerated() {
            let response = router.handle(
                toolCall(id: 320 + index, name: "brain_store", arguments: [
                    "content": content,
                    "project": "brainlayer",
                    "conversation_id": "client-forged-session",
                ]),
                session: session
            )
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertNil(result["isError"])
            let stored = try XCTUnwrap(result["_brainbarStoredChunk"] as? [String: Any])
            chunkIDs.append(try XCTUnwrap(stored["chunk_id"] as? String))
        }

        let expanded = try db.expandChunk(id: chunkIDs[1], before: 1, after: 1)
        let before = try XCTUnwrap(expanded["before_context"] as? [[String: Any]])
        let after = try XCTUnwrap(expanded["after_context"] as? [[String: Any]])
        XCTAssertEqual(before.map { $0["content"] as? String }, [contents[0]])
        XCTAssertEqual(after.map { $0["content"] as? String }, [contents[2]])

        let states = try chunkSessionStates(path: tempDB)
        XCTAssertEqual(states.map(\.content), contents)
        XCTAssertEqual(Set(states.compactMap(\.conversationID)).count, 1)
        XCTAssertEqual(states.compactMap(\.position), [0, 1, 2])
        XCTAssertFalse(states.contains { $0.conversationID == nil || $0.conversationID?.isEmpty == true })
        XCTAssertFalse(states.contains { $0.conversationID == "client-forged-session" })
    }

    /// Regression: brain_search(unread_only) marks messages delivered (a write).
    /// It must run on the writable connection, not the read-only read handle —
    /// otherwise markDelivered fails with `SQLite step failed: 8` (SQLITE_READONLY).
    func testUnreadSearchUsesWritableConnectionForMarkDelivered() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-unread-route-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let setupDB = BrainDatabase(path: tempDB)
        try setupDB.insertChunk(
            id: "unread-route-target",
            content: "Unread route target content about sockets",
            sessionId: "unread-session",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 6,
            tags: "[\"unread-route\"]"
        )
        setupDB.close()

        let writeDB = BrainDatabase(path: tempDB)
        let readDB = BrainDatabase(
            path: tempDB,
            openConfiguration: .init(busyTimeoutMillis: 250, readOnly: true)
        )
        defer { writeDB.close() }
        defer { readDB.close() }

        // Read handle is genuinely read-only; the old path attempted markDelivered
        // here and failed with SQLITE_READONLY.
        XCTAssertEqual(try sqlitePragma(handle: readDB.dbHandle, name: "query_only"), "1")

        let router = MCPRouter(profile: "full")
        router.setDatabases(write: writeDB, read: readDB)

        let response = router.handle(toolCall(id: 401, name: "brain_search", arguments: [
            "query": "sockets",
            "num_results": 5,
            "agent_id": "unread-route-agent",
            "unread_only": true,
        ]))

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"] as? Bool, "unread search must not error on a read-only read handle")
        let text = try toolText(response)
        XCTAssertFalse(text.contains("SQLite step failed"), text)
        XCTAssertTrue(text.contains("Unread route target content"), text)

        // markDelivered must have written through the writable connection.
        XCTAssertNotNil(try writeDB.subscription(agentID: "unread-route-agent"))
    }

    func testBrainSearchFallsBackToReadDatabaseWhenHybridHelperExceedsBudget() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-budget-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let writeDB = BrainDatabase(path: tempDB)
        defer { writeDB.close() }
        try writeDB.insertChunk(
            id: "hybrid-budget-fallback",
            content: "Hybrid budget fallback content from Swift read database",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )
        let readDB = BrainDatabase(
            path: tempDB,
            openConfiguration: .init(busyTimeoutMillis: 250, readOnly: true)
        )
        defer { readDB.close() }

        let helper = RecordingHybridSearchClient(
            response: HybridSearchResponse(text: "slow helper should not win"),
            delay: 0.50
        )
        let router = MCPRouter(profile: "full", hybridSearchClient: helper, hybridSearchBudget: 0.05)
        router.setDatabases(write: writeDB, read: readDB)

        let started = Date()
        let response = router.handle(toolCall(id: 307, name: "brain_search", arguments: [
            "query": "hybrid budget fallback",
            "num_results": 5
        ]))
        let elapsed = Date().timeIntervalSince(started)

        XCTAssertLessThan(elapsed, 0.25)
        XCTAssertEqual(helper.requests.count, 1)
        let text = try toolText(response)
        XCTAssertTrue(text.contains("Hybrid budget fallback content"), text)
        XCTAssertFalse(text.contains("slow helper should not win"), text)
    }

    func testBrainSearchDoesNotCallHybridHelperBeforeItIsReady() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-hybrid-not-ready-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertChunk(
            id: "hybrid-not-ready-fallback",
            content: "Hybrid not ready fallback content from Swift database",
            sessionId: "s1",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 7
        )

        let helper = RecordingHybridSearchClient(
            response: HybridSearchResponse(text: "helper should not be called while warming")
        )
        helper.ready = false
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)

        let response = router.handle(toolCall(id: 308, name: "brain_search", arguments: [
            "query": "hybrid not ready fallback",
            "num_results": 5
        ]))

        XCTAssertEqual(helper.requests.count, 0)
        XCTAssertEqual(helper.warmStarts, 1)
        let text = try toolText(response)
        XCTAssertTrue(text.contains("Hybrid not ready fallback content"), text)
        XCTAssertFalse(text.contains("helper should not be called while warming"), text)
    }

    func testBrainSearchUnreadOnlyStaysOnBrainBarQueuePathWhenHybridHelperExists() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-unread-helper-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "read-1", content: "Agent message already delivered", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"agent-message\"]")
        try db.insertChunk(id: "unread-1", content: "Agent message still unread", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"agent-message\"]")
        _ = try db.upsertSubscription(agentID: "agent-1", tags: ["agent-message"])
        guard let readSeq = try db.chunkRowID(forChunkID: "read-1") else {
            XCTFail("expected read-1 rowid")
            return
        }
        try db.acknowledge(agentID: "agent-1", seq: readSeq)

        let helper = RecordingHybridSearchClient(
            response: HybridSearchResponse(text: "helper should not be called")
        )
        let router = MCPRouter(profile: "full", hybridSearchClient: helper)
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 18,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": [
                    "query": "agent message",
                    "subscriber_id": "agent-1",
                    "unread_only": true
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("Agent message still unread"), "Unread queue searches must preserve BrainBar subscriber cursor behavior.")
        XCTAssertTrue(text.contains("unread-1"), "Compact results retain canonical chunk IDs")
        XCTAssertEqual(helper.requests.count, 0)
    }

    func testBrainMaintenanceRebuildTrigramToolReturnsProgressMetadata() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-maintenance-\(UUID().uuidString).db"
        defer {
            removeBrainBarTestDatabase(tempDB)
            try? FileManager.default.removeItem(atPath: tempDB + "-wal")
            try? FileManager.default.removeItem(atPath: tempDB + "-shm")
        }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        for index in 0..<30 {
            try db.insertChunk(id: "mcp-trigram-\(index)", content: "MCP trigram maintenance fixture \(index)", sessionId: "mcp", project: "brainlayer", contentType: "assistant_text", importance: 5)
        }
        try sqliteExec(path: tempDB, sql: "DELETE FROM chunks_fts_trigram")

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": [
                "name": "brain_maintenance_rebuild_trigram",
                "arguments": ["batch_size": 1]
            ]
        ])

        let result = response["result"] as? [String: Any]
        XCTAssertNotEqual(result?["isError"] as? Bool, true)
        let progress = result?["progress"] as? [String: Any]
        XCTAssertEqual(progress?["state"] as? String, "done")
        XCTAssertEqual(progress?["processed"] as? Int, 30)
        XCTAssertEqual(progress?["total"] as? Int, 30)
        let events = result?["events"] as? [[String: Any]] ?? []
        XCTAssertLessThanOrEqual(events.count, 25)
        XCTAssertEqual(events.last?["state"] as? String, "done")
    }

    func testBrainMaintenanceRebuildTrigramCancelReturnsBeforeSchemaWrites() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-maintenance-cancel-\(UUID().uuidString).db"
        defer {
            removeBrainBarTestDatabase(tempDB)
            try? FileManager.default.removeItem(atPath: tempDB + "-wal")
            try? FileManager.default.removeItem(atPath: tempDB + "-shm")
        }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try sqliteExec(path: tempDB, sql: "DROP TABLE IF EXISTS chunks_fts_trigram")

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": [
                "name": "brain_maintenance_rebuild_trigram",
                "arguments": ["cancel": true]
            ]
        ])

        let result = response["result"] as? [String: Any]
        XCTAssertNotEqual(result?["isError"] as? Bool, true)
        let progress = result?["progress"] as? [String: Any]
        XCTAssertEqual(progress?["state"] as? String, "cancelled")
        XCTAssertEqual(progress?["processed"] as? Int, 0)
        XCTAssertEqual(progress?["total"] as? Int, 0)
        XCTAssertFalse(try db.tableExists("chunks_fts_trigram"))
    }

    func testToolsCallUnknownToolReturnsError() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": [
                "name": "nonexistent_tool",
                "arguments": [:] as [String: Any]
            ]
        ]

        let response = router.handle(request)
        let error = response["error"] as? [String: Any]

        XCTAssertNotNil(error, "Unknown tool should return JSON-RPC error")
        XCTAssertEqual(error?["code"] as? Int, -32601, "Should be method-not-found error")
        XCTAssertEqual(error?["message"] as? String, "Unknown tool: nonexistent_tool")
    }

    func testBrainDigestRejectsOversizedContentAtSchemaLayer() throws {
        let router = MCPRouter(profile: "full")
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": [
                "name": "brain_digest",
                "arguments": [
                    "content": String(repeating: "x", count: 200_001)
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        let text = try XCTUnwrap(content.first?["text"] as? String)

        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertTrue(text.contains("Schema validation error"))
        XCTAssertTrue(text.contains("content length 200001 exceeds maxLength 200000"))
    }

    func testBrainDigestSchemaExposesProjectAndTitle() throws {
        let router = MCPRouter(profile: "full")
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/list"
        ])
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        let tools = try XCTUnwrap(result["tools"] as? [[String: Any]])
        let digest = try XCTUnwrap(tools.first(where: { $0["name"] as? String == "brain_digest" }))
        let schema = try XCTUnwrap(digest["inputSchema"] as? [String: Any])
        let properties = try XCTUnwrap(schema["properties"] as? [String: Any])
        XCTAssertNotNil(properties["content"], "digest schema must expose content")
        XCTAssertNotNil(properties["project"], "digest schema must expose project")
        XCTAssertNotNil(properties["title"], "digest schema must expose title")
        let required = schema["required"] as? [String] ?? []
        XCTAssertEqual(required, ["content"], "only content should be required")
    }

    func testBrainDigestHandlerScopesChunkToProject() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-digest-scope-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try db.insertEntity(id: "project-brainlayer", type: "project", name: "BrainLayer")

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": [
                "name": "brain_digest",
                "arguments": [
                    "content": "Noa Example discussed BrainLayer architecture. The project uses SQLite and Swift for a fast retrieval pipeline.",
                    "project": "gen16-router-scope"
                ] as [String: Any]
            ] as [String: Any]
        ])
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"] as? Bool)

        let scoped = try db.search(query: "BrainLayer architecture", limit: 10, project: "gen16-router-scope")
        XCTAssertFalse(scoped.isEmpty, "Digested chunk should be findable under the project passed to brain_digest")

        // A known canonical entity should be reused and linked by the digest.
        let entity = try db.lookupEntity(query: "BrainLayer")
        XCTAssertEqual(entity?["entity_id"] as? String, "project-brainlayer")
    }

    func testBrainDigestStoresTheFullInputContent() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-digest-full-content-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        let input = "DIGEST-CUTOFF " + String(repeating: "é", count: 677) + " FULL-TAIL"
        XCTAssertEqual(input.count, 701)
        XCTAssertGreaterThan(input.utf8.count, input.count)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": [
                "name": "brain_digest",
                "arguments": ["content": input]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"] as? Bool)
        XCTAssertEqual(result["content_integrity"] as? String, "verified")
        XCTAssertEqual(result["expected_characters"] as? Int, input.count)
        XCTAssertEqual(result["stored_characters"] as? Int, input.count)
        XCTAssertEqual(result["expected_bytes"] as? Int, input.utf8.count)
        XCTAssertEqual(result["stored_bytes"] as? Int, input.utf8.count)
        let matches = try db.search(query: "DIGEST-CUTOFF", limit: 1)
        let stored = try XCTUnwrap(matches.first?["content"] as? String)
        XCTAssertEqual(stored.count, input.count, "brain_digest stored \(stored.count) characters from a \(input.count)-character input")
        XCTAssertEqual(stored, input)
    }

    func testBrainDigestRejectsTruncatedStoredContent() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-digest-truncation-rejection-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try sqliteExec(
            path: tempDB,
            sql: """
            CREATE TRIGGER truncate_digest_after_insert
            AFTER INSERT ON chunks
            WHEN NEW.source = 'digest'
            BEGIN
                UPDATE chunks
                SET content = substr(NEW.content, 1, 500) || '...', char_count = 503
                WHERE rowid = NEW.rowid;
            END;
            """
        )

        let input = "DIGEST-TRUNCATION " + String(repeating: "é", count: 700) + " FULL-TAIL"
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": [
                "name": "brain_digest",
                "arguments": ["content": input]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertTrue(
            try db.search(query: "DIGEST-TRUNCATION", limit: 10).isEmpty,
            "A digest whose persisted content differs from its input must roll back"
        )
    }

    func testBrainDigestFailsClosedWhenStoredContentCannotBeRead() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-digest-unreadable-content-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try sqliteExec(
            path: tempDB,
            sql: """
            CREATE TRIGGER remove_digest_after_insert
            AFTER INSERT ON chunks
            WHEN NEW.source = 'digest'
            BEGIN
                DELETE FROM chunks WHERE rowid = NEW.rowid;
            END;
            """
        )

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": [
                "name": "brain_digest",
                "arguments": ["content": String(repeating: "digest integrity check ", count: 40)]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true)
        let contentBlocks = try XCTUnwrap(result["content"] as? [[String: Any]])
        let errorText = try XCTUnwrap(contentBlocks.first?["text"] as? String)
        XCTAssertTrue(errorText.contains("Stored content integrity check failed"))
        XCTAssertTrue(try db.search(query: "integrity", limit: 10).isEmpty)
    }

    func testBrainDigestRejectsEmbeddedNullSuffixInStoredContent() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-digest-null-suffix-rejection-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }
        try sqliteExec(
            path: tempDB,
            sql: """
            CREATE TRIGGER append_null_suffix_to_digest
            AFTER INSERT ON chunks
            WHEN NEW.source = 'digest'
            BEGIN
                UPDATE chunks
                SET content = NEW.content || char(0) || 'CORRUPT-SUFFIX'
                WHERE rowid = NEW.rowid;
            END;
            """
        )

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": [
                "name": "brain_digest",
                "arguments": ["content": String(repeating: "digest raw byte check ", count: 40)]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true)
        XCTAssertTrue(
            try db.search(query: "digest", limit: 10).isEmpty,
            "A digest with an appended embedded-NUL suffix must roll back"
        )
    }

    func testBrainSubscribeToolIsServerHandled() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": [
                "name": "brain_subscribe",
                "arguments": [
                    "subscriber_id": "agent-1",
                    "tags": ["agent-message"]
                ] as [String: Any]
            ]
        ]

        let response = router.handle(request)
        let result = response["result"] as? [String: Any]
        XCTAssertEqual(result?["isError"] as? Bool, true)
    }

    func testBrainUnsubscribeToolIsServerHandled() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": [
                "name": "brain_unsubscribe",
                "arguments": [
                    "subscriber_id": "agent-1"
                ] as [String: Any]
            ]
        ]

        let response = router.handle(request)
        let result = response["result"] as? [String: Any]
        XCTAssertEqual(result?["isError"] as? Bool, true)
    }

    func testBrainAckToolIsServerHandled() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": [
                "name": "brain_ack",
                "arguments": [
                    "agent_id": "agent-1",
                    "seq": 42
                ] as [String: Any]
            ]
        ]

        let response = router.handle(request)
        let result = response["result"] as? [String: Any]
        XCTAssertEqual(result?["isError"] as? Bool, true)
    }

    // MARK: - Unknown method

    func testUnknownMethodReturnsError() throws {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 6,
            "method": "unknown/method",
        ]

        let response = router.handle(request)
        let error = response["error"] as? [String: Any]

        XCTAssertNotNil(error)
        XCTAssertEqual(error?["code"] as? Int, -32601)
    }

    // MARK: - brain_search with filters (H3)

    func testBrainSearchPassesProjectFilter() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-filter-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "f-1", content: "Socket handling code", sessionId: "s1", project: "brainbar", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "f-2", content: "Socket connection code", sessionId: "s2", project: "other-proj", contentType: "assistant_text", importance: 5)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "socket", "project": "brainbar"] as [String: Any]
            ] as [String: Any]
        ])

        // Result is now formatted text, not raw JSON
        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.hasPrefix("## "), "Should contain markdown header")
        XCTAssertTrue(text.contains("Socket handling code"), "Should contain the brainbar project chunk content")
        XCTAssertFalse(text.contains("Socket connection code"), "Should not contain other project chunk")
        XCTAssertTrue(text.contains("f-1"), "Compact results retain canonical chunk IDs")
    }

    func testBrainSearchFullDetailExposesChunkID() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-detail-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "detail-1", content: "Socket handling code", sessionId: "s1", project: "brainbar", contentType: "assistant_text", importance: 5)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "socket", "project": "brainbar", "detail": "full"] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.hasPrefix("## "), "Should contain markdown header")
        XCTAssertTrue(text.contains("Socket handling code"), "Should contain chunk content")
        XCTAssertTrue(text.contains("- ID: detail-1"), "full detail must expose chunk_id for chaining")
    }

    func testBrainSearchPassesImportanceMinFilter() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-imp-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "i-1", content: "Critical security finding", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 9)
        try db.insertChunk(id: "i-2", content: "Security review notes", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 3)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "security", "importance_min": 7] as [String: Any]
            ] as [String: Any]
        ])

        // Result is now formatted text, not raw JSON
        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.hasPrefix("## "), "Should contain markdown header")
        XCTAssertTrue(text.contains("Critical security finding"), "Should contain the high-importance chunk content")
        XCTAssertFalse(text.contains("Security review notes"), "Should not contain low-importance chunk")
        XCTAssertTrue(text.contains("i-1"), "Compact results retain canonical chunk IDs")
    }

    func testBrainSearchPassesSourceFilter() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-source-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        _ = try db.store(content: "Sagit meeting notes", tags: ["meeting"], importance: 6, source: "whatsapp")
        _ = try db.store(content: "Sagit meeting notes", tags: ["meeting"], importance: 6, source: "youtube")

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "Sagit meeting", "source": "whatsapp"] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("Sagit meeting notes"))
        XCTAssertTrue(text.contains("1/1"), "Only one matching source should be returned")
    }

    func testBrainSearchSourceAllKeepsKGAugmentation() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-source-all-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertEntity(id: "person-sagit", type: "person", name: "Sagit Stern", metadata: "{}")
        try db.insertEntity(id: "project-techgym", type: "project", name: "TechGym", metadata: "{}")
        try db.insertRelation(sourceId: "person-sagit", targetId: "project-techgym", relationType: "lectures_at")
        try db.insertChunk(
            id: "kg-search-target",
            content: "Sagit Stern delivered the TechGym lecture about retrieval quality.",
            sessionId: "s1",
            project: "test",
            contentType: "assistant_text",
            importance: 8
        )

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 26,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "Sagit Stern TechGym", "source": "all", "include_kg": true] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("## Entity: Sagit Stern"))
        XCTAssertTrue(text.contains("lectures_at: TechGym"))
        XCTAssertTrue(text.contains("Sagit Stern delivered the TechGym lecture"))
        XCTAssertTrue(text.contains("kg-search-ta"), "Compact results retain canonical chunk IDs")
    }

    func testReadAnswerArchivedNameShowsOwnCardAndMemories() throws {
        let path = brainBarTestTemporaryPath() + "archived-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "a", type: "person", name: "Ben")
        try db.insertEntity(id: "b", type: "person", name: "Benjamin")
        try db.insertChunk(id: "memo", content: "Ben worked here", sessionId: "s", project: "p",
                           contentType: "user_message", importance: 5)
        try db.linkEntityChunk(entityId: "a", chunkId: "memo")
        db.exec("ALTER TABLE kg_entities ADD COLUMN status TEXT DEFAULT 'active'")
        db.exec("UPDATE kg_entities SET status='archived' WHERE id='a'")
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        for (tool, key) in [("brain_entity", "query"), ("brain_get_person", "name")] {
            let text = try toolText(router.handle(toolCall(id: 1, name: tool, arguments: [key: "Ben"])))
            XCTAssertTrue(text.hasPrefix("## Entity: Ben (archived)"), text)
            if tool == "brain_get_person" { XCTAssertTrue(text.contains("Ben worked here"), text) }
        }
    }

    func testReadAnswerRelationDirectionOnBothCards() throws {
        let path = brainBarTestTemporaryPath() + "directions-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "a", type: "person", name: "Ada")
        try db.insertEntity(id: "b", type: "person", name: "Ben")
        try db.insertRelation(sourceId: "a", targetId: "b", relationType: "manages")
        try db.insertRelation(sourceId: "b", targetId: "a", relationType: "manages")
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        for (tool, key) in [("brain_entity", "query"), ("brain_get_person", "name")] {
            let text = try toolText(router.handle(toolCall(id: 1, name: tool, arguments: [key: "Ben"])))
            XCTAssertTrue(text.contains("- Ada manages Ben"), text)
            XCTAssertEqual(text.components(separatedBy: "- manages: Ada").count, 2, text)
        }
    }

    func testBrainEntityUsesPythonSimpleEntityStructure() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-entity-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertEntity(
            id: "proj-1",
            type: "project",
            name: "BrainLayer",
            metadata: #"{"language":"Swift","owner":"Noa"}"#
        )
        try db.insertEntity(id: "tool-1", type: "tool", name: "Claude Code")
        try db.insertRelation(sourceId: "proj-1", targetId: "tool-1", relationType: "used_by")

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": [
                "name": "brain_entity",
                "arguments": ["query": "BrainLayer"] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("## Entity: BrainLayer"))
        XCTAssertTrue(text.contains("### KG Facts"))
        XCTAssertTrue(text.contains("used_by: Claude Code"))
        XCTAssertFalse(text.contains("### Recent context"))
    }

    func testReadAnswerProjectCountExcludesEmptyNames() throws {
        let path = brainBarTestTemporaryPath() + "projects-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let request = toolCall(id: 1, name: "brain_recall", arguments: ["mode": "stats"])
        for index in 0...13 {
            try db.insertChunk(id: "m\(index)", content: "Note \(index)", sessionId: "s",
                               project: index == 0 ? "" : "p\(index)", contentType: "note", importance: 5)
            if index == 12 {
                XCTAssertFalse(try toolText(router.handle(request)).contains("12 of"))
            }
        }
        let text = try toolText(router.handle(request))
        XCTAssertTrue(text.contains("12 of 13"), text)
        XCTAssertFalse(text.contains("p9"), text)
    }

    func testReadAnswerTagLimitOffersNarrowerQueryOnlyWhenCut() throws {
        let path = brainBarTestTemporaryPath() + "tags-limit-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        func tags(_ query: String) throws -> String {
            try toolText(router.handle(toolCall(id: 1, name: "brain_tags", arguments: ["query": query])))
        }
        let names = (1...50).map { String(format: "release-%02d", $0) }
        let json = String(decoding: try JSONEncoder().encode(names), as: UTF8.self)
        try db.insertChunk(id: "first", content: "First", sessionId: "s", project: "p",
                           contentType: "note", importance: 5, tags: json)
        XCTAssertFalse(try tags("release-").contains("more"))
        try db.insertChunk(id: "last", content: "Last", sessionId: "s", project: "p",
                           contentType: "note", importance: 5, tags: #"["release-51"]"#)
        let text = try tags("release-")
        XCTAssertTrue(text.contains("more") && text.contains("query"))
        XCTAssertTrue(text.contains("release-50"))
        XCTAssertFalse(text.contains("release-51"))
        XCTAssertTrue(try tags("release-51").contains("release-51 (1)"))
    }

    func testBrainRecallStatsIncludesProjectAndTypeLists() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-stats-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "s-1", content: "Search result one", sessionId: "session-1", project: "brainlayer", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "s-2", content: "Search result two", sessionId: "session-2", project: "orchestrator", contentType: "user_message", importance: 4)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": [
                "name": "brain_recall",
                "arguments": ["mode": "stats"] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("BrainLayer Stats"))
        XCTAssertTrue(text.contains("Projects: brainlayer, orchestrator"))
        XCTAssertTrue(text.contains("Types: assistant_text, user_message"))
    }

    func testBrainRecallRejectsUnsupportedModes() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-recall-rejected-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let database = BrainDatabase(path: tempDB)
        defer { database.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabase(database)
        for mode in ["summary", "sessions", "operations", "plan", "bogus"] {
            let rejected = router.handle(toolCall(id: 141, name: "brain_recall", arguments: ["mode": mode]))
            let result = try XCTUnwrap(rejected["result"] as? [String: Any])
            let content = try XCTUnwrap(result["content"] as? [[String: Any]])
            let text = try XCTUnwrap(content.first?["text"] as? String)
            XCTAssertEqual(result["isError"] as? Bool, true, mode)
            XCTAssertTrue(text.contains("Schema validation error: mode must be one of"), text)
            XCTAssertFalse(text.contains("BrainLayer Stats"), text)
        }
    }

    func testBrainRecallStatsDoesNotReadGraph() throws {
        let path = brainBarTestTemporaryPath() + "stats-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertChunk(id: "1", content: "note", sessionId: "s", project: "p", contentType: "note", importance: 5)
        let expected = TextFormatter.formatStats(StatsResult(payload: try db.recallStats()))
        db.exec("ALTER TABLE kg_relations RENAME TO unavailable_relations")
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let text = try toolText(router.handle(toolCall(id: 140, name: "brain_recall", arguments: ["mode": "stats"])))
        XCTAssertEqual(Array(text.utf8), Array(expected.utf8))
    }

    func testBrainRecallWorkingModesPreserveResponseContracts() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-recall-fallback-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(
            id: "recall-context-target",
            content: "Context result must keep its dedicated response",
            sessionId: "recall-session",
            project: "brainlayer",
            contentType: "assistant_text",
            importance: 5
        )
        db.recordInjectionEvent(
            sessionID: "recall-session",
            query: "injection response must stay unchanged",
            chunkIDs: ["recall-context-target"],
            tokenCount: 12,
            timestamp: "2026-09-07T12:00:00.000Z"
        )

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let fallbackNoticeFragment = "is not implemented by the served BrainBar handler; returned stats instead."
        func recall(_ arguments: [String: Any]) throws -> String {
            try toolText(router.handle(toolCall(id: 140, name: "brain_recall", arguments: arguments)))
        }

        for arguments in [
            ["mode": "context"],
            ["mode": "context", "session_id": ""],
        ] {
            let text = try recall(arguments)
            XCTAssertTrue(text.contains("BrainLayer Stats"), text)
            XCTAssertTrue(text.contains("brain_recall mode \"context\" requires session_id; returned stats instead."), text)
        }

        let explicitStats = try recall(["mode": "stats"])
        let defaultStats = try recall([:])
        XCTAssertEqual(defaultStats, explicitStats)
        XCTAssertFalse(explicitStats.contains(fallbackNoticeFragment), explicitStats)

        let injections = try recall(["mode": "injections", "session_id": "recall-session"])
        XCTAssertTrue(injections.contains("injection response must stay unchanged"), injections)
        XCTAssertFalse(injections.contains(fallbackNoticeFragment), injections)

        let context = try recall(["mode": "context", "session_id": "recall-session"])
        XCTAssertTrue(context.contains("Context result must keep its dedicated response"), context)
        XCTAssertFalse(context.contains(fallbackNoticeFragment), context)
    }

    func testBrainRecallInjectionsReturnsRecentEvents() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-injections-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.recordInjectionEvent(
            sessionID: "claude-session-9",
            query: "voicebar sleep recovery",
            chunkIDs: ["chunk-a", "chunk-b"],
            tokenCount: 91,
            timestamp: "2026-03-31T04:03:00.000Z"
        )

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": [
                "name": "brain_recall",
                "arguments": ["mode": "injections", "session_id": "claude-session-9"] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.contains("claude-session-9"))
        XCTAssertTrue(text.contains("voicebar sleep recovery"))
        XCTAssertTrue(text.contains("chunk-a"))
        XCTAssertTrue(text.contains("91"))
    }

    func testBrainSearchUnreadOnlyFiltersAckedChunksByCursor() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-unread-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "read-1", content: "Agent message already delivered", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"agent-message\"]")
        try db.insertChunk(id: "unread-1", content: "Agent message still unread", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 5, tags: "[\"agent-message\"]")
        _ = try db.upsertSubscription(agentID: "agent-1", tags: ["agent-message"])
        guard let readSeq = try db.chunkRowID(forChunkID: "read-1") else {
            XCTFail("expected read-1 rowid")
            return
        }
        try db.acknowledge(agentID: "agent-1", seq: readSeq)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": [
                    "query": "agent message",
                    "subscriber_id": "agent-1",
                    "unread_only": true
                ] as [String: Any]
            ] as [String: Any]
        ])

        // Result is now formatted text, not raw JSON
        let result = response["result"] as? [String: Any]
        let content = result?["content"] as? [[String: Any]]
        let text = content?.first?["text"] as? String ?? ""

        XCTAssertTrue(text.hasPrefix("## "), "Should contain markdown header")
        XCTAssertTrue(text.contains("Agent message still unread"), "Should contain the unread chunk content")
        XCTAssertTrue(text.contains("unread-1"), "Compact results retain canonical chunk IDs")
        XCTAssertTrue(text.contains("ID|score|project|date|source"), "Should label compact result columns")
    }

    func testArchiveMalformedMetadataRefusesOnlyWithReason() throws {
        let path = brainBarTestTemporaryPath() + "malformed-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertChunk(id: "old", content: "estimate", sessionId: "s", project: "p",
                           contentType: "assistant_text", importance: 5)
        try sqliteExec(path: path, sql: "UPDATE chunks SET metadata='{broken'")
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let request = toolCall(id: 1, name: "brain_archive", arguments: ["chunk_id": "old", "reason": "obsolete"])
        let result = try XCTUnwrap(router.handle(request)["result"] as? [String: Any])
        XCTAssertEqual(result["isError"] as? Bool, true)
        let text = try XCTUnwrap((result["content"] as? [[String: Any]])?.first?["text"] as? String)
        XCTAssertTrue(text.contains("cannot add archive reason"), text)
        XCTAssertNil(try db.getChunk(id: "old")?["archived_at"] as? String)
        XCTAssertEqual(try chunkMetadata(path: path, content: "estimate"), "{broken")
        XCTAssertTrue(try db.archiveChunk(id: "old"))
        XCTAssertNotNil(try db.getChunk(id: "old")?["archived_at"] as? String)
        XCTAssertEqual(try chunkMetadata(path: path, content: "estimate"), "{broken")
    }

    func testArchiveKeepsScrubbedReasonForExpansion() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("archive.db").path
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        try db.insertChunk(id: "old", content: "estimate", sessionId: "s", project: "p", contentType: "assistant_text", importance: 5)
        try sqliteExec(path: path, sql: #"UPDATE chunks SET metadata='{"prior":42}'"#)
        let expand = toolCall(id: 1, name: "brain_expand", arguments: ["chunk_id": "old"])
        XCTAssertFalse(try toolText(router.handle(expand)).contains("Archive reason"))
        let token = "ghp_" + String(repeating: "0", count: 36)
        let request = toolCall(id: 2, name: "brain_archive", arguments: ["chunk_id": "old", "reason": "obsolete \(token)"])
        try sqliteExec(path: path, sql: """
            CREATE TRIGGER reject_reason BEFORE UPDATE OF metadata ON chunks BEGIN
                SELECT RAISE(ABORT, 'fixture');
            END;
            """)
        XCTAssertEqual((router.handle(request)["result"] as? [String: Any])?["isError"] as? Bool, true)
        XCTAssertNil(try db.getChunk(id: "old")?["archived_at"] as? String)
        try sqliteExec(path: path, sql: "DROP TRIGGER reject_reason")
        let receipt = try toolText(router.handle(request))
        let expanded = try toolText(router.handle(expand))
        let metadata = try XCTUnwrap(try chunkMetadata(path: path, content: "estimate"))
        for text in [receipt, expanded, metadata] {
            XCTAssertFalse(text.contains(token))
            XCTAssertTrue(text.contains("obsolete [REDACTED:github]"))
        }
        let fields = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(metadata.utf8)) as? [String: Any])
        XCTAssertEqual(fields["prior"] as? Int, 42)
        XCTAssertEqual(fields["archive_reason"] as? String, "obsolete [REDACTED:github]")
        XCTAssertNotNil(try db.getChunk(id: "old")?["archived_at"] as? String)

        PersonalNumberMask.enabledForTesting = true
        defer { PersonalNumberMask.enabledForTesting = nil }
        let maskedRequest = toolCall(id: 3, name: "brain_archive",
            arguments: ["chunk_id": "old", "reason": "Bank account 12345678 is obsolete"])
        for text in [try toolText(router.handle(maskedRequest)), try toolText(router.handle(expand))] {
            XCTAssertTrue(text.contains("Bank account [personal-number] is obsolete"))
            XCTAssertFalse(text.contains("12345678"))
        }
        try sqliteExec(path: path, sql: "UPDATE chunks SET metadata='[]', archived_at=NULL")
        XCTAssertThrowsError(try db.archiveChunk(id: "old", reason: "keep the array"))
        XCTAssertNil(try db.getChunk(id: "old")?["archived_at"] as? String)
        XCTAssertEqual(try chunkMetadata(path: path, content: "estimate"), "[]")
        XCTAssertTrue(try db.archiveChunk(id: "old"))
        XCTAssertFalse(try toolText(router.handle(expand)).contains("Archive reason"))
    }

    func testBrainArchiveHidesChunkFromDefaultSearch() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-archive-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "archive-target", content: "Archive this stale memory", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let archiveResponse = router.handle([
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": [
                "name": "brain_archive",
                "arguments": ["chunk_id": "archive-target", "reason": "stale"] as [String: Any]
            ] as [String: Any]
        ])

        let archiveText = ((archiveResponse["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(archiveText.contains("archived"))

        let searchResponse = router.handle([
            "jsonrpc": "2.0",
            "id": 18,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "Archive this stale memory"] as [String: Any]
            ] as [String: Any]
        ])

        let searchText = ((searchResponse["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(searchText.contains("No results found"))
    }

    func testBrainSupersedeHidesOldChunkAndKeepsReplacement() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-supersede-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertChunk(id: "old-chunk", content: "TechGym guidance old version", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "new-chunk", content: "TechGym guidance new version", sessionId: "s2", project: "test", contentType: "assistant_text", importance: 9)
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let supersedeResponse = router.handle([
            "jsonrpc": "2.0",
            "id": 19,
            "method": "tools/call",
            "params": [
                "name": "brain_supersede",
                "arguments": [
                    "old_chunk_id": "old-chunk",
                    "new_chunk_id": "new-chunk"
                ] as [String: Any]
            ] as [String: Any]
        ])

        let supersedeText = ((supersedeResponse["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(supersedeText.contains("superseded"))

        let oldSearch = router.handle([
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "old-chunk"] as [String: Any]
            ] as [String: Any]
        ])
        let oldText = ((oldSearch["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(oldText.contains("No results found"))

        let newSearch = router.handle([
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": [
                "name": "brain_search",
                "arguments": ["query": "new-chunk"] as [String: Any]
            ] as [String: Any]
        ])
        let newText = ((newSearch["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(newText.contains("new-chunk"))
    }

    func testReadAnswerPersonContextRanksLiteralContentAndSummaryWithoutFiltering() throws {
        let path = brainBarTestTemporaryPath() + "context-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "b", type: "person", name: "Ben")
        let notes = ["budget for renewal", "rateXA", "rate%_", "summary only"]
        for (index, note) in notes.enumerated() {
            try db.insertChunk(id: "m\(index)", content: note, sessionId: "s", project: "p",
                               contentType: "note", importance: 5)
            try db.linkEntityChunk(entityId: "b", chunkId: "m\(index)", relevance: 1 - Double(index) / 10)
        }
        db.exec("UPDATE chunks SET summary='rate%_' WHERE id='m3'")
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        func memories(_ context: String, _ limit: Int) throws -> [String] {
            let text = try toolText(router.handle(toolCall(id: 1, name: "brain_get_person", arguments: [
                "name": "Ben", "context": context, "num_memories": limit
            ])))
            return text.components(separatedBy: "\n").filter { $0.hasPrefix("- ") }.map { String($0.dropFirst(2)) }
        }
        XCTAssertEqual(try memories("renewal budget", 4), notes)
        XCTAssertEqual(try memories("RATE%_", 3), ["rate%_", "summary only", "budget for renewal"])
        XCTAssertEqual(try memories("rate_", 2), Array(notes.prefix(2)))
        XCTAssertEqual(try memories("%", 1), ["rate%_"])
    }

    func testReadAnswerPersonDisclosesOmittedMemoriesWithinRequestedLimit() throws {
        let path = brainBarTestTemporaryPath() + "person-limit-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(path) }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        try db.insertEntity(id: "b", type: "person", name: "Ben")
        for index in 1...51 {
            try db.insertChunk(id: "m\(index)", content: "Note \(index)", sessionId: "s", project: "p",
                               contentType: "note", importance: 5)
            try db.linkEntityChunk(entityId: "b", chunkId: "m\(index)")
        }
        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        func card(_ count: Int) throws -> String {
            try toolText(router.handle(toolCall(id: 1, name: "brain_get_person", arguments: [
                "name": "Ben", "num_memories": count
            ])))
        }
        XCTAssertFalse(try card(5).contains("more"))
        XCTAssertTrue(try card(10).contains("5 more"))
        XCTAssertTrue(try card(51).contains("45 more"))
    }

    func testBrainGetPersonReturnsRelationsAndMemories() throws {
        let tempDB = brainBarTestTemporaryPath() + "brainbar-person-\(UUID().uuidString).db"
        defer { removeBrainBarTestDatabase(tempDB) }
        let db = BrainDatabase(path: tempDB)
        defer { db.close() }

        try db.insertEntity(id: "person-sagit", type: "person", name: "Sagit Stern", metadata: #"{"role":"Founder","preferences":{"topic":"TechGym"}}"#)
        try db.insertEntity(id: "project-techgym", type: "project", name: "TechGym", metadata: "{}")
        try db.insertRelation(sourceId: "person-sagit", targetId: "project-techgym", relationType: "lectures_at")
        try db.insertChunk(id: "mem-sagit-1", content: "Sagit Stern gave the TechGym lecture about search ranking.", sessionId: "s1", project: "test", contentType: "assistant_text", importance: 8)
        try db.linkEntityChunk(entityId: "person-sagit", chunkId: "mem-sagit-1", relevance: 0.9)

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": [
                "name": "brain_get_person",
                "arguments": ["name": "Sagit Stern", "num_memories": 5] as [String: Any]
            ] as [String: Any]
        ])

        let text = ((response["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
        XCTAssertTrue(text.contains("Entity:"))
        XCTAssertTrue(text.contains("Sagit Stern"))
        XCTAssertTrue(text.contains("lectures_at"))
        XCTAssertTrue(text.contains("TechGym lecture"))
    }

    func testRetiredBrainEnrichIsAbsentFromEveryPalette() throws {
        for profile in ["core", "full", "operator"] {
            let router = MCPRouter(profile: profile)
            XCTAssertFalse(listedToolNames(router).contains("brain_enrich"))
            _ = router.handle(toolCall(id: 90, name: "expand_palette", arguments: [:]))
            XCTAssertFalse(listedToolNames(router).contains("brain_enrich"))
        }
    }

    func testRetiredBrainEnrichRejectsCallsAndPreservesMetadata() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let dbPath = tempDir.appendingPathComponent("retirement.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        try db.insertChunk(id: "pending", content: String(repeating: "Synthetic memory. ", count: 10),
                           sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        try db.insertChunk(id: "historical", content: "Previously enriched synthetic memory",
                           sessionId: "s1", project: "test", contentType: "assistant_text", importance: 5)
        db.exec("UPDATE chunks SET summary = 'Retained summary', enriched_at = '2026-01-01', enrich_status = 'success' WHERE id = 'historical'")
        let before = try db.enrichmentStats()
        for profile in ["core", "full", "operator"] {
            let router = MCPRouter(profile: profile, dbPath: dbPath)
            router.setDatabase(db)
            _ = router.handle(toolCall(id: 90, name: "expand_palette", arguments: [:]))
            for arguments: [String: Any] in [
                ["mode": "realtime", "limit": 5],
                ["mode": "batch", "phase": "submit", "chunk_ids": ["pending"]],
                ["stats": true],
            ] {
                let response = router.handle(toolCall(id: 91, name: "brain_enrich", arguments: arguments))
                XCTAssertEqual((response["error"] as? [String: Any])?["code"] as? Int, -32601)
                XCTAssertNil(response["result"])
            }
        }
        XCTAssertNil(try chunkEnrichedAt(path: dbPath, id: "pending"))
        XCTAssertEqual(try chunkEnrichedAt(path: dbPath, id: "historical"), "2026-01-01")
        XCTAssertEqual(try db.getChunk(id: "historical")?["summary"] as? String, "Retained summary")
        let after = try db.enrichmentStats()
        XCTAssertEqual(after.enriched, before.enriched)
        XCTAssertEqual(after.unenrichedEligible, before.unenrichedEligible)
    }

    // MARK: - brain_store queue fallback

    func testLockedStoreDoesNotAttemptAnyOfTwoHundredWaitingNotes() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let backlog = (0..<200).map { "waiting-\($0)" }
        let lines = backlog.map { #"{"content":"\#($0)","chunk_id":"id-\#($0)","tags":[],"importance":5,"source":"mcp"}"# }
        try (lines.joined(separator: "\n") + "\n").write(to: queue, atomically: true, encoding: .utf8)

        // Isolate the request's pass from startup and deferred retries.
        let drains = DispatchQueue(label: "test.locked-backlog")
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drains)
        drains.suspend()
        defer { drains.resume(); XCTAssertTrue(router.stopPendingStoreDrains()) }
        router.setDatabase(db)
        var writer: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(path, &writer, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil), SQLITE_OK)
        let handle = try XCTUnwrap(writer)
        defer { sqlite3_close(handle) }
        XCTAssertEqual(sqlite3_exec(handle, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        var attempts = 0
        db.onStoreTransactionForTesting = { attempts += 1 }
        let request = toolCall(id: 1, name: "brain_store", arguments: ["content": "incoming"])
        let result = try XCTUnwrap(router.handle(request)["result"] as? [String: Any])
        XCTAssertEqual(result["status"] as? String, "DEFERRED")
        XCTAssertEqual(attempts, 1, "only the direct write")
        let pending = try String(contentsOf: queue, encoding: .utf8).split(separator: "\n").map(String.init)
        XCTAssertEqual(pending.count, 201)
        XCTAssertEqual(Array(pending.dropLast()), lines)
        XCTAssertTrue(db.flushPendingStores(busyTimeoutMillis: 25, retries: 0).isEmpty)
        db.onStoreTransactionForTesting = nil
        XCTAssertEqual(attempts, 2, "a locked pass must stop after one additional attempt")
        XCTAssertEqual(sqlite3_exec(handle, "ROLLBACK", nil, nil, nil), SQLITE_OK)
        _ = db.flushPendingStores()
        XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 0)
        XCTAssertEqual(try chunkContents(path: path).sorted(), (backlog + ["incoming"]).sorted())
    }

    func testLockedReplayDoesNotGiveAWaitingLineItsNeighboursQueueID() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let first = #"{"content":"already stored","queue_id":"known","tags":[],"importance":5,"source":"mcp"}"#
        let twins = ["one", "two"].map {
            #"{"content":"same words","project":"\#($0)","chunk_id":"id-\#($0)","tags":["a/b"],"importance":5,"source":"mcp","supersedes":"old-\#($0)"}"#
        }
        try (first + "\n").write(to: queue, atomically: true, encoding: .utf8)
        XCTAssertEqual(db.flushPendingStores().count, 1)

        let writer = try openSQLiteConnection(path: path)
        defer { sqlite3_close(writer) }
        func flushWhileLocked(_ lines: [String]) throws -> Data {
            try (lines.joined(separator: "\n") + "\n").write(to: queue, atomically: true, encoding: .utf8)
            XCTAssertEqual(sqlite3_exec(writer, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
            XCTAssertEqual(db.flushPendingStores(busyTimeoutMillis: 1, retries: 0).count, 0)
            XCTAssertEqual(sqlite3_exec(writer, "ROLLBACK", nil, nil, nil), SQLITE_OK)
            return try Data(contentsOf: queue)
        }
        // The first line only has to be dropped, so the lock is met at the second.
        // Lines that need no place of their own may move up: the stored one leaves the file.
        let recovery = #"{"content":"left\u0000right","tags":[],"importance":5,"source":"mcp"}"#
        let numbered = #"{"content":"numbered","queue_id":"own","tags":[],"importance":5,"source":"mcp"}"#
        let moved = try flushWhileLocked([first, numbered, recovery, numbered, "damaged"])
        XCTAssertEqual(moved.split(separator: 0x0A).count, 4)
        XCTAssertEqual(moved.split(separator: 0x0A).dropFirst().map { String(decoding: $0, as: UTF8.self) },
                       [recovery, numbered, "damaged"], "what waits keeps its bytes")

        let whole = try flushWhileLocked([first] + twins)
        XCTAssertEqual(String(decoding: whole, as: UTF8.self), ([first] + twins).joined(separator: "\n") + "\n",
                       "the second twin is known by its place, so nothing moves")

        XCTAssertEqual(db.flushPendingStores().count, 2, "neither is taken for the other")
        XCTAssertEqual(try chunkContents(path: path).filter { $0 == "same words" }.count, 2)
        XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 0)
    }

    func testTenContendedStoresShareOneRepeatingScanForDamagedLine() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: dir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        try Data("damaged\n".utf8).write(to: queue)
        let drains = DispatchQueue(label: "test.shared-scan")
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drains)
        let repeating = DispatchSemaphore(value: 0)
        let once = DispatchSemaphore(value: 0)
        router.observeScanScheduledForTesting { ownsRetry in
            (ownsRetry ? repeating : once).signal()
        }
        let lock = open(dir.appendingPathComponent(".pending-stores.jsonl.lock").path, O_CREAT | O_RDWR, 0o600)
        guard lock >= 0 else { return XCTFail("cannot open queue lock") }
        drains.suspend()
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        do {
            defer { close(lock); drains.resume() }
            XCTAssertEqual(flock(lock, LOCK_EX | LOCK_NB), 0)
            router.setDatabase(db)
            for id in 1...10 {
                let request = toolCall(id: id, name: "brain_store", arguments: ["content": "contended-\(id)"])
                let result = try XCTUnwrap(router.handle(request)["result"] as? [String: Any])
                XCTAssertEqual(result["status"] as? String, "STORED")
            }
        }
        let deadline = DispatchTime.now() + .seconds(5)
        // Startup and ten handoffs yield one owner and ten single passes.
        for _ in 1...10 { XCTAssertEqual(once.wait(timeout: deadline), .success) }
        XCTAssertEqual(repeating.wait(timeout: deadline), .success)
        XCTAssertEqual(repeating.wait(timeout: deadline), .success, "damaged line keeps the owner retrying")
    }

    func testStoresDuringHundredNoteDrainAreKeptExactlyOnce() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let backlog = (0..<100).map { "waiting-\($0)" }
        let incoming = (0..<25).map { "incoming-\($0)" }
        let lines = backlog.map { #"{"content":"\#($0)","chunk_id":"id-\#($0)","tags":[],"importance":5,"source":"mcp"}"# }
        try (lines.joined(separator: "\n") + "\n").write(to: queue, atomically: true, encoding: .utf8)

        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        db.pendingStoreReplayDurabilityBarrierForTesting = { [unowned db] in
            entered.signal()
            XCTAssertEqual(release.wait(timeout: .now() + 30), .success)
            try db.syncCommittedWritesToStableStorage()
        }
        let drains = DispatchQueue(label: "test.hundred-note-drain")
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drains)
        defer {
            release.signal()
            XCTAssertTrue(router.stopPendingStoreDrains())
        }
        router.setDatabase(db)
        guard entered.wait(timeout: .now() + 10) == .success else { return XCTFail("drain never reached barrier") }
        for (index, content) in incoming.enumerated() {
            let request = toolCall(id: index + 1, name: "brain_store", arguments: ["content": content])
            let result = try XCTUnwrap(router.handle(request)["result"] as? [String: Any])
            XCTAssertTrue(["STORED", "DEFERRED"].contains(result["status"] as? String ?? ""), content)
            XCTAssertNotNil(result["chunk_id"])
        }
        release.signal()
        drains.sync {}
        db.pendingStoreReplayDurabilityBarrierForTesting = nil
        _ = db.flushPendingStores()
        XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 0)
        XCTAssertEqual(try chunkContents(path: path).sorted(), (backlog + incoming).sorted())
    }

    func testBlankNotesCannotBeStoredQueuedOrUsedAsReplacements() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full", dbPath: path)
        router.setDatabase(db)
        for blank in ["", " \t\n\u{2003}"] {
            let request = toolCall(id: 1, name: "brain_store", arguments: ["content": blank])
            for backup in [false, true] {
                let response = router.handle(request, deferStoreForBackup: backup)
                let result = try XCTUnwrap(response["result"] as? [String: Any])
                XCTAssertEqual(result["isError"] as? Bool, true)
                XCTAssertNil(result["status"])
                XCTAssertNil(result["chunk_id"])
                XCTAssertTrue((result["content"] as? [[String: String]])?.first?["text"]?.contains("REJECTED") == true)
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
        XCTAssertEqual(try chunkContents(path: path), [])
        for text in ["!?", "אור"] {
            let response = router.handle(toolCall(id: 2, name: "brain_store", arguments: ["content": text]))
            XCTAssertEqual((response["result"] as? [String: Any])?["status"] as? String, "STORED")
        }
        for (id, text) in [("old", "keep this"), ("legacy", " \t\u{2003}")] {
            try db.insertChunk(id: id, content: text, sessionId: "s", project: "p", contentType: "assistant_text", importance: 5)
        }
        let response = router.handle(toolCall(id: 3, name: "brain_supersede",
            arguments: ["old_chunk_id": "old", "new_chunk_id": "legacy"]))
        XCTAssertEqual((response["result"] as? [String: Any])?["isError"] as? Bool, true)
        XCTAssertNil(try db.getChunk(id: "old")?["superseded_by"] as? String)
    }

    func testBrainStoreRejectsNULBeforeAcceptanceAndKeepsOldLine() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full", dbPath: path)
        router.setDatabase(db)
        let request = toolCall(id: 1, name: "brain_store", arguments: ["content": "left\u{0}right"])
        for backup in [false, true] {
            let response = router.handle(request, deferStoreForBackup: backup)
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertEqual(result["isError"] as? Bool, true)
            XCTAssertNil(result["status"])
            XCTAssertNil(result["chunk_id"])
            let text = (result["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
            XCTAssertTrue(text.contains("REJECTED") && text.contains("NUL"), text)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
        let legacy = Data(#"{"content":"left\u0000right","tags":[],"importance":5,"source":"mcp"}"#.utf8)
        try legacy.write(to: queue)
        let response = router.handle(toolCall(id: 2, name: "brain_store", arguments: ["content": "whole"]))
        XCTAssertEqual((response["result"] as? [String: Any])?["status"] as? String, "STORED")
        XCTAssertEqual(try chunkContents(path: path), ["whole"])
        XCTAssertEqual(try Data(contentsOf: queue), legacy)
        db.pendingStoreSyncForTesting = { _ in XCTFail("unchanged recovery line must not be rewritten") }
        XCTAssertTrue(db.flushPendingStores().isEmpty)
    }

    func testDeferredAppendAfterTornTailCanReplay() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let router = MCPRouter(profile: "full", dbPath: path)
        let torn = Data([0x7b, 0xc3, 0x28])
        try torn.write(to: queue)
        let response = router.handle(toolCall(id: 1, name: "brain_store", arguments: ["content": "whole"]),
                                     deferStoreForBackup: true)
        XCTAssertEqual((response["result"] as? [String: Any])?["status"] as? String, "DEFERRED")
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertEqual(try chunkContents(path: path), ["whole"])
        XCTAssertEqual(try Data(contentsOf: queue), torn + Data([10]))
    }

    func testDeferredReceiptSyncsAncestorsCreatedByRouterSnapshot() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let first = tempDir.appendingPathComponent("first")
        let nested = first.appendingPathComponent("nested")
        let queuePath = nested.appendingPathComponent("queue/pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        let drainQueue = DispatchQueue(label: "test.ancestor-sync")
        drainQueue.suspend()
        defer { drainQueue.resume(); drainQueue.sync {} }
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drainQueue)
        router.setDatabase(db)
        let required = Set([tempDir.path, first.path, nested.path])
        var synced = Set<String>()
        db.pendingStoreDirectorySyncForTesting = { directory in
            try syncPendingStoreTestDirectory(directory)
            synced.insert(directory.path)
        }
        db.pendingStoreSyncForTesting = { fd in
            XCTAssertTrue(required.isSubset(of: synced), "ancestor barriers precede the queue-file barrier")
            try BrainDatabase.syncPendingStoreDescriptor(fd)
        }
        db.failNextStoreWithBusyForTesting = true
        let response = router.handle(toolCall(id: 240, name: "brain_store", arguments: ["content": "Nested durable queue"]))
        XCTAssertEqual((response["result"] as? [String: Any])?["status"] as? String, "DEFERRED")
        XCTAssertTrue(required.isSubset(of: synced), "the router snapshot must not create unsynced ancestors")
        XCTAssertEqual(db.flushPendingStores().count, 1)
    }

    func testDeferredReceiptRetriesFailedAncestorSyncBeforeAcknowledging() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let parent = tempDir.appendingPathComponent("parent")
        let queuePath = parent.appendingPathComponent("queue/pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        let drainQueue = DispatchQueue(label: "test.ancestor-sync-retry")
        drainQueue.suspend()
        defer { drainQueue.resume(); drainQueue.sync {} }
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drainQueue)
        router.setDatabase(db)
        var failures = 0
        var failSync = true
        db.pendingStoreDirectorySyncForTesting = { directory in
            if directory.path == parent.path && failSync {
                failures += 1
                throw BrainDatabase.DBError.exec(SQLITE_IOERR, "injected ancestor sync failure")
            }
            try syncPendingStoreTestDirectory(directory)
        }
        for _ in 0..<2 {
            db.failNextStoreWithBusyForTesting = true
            let response = router.handle(toolCall(id: 241, name: "brain_store", arguments: ["content": "Retry ancestor barrier"]))
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertEqual(result["isError"] as? Bool, true)
            XCTAssertNil(result["status"])
            XCTAssertNil(result["chunk_id"])
            XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
        }
        XCTAssertGreaterThanOrEqual(failures, 2, "an existing directory must not waive the failed parent barrier")
        failSync = false
        db.failNextStoreWithBusyForTesting = true
        let response = router.handle(toolCall(id: 242, name: "brain_store", arguments: ["content": "Retry ancestor barrier"]))
        XCTAssertEqual((response["result"] as? [String: Any])?["status"] as? String, "DEFERRED")
        XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 1)
        XCTAssertEqual(db.flushPendingStores().count, 1)
    }

    func testDeferredReceiptWaitsForQueueSyncAndFailsClosedOnSyncError() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        // Hold replay until the receipt and the on-disk queue have been inspected.
        let drainQueue = DispatchQueue(label: "test.queue-sync-drain")
        drainQueue.suspend()
        defer { drainQueue.resume(); drainQueue.sync {} }
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drainQueue)
        router.setDatabase(db)
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        db.pendingStoreSyncForTesting = { fd in
            entered.signal()
            guard release.wait(timeout: .now() + 5) == .success else {
                throw BrainDatabase.DBError.exec(SQLITE_IOERR, "sync barrier timed out")
            }
            XCTAssertEqual(fsync(fd), 0)
        }
        db.failNextStoreWithBusyForTesting = true
        DispatchQueue.global().async {
            let response = router.handle(toolCall(id: 230, name: "brain_store", arguments: ["content": "Durable receipt barrier"]))
            let result = response["result"] as? [String: Any]
            XCTAssertEqual(result?["status"] as? String, "DEFERRED")
            finished.signal()
        }
        // Both the queue file and its parent directory must sync before success.
        for _ in 0..<2 {
            XCTAssertEqual(entered.wait(timeout: .now() + 1), .success)
            XCTAssertEqual(finished.wait(timeout: .now() + 0.02), .timedOut)
            release.signal()
        }
        XCTAssertEqual(finished.wait(timeout: .now() + 5), .success)
        // Roll back the separator too, including when only the directory sync failed.
        var retained = try Data(contentsOf: queuePath)
        XCTAssertEqual(retained.popLast(), 10)
        try retained.write(to: queuePath)
        for failureIndex in 1...2 {
            var syncCount = 0
            db.pendingStoreSyncForTesting = { fd in
                syncCount += 1
                if syncCount == failureIndex {
                    throw BrainDatabase.DBError.exec(SQLITE_IOERR, "injected queue sync failure")
                }
                XCTAssertEqual(fsync(fd), 0)
            }
            db.failNextStoreWithBusyForTesting = true
            let content = "Failed sync must never replay \(failureIndex)"
            let response = router.handle(toolCall(id: 231, name: "brain_store", arguments: ["content": content]))
            let result = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertEqual(result["isError"] as? Bool, true)
            XCTAssertNil(result["status"])
            XCTAssertNil(result["chunk_id"])
            let text = (result["content"] as? [[String: Any]])?.first?["text"] as? String ?? ""
            XCTAssertTrue(text.contains("ERROR"))
            XCTAssertEqual(try Data(contentsOf: queuePath), retained, "rollback preserves earlier receipts")
            XCTAssertFalse(try chunkContents(path: dbPath).contains(content))
        }
        db.pendingStoreSyncForTesting = nil
        XCTAssertEqual(db.flushPendingStores().count, 1, "only the acknowledged item can replay")
        XCTAssertEqual(try chunkContents(path: dbPath), ["Durable receipt barrier"])
    }

    func testPendingQueueRewriteSyncsParentDirectoryAfterReplacement() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        try "malformed retained line\n".write(to: queuePath, atomically: false, encoding: .utf8)
        _ = try db.queuePendingStore(content: "Rewrite durable item", tags: [], importance: 5, source: "mcp")
        var syncedDirectory = false
        db.pendingStoreSyncForTesting = { fd in
            var info = stat()
            XCTAssertEqual(fstat(fd, &info), 0)
            if info.st_mode & S_IFMT == S_IFDIR {
                XCTAssertEqual(try String(contentsOf: queuePath, encoding: .utf8), "malformed retained line\n")
                syncedDirectory = true
            }
            XCTAssertEqual(fsync(fd), 0)
        }
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertTrue(syncedDirectory, "the renamed queue must be durable before rewrite completes")
        XCTAssertEqual(db.flushPendingStores().count, 0)
        XCTAssertEqual(try chunkContents(path: tempDir.appendingPathComponent("brainbar.db").path), ["Rewrite durable item"])
    }

    // #695: the queue line is the F_FULLFSYNC'd copy of a DEFERRED receipt. Replay commits run
    // under synchronous=NORMAL, so the line may only leave the queue after a barrier has made
    // those commits durable — never before, and never when the barrier fails.
    func testReplayDropsQueueRowsOnlyAfterCommitDurabilityBarrier() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        // A retained malformed line forces a real rename rewrite instead of a delete.
        try "malformed retained line\n".write(to: queuePath, atomically: false, encoding: .utf8)
        _ = try db.queuePendingStore(content: "Barrier order one", tags: [], importance: 5, source: "mcp")
        _ = try db.queuePendingStore(content: "Barrier order two", tags: [], importance: 5, source: "mcp")
        let acknowledged = try Data(contentsOf: queuePath)
        var events: [String] = []
        db.pendingStoreReplayDurabilityBarrierForTesting = { [unowned db] in
            // Forced order: both replay commits are visible, and not one queue byte has moved.
            XCTAssertEqual(try chunkContents(path: dbPath), ["Barrier order one", "Barrier order two"])
            XCTAssertEqual(try Data(contentsOf: queuePath), acknowledged)
            events.append("commit-barrier")
            try db.syncCommittedWritesToStableStorage()
        }
        db.pendingStoreSyncForTesting = { fd in
            events.append("queue-sync")
            XCTAssertEqual(fsync(fd), 0)
        }
        XCTAssertEqual(db.flushPendingStores().count, 2)
        XCTAssertEqual(events.first, "commit-barrier", "no queue rewrite may precede the commit barrier: \(events)")
        XCTAssertEqual(events.filter { $0 == "commit-barrier" }.count, 1)
        XCTAssertTrue(events.contains("queue-sync"))
        XCTAssertEqual(try String(contentsOf: queuePath, encoding: .utf8), "malformed retained line\n")
    }

    func testReplayKeepsAcknowledgedRowsWhenCommitBarrierFailsAndReplaysOnceAfterRestart() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        let queued = try db.queuePendingStore(content: "Barrier failure fixture", tags: [], importance: 5, source: "mcp")
        let acknowledged = try Data(contentsOf: queuePath)
        var queueSyncs = 0
        db.pendingStoreSyncForTesting = { fd in
            queueSyncs += 1
            XCTAssertEqual(fsync(fd), 0)
        }
        db.pendingStoreReplayDurabilityBarrierForTesting = {
            throw BrainDatabase.DBError.exec(SQLITE_IOERR, "injected WAL sync failure")
        }
        // The row is committed and reported, but its only durable copy must stay queued.
        XCTAssertEqual(db.flushPendingStores().map(\.storedChunk.chunkID), [queued.chunkID])
        XCTAssertEqual(try Data(contentsOf: queuePath), acknowledged, "an undurable replay dropped an acknowledged row")
        XCTAssertEqual(queueSyncs, 0, "no queue rewrite may start after a failed commit barrier")
        db.close()

        // Restart with the real barrier: the row is recognised as stored, not stored twice,
        // and only now does the queue let go of it.
        let restarted = BrainDatabase(path: dbPath)
        defer { restarted.close() }
        XCTAssertTrue(restarted.flushPendingStores().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
        XCTAssertEqual(try chunkContents(path: dbPath), ["Barrier failure fixture"])
    }

    func testCommitDurabilityBarrierSyncsAnOpenWALAndFailsClosedWhenNotOpen() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        _ = try db.store(content: "Barrier WAL fixture", tags: [], importance: 5, source: "mcp")
        XCTAssertNoThrow(try db.syncCommittedWritesToStableStorage())
        db.close()
        XCTAssertThrowsError(try db.syncCommittedWritesToStableStorage())
    }

    // The barrier calls xSync on a raw sqlite3_file pointer, a direct VFS callback that SQLite's
    // connection mutex does not cover. A shutdown close() racing a background replay must either
    // wait for the sync to finish or make the barrier refuse; it may never free the handle in
    // between. The hook parks the barrier in exactly that window, so the race is forced, not slept.
    func testCommitDurabilityBarrierRacingCloseNeverSyncsAFreedHandle() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        _ = try db.store(content: "Barrier close race fixture", tags: [], importance: 5, source: "mcp")

        let reachedSync = DispatchSemaphore(value: 0)
        let releaseSync = DispatchSemaphore(value: 0)
        let barrierDone = DispatchSemaphore(value: 0)
        let closeReturned = DispatchSemaphore(value: 0)
        let stateLock = NSLock()
        var handleFreedMidBarrier = false
        var barrierResult: Result<Void, Error>?
        db.commitDurabilityBarrierWillSyncForTesting = {
            reachedSync.signal()
            releaseSync.wait()
            // Without the fix the handle is already gone here. Refusing keeps the failing run
            // from calling xSync on freed memory; the assertions below still record the defect.
            stateLock.lock(); defer { stateLock.unlock() }
            if handleFreedMidBarrier {
                throw BrainDatabase.DBError.exec(SQLITE_MISUSE, "close() freed the handle mid-barrier")
            }
        }
        Thread.detachNewThread {
            let result = Result { try db.syncCommittedWritesToStableStorage() }
            stateLock.lock(); barrierResult = result; stateLock.unlock()
            barrierDone.signal()
        }
        XCTAssertEqual(reachedSync.wait(timeout: .now() + 10), .success, "barrier never reached its sync")

        // Parked between its guard and xSync, the barrier must hold the lock close() takes.
        let barrierHoldsCloseLock = db.transactionLockIsHeldElsewhereForTesting()
        XCTAssertTrue(barrierHoldsCloseLock, "close() could free the handle while the barrier is about to sync it")
        if barrierHoldsCloseLock {
            Thread.detachNewThread {
                db.close()
                closeReturned.signal()
            }
        } else {
            db.close()
            stateLock.lock(); handleFreedMidBarrier = true; stateLock.unlock()
            closeReturned.signal()
        }
        releaseSync.signal()

        XCTAssertEqual(barrierDone.wait(timeout: .now() + 10), .success, "barrier never finished")
        XCTAssertEqual(closeReturned.wait(timeout: .now() + 10), .success, "close() never returned after the barrier")
        stateLock.lock(); let result = barrierResult; stateLock.unlock()
        XCTAssertNoThrow(try result?.get(), "the barrier that won the race must complete its sync")
        XCTAssertFalse(db.isOpen)
        // Once close() has won, a later barrier refuses cleanly instead of touching the handle.
        XCTAssertThrowsError(try db.syncCommittedWritesToStableStorage()) { error in
            guard case BrainDatabase.DBError.notOpen = error else {
                return XCTFail("expected notOpen, got \(error)")
            }
        }
    }

    func testDeferredStoreQueueSyncLatency() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        var syncMilliseconds = 0.0
        db.pendingStoreSyncForTesting = { fd in
            let start = DispatchTime.now().uptimeNanoseconds
            try BrainDatabase.syncPendingStoreDescriptor(fd)
            syncMilliseconds += Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        }
        db.pendingStoreDirectorySyncForTesting = { directory in
            let start = DispatchTime.now().uptimeNanoseconds
            try syncPendingStoreTestDirectory(directory)
            syncMilliseconds += Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        }
        var samples: [Double] = []
        for _ in 0..<100 {
            syncMilliseconds = 0
            _ = try db.queuePendingStore(
                content: String(repeating: "q", count: 1_024),
                tags: [], importance: 5, source: "mcp"
            )
            samples.append(syncMilliseconds)
        }
        samples.sort()
        print(String(format: "DEFERRED_FSYNC_COST includes_ancestors=true samples=100 payload_bytes=1024 p50_ms=%.3f p95_ms=%.3f mean_ms=%.3f max_ms=%.3f",
                     samples[50], samples[95], samples.reduce(0, +) / 100, samples[99]))
        XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 100)
    }

    func testDurableQueueReplaysOnceAfterDatabaseCopyAndRestart() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queuePath)
        defer { restore() }
        let originalPath = tempDir.appendingPathComponent("original.db").path
        let original = BrainDatabase(path: originalPath)
        defer { original.close() }
        let queued = try original.queuePendingStore(content: "Restart durability fixture", tags: [], importance: 5, source: "mcp")
        original.close()
        let copiedPath = tempDir.appendingPathComponent("copied.db").path
        try FileManager.default.copyItem(atPath: originalPath, toPath: copiedPath)
        let restarted = BrainDatabase(path: copiedPath)
        XCTAssertEqual(restarted.flushPendingStores().map(\.storedChunk.chunkID), [queued.chunkID])
        restarted.close()
        let reopened = BrainDatabase(path: copiedPath)
        defer { reopened.close() }
        XCTAssertTrue(reopened.flushPendingStores().isEmpty)
        XCTAssertEqual(try chunkContents(path: copiedPath), ["Restart durability fixture"])
    }

    func testBrainStoreQueuesWithoutDatabaseWhenRouterHasDBPath() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let router = MCPRouter(profile: "full", dbPath: dbPath)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Store should queue even before the database opens",
                    "tags": ["queue-on-lock"],
                    "importance": 8
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"])
        XCTAssertEqual(result["queued"] as? Bool, true)
        let queueID = try XCTUnwrap(result["queue_id"] as? String)
        let queuedAt = try XCTUnwrap(result["queued_at"] as? String)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let text = try XCTUnwrap((result["content"] as? [[String: Any]])?.first?["text"] as? String)
        XCTAssertFalse(queueID.isEmpty)
        XCTAssertTrue(chunkID.hasPrefix("brainbar-"))
        XCTAssertNotNil(ISO8601DateFormatter().date(from: queuedAt))
        assertDeferredBrainStoreReceipt(
            result,
            chunkID: chunkID,
            queueID: queueID,
            queuedAt: queuedAt,
            queuePath: queuePath,
            reason: "DB_NOT_OPEN"
        )
        XCTAssertEqual(
            text,
            "\u{2502} \u{2714} STORED (deferred): DB_NOT_OPEN \u{2192} \(chunkID) \u{2500} durably queued; "
                + "the drain persists it automatically \u{2500} it WILL be stored under exactly this "
                + "chunk_id. Do NOT re-store, do NOT retry, and do NOT save a fallback copy."
        )
        XCTAssertFalse(text.contains("\u{1b}["))

        let queuedPayload = try XCTUnwrap(readSinglePendingStorePayload(queuePath: queuePath))
        XCTAssertEqual(queuedPayload["content"] as? String, "Store should queue even before the database opens")
        XCTAssertEqual(queuedPayload["queue_id"] as? String, queueID)
        XCTAssertEqual(queuedPayload["queued_at"] as? String, queuedAt)
        XCTAssertEqual(queuedPayload["chunk_id"] as? String, chunkID)
    }

    func testPendingStoresDrainAfterDatabaseInjection() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let router = MCPRouter(profile: "full", dbPath: dbPath)
        defer { withExtendedLifetime(router) {} }

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 90,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Queued before injection must drain once the database opens",
                    "tags": ["drain-on-injection"],
                    "importance": 6
                ] as [String: Any]
            ] as [String: Any]
        ])
        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["queued"] as? Bool, true)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)

        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        XCTAssertTrue(db.isOpen)
        router.setDatabase(db)

        let deadline = Date().addingTimeInterval(5)
        var drained = false
        while Date() < deadline {
            if db.pendingStoreQueueSnapshot().depth == 0 {
                drained = true
                break
            }
            RunLoop.current.run(until: Date().addingTimeInterval(0.1))
        }
        XCTAssertTrue(drained, "pending store queued before injection was never drained")
        let results = try db.search(query: "Queued before injection must drain", limit: 5)
        XCTAssertTrue(results.contains { ($0["chunk_id"] as? String) == chunkID })
    }

    func testBrainStoreQueuesWhenDatabaseHandleIsNotOpen() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let db = BrainDatabase(path: dbPath)
        db.close()

        let router = MCPRouter(profile: "full", dbPath: dbPath)
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Store should queue when the database handle is not open",
                    "tags": ["queue-on-lock"],
                    "importance": 7
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"])
        XCTAssertEqual(result["queued"] as? Bool, true)
        XCTAssertFalse((result["queue_id"] as? String ?? "").isEmpty)
        XCTAssertFalse((result["queued_at"] as? String ?? "").isEmpty)
        let queueID = try XCTUnwrap(result["queue_id"] as? String)
        let queuedAt = try XCTUnwrap(result["queued_at"] as? String)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let text = try XCTUnwrap((result["content"] as? [[String: Any]])?.first?["text"] as? String)
        assertDeferredBrainStoreReceipt(
            result,
            chunkID: chunkID,
            queueID: queueID,
            queuedAt: queuedAt,
            queuePath: queuePath,
            reason: "DB_NOT_OPEN"
        )
        XCTAssertEqual(
            text,
            "\u{2502} \u{2714} STORED (deferred): DB_NOT_OPEN \u{2192} \(chunkID) \u{2500} durably queued; "
                + "the drain persists it automatically \u{2500} it WILL be stored under exactly this "
                + "chunk_id. Do NOT re-store, do NOT retry, and do NOT save a fallback copy."
        )
        XCTAssertFalse(text.contains("\u{1b}["))

        let queuedPayload = try XCTUnwrap(readSinglePendingStorePayload(queuePath: queuePath))
        XCTAssertEqual(queuedPayload["content"] as? String, "Store should queue when the database handle is not open")
        XCTAssertEqual(queuedPayload["chunk_id"] as? String, chunkID)
    }

    func testBrainStoreQueuesWhenWriteHitsTransientSQLiteLock() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        db.failNextStoreWithBusyForTesting = true

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Store should queue after transient SQLite lock",
                    "tags": ["queue-fallback"],
                    "importance": 7
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        let text = ((result?["content"] as? [[String: Any]])?.first?["text"] as? String) ?? ""

        XCTAssertNotEqual(result?["isError"] as? Bool, true, "brain_store should queue instead of surfacing a transient lock")
        XCTAssertTrue(text.localizedCaseInsensitiveContains("queued"))
        let queueID = try XCTUnwrap(result?["queue_id"] as? String)
        let queuedAt = try XCTUnwrap(result?["queued_at"] as? String)
        let chunkID = try XCTUnwrap(result?["chunk_id"] as? String)
        XCTAssertFalse(queueID.isEmpty)
        XCTAssertTrue(chunkID.hasPrefix("brainbar-"))
        XCTAssertNotNil(ISO8601DateFormatter().date(from: queuedAt))
        assertDeferredBrainStoreReceipt(
            try XCTUnwrap(result),
            chunkID: chunkID,
            queueID: queueID,
            queuedAt: queuedAt,
            queuePath: queuePath
        )
        XCTAssertEqual(
            text,
            "\u{2502} \u{2714} STORED (deferred): DB busy \u{2192} \(chunkID) \u{2500} durably queued; "
                + "the drain persists it automatically \u{2500} it WILL be stored under exactly this "
                + "chunk_id. Do NOT re-store, do NOT retry, and do NOT save a fallback copy."
        )
        XCTAssertFalse(text.contains("\u{1b}["))
        XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath.path))

        let queuedText = try String(contentsOf: queuePath, encoding: .utf8)
        XCTAssertTrue(queuedText.contains("Store should queue after transient SQLite lock"))
        XCTAssertTrue(queuedText.contains(queueID))
        XCTAssertTrue(queuedText.contains(queuedAt))
        XCTAssertTrue(queuedText.contains(chunkID))
    }

    func testDeferredLifecycleEmitsOneQueuedAndOneCommittedIdentity() throws {
        for restart in [false, true] {
            let dir = makeTempTestDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let restore = setPendingStoreQueuePath(dir.appendingPathComponent("pending-stores.jsonl"))
            defer { restore() }
            let log = dir.appendingPathComponent("deferred.jsonl")
            let old = ProcessInfo.processInfo.environment["BRAINLAYER_DEFERRED_TELEMETRY_PATH"]
            setenv("BRAINLAYER_DEFERRED_TELEMETRY_PATH", log.path, 1)
            defer {
                if let old { setenv("BRAINLAYER_DEFERRED_TELEMETRY_PATH", old, 1) }
                else { unsetenv("BRAINLAYER_DEFERRED_TELEMETRY_PATH") }
            }
            let path = dir.appendingPathComponent("test.db").path
            var db = BrainDatabase(path: path)
            defer { db.close() }
            var lock: OpaquePointer?
            XCTAssertEqual(sqlite3_open(path, &lock), SQLITE_OK)
            defer { sqlite3_close(lock) }
            XCTAssertEqual(sqlite3_exec(lock, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
            defer { sqlite3_exec(lock, "ROLLBACK", nil, nil, nil) }
            var router: MCPRouter? = MCPRouter(profile: "full")
            router?.setDatabase(db)
            let content = "private lifecycle content must never reach telemetry"
            let response = try XCTUnwrap(router?.handle(toolCall(id: 220, name: "brain_store", arguments: [
                "content": content, "tags": ["private-tag"], "project": "private-project"
            ])))
            let receipt = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertEqual(receipt["status"] as? String, "DEFERRED")
            if restart {
                router = nil
                db.close()
            }
            Thread.sleep(forTimeInterval: 0.06)
            XCTAssertEqual(sqlite3_exec(lock, "ROLLBACK", nil, nil, nil), SQLITE_OK)
            if restart {
                db = BrainDatabase(path: path)
                router = MCPRouter(profile: "full")
                router?.setDatabase(db)
            }
            let deadline = Date().addingTimeInterval(4)
            var events: [[String: Any]] = []
            repeat {
                let text = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
                events = text.split(separator: "\n").compactMap {
                    (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any]
                }
                if events.contains(where: { $0["event"] as? String == "committed" }) { break }
                Thread.sleep(forTimeInterval: 0.02)
            } while Date() < deadline
            XCTAssertEqual(events.compactMap { $0["event"] as? String }, ["queued", "committed"])
            for event in events {
                XCTAssertEqual(event["queue_id"] as? String, receipt["queue_id"] as? String)
                XCTAssertEqual(event["chunk_id"] as? String, receipt["chunk_id"] as? String)
            }
            XCTAssertGreaterThanOrEqual(events.last?["queue_to_commit_ms"] as? Double ?? -1, 60)
            XCTAssertNotNil(events.first?["queued_at_epoch"])
            XCTAssertEqual(events.first?["queued_at_epoch"] as? Double, events.last?["queued_at_epoch"] as? Double)
            DeferredStoreTelemetry.waitForWritesForTesting()
            let summaryPath = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: dir,
                includingPropertiesForKeys: nil).first { $0.lastPathComponent.hasPrefix("deferred-summary-") })
            let summary = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: summaryPath)) as? [String: Any])
            XCTAssertEqual((summary["queued|DB_BUSY"] as? [String: Any])?["count"] as? Int, 1)
            XCTAssertEqual((summary["committed|DB_BUSY"] as? [String: Any])?["count"] as? Int, 1)
            let text = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
            for secret in [content, "private-tag", "private-project"] { XCTAssertFalse(text.contains(secret)) }
            router = nil
        }
    }

    func testDeferredBrainStoreRetryReusesQueuedChunkInsteadOfCreatingSecondRow() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        db.failNextStoreWithBusyForTesting = true

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)
        let session = router.makePaletteSession()
        let content = "A client retry after DEFERRED must resolve to the queued chunk"
        let arguments: [String: Any] = [
            "content": content,
            "tags": ["deferred-retry"],
            "importance": 7,
        ]

        let deferredResponse = router.handle(
            toolCall(id: 223, name: "brain_store", arguments: arguments),
            session: session
        )
        let deferred = try XCTUnwrap(deferredResponse["result"] as? [String: Any])
        XCTAssertEqual(deferred["status"] as? String, "DEFERRED")
        let queuedChunkID = try XCTUnwrap(deferred["chunk_id"] as? String)

        _ = db.flushPendingStores()
        XCTAssertEqual(try chunkContents(path: dbPath).filter { $0 == content }.count, 1)

        let retryResponse = router.handle(
            toolCall(id: 224, name: "brain_store", arguments: arguments),
            session: session
        )
        let retryResult = try XCTUnwrap(retryResponse["result"] as? [String: Any])
        XCTAssertNil(retryResult["isError"])
        XCTAssertNotEqual(retryResult["status"] as? String, "DEFERRED")
        let stored = try XCTUnwrap(retryResult["_brainbarStoredChunk"] as? [String: Any])

        XCTAssertEqual(stored["chunk_id"] as? String, queuedChunkID)
        XCTAssertEqual(
            try chunkContents(path: dbPath).filter { $0 == content }.count,
            1,
            "retrying a durable DEFERRED receipt must not create a second chunk"
        )
    }

    func testDirectStoresAndRealChunkIDsDoNotRequireReceiptColumns() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let db = BrainDatabase(path: dir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }
        let broken = "CREATE TABLE brainbar_deferred_receipts (unrelated TEXT)"
        XCTAssertEqual(sqlite3_exec(db.dbHandle, broken, nil, nil, nil), SQLITE_OK)
        let stored = try db.store(content: "real note", tags: [], importance: 5, source: "mcp")
        XCTAssertEqual(try db.getChunk(id: stored.chunkID)?["content"] as? String, "real note")
        XCTAssertEqual(try db.updateChunk(id: stored.chunkID, tags: ["real"]), ["real"])
        XCTAssertTrue(try db.archiveChunk(id: stored.chunkID))
        XCTAssertThrowsError(try db.getChunk(id: "missing"))
    }

    func testWaitingReplacementInSecondPositionIsAtomic() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let path = dir.appendingPathComponent("test.db").path
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let old = try db.store(content: "old", tags: [], importance: 5, source: "mcp", conversationID: "session")
        _ = try db.store(content: "old", tags: [], importance: 5, source: "mcp", chunkID: "manual-link",
                         queueID: "link", conversationID: "session")
        let first = #"{"content":"first"}"#
        let second = #"{"content":"new","supersedes":"manual-link","chunk_id":"manual-new"}"#
        try Data((first + "\n" + second + "\n").utf8).write(to: queue)
        try sqliteExec(path: path, sql: """
            CREATE TRIGGER fail_retirement BEFORE UPDATE OF superseded_by ON chunks
            BEGIN SELECT RAISE(ABORT, 'retry'); END;
            """)
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertNil(try db.getChunk(id: "manual-new"))
        XCTAssertTrue(try String(contentsOf: queue, encoding: .utf8).contains("supersedes"))
        try sqliteExec(path: path, sql: "DROP TRIGGER fail_retirement")
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertEqual(try db.getChunk(id: old.chunkID)?["superseded_by"] as? String, "manual-new")
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
    }

    func testWaitingPersonalAndMissingTargetsStillDeliver() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: dir.appendingPathComponent("test.db").path)
        defer { db.close() }
        _ = try db.store(content: "family", tags: [], importance: 5, source: "mcp", chunkID: "manual-old")
        _ = try db.store(content: "saved", tags: [], importance: 5, source: "mcp", chunkID: "manual-direct")
        let lines = [
            #"{"content":"saved","chunk_id":"manual-direct"}"#,
            #"{"content":"new","supersedes":"manual-old"}"#,
            #"{"content":"other","supersedes":"missing"}"#,
            #"{"content":"last","supersedes":""}"#,
        ]
        try Data(lines.joined(separator: "\n").utf8).write(to: queue)
        XCTAssertEqual(db.flushPendingStores().count, 4)
        XCTAssertNil(try db.getChunk(id: "manual-old")?["superseded_by"] as? String)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
    }

    func testWaitingRefusedReplacementStillDelivers() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: dir.appendingPathComponent("test.db").path)
        defer { db.close() }
        _ = try db.store(content: "old", tags: [], importance: 5, source: "mcp", chunkID: "manual-old")
        _ = try db.store(content: "kept", tags: [], importance: 5, source: "mcp", chunkID: "manual-kept")
        XCTAssertTrue(try db.archiveChunk(id: "manual-kept"))
        let lines = [
            #"{"content":"kept","chunk_id":"manual-kept","supersedes":"manual-old"}"#,
            #"{"content":"after"}"#,
        ]
        try Data(lines.joined(separator: "\n").utf8).write(to: queue)
        XCTAssertEqual(db.flushPendingStores().count, 2)
        XCTAssertNil(try db.getChunk(id: "manual-old")?["superseded_by"] as? String)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
    }

    func testWaitingSharedIDsAndOutsideAppend() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: dir.appendingPathComponent("test.db").path)
        defer { db.close() }
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("tests/fixtures/pending-store-ids.json")
        let cases = try JSONDecoder().decode([[String: String]].self, from: Data(contentsOf: fixture))
        let lines = cases.map { Data(($0["line"]! + "\n").utf8) }
        try lines[0].write(to: queue)
        db.pendingStoreReplayDurabilityBarrierForTesting = {
            let handle = try FileHandle(forWritingTo: queue)
            defer { try? handle.close() }
            try handle.seekToEnd()
            for line in lines.dropFirst() { try handle.write(contentsOf: line) }
        }
        XCTAssertEqual(db.flushPendingStores().count, 1)
        XCTAssertEqual(try Data(contentsOf: queue), lines.reduce(Data(), +))
        db.pendingStoreReplayDurabilityBarrierForTesting = nil
        XCTAssertEqual(db.flushPendingStores().count, cases.count - 1)
        for row in cases {
            XCTAssertTrue(try db.hasStoredQueuedItemForTesting(queueID: row["expected"]!))
        }
    }

    func testWaitingCrashAcrossReaders() throws {
        guard let python = ProcessInfo.processInfo.environment["WAITREADERS_PYTHON"] else {
            throw XCTSkip("Cross-reader crash case skipped because WAITREADERS_PYTHON is unset. Set it to the BrainLayer test interpreter.")
        }
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let path = dir.appendingPathComponent("waitreaders.db").path
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        func runPython(_ mode: String, expected: Int32 = 0) throws {
            let child = Process()
            child.executableURL = URL(fileURLWithPath: python)
            child.arguments = [root.appendingPathComponent("tests/fixtures/pending_replay.py").path, path, mode]
            var env = ProcessInfo.processInfo.environment
            env["BRAINLAYER_DB"] = path
            env["PYTHONPATH"] = root.appendingPathComponent("src").path
            env["BRAINLAYER_QUEUE_DIR"] = dir.appendingPathComponent("queue").path
            env["BRAINLAYER_FORBID_EMBEDDING_MODEL"] = "1"
            env["BRAINLAYER_FORBID_BRAINBAR_SOCKET"] = "1"
            child.environment = env
            try child.run()
            child.waitUntilExit()
            XCTAssertEqual(child.terminationStatus, expected)
        }
        try runPython("initialize")
        let first = BrainDatabase(path: path)
        try Data(#"{"content":"orchid"}"#.utf8).write(to: queue)
        first.pendingStoreReplayDurabilityBarrierForTesting = {
            throw BrainDatabase.DBError.exec(SQLITE_IOERR, "stop before rewrite")
        }
        XCTAssertEqual(first.flushPendingStores().count, 1)
        first.close()
        XCTAssertTrue(FileManager.default.fileExists(atPath: queue.path))
        try runPython("replay")
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
        try Data(#"{"content":"lilac"}"#.utf8).write(to: queue)
        try runPython("crash", expected: 73)
        XCTAssertTrue(FileManager.default.fileExists(atPath: queue.path))
        let restarted = BrainDatabase(path: path)
        defer { restarted.close() }
        XCTAssertTrue(restarted.flushPendingStores().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
        XCTAssertEqual(try chunkContents(path: path).sorted(), ["lilac", "orchid"])
    }

    func testDeferredRepeatUnderSQLiteLockStillResolvesAfterBarrierFailureAndRestart() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("brainbar.db").path
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let drains = DispatchQueue(label: "test.deferred-repeat")
        drains.suspend()
        defer { drains.resume(); drains.sync {} }
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drains)
        router.setDatabase(db)
        let session = router.makePaletteSession()
        let request = toolCall(id: 1, name: "brain_store", arguments: ["content": "twice", "project": "repeat"])
        let first = try XCTUnwrap(router.handle(request, session: session)["result"] as? [String: Any])
        let original = try XCTUnwrap(first["chunk_id"] as? String)
        var writer: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(path, &writer, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil), SQLITE_OK)
        let handle = try XCTUnwrap(writer)
        defer { sqlite3_close(handle) }
        XCTAssertEqual(sqlite3_exec(handle, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        let repeatResult = try XCTUnwrap(router.handle(request, session: session)["result"] as? [String: Any])
        XCTAssertEqual(sqlite3_exec(handle, "ROLLBACK", nil, nil, nil), SQLITE_OK)
        XCTAssertEqual(repeatResult["status"] as? String, "DEFERRED")
        let promised = try XCTUnwrap(repeatResult["chunk_id"] as? String)
        let before = try Data(contentsOf: queue)
        db.pendingStoreReplayDurabilityBarrierForTesting = {
            throw BrainDatabase.DBError.exec(SQLITE_IOERR, "injected sync failure")
        }
        XCTAssertEqual(db.flushPendingStores().map(\.storedChunk.chunkID), [original])
        XCTAssertEqual(try Data(contentsOf: queue), before)
        db.close()

        let restarted = BrainDatabase(path: path)
        defer { restarted.close() }
        XCTAssertTrue(restarted.flushPendingStores().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
        XCTAssertEqual(try chunkContents(path: path), ["twice"])
        XCTAssertEqual(try restarted.getChunk(id: promised)?["id"] as? String, original)
        XCTAssertEqual(try restarted.search(query: promised, limit: 1).first?["chunk_id"] as? String, original)
        XCTAssertTrue(try restarted.search(query: promised, limit: 1, project: "different").isEmpty)
        let reader = MCPRouter(profile: "full")
        reader.setDatabase(restarted)
        let expand = toolCall(id: 2, name: "brain_expand", arguments: ["chunk_id": promised])
        XCTAssertTrue(try toolText(reader.handle(expand)).contains("twice"))
        XCTAssertEqual(try restarted.updateChunk(id: promised, tags: ["found"]), ["found"])
        XCTAssertTrue(try restarted.archiveChunk(id: promised))
        XCTAssertTrue(try restarted.search(query: promised, limit: 1).isEmpty)
        XCTAssertNotNil(try restarted.getChunk(id: original)?["archived_at"] as? String)
    }

    func testBrainStoreMCPWriteBudgetQueuesPromptlyUnderSQLiteLock() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        var lockDB: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        XCTAssertEqual(sqlite3_open_v2(dbPath, &lockDB, flags, nil), SQLITE_OK)
        let lockHandle = try XCTUnwrap(lockDB)
        defer { sqlite3_close(lockHandle) }
        XCTAssertEqual(sqlite3_exec(lockHandle, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        var lockHeld = true
        defer {
            if lockHeld {
                sqlite3_exec(lockHandle, "ROLLBACK", nil, nil, nil)
            }
        }

        let router = MCPRouter(profile: "full")
        router.setDatabase(db)

        let started = Date()
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 220,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "MCP store should queue promptly while SQLite is locked",
                    "tags": ["queue-fallback"],
                    "importance": 7
                ] as [String: Any]
            ] as [String: Any]
        ])
        let elapsed = Date().timeIntervalSince(started)

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"])
        XCTAssertEqual(result["queued"] as? Bool, true)
        let mcpWriteBudget: TimeInterval = 1.0
        XCTAssertLessThan(elapsed, mcpWriteBudget)
        assertDeferredBrainStoreReceipt(
            result,
            chunkID: try XCTUnwrap(result["chunk_id"] as? String),
            queueID: try XCTUnwrap(result["queue_id"] as? String),
            queuedAt: try XCTUnwrap(result["queued_at"] as? String),
            queuePath: queuePath
        )

        sqlite3_exec(lockHandle, "ROLLBACK", nil, nil, nil)
        lockHeld = false
    }

    func testBrainStoreQueuedCurrentWriteDrainsAfterLockClearsWithoutAnotherCall() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        db.commitDurabilityBarrierWillSyncForTesting = {
            // Force the visible-row / still-durable-queue window the waiter must tolerate.
            Thread.sleep(forTimeInterval: 0.2)
        }

        var lockDB: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        XCTAssertEqual(sqlite3_open_v2(dbPath, &lockDB, flags, nil), SQLITE_OK)
        let lockHandle = try XCTUnwrap(lockDB)
        defer { sqlite3_close(lockHandle) }
        XCTAssertEqual(sqlite3_exec(lockHandle, "BEGIN IMMEDIATE", nil, nil, nil), SQLITE_OK)
        var lockHeld = true
        defer {
            if lockHeld {
                sqlite3_exec(lockHandle, "ROLLBACK", nil, nil, nil)
            }
        }

        let router = MCPRouter(profile: "full")
        defer { XCTAssertEqual(router.finishOwnedWorkForTesting(deadline: .now() + 5), .finished) }
        router.setDatabase(db)

        let queuedContent = "Queued current write should drain after the writer lock clears"
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 221,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": queuedContent,
                    "tags": ["queue-fallback"],
                    "importance": 7
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertNil(result["isError"])
        XCTAssertEqual(result["queued"] as? Bool, true)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        XCTAssertEqual(try readSinglePendingStorePayload(queuePath: queuePath)?["chunk_id"] as? String, chunkID)

        sqlite3_exec(lockHandle, "ROLLBACK", nil, nil, nil)
        lockHeld = false

        let deadline = Date().addingTimeInterval(1.5)
        var storedContents: [String] = []
        while Date() < deadline {
            storedContents = (try? chunkContents(path: dbPath)) ?? []
            // A committed row is visible before its durability sync and queue rewrite finish.
            if storedContents.contains(queuedContent),
               !FileManager.default.fileExists(atPath: queuePath.path) {
                break
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        XCTAssertTrue(
            storedContents.contains(queuedContent),
            "queued brain_store should drain after the transient writer lock clears without requiring another brain_store call"
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
    }

    func testDeferredBrainStoreDrainRetriesAfterTransientQueueReadFailure() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let retainedQueuePath = tempDir.appendingPathComponent("retained-pending-stores.jsonl")
        let drainQueue = DispatchQueue(label: "test.deferred-store-unreadable-retry")
        let blockerStarted = DispatchSemaphore(value: 0)
        let installFault = DispatchSemaphore(value: 0)
        let faultInstalled = DispatchSemaphore(value: 0)
        let releaseDrain = DispatchSemaphore(value: 0)
        let unreadableRetry = DispatchSemaphore(value: 0)
        drainQueue.async {
            blockerStarted.signal()
            guard installFault.wait(timeout: .now() + 5.0) == .success else {
                XCTFail("fault setup was not requested before the bounded drain barrier expired")
                faultInstalled.signal()
                return
            }
            do {
                let bytes = try Data(contentsOf: queuePath)
                try bytes.write(to: retainedQueuePath, options: .atomic)
                try FileManager.default.removeItem(at: queuePath)
                try FileManager.default.createDirectory(at: queuePath, withIntermediateDirectories: false)
            } catch {
                XCTFail("could not install the real unreadable queue fault: \(error)")
            }
            faultInstalled.signal()
            XCTAssertEqual(releaseDrain.wait(timeout: .now() + 5.0), .success, "fault barrier must be released")
        }
        defer {
            installFault.signal()
            releaseDrain.signal()
            let barrierFinished = DispatchSemaphore(value: 0)
            drainQueue.async { barrierFinished.signal() }
            XCTAssertEqual(barrierFinished.wait(timeout: .now() + 5.0), .success, "drain barrier teardown must finish")
        }
        guard blockerStarted.wait(timeout: .now() + 5.0) == .success else {
            XCTFail("serial drain queue did not enter its bounded fault barrier")
            return
        }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        db.failNextStoreWithBusyForTesting = true
        let durabilityEntered = DispatchSemaphore(value: 0)
        let releaseDurability = DispatchSemaphore(value: 0)
        defer { releaseDurability.signal() }
        db.commitDurabilityBarrierWillSyncForTesting = {
            durabilityEntered.signal()
            XCTAssertEqual(releaseDurability.wait(timeout: .now() + 5), .success)
        }

        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drainQueue)
        defer { withExtendedLifetime(router) {} }
        router.setDatabase(db)

        let queuedContent = "Queued current write survives one unreadable pending store queue snapshot"
        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 222,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": queuedContent,
                    "tags": ["queue-fallback"],
                    "importance": 7
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = try XCTUnwrap(response["result"] as? [String: Any])
        XCTAssertEqual(result["queued"] as? Bool, true)
        let chunkID = try XCTUnwrap(result["chunk_id"] as? String)
        let queuedBytes = try Data(contentsOf: queuePath)
        XCTAssertTrue(String(decoding: queuedBytes, as: UTF8.self).contains(queuedContent))
        router.observeUnreadablePendingStoreRetryForTesting { observedChunkID in
            XCTAssertEqual(observedChunkID, chunkID, "witness must identify this queued target")
            print("PR1249_RETRY_WITNESS chunk_id=\(observedChunkID) unreadable=true retry_scheduled=true")
            unreadableRetry.signal()
        }
        installFault.signal()
        guard faultInstalled.wait(timeout: .now() + 5.0) == .success else {
            XCTFail("unreadable queue fault was not installed before releasing drains")
            return
        }
        var isDirectory: ObjCBool = false
        XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath.path, isDirectory: &isDirectory))
        XCTAssertTrue(isDirectory.boolValue, "fault must be a real unreadable queue directory")
        releaseDrain.signal()
        guard unreadableRetry.wait(timeout: .now() + 5.0) == .success else {
            XCTFail("this target never acknowledged an unreadable snapshot and scheduled retry")
            return
        }
        XCTAssertEqual(try Data(contentsOf: retainedQueuePath), queuedBytes, "fault must retain the queued bytes")
        XCTAssertFalse(try chunkContents(path: dbPath).contains(queuedContent), "unreadable queue must not have persisted yet")
        try drainQueue.sync {
            try FileManager.default.removeItem(at: queuePath)
            try queuedBytes.write(to: queuePath, options: .atomic)
            XCTAssertEqual(try Data(contentsOf: queuePath), queuedBytes, "restore must preserve the acknowledged queue")
            print("PR1249_RESTORE_WITNESS chunk_id=\(chunkID) queue_bytes_preserved=true serialized=true")
        }

        let deadline = Date().addingTimeInterval(2.0)
        XCTAssertEqual(durabilityEntered.wait(timeout: .now() + 2), .success)
        var storedObservations = 0
        var storedContents: [String] = []
        while Date() < deadline {
            storedContents = (try? chunkContents(path: dbPath)) ?? []
            if storedContents.contains(queuedContent) {
                storedObservations += 1
                if storedObservations == 1 {
                    XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath.path),
                                  "queue must remain durable while its commit barrier is held")
                }
                // Cleanup must remain pending through the first visible-row observation.
                if storedObservations == 2 { releaseDurability.signal() }
                if !FileManager.default.fileExists(atPath: queuePath.path) { break }
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        XCTAssertTrue(
            storedContents.contains(queuedContent),
            "deferred drain should retry instead of treating an unreadable queue snapshot as an empty queue"
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
    }

    func testStartupDrainRetriesAfterTransientQueueReadFailure() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        _ = try db.queuePendingStore(
            content: "Startup drain survives one unreadable pending store queue snapshot",
            tags: ["startup-retry"],
            importance: 7,
            source: "mcp",
            chunkID: "brainbar-startup-retry"
        )
        let queuedText = try String(contentsOf: queuePath, encoding: .utf8)

        try FileManager.default.removeItem(at: queuePath)
        try FileManager.default.createDirectory(at: queuePath, withIntermediateDirectories: false)

        let startupDrainQueue = DispatchQueue(label: "test.pending-store-startup-retry")
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: startupDrainQueue)
        defer { XCTAssertEqual(router.finishOwnedWorkForTesting(deadline: .now() + 5), .finished) }
        router.setDatabase(db)
        startupDrainQueue.sync {}

        // A retry must see either the unreadable fault or the restored queue, never the
        // absent-file window between removal and replacement (which means "empty").
        try startupDrainQueue.sync {
            try FileManager.default.removeItem(at: queuePath)
            // Let the 250 ms retry become eligible while the replacement is in progress.
            // Serialization must keep that retry from observing an absent queue.
            Thread.sleep(forTimeInterval: 0.4)
            try queuedText.write(to: queuePath, atomically: true, encoding: .utf8)
        }

        let deadline = Date().addingTimeInterval(2.0)
        var storedContents: [String] = []
        while Date() < deadline {
            storedContents = (try? chunkContents(path: dbPath)) ?? []
            if storedContents.contains("Startup drain survives one unreadable pending store queue snapshot")
                && !FileManager.default.fileExists(atPath: queuePath.path) {
                break
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        XCTAssertTrue(
            storedContents.contains("Startup drain survives one unreadable pending store queue snapshot"),
            "startup drain should retry when its first pending-store queue snapshot is unreadable"
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
    }

    func testDeferredBrainStoreDrainIsNotBlockedByAnotherRouterScheduler() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let blockedDrainQueue = DispatchQueue(label: "test.pending-store-drain.blocked")
        let blockerStarted = expectation(description: "first router drain queue is blocked")
        let releaseBlocker = DispatchSemaphore(value: 0)
        blockedDrainQueue.async {
            blockerStarted.fulfill()
            releaseBlocker.wait()
        }
        wait(for: [blockerStarted], timeout: 1.0)
        defer { releaseBlocker.signal() }

        let blockedDB = BrainDatabase(path: tempDir.appendingPathComponent("blocked.db").path)
        defer { blockedDB.close() }
        let blockedRouter = MCPRouter(profile: "full", pendingStoreDrainQueue: blockedDrainQueue)
        defer { withExtendedLifetime(blockedRouter) {} }
        blockedRouter.setDatabase(blockedDB)

        let drainingQueuePath = tempDir.appendingPathComponent("draining-pending-stores.jsonl")
        let restoreDrainingQueuePath = setPendingStoreQueuePath(drainingQueuePath)
        defer { restoreDrainingQueuePath() }

        let drainingDBPath = tempDir.appendingPathComponent("draining.db").path
        let drainingDB = BrainDatabase(path: drainingDBPath)
        defer { drainingDB.close() }
        _ = try drainingDB.queuePendingStore(
            content: "A router drain must not wait behind another router's scheduler",
            tags: ["drain-isolation"],
            importance: 7,
            source: "mcp"
        )

        let drainingRouter = MCPRouter(profile: "full")
        defer { withExtendedLifetime(drainingRouter) {} }
        drainingRouter.setDatabase(drainingDB)

        let deadline = Date().addingTimeInterval(1.5)
        var storedContents: [String] = []
        while Date() < deadline {
            storedContents = (try? chunkContents(path: drainingDBPath)) ?? []
            // The row is visible at commit; the queue only lets go after the durability barrier
            // and rewrite that follow, so wait for both before asserting either.
            if storedContents.contains("A router drain must not wait behind another router's scheduler"),
               !FileManager.default.fileExists(atPath: drainingQueuePath.path) {
                break
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        XCTAssertTrue(
            storedContents.contains("A router drain must not wait behind another router's scheduler"),
            "one router's blocked queue scan must not stall another router's deferred-store drain"
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: drainingQueuePath.path))
    }

    func testReplayLimitInterruptedPassKeepsLegacyPositions() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let path = dir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let bytes = Data("""
        {"content":"first","tags":[],"importance":5,"source":"mcp","queue_id":"one"}
        {"content":"legacy","tags":[],"importance":5,"source":"mcp"}
        {"content":"last","tags":[],"importance":5,"source":"mcp","queue_id":"three"}
        """.utf8)
        try bytes.write(to: queue)
        var attempted = false
        db.onStoreTransactionForTesting = { attempted = true }
        let first = db.flushPendingStores(shouldReplay: { !attempted })
        db.onStoreTransactionForTesting = nil
        XCTAssertEqual(first.count, 1)
        XCTAssertEqual(try Data(contentsOf: queue), bytes)
        XCTAssertEqual(db.flushPendingStores().count, 2)
        XCTAssertEqual(try chunkContents(path: path), ["first", "legacy", "last"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
    }

    func testReplayLimitYieldsToWaitingAppend() throws {
        try checkReplayYield(forBackup: false)
    }

    func testReplayLimitYieldsToBackup() throws {
        try checkReplayYield(forBackup: true)
    }

    private func checkReplayYield(forBackup: Bool) throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let path = dir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let backlog = (0..<32).map { "waiting-\($0)" }
        let lines = backlog.map { #"{"content":"\#($0)","chunk_id":"\#($0)","tags":[],"importance":5,"source":"mcp"}"# }
        let bytes = Data((lines.joined(separator: "\n") + "\n").utf8)
        try bytes.write(to: queue)

        // Hold the first transaction until the competing request is observable.
        // A non-yielding pass blocks on the second note until the save has answered.
        let first = DispatchSemaphore(value: 0)
        let resumeFirst = DispatchSemaphore(value: 0)
        let remaining = DispatchGroup()
        remaining.enter()
        var attempts = 0
        db.onStoreTransactionForTesting = {
            attempts += 1
            if attempts == 1 {
                first.signal()
                XCTAssertEqual(resumeFirst.wait(timeout: .now() + 10), .success)
            } else if attempts == 2 {
                XCTAssertEqual(remaining.wait(timeout: .now() + 10), .success)
            }
        }
        let yielded = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        let router = MCPRouter(profile: "full", dbPath: path, onPendingStoresFlushed: { items in
            if items.count == 1 {
                XCTAssertEqual(items.first?.storedChunk.chunkID, backlog.first)
                yielded.signal()
                // Keep later passes out of the file until the receipt and bytes
                // have been checked. The callback runs after both locks are free.
                XCTAssertEqual(remaining.wait(timeout: .now() + 10), .success)
            } else {
                XCTAssertEqual(items.count, backlog.count)
                finished.signal()
            }
        })
        defer {
            resumeFirst.signal()
            router.backupSnapshotFinished()
            XCTAssertTrue(router.stopPendingStoreDrains())
        }
        router.setDatabase(db)
        do {
            defer { remaining.leave() }
            guard first.wait(timeout: .now() + 5) == .success else { return XCTFail("Replay never started") }
            if forBackup {
                router.backupSnapshotStarted()
                resumeFirst.signal()
                // The backup alone must interrupt replay, before the save even starts.
                XCTAssertEqual(yielded.wait(timeout: .now() + 5), .success)
            } else {
                db.failNextStoreWithBusyForTesting = true
            }
            let call = toolCall(id: 2, name: "brain_store", arguments: ["content": "second save"])
            let response = BrainDatabase.$appendWaitingForTesting.withValue({ resumeFirst.signal() }) {
                router.handle(call, deferStoreForBackup: forBackup)
            }
            let receipt = try XCTUnwrap(response["result"] as? [String: Any])
            XCTAssertEqual(receipt["status"] as? String, "DEFERRED")
            guard receipt["isError"] as? Bool != true else { return }
            if !forBackup { XCTAssertEqual(yielded.wait(timeout: .now() + 5), .success) }
            let file = try Data(contentsOf: queue)
            XCTAssertTrue(file.starts(with: bytes))
            XCTAssertEqual(file.split(separator: 0x0A).count, backlog.count + 1)
            XCTAssertEqual(try chunkContents(path: path), [backlog[0]])
        }
        if forBackup { router.backupSnapshotFinished() }
        XCTAssertEqual(finished.wait(timeout: .now() + 10), .success)
        XCTAssertEqual(try chunkContents(path: path), backlog + ["second save"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
    }

    func testReplayLimitAnswersBeforeBacklogAndDrainsWithoutAnotherRequest() throws {
        let dir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let queue = dir.appendingPathComponent("pending-stores.jsonl")
        let restore = setPendingStoreQueuePath(queue)
        defer { restore() }
        let path = dir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: path)
        defer { db.close() }
        let drains = DispatchQueue(label: "test.receipt-before-replay")
        let replayed = DispatchSemaphore(value: 0)
        let backlog = (0..<64).map { "waiting-\($0)" }
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drains, onPendingStoresFlushed: { items in
            XCTAssertEqual(items.map { $0.storedChunk.chunkID }, backlog)
            replayed.signal()
        })
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        router.setDatabase(db)
        drains.sync {} // Startup saw an empty file. Only this save can initiate replay.
        drains.suspend()
        do {
            defer { drains.resume() }
            let lines = backlog.map { #"{"content":"\#($0)","chunk_id":"\#($0)","tags":[],"importance":5,"source":"mcp"}"# }
            let bytes = Data((lines.joined(separator: "\n") + "\n").utf8)
            try bytes.write(to: queue)
            let call = toolCall(id: 1, name: "brain_store", arguments: ["content": "incoming"])
            let result = try XCTUnwrap(router.handle(call)["result"] as? [String: Any])
            XCTAssertEqual(result["status"] as? String, "STORED")
            XCTAssertEqual(result["flushed_count"] as? Int, 0)
            XCTAssertEqual((result["_brainbarFlushedQueuedChunks"] as? [[String: Any]])?.count, 0)
            XCTAssertEqual(try chunkContents(path: path), ["incoming"])
            XCTAssertEqual(try Data(contentsOf: queue), bytes)
        }
        XCTAssertEqual(replayed.wait(timeout: .now() + 15), .success)
        XCTAssertEqual(try chunkContents(path: path), ["incoming"] + backlog)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queue.path))
    }

    func testBrainStoreFlushesPendingQueueAfterSuccessfulStore() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let queuedPayload = """
        {"content":"Queued item should flush","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try queuedPayload.write(to: queuePath, atomically: true, encoding: .utf8)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        let replayed = DispatchSemaphore(value: 0)
        let router = MCPRouter(profile: "full", onPendingStoresFlushed: { _ in replayed.signal() })
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Live write triggers flush",
                    "tags": ["live"],
                    "importance": 5
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        XCTAssertNil(result?["isError"])
        XCTAssertEqual(result?["flushed_count"] as? Int, 0)
        XCTAssertEqual((result?["_brainbarFlushedQueuedChunks"] as? [[String: Any]])?.count, 0)
        XCTAssertEqual(replayed.wait(timeout: .now() + 5), .success)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path), "successful store should drain the pending queue")

        let contents = try chunkContents(path: dbPath)
        XCTAssertTrue(contents.contains("Queued item should flush"))
        XCTAssertTrue(contents.contains("Live write triggers flush"))
    }

    func testBrainStoreFlushesPendingQueueWhenCurrentStoreQueues() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let queuedPayload = """
        {"content":"Queued item should flush even when live write queues","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try (queuedPayload + "\n").write(to: queuePath, atomically: true, encoding: .utf8)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }
        db.failNextStoreWithBusyForTesting = true

        let replayed = DispatchSemaphore(value: 0)
        let drains = DispatchQueue(label: "test.queued-save-replay")
        let router = MCPRouter(profile: "full", pendingStoreDrainQueue: drains, onPendingStoresFlushed: { _ in replayed.signal() })
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        drains.suspend()
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 24,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Live write queues but still triggers flush",
                    "tags": ["live"],
                    "importance": 5
                ] as [String: Any]
            ] as [String: Any]
        ])

        drains.resume()
        let result = response["result"] as? [String: Any]
        XCTAssertNil(result?["isError"])
        // The live write queued (busy DB), but the existing backlog must still drain.
        XCTAssertEqual(result?["queued"] as? Bool, true)
        XCTAssertEqual(result?["flushed_count"] as? Int, 0)
        XCTAssertEqual((result?["_brainbarFlushedQueuedChunks"] as? [[String: Any]])?.count, 0)
        XCTAssertEqual(replayed.wait(timeout: .now() + 5), .success)

        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))
        XCTAssertEqual(try chunkContents(path: dbPath), [
            "Queued item should flush even when live write queues",
            "Live write queues but still triggers flush"
        ])
    }

    func testBrainStoreFlushKeepsMalformedQueueLines() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let seededQueue = """
        not-json
        {"content":"Queued valid item survives malformed sibling","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try seededQueue.write(to: queuePath, atomically: true, encoding: .utf8)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        let replayed = DispatchSemaphore(value: 0)
        let router = MCPRouter(profile: "full", onPendingStoresFlushed: { _ in replayed.signal() })
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Live write tolerates malformed queue lines",
                    "tags": ["live"],
                    "importance": 5
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        XCTAssertNil(result?["isError"])
        XCTAssertEqual(result?["flushed_count"] as? Int, 0)
        XCTAssertEqual((result?["_brainbarFlushedQueuedChunks"] as? [[String: Any]])?.count, 0)
        XCTAssertEqual(replayed.wait(timeout: .now() + 5), .success)

        let remainingText = try String(contentsOf: queuePath, encoding: .utf8)
        XCTAssertEqual(remainingText.trimmingCharacters(in: .whitespacesAndNewlines), "not-json")

        let contents = try chunkContents(path: dbPath)
        XCTAssertTrue(contents.contains("Queued valid item survives malformed sibling"))
        XCTAssertTrue(contents.contains("Live write tolerates malformed queue lines"))
    }

    func testBrainStoreFlushKeepsInvalidUTF8QueueLines() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let invalidLine = Data([0xC3, 0x28, 0x0A])
        let validLine = Data("""
        {"content":"Queued valid item survives invalid utf8 sibling","tags":["queued"],"importance":4,"source":"mcp"}
        """.utf8)
        try (invalidLine + validLine + Data([0x0A])).write(to: queuePath, options: .atomic)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        let replayed = DispatchSemaphore(value: 0)
        let router = MCPRouter(profile: "full", onPendingStoresFlushed: { _ in replayed.signal() })
        defer { XCTAssertTrue(router.stopPendingStoreDrains()) }
        router.setDatabase(db)

        let response = router.handle([
            "jsonrpc": "2.0",
            "id": 23,
            "method": "tools/call",
            "params": [
                "name": "brain_store",
                "arguments": [
                    "content": "Live write tolerates invalid utf8 queue lines",
                    "tags": ["live"],
                    "importance": 5
                ] as [String: Any]
            ] as [String: Any]
        ])

        let result = response["result"] as? [String: Any]
        XCTAssertNil(result?["isError"])
        XCTAssertEqual(result?["flushed_count"] as? Int, 0)
        XCTAssertEqual((result?["_brainbarFlushedQueuedChunks"] as? [[String: Any]])?.count, 0)
        XCTAssertEqual(replayed.wait(timeout: .now() + 5), .success)

        let remainingData = try Data(contentsOf: queuePath)
        XCTAssertEqual(remainingData, invalidLine)

        let contents = try chunkContents(path: dbPath)
        XCTAssertTrue(contents.contains("Queued valid item survives invalid utf8 sibling"))
        XCTAssertTrue(contents.contains("Live write tolerates invalid utf8 queue lines"))
    }

    func testBrainStoreLegacyQueueLinesStayIdempotentAcrossReplay() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let legacyLine = """
        {"content":"Legacy queue line without queue id","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try (legacyLine + "\n").write(to: queuePath, atomically: true, encoding: .utf8)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        let firstFlush = db.flushPendingStores()
        XCTAssertEqual(firstFlush.count, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))

        let metadata = try chunkMetadata(path: dbPath, content: "Legacy queue line without queue id")
        XCTAssertNotNil(metadata)
        XCTAssertTrue(metadata?.contains("brainbar_queue_id") == true)

        try (legacyLine + "\n").write(to: queuePath, atomically: true, encoding: .utf8)

        let secondFlush = db.flushPendingStores()
        XCTAssertTrue(secondFlush.isEmpty)

        let contents = try chunkContents(path: dbPath)
        XCTAssertEqual(contents.filter { $0 == "Legacy queue line without queue id" }.count, 1)
    }

    func testBrainStoreLegacyQueuePreservesDuplicatePayloadLines() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let legacyLine = """
        {"content":"Repeated legacy queue payload","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try (legacyLine + "\n" + legacyLine + "\n").write(to: queuePath, atomically: true, encoding: .utf8)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        let flushed = db.flushPendingStores()
        XCTAssertEqual(flushed.count, 2)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))

        let contents = try chunkContents(path: dbPath)
        XCTAssertEqual(contents.filter { $0 == "Repeated legacy queue payload" }.count, 2)
    }

    func testBrainStoreLegacyQueueDuplicateSurvivesPartialFlushCompaction() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let legacyLine = """
        {"content":"Repeated legacy queue payload with transient failure","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try (legacyLine + "\n" + legacyLine + "\n").write(to: queuePath, atomically: true, encoding: .utf8)

        let dbPath = tempDir.appendingPathComponent("brainbar.db").path
        let db = BrainDatabase(path: dbPath)
        defer { db.close() }

        try sqliteExec(path: dbPath, sql: """
            CREATE TRIGGER fail_second_repeated_legacy_insert
            BEFORE INSERT ON chunks
            WHEN NEW.content = 'Repeated legacy queue payload with transient failure'
                 AND (SELECT COUNT(*) FROM chunks WHERE content = NEW.content) > 0
            BEGIN
                SELECT RAISE(ABORT, 'fail second repeated legacy insert');
            END;
        """)

        let firstFlush = db.flushPendingStores()
        XCTAssertEqual(firstFlush.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath.path))
        let compactedQueue = try String(contentsOf: queuePath, encoding: .utf8)
        XCTAssertTrue(compactedQueue.contains("queue_id"))
        XCTAssertFalse(compactedQueue.contains("\n\n"))

        try sqliteExec(path: dbPath, sql: "DROP TRIGGER fail_second_repeated_legacy_insert")

        let secondFlush = db.flushPendingStores()
        XCTAssertEqual(secondFlush.count, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: queuePath.path))

        let contents = try chunkContents(path: dbPath)
        XCTAssertEqual(contents.filter { $0 == "Repeated legacy queue payload with transient failure" }.count, 2)
    }

    func testQueuePendingStorePreservesConcurrentFirstWrites() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }

        let iterations = 24
        let failureLock = NSLock()
        var failures: [String] = []

        DispatchQueue.concurrentPerform(iterations: iterations) { index in
            do {
                try db.queuePendingStore(
                    content: "Concurrent queue item \(index)",
                    tags: ["queued"],
                    importance: 5,
                    source: "mcp"
                )
            } catch {
                failureLock.lock()
                failures.append(String(describing: error))
                failureLock.unlock()
            }
        }

        XCTAssertTrue(failures.isEmpty, "queuePendingStore should serialize concurrent first writes without errors: \(failures)")

        let queuedText = try String(contentsOf: queuePath, encoding: .utf8)
        let lines = queuedText.split(whereSeparator: \.isNewline)
        XCTAssertEqual(lines.count, iterations)
        let queuedContents = try lines.map {
            try JSONDecoder().decode(BrainDatabase.PendingStoreItem.self, from: Data($0.utf8)).content
        }
        XCTAssertEqual(
            queuedContents.sorted(),
            (0..<iterations).map { "Concurrent queue item \($0)" }.sorted(),
            "Every submitted text must be queued exactly once"
        )
    }

    func testPendingStoreRetryReusesReceiptOnlyWithinConversationAndProject() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }
        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }

        func queue(
            project: String, conversation: String, tags: [String] = ["retry"]
        ) throws -> (queueID: String, queuedAt: String, chunkID: String) {
            try db.queuePendingStore(
                content: "same retry payload", tags: tags, importance: 5,
                source: "mcp", project: project, conversationID: conversation
            )
        }
        let first = try queue(project: "one", conversation: "session-a")
        let retry = try queue(project: "one", conversation: "session-a")
        XCTAssertEqual(retry.queueID, first.queueID)
        XCTAssertEqual(retry.chunkID, first.chunkID)
        XCTAssertEqual(retry.queuedAt, first.queuedAt)
        XCTAssertNotEqual(try queue(project: "two", conversation: "session-a").chunkID, first.chunkID)
        XCTAssertNotEqual(try queue(project: "one", conversation: "session-b").chunkID, first.chunkID)
        let other = try queue(project: "one", conversation: "session-a", tags: ["retry", "second"])
        XCTAssertNotEqual(other.queueID, first.queueID)
        XCTAssertEqual(try queue(project: "one", conversation: "session-a", tags: ["second", "retry", "retry"]).queueID,
                       other.queueID)
        XCTAssertEqual(db.pendingStoreQueueSnapshot().depth, 4)
    }

    func testQueuePendingStoreCreatesPrivateQueueFile() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }

        try db.queuePendingStore(
            content: "Private queued content",
            tags: ["queued"],
            importance: 5,
            source: "mcp"
        )

        XCTAssertEqual(try posixPermissions(path: queuePath), 0o600)
    }

    func testQueuePendingStoreRejectsAppendsPastConfiguredLineCap() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }
        let restoreMaxLines = setPendingStoreQueueMaxLines(3)
        defer { restoreMaxLines() }

        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }

        for index in 0..<3 {
            try db.queuePendingStore(
                content: "Queued item \(index)",
                tags: ["queued"],
                importance: 5,
                source: "mcp"
            )
        }

        XCTAssertThrowsError(try db.queuePendingStore(
            content: "Rejected queued item",
            tags: ["queued"],
            importance: 5,
            source: "mcp"
        ))

        let queuedText = try String(contentsOf: queuePath, encoding: .utf8)
        let lines = queuedText.split(whereSeparator: \.isNewline)
        XCTAssertEqual(lines.count, 3)
        XCTAssertTrue(queuedText.contains("Queued item 0"))
        XCTAssertTrue(queuedText.contains("Queued item 2"))
        XCTAssertFalse(queuedText.contains("Rejected queued item"))
        XCTAssertEqual(try posixPermissions(path: queuePath), 0o600)
    }

    func testBrainStoreFlushRewriteKeepsQueueFilePrivate() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let queuePath = tempDir.appendingPathComponent("pending-stores.jsonl")
        let restoreQueuePath = setPendingStoreQueuePath(queuePath)
        defer { restoreQueuePath() }

        let seededQueue = """
        not-json
        {"content":"Private rewritten queued item","tags":["queued"],"importance":4,"source":"mcp"}
        """
        try seededQueue.write(to: queuePath, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: queuePath.path)

        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }

        let flushed = db.flushPendingStores()

        XCTAssertEqual(flushed.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: queuePath.path))
        XCTAssertEqual(try posixPermissions(path: queuePath), 0o600)
    }

    func testShouldQueueOnlyTransientSQLiteStoreErrors() throws {
        let tempDir = makeTempTestDirectory()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let db = BrainDatabase(path: tempDir.appendingPathComponent("brainbar.db").path)
        defer { db.close() }

        XCTAssertTrue(db.shouldQueueStoreError(BrainDatabase.DBError.prepare(SQLITE_BUSY)))
        XCTAssertTrue(db.shouldQueueStoreError(BrainDatabase.DBError.step(SQLITE_LOCKED)))
        XCTAssertTrue(db.shouldQueueStoreError(BrainDatabase.DBError.exec(SQLITE_BUSY, "database is busy")))

        XCTAssertFalse(db.shouldQueueStoreError(BrainDatabase.DBError.prepare(SQLITE_ERROR)))
        XCTAssertFalse(db.shouldQueueStoreError(BrainDatabase.DBError.step(SQLITE_CORRUPT)))
        XCTAssertFalse(db.shouldQueueStoreError(BrainDatabase.DBError.exec(SQLITE_CANTOPEN, "cannot open database")))
        XCTAssertFalse(db.shouldQueueStoreError(NSError(domain: "test", code: 1)))
    }

    // MARK: - Notifications (no id)

    func testNotificationDoesNotRequireResponse() {
        let router = MCPRouter(profile: "full")
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        ]

        let response = router.handle(request)
        // Notifications should return empty/nil response (no id to respond to)
        XCTAssertTrue(response.isEmpty || response["id"] == nil)
    }
}

private func makeTempTestDirectory() -> URL {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
}

private func syncPendingStoreTestDirectory(_ directory: URL) throws {
    let fd = open(directory.path, O_RDONLY | O_DIRECTORY)
    guard fd >= 0 else { throw BrainDatabase.DBError.exec(SQLITE_IOERR, "test directory open failed") }
    defer { Darwin.close(fd) }
    try BrainDatabase.syncPendingStoreDescriptor(fd)
}

private func setPendingStoreQueuePath(_ path: URL) -> () -> Void {
    let previous = ProcessInfo.processInfo.environment["BRAINBAR_PENDING_STORES_PATH"]
    setenv("BRAINBAR_PENDING_STORES_PATH", path.path, 1)
    return {
        if let previous {
            setenv("BRAINBAR_PENDING_STORES_PATH", previous, 1)
        } else {
            unsetenv("BRAINBAR_PENDING_STORES_PATH")
        }
    }
}

private func setPendingStoreQueueMaxLines(_ maxLines: Int) -> () -> Void {
    let key = "BRAINBAR_PENDING_STORES_MAX_LINES"
    let previous = ProcessInfo.processInfo.environment[key]
    setenv(key, String(maxLines), 1)
    return {
        if let previous {
            setenv(key, previous, 1)
        } else {
            unsetenv(key)
        }
    }
}

private func posixPermissions(path: URL) throws -> Int {
    let attributes = try FileManager.default.attributesOfItem(atPath: path.path)
    return (attributes[.posixPermissions] as? NSNumber)?.intValue ?? 0
}

private func readSinglePendingStorePayload(queuePath: URL) throws -> [String: Any]? {
    guard FileManager.default.fileExists(atPath: queuePath.path) else { return nil }
    let queuedText = try String(contentsOf: queuePath, encoding: .utf8)
    let lines = queuedText.split(whereSeparator: \.isNewline)
    guard lines.count == 1 else { return nil }
    let data = Data(lines[0].utf8)
    return try JSONSerialization.jsonObject(with: data) as? [String: Any]
}

private func chunkContents(path: String) throws -> [String] {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "MCPRouterTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }

    var stmt: OpaquePointer?
    let sql = "SELECT content FROM chunks ORDER BY rowid ASC"
    let prepareRC = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
    guard prepareRC == SQLITE_OK else {
        throw NSError(domain: "MCPRouterTests", code: Int(prepareRC))
    }
    defer { sqlite3_finalize(stmt) }

    var results: [String] = []
    while sqlite3_step(stmt) == SQLITE_ROW {
        if let value = sqlite3_column_text(stmt, 0) {
            results.append(String(cString: value))
        }
    }
    return results
}

private struct ChunkSessionState: Equatable {
    let content: String
    let conversationID: String?
    let position: Int64?
}

private func chunkSessionStates(path: String) throws -> [ChunkSessionState] {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "MCPRouterTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }

    var stmt: OpaquePointer?
    let sql = "SELECT content, conversation_id, position FROM chunks ORDER BY rowid ASC"
    let prepareRC = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
    guard prepareRC == SQLITE_OK else {
        throw NSError(domain: "MCPRouterTests", code: Int(prepareRC))
    }
    defer { sqlite3_finalize(stmt) }

    var results: [ChunkSessionState] = []
    while sqlite3_step(stmt) == SQLITE_ROW {
        let content = sqlite3_column_text(stmt, 0).map { String(cString: $0) } ?? ""
        let conversationID = sqlite3_column_text(stmt, 1).map { String(cString: $0) }
        let position = sqlite3_column_type(stmt, 2) == SQLITE_NULL ? nil : sqlite3_column_int64(stmt, 2)
        results.append(
            ChunkSessionState(content: content, conversationID: conversationID, position: position)
        )
    }
    return results
}

private func chunkMetadata(path: String, content: String) throws -> String? {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "MCPRouterTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }

    var stmt: OpaquePointer?
    let sql = "SELECT metadata FROM chunks WHERE content = ? ORDER BY rowid DESC LIMIT 1"
    let prepareRC = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
    guard prepareRC == SQLITE_OK else {
        throw NSError(domain: "MCPRouterTests", code: Int(prepareRC))
    }
    defer { sqlite3_finalize(stmt) }

    let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    sqlite3_bind_text(stmt, 1, content, -1, transient)
    guard sqlite3_step(stmt) == SQLITE_ROW else {
        return nil
    }
    guard let value = sqlite3_column_text(stmt, 0) else {
        return nil
    }
    return String(cString: value)
}

private func chunkEnrichedAt(path: String, id: String) throws -> String? {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "MCPRouterTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }

    var stmt: OpaquePointer?
    let sql = "SELECT enriched_at FROM chunks WHERE id = ? LIMIT 1"
    let prepareRC = sqlite3_prepare_v2(db, sql, -1, &stmt, nil)
    guard prepareRC == SQLITE_OK else {
        throw NSError(domain: "MCPRouterTests", code: Int(prepareRC))
    }
    defer { sqlite3_finalize(stmt) }

    let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    sqlite3_bind_text(stmt, 1, id, -1, transient)
    guard sqlite3_step(stmt) == SQLITE_ROW else {
        return nil
    }
    guard let value = sqlite3_column_text(stmt, 0) else {
        return nil
    }
    return String(cString: value)
}

private func toolCall(id: Int, name: String, arguments: [String: Any]) -> [String: Any] {
    [
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": [
            "name": name,
            "arguments": arguments
        ] as [String: Any]
    ]
}

private func toolText(_ response: [String: Any]) throws -> String {
    let result = try XCTUnwrap(response["result"] as? [String: Any])
    XCTAssertNil(result["isError"], String(describing: result))
    let content = try XCTUnwrap(result["content"] as? [[String: Any]])
    return content.compactMap { $0["text"] as? String }.joined(separator: "\n")
}

private func sqlitePragma(handle: OpaquePointer?, name: String) throws -> String {
    guard let handle else {
        throw NSError(domain: "MCPRouterTests", code: Int(SQLITE_MISUSE))
    }
    var stmt: OpaquePointer?
    let sql = "PRAGMA \(name)"
    let prepareRC = sqlite3_prepare_v2(handle, sql, -1, &stmt, nil)
    guard prepareRC == SQLITE_OK else {
        throw NSError(domain: "MCPRouterTests", code: Int(prepareRC))
    }
    defer { sqlite3_finalize(stmt) }

    guard sqlite3_step(stmt) == SQLITE_ROW,
          let value = sqlite3_column_text(stmt, 0) else {
        throw NSError(domain: "MCPRouterTests", code: Int(SQLITE_EMPTY))
    }
    return String(cString: value)
}

private func sqliteExec(path: String, sql: String) throws {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "MCPRouterTests", code: Int(rc))
    }
    defer { sqlite3_close(db) }

    let execRC = sqlite3_exec(db, sql, nil, nil, nil)
    guard execRC == SQLITE_OK else {
        throw NSError(domain: "MCPRouterTests", code: Int(execRC))
    }
}

private func openSQLiteConnection(path: String) throws -> OpaquePointer {
    var db: OpaquePointer?
    let rc = sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil)
    guard rc == SQLITE_OK, let db else {
        throw NSError(domain: "MCPRouterTests", code: Int(rc))
    }
    return db
}

// MARK: - Issue #726 Part B — tool-description house style
//
// skillCreator's measured norm across 86 golems skills (check-skill-library.mjs):
// median 125 chars, p90 263, max 475. Etan, 2026-08-19: "the tool descriptions
// should be extremely short. Just tell them what to do with it." The shape is
// (a) what it does as a verb phrase, (b) the words a user actually says, and
// (c) a one-clause not-for ONLY where a sibling tool is genuinely confusable.
final class ToolDescriptionHouseStyleTests: XCTestCase {
    /// Tools with a near-neighbour an agent can plausibly pick instead. Only these
    /// owe a not-for clause; a tool with no near-neighbour does not.
    private static let confusableSiblings: [String: [String]] = [
        "brain_search": ["brain_recall"],
        "brain_recall": ["brain_search"],
        "brain_entity": ["brain_search"],
        "brain_store": ["brain_digest"],
        "brain_digest": ["brain_store"],
        "brain_update": ["brain_store", "brain_archive"],
        "brain_archive": ["brain_supersede"],
        "brain_supersede": ["brain_archive"],
    ]

    private func descriptions() -> [String: String] {
        var result: [String: String] = [:]
        for definition in MCPRouter.toolDefinitions {
            guard let name = definition["name"] as? String,
                  let description = definition["description"] as? String else { continue }
            result[name] = description
        }
        return result
    }

    func testEveryToolHasANonEmptyDescription() {
        for definition in MCPRouter.toolDefinitions {
            let name = (definition["name"] as? String) ?? "unknown"
            let description = (definition["description"] as? String) ?? ""
            XCTAssertFalse(description.isEmpty, "\(name) has no description")
        }
    }

    func testDescriptionsStayWithinTheHouseStyleBudget() {
        let lengths = descriptions().values.map(\.count).sorted()
        XCTAssertFalse(lengths.isEmpty)

        for (name, description) in descriptions() {
            // Hard cap, parity with tests/test_tool_description_quality.py.
            XCTAssertLessThan(description.count, 1024, "\(name) is \(description.count) chars")
            // Doctrine max is 475; BrainBar's palette is small enough to sit well under it.
            XCTAssertLessThanOrEqual(
                description.count,
                320,
                "\(name) is \(description.count) chars — over the per-tool ceiling"
            )
        }

        let median = lengths[lengths.count / 2]
        XCTAssertLessThanOrEqual(median, 175, "median description length is \(median) chars")
    }

    func testConfusableToolsNameTheSiblingToUseInstead() {
        let all = descriptions()
        for (name, siblings) in Self.confusableSiblings {
            let description = try? XCTUnwrap(all[name])
            let text = description ?? ""
            XCTAssertTrue(
                siblings.contains { text.contains($0) },
                "\(name) is confusable with \(siblings.joined(separator: "/")) and must name the alternative"
            )
        }
    }

    /// PR #725's outcome contract must survive the shortening — compressed, not cut.
    /// Its ENFORCEMENT is the write-time dedupe, not this sentence; the sentence only
    /// stops an agent re-storing on an ambiguous response.
    func testBrainStoreKeepsItsOutcomeContract() throws {
        let description = try XCTUnwrap(descriptions()["brain_store"])
        for outcome in ["STORED", "DUPLICATE", "MERGED", "DEFERRED", "REJECTED", "ERROR"] {
            XCTAssertTrue(description.contains(outcome), "brain_store lost the \(outcome) outcome")
        }
        XCTAssertTrue(description.contains("do NOT re-store"))
    }
}
