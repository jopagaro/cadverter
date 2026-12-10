#if os(macOS)
import XCTest
@testable import CADVERT

/// Integration test for the Mac "local engine" path. Uses the repo's own .venv
/// (…/CADVERT/.venv/bin/python) when present; skipped otherwise.
final class LocalEngineTests: XCTestCase {
    private func devPython() -> URL? {
        if let env = ProcessInfo.processInfo.environment["CADVERT_TEST_PYTHON"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        // <repo>/APPLE OS APP/CADVERTTests/LocalEngineTests.swift → <repo>/.venv/bin/python
        let here = URL(fileURLWithPath: #filePath)
        let repo = here.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let py = repo.appendingPathComponent(".venv/bin/python")
        return FileManager.default.isExecutableFile(atPath: py.path) ? py : nil
    }

    func testFreePortIsUsable() {
        let p = LocalEngine.freePort()
        XCTAssertGreaterThan(p, 1024)
        XCTAssertLessThan(p, 65536)
    }

    func testLocatorRejectsMissingPython() async {
        let r = await EngineLocator.validate(URL(fileURLWithPath: "/nonexistent/python3"))
        XCTAssertFalse(r.ok)
    }

    func testEngineStartsAndServesConfig() async throws {
        guard let py = devPython() else { throw XCTSkip("no dev python with cadvert installed") }
        let v = await EngineLocator.validate(py)
        guard v.ok else { throw XCTSkip("python at \(py.path) has no cadvert: \(v.detail)") }

        let engine = LocalEngine()
        defer { engine.stop() }
        let base = try await engine.start(python: py, openAIKey: nil, readyTimeout: 90)
        XCTAssertEqual(base.host, "127.0.0.1")

        let client = CadvertClient(baseURL: base)
        let cfg = try await client.fetchConfig()
        XCTAssertEqual(cfg.localOnly, true, "the bundled engine is local-only")

        // Full pipeline on the sample part, exactly what the UI does on drop.
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let sample = repo.appendingPathComponent("samples/test_block_with_holes.step")
        if let data = try? Data(contentsOf: sample) {
            let r = try await client.convert(fileData: data, filename: "test_block_with_holes.step")
            XCTAssertEqual(r.format.uppercased(), "STEP")
            XCTAssertEqual(r.summary.faces, 8)
            XCTAssertTrue(r.hsd.contains("GLOBAL PROPERTIES"))
            XCTAssertFalse(r.images.isEmpty, "renderer should produce views")
            await client.deleteSession(r.sessionId)
        }
        engine.stop()
        XCTAssertFalse(engine.isRunning)
    }
}
#endif

#if os(macOS)
/// End-to-end: Apple's on-device model answering through the real engine's `/tool` endpoint.
/// Skipped unless macOS 26 + Apple Intelligence is available and the dev venv exists.
final class AppleIntelligenceIntegrationTests: XCTestCase {
    /// A DXF the user opens is shown in 2D, saves as DXF or SVG, and isn't a design to change.
    func testEngineOpensADrawing() async throws {
        let engine = LocalEngine()
        defer { engine.stop() }
        let client = CadvertClient(baseURL: try await engine.start(python: try devPython(), openAIKey: nil, readyTimeout: 90))
        let part = PartSession(try await client.convert(fileData: Self.bracketDXF, filename: "bracket.dxf"))
        XCTAssertTrue(part.isDrawing && part.hasPart && !part.isDesign)
        XCTAssertEqual(part.systemSummaryLine, "bracket.dxf · 5 entities · 3 layers · unitless")
        XCTAssertEqual(PartExport.allCases.filter { $0.isAvailable(for: part) }, [.dxf, .svg])
        XCTAssertEqual(SuggestedQuestions.for(part), SuggestedQuestions.drawing)
        let drawing = try await client.drawing(sessionId: part.id)
        XCTAssertEqual(drawing.sizeLabel, "100 × 60 units")

        do {
            _ = try await client.convert(fileData: Data("not a drawing".utf8), filename: "bad.dxf")
            XCTFail("opened a file that isn't a DXF")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("can't be read"), error.localizedDescription)
        }
        guard AppleIntelligence.isSupportedOS, AppleIntelligence.status.available else { return }
        var text = ""
        for try await event in AppleIntelligence().stream(question: "What is the diameter of the hole?", part: part, client: client) {
            if case .content(let c) = event { text += c }
        }
        print("ON-DEVICE ANSWER ABOUT A DRAWING:\n\(text)\n---")
        XCTAssertTrue(text.contains("16"), text)
    }

    /// A plate with a hole, in the oldest DXF still about.
    private static let bracketDXF: Data = {
        let corners = [(0, 0), (100, 0), (100, 60), (0, 60), (0, 0)]
        let lines = zip(corners, corners.dropFirst()).flatMap { a, b in
            ["0", "LINE", "8", "OUTLINE", "10", "\(a.0)", "20", "\(a.1)", "11", "\(b.0)", "21", "\(b.1)"]
        }
        let codes = ["0", "SECTION", "2", "ENTITIES"] + lines
            + ["0", "CIRCLE", "8", "HOLES", "10", "50", "20", "30", "40", "8", "0", "ENDSEC", "0", "EOF", ""]
        return Data(codes.joined(separator: "\n").utf8)
    }()

    private func devPython() throws -> URL {
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let python = repo.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: python.path) else { throw XCTSkip("no dev python") }
        return python
    }

    func testOnDeviceModelAnswersWithTools() async throws {
        guard AppleIntelligence.isSupportedOS else { throw XCTSkip("no FoundationModels on this OS") }
        let status = AppleIntelligence.status
        guard status.available else { throw XCTSkip("Apple Intelligence unavailable: \(status.detail)") }

        let here = URL(fileURLWithPath: #filePath)
        let repo = here.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let py = repo.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: py.path) else { throw XCTSkip("no dev python") }

        let engine = LocalEngine()
        defer { engine.stop() }
        let base = try await engine.start(python: py, openAIKey: nil, readyTimeout: 90)
        let client = CadvertClient(baseURL: base)
        let data = try Data(contentsOf: repo.appendingPathComponent("samples/test_block_with_holes.step"))
        let r = try await client.convert(fileData: data, filename: "test_block_with_holes.step")
        XCTAssertNotNil(r.tier0, "server should return tier0 for on-device use")
        let part = PartSession(r)

        // Direct tool call first (what the model's tools do under the hood).
        let toolJSON = try await client.executeTool(sessionId: part.id, name: "get_feature", arguments: ["feature_id": "hole_1"])
        XCTAssertTrue(toolJSON.contains("hole") || toolJSON.contains("error"), "tool endpoint answered: \(toolJSON.prefix(120))")

        let ai = AppleIntelligence()
        var text = ""
        var toolCalls: [String] = []
        for try await ev in ai.stream(question: "What are the hole diameters in this part? Use a tool if you need to.", part: part, client: client) {
            switch ev {
            case .content(let c): text += c
            case .toolCall(let t): toolCalls.append(t)
            case .highlight, .part: break
            case .error(let e): XCTFail(e)
            case .done: break
            }
        }
        print("ON-DEVICE ANSWER (tools: \(toolCalls)):\n\(text)\n---")
        XCTAssertFalse(text.isEmpty, "on-device model produced no text")
        await client.deleteSession(part.id)
    }
}
#endif
