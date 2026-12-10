import XCTest
@testable import CADVERT

final class ModelsDecodingTests: XCTestCase {
    let convertJSON = """
    {
      "session_id": "abc-123",
      "hsd": "PART: bracket\\nUNITS: mm",
      "images": [
        {"name": "bracket_front", "url": "/sessions/abc-123/views/bracket_front.png"},
        {"name": "bracket_iso", "url": "/sessions/abc-123/views/bracket_iso.png"}
      ],
      "format": "STEP",
      "is_mesh": false,
      "filename": "bracket.step",
      "units": "mm",
      "summary": {
        "format": "STEP", "schema": "AP214", "units": "mm", "is_mesh": false,
        "faces": 8, "edges": 18, "bodies": 1, "gdt_count": 2,
        "features": {"THROUGH_HOLE": 2, "PATTERN": 1}
      }
    }
    """

    func testConvertResponseDecodes() throws {
        let r = try JSONDecoder().decode(ConvertResponse.self, from: Data(convertJSON.utf8))
        XCTAssertEqual(r.sessionId, "abc-123")
        XCTAssertEqual(r.images.count, 2)
        XCTAssertEqual(r.images[1].label, "iso")
        XCTAssertEqual(r.summary.faces, 8)
        XCTAssertEqual(r.summary.features?["THROUGH_HOLE"], 2)
        XCTAssertEqual(r.summary.sortedFeatures.first?.name, "THROUGH_HOLE")

        let session = PartSession(r)
        XCTAssertEqual(session.stem, "bracket")
        XCTAssertEqual(session.systemSummaryLine,
                       "bracket.step processed · 8 faces · 18 edges · mm · 2 through hole, 1 pattern")
    }

    func testImageURLResolvesAgainstBase() throws {
        let r = try JSONDecoder().decode(ConvertResponse.self, from: Data(convertJSON.utf8))
        let base = URL(string: "http://127.0.0.1:8765")!
        XCTAssertEqual(r.images[0].resolvedURL(base: base)?.absoluteString,
                       "http://127.0.0.1:8765/sessions/abc-123/views/bracket_front.png")
    }

    func testMeshSummaryLine() throws {
        var r = try JSONDecoder().decode(ConvertResponse.self, from: Data(convertJSON.utf8))
        r.isMesh = true; r.format = "STL"; r.filename = "part.stl"
        XCTAssertEqual(PartSession(r).systemSummaryLine, "part.stl · STL (mesh) · Ask about shape and size.")
    }

    func testExportsOfferedForEachKindOfPart() throws {
        let r = try JSONDecoder().decode(ConvertResponse.self, from: Data(convertJSON.utf8))
        func offered(_ s: PartSession) -> [PartExport] { PartExport.allCases.filter { $0.isAvailable(for: s) } }

        // A STEP part: meshes and its feature table — not STEP again, and no BOM for one part.
        XCTAssertEqual(offered(PartSession(r)), [.stl, .threeMF, .obj, .glb, .features])

        var iges = r; iges.format = "IGES"
        XCTAssertTrue(offered(PartSession(iges)).contains(.step))

        var assembly = r; assembly.summary.components = 6; assembly.summary.parts = 2
        XCTAssertTrue(offered(PartSession(assembly)).contains(.bom))

        var mesh = r; mesh.isMesh = true; mesh.format = "STL"; mesh.summary.features = nil
        XCTAssertEqual(offered(PartSession(mesh)), [.stl, .threeMF, .obj, .glb])

        XCTAssertEqual(PartExport.threeMF.filename(for: "bracket"), "bracket.3mf")
        XCTAssertEqual(PartExport.bom.filename(for: "bracket"), "bracket BOM.csv")
        XCTAssertEqual(PartExport.threeMF.contentType.preferredFilenameExtension, "3mf")
        XCTAssertEqual(PartExport.glb.contentType.preferredFilenameExtension, "glb")
        XCTAssertEqual(PartExport.step.contentType.preferredFilenameExtension, "step")
    }

    func testAssemblyCountsDecode() throws {
        let s = try JSONDecoder().decode(PartSummary.self, from: Data(#"{"components": 6, "parts": 2}"#.utf8))
        XCTAssertEqual(s.components, 6)
        XCTAssertEqual(s.parts, 2)
    }

    func testServerConfigDecodes() throws {
        let cfg = try JSONDecoder().decode(ServerConfig.self,
            from: Data(#"{"local_only": true, "max_file_mb": 500, "design": true, "drawing": true}"#.utf8))
        XCTAssertEqual(cfg.localOnly, true)
        XCTAssertEqual(cfg.maxFileMB, 500)
        XCTAssertEqual(cfg.design, true)
        XCTAssertEqual(cfg.drawing, true)
    }

    func testServerConfigToleratesMissingFields() throws {
        // The engine ships separately from the app; an unknown or older /config must
        // still connect rather than failing to decode.
        let cfg = try JSONDecoder().decode(ServerConfig.self, from: Data("{}".utf8))
        XCTAssertNil(cfg.localOnly)
        XCTAssertNil(cfg.providers)
        XCTAssertNil(cfg.design)      // an older engine: no Design button
        XCTAssertNil(cfg.drawing)
    }

    func testErrorMapping() {
        let plain = Data(#"{"detail": "File too large"}"#.utf8)
        XCTAssertEqual(CadvertError.from(status: 413, data: plain), .http(status: 413, message: "File too large"))

        let needsKey = Data(#"{"detail": {"error": "api_key_required", "provider": "anthropic", "message": "Add your Anthropic API key"}}"#.utf8)
        XCTAssertEqual(CadvertError.from(status: 400, data: needsKey), .apiKeyRequired("Add your Anthropic API key"))

        XCTAssertEqual(CadvertError.from(status: 401, data: Data()), .unauthorized("unauthorized"))
    }

    func testSupportedFormats() {
        XCTAssertEqual(SupportedFormat.from(filename: "Part.STP"), .stp)
        XCTAssertEqual(SupportedFormat.from(filename: "Drawing.DXF"), .dxf)
        XCTAssertNil(SupportedFormat.from(filename: "drawing.dwg"))
        XCTAssertEqual(SupportedFormat.allCases.filter(\.isDrawing), [.dxf])
        XCTAssertTrue(SupportedFormat.step.isFullAnalysis)
        XCTAssertFalse(SupportedFormat.stl.isFullAnalysis)
    }

    func testProcessingStagesMatchWebUI() {
        XCTAssertEqual(ProcessingStages.label(elapsed: 0), "Uploading file…")
        XCTAssertEqual(ProcessingStages.label(elapsed: 2), "Loading geometry…")
        XCTAssertEqual(ProcessingStages.label(elapsed: 9), "Building topology graph…")
        XCTAssertEqual(ProcessingStages.label(elapsed: 31), "Detecting features…")
        XCTAssertEqual(ProcessingStages.label(elapsed: 40), "Computing spatial relationships…")
        XCTAssertEqual(ProcessingStages.label(elapsed: 100), "Rendering views…")
        XCTAssertEqual(ProcessingStages.label(elapsed: 200), "Almost there…")
        XCTAssertEqual(ProcessingStages.percent(elapsed: 0), 5)
        XCTAssertEqual(ProcessingStages.percent(elapsed: 10), 14)
        XCTAssertEqual(ProcessingStages.percent(elapsed: 1000), 95)
    }

    func testToolLabels() {
        XCTAssertEqual(ToolLabels.label(for: "measure_distance"), "Computing exact distance")
        XCTAssertEqual(ToolLabels.label(for: "mystery"), "Calling mystery")
    }
}
