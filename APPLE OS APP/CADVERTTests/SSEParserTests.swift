import XCTest
@testable import CADVERT

final class SSEParserTests: XCTestCase {
    func testContentLine() {
        XCTAssertEqual(SSEParser.parse(line: #"data: {"content": "Hello"}"#), .content("Hello"))
    }

    func testToolCallLine() {
        XCTAssertEqual(SSEParser.parse(line: #"data: {"tool_call": "get_feature"}"#), .toolCall("get_feature"))
    }

    func testHighlightLine() {
        XCTAssertEqual(SSEParser.parse(line: #"data: {"highlight": {"faces": [12, 30], "label": "Thinnest wall · 1.6 mm"}}"#),
                       .highlight(ViewerHighlight(faces: [12, 30], label: "Thinnest wall · 1.6 mm")))
        XCTAssertEqual(SSEParser.parse(line: #"data: {"highlight": {"faces": [4]}}"#),
                       .highlight(ViewerHighlight(faces: [4], label: "")))
        XCTAssertNil(SSEParser.parse(line: #"data: {"highlight": {"faces": []}}"#))
    }

    func testPartLine() throws {
        let line = #"data: {"part": {"session_id": "s1", "hsd": "", "tier0": "PART: Plate", "images": [], "format": "Generated", "is_mesh": false, "filename": "Plate.step", "units": "mm", "summary": {"faces": 12, "features": {"THROUGH_HOLE": 4}}, "design": true, "version": 2, "recipe": {"name": "Plate", "steps": [{"op": "box", "size": [80, 50, 6]}]}}}"#
        guard case .part(let r, let recipe)? = SSEParser.parse(line: line) else { return XCTFail("not a part event") }
        XCTAssertEqual(r.sessionId, "s1")
        XCTAssertEqual(r.design, true)
        XCTAssertEqual(r.version, 2)
        XCTAssertEqual(r.summary.features?["THROUGH_HOLE"], 4)
        let object = try JSONSerialization.jsonObject(with: try XCTUnwrap(recipe)) as? [String: Any]
        XCTAssertEqual(object?["name"] as? String, "Plate")

        let session = PartSession(r)
        XCTAssertTrue(session.isDesign && session.hasPart)
        XCTAssertEqual(session.stem, "Plate")
        XCTAssertTrue(PartExport.step.isAvailable(for: session))
    }

    /// The recipe is kept as it was written: its names are worked out, and its counters nest, in order.
    func testARecipeKeepsItsOrder() throws {
        let recipe = #"{"name": "Ring", "params": {"w": 80, "a": "=w/2", "z": 3, "b": "=a+z"}, "steps": []}"#
        let text = String(data: try JSONEncoder().encode(recipe), encoding: .utf8)!
        let line = #"data: {"part": {"session_id": "s1", "hsd": "", "tier0": "", "images": [], "format": "Generated", "is_mesh": false, "filename": "Ring.step", "units": "mm", "summary": {}, "design": true, "version": 1, "recipe": \#(recipe), "recipe_json": \#(text)}}"#
        guard case .part(_, let kept)? = SSEParser.parse(line: line) else { return XCTFail("not a part event") }
        XCTAssertEqual(kept.map { String(decoding: $0, as: UTF8.self) }, recipe)
    }

    func testEmptyDesignHasNoPart() throws {
        let json = #"{"session_id": "s2", "hsd": "", "tier0": "", "images": [], "format": "Generated", "is_mesh": false, "filename": "New part.step", "units": "mm", "summary": {}, "design": true, "version": 0}"#
        let session = PartSession(try JSONDecoder().decode(ConvertResponse.self, from: Data(json.utf8)))
        XCTAssertTrue(session.isDesign)
        XCTAssertFalse(session.hasPart)
        XCTAssertTrue(session.systemSummaryLine.hasPrefix("New part"))
    }

    func testDrawingPartLine() throws {
        let line = #"data: {"part": {"session_id": "d1", "hsd": "DRAWING: Gasket", "tier0": "DRAWING: Gasket", "images": [], "format": "Drawing", "is_mesh": false, "filename": "Gasket.dxf", "units": "mm", "summary": {"format": "Drawing", "entities": 5, "layers": 3, "features": {"CIRCLE": 3, "LWPOLYLINE": 1, "DIMENSION": 1}, "sheet": "A3 landscape", "scale": "1:1"}, "design": true, "drawing": true, "version": 1, "recipe": {"name": "Gasket", "steps": [{"op": "rect", "size": [120, 80]}]}}}"#
        guard case .part(let r, _)? = SSEParser.parse(line: line) else { return XCTFail("not a part event") }
        let session = PartSession(r)
        XCTAssertTrue(session.isDrawing && session.isDesign && session.hasPart)
        XCTAssertEqual(session.kind, .drawing)
        XCTAssertEqual(session.summary.entities, 5)
        XCTAssertEqual(session.summary.scale, "1:1")
        XCTAssertTrue(session.systemSummaryLine.contains("5 entities"))
        // A drawing saves as DXF or SVG, never as a mesh or STEP.
        XCTAssertEqual(PartExport.allCases.filter { $0.isAvailable(for: session) }, [.dxf, .svg])
    }

    func testEmptyDrawingHasNoDrawing() throws {
        let json = #"{"session_id": "d2", "hsd": "", "tier0": "", "images": [], "format": "Drawing", "is_mesh": false, "filename": "New drawing.dxf", "units": "mm", "summary": {}, "design": true, "drawing": true, "version": 0}"#
        let session = PartSession(try JSONDecoder().decode(ConvertResponse.self, from: Data(json.utf8)))
        XCTAssertFalse(session.hasPart)
        XCTAssertTrue(session.systemSummaryLine.hasPrefix("New drawing"))
    }

    func testErrorLine() {
        XCTAssertEqual(SSEParser.parse(line: #"data: {"error": "boom"}"#), .error("boom"))
    }

    func testDone() {
        XCTAssertEqual(SSEParser.parse(line: "data: [DONE]"), .done)
    }

    func testIgnoresNonDataAndPartialJSON() {
        XCTAssertNil(SSEParser.parse(line: ""))
        XCTAssertNil(SSEParser.parse(line: "event: ping"))
        XCTAssertNil(SSEParser.parse(line: #"data: {"content": "unterminated"#))
    }

    func testTrailingNewlineTolerated() {
        XCTAssertEqual(SSEParser.parse(line: "data: {\"content\": \"x\"}\r"), .content("x"))
    }
}
