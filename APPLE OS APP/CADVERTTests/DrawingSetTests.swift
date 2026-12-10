import XCTest
@testable import CADVERT

/// Sets of drawings: many sheets in one session.
final class DrawingSetTests: XCTestCase {
    private static func sheets(_ numbers: [String]) -> String {
        numbers.map { #"{"number": "\#($0)", "title": "PLAN \#($0)", "size": "ARCH_D", "scale": "1:100"}"# }.joined(separator: ", ")
    }

    private static func set(_ numbers: [String], version: Int = 1) -> ConvertResponse {
        let sheets = numbers.isEmpty ? "" : #", "sheets": [\#(sheets(numbers))]"#
        return try! JSONDecoder().decode(ConvertResponse.self, from: Data("""
        {"session_id": "d1", "hsd": "h", "images": [], "format": "Drawing", "is_mesh": false, "filename": "Cabin.dxf", "units": "mm",
         "design": true, "drawing": true, "version": \(version), "summary": {"entities": 9, "layers": 3, "sheet": "A3", "scale": "1:50"}\(sheets)}
        """.utf8))
    }

    private static let preview = Data(#"{"units": "mm", "bounds": [0, 0, 10, 5], "strokes": [], "fills": []}"#.utf8)

    private static func engine() async throws -> FakeEngine {
        try await FakeEngine { path in
            if path == "/config" { return Data(#"{"design": true, "drawing": true, "drawing_sets": true}"#.utf8) }
            if path.hasPrefix("/drawing/") { return preview }
            if path.hasPrefix("/chat/") { return Data("data: [DONE]\n\n".utf8) }
            return nil
        }
    }

    func testSheetsDecode() {
        let set = PartSession(Self.set(["A-101", "A-102"]))
        XCTAssertTrue(set.isSet)
        XCTAssertEqual(set.systemSummaryLine, "Cabin.dxf · 2 sheets · 9 entities · mm")
        XCTAssertEqual(PartSession(Self.set([])).systemSummaryLine, "Cabin.dxf · 9 entities · 3 layers · mm")
        XCTAssertEqual(set.sheets[0].label, "A-101 · PLAN A-101")
        XCTAssertEqual(set.sheets[0].paper, "ARCH D at 1:100")
        XCTAssertFalse(PartSession(Self.set([])).isSet)
        XCTAssertEqual(DrawingSheet(title: "ROOF").label, "ROOF")
        XCTAssertNil(DrawingSheet().paper)
        XCTAssertEqual(DrawingSheet(size: "A3").paper, "A3")
    }

    func testStayingAtTheSameSheet() {
        let sheets = ["A-101", "A-201", "A-301"].map { DrawingSheet(number: $0) }
        XCTAssertEqual(DrawingSheet.index(keeping: "A-201", at: 0, in: sheets), 1)
        XCTAssertEqual(DrawingSheet.index(keeping: "A-900", at: 2, in: sheets), 2)
        XCTAssertEqual(DrawingSheet.index(keeping: "A-900", at: 7, in: sheets), 2)
        XCTAssertEqual(DrawingSheet.index(keeping: nil, at: 1, in: []), 0)
    }

    func testExports() throws {
        let set = PartSession(Self.set(["A-101"])), one = PartSession(Self.set([]))
        let engine = try JSONDecoder().decode(ServerConfig.self, from: Data(#"{"drawing_sets": true}"#.utf8))
        func offered(_ s: PartSession, _ e: ServerConfig?) -> [PartExport] { PartExport.allCases.filter { $0.isAvailable(for: s, engine: e) } }
        XCTAssertEqual(offered(set, engine), [.dxf, .svg, .pdf, .zip])
        XCTAssertEqual(offered(one, engine), [.dxf, .svg, .pdf])
        XCTAssertEqual(offered(one, nil), [.dxf, .svg])                 // an older engine makes no PDFs

        XCTAssertEqual(PartExport.pdf.filename(for: "Cabin"), "Cabin.pdf")
        XCTAssertEqual(PartExport.zip.filename(for: "Cabin"), "Cabin DXF.zip")
        XCTAssertEqual(PartExport.dxf.filename(for: "Cabin", sheet: "A/101"), "Cabin A-101.dxf")
        XCTAssertEqual(PartExport.pdf.contentType.preferredFilenameExtension, "pdf")
        XCTAssertEqual(PartExport.zip.contentType.preferredFilenameExtension, "zip")
    }

    func testWordsForSets() throws {
        let new = try JSONDecoder().decode(ServerConfig.self, from: Data(#"{"drawing_sets": true}"#.utf8))
        XCTAssertTrue(DesignKind.drawing.introduction(new).hasPrefix("New drawing or set of plans ·"))
        XCTAssertTrue(DesignKind.drawing.introduction().hasPrefix("New drawing ·"))
        XCTAssertTrue(SuggestedDrawings.for(new)[0].hasPrefix("A full set of plans"))
        XCTAssertEqual(SuggestedDrawings.for(nil), SuggestedDrawings.all)
        XCTAssertEqual(ToolLabels.map["make_drawing_set"], "Drawing the sheets")
    }

    @MainActor
    func testSheetsLoadAsTheyAreOpenedAndOnlyOnce() async throws {
        let engine = try await Self.engine()
        let model = await AppModel.connected(to: engine)
        model.session = PartSession(Self.set(["A-101", "A-201", "A-301"], version: 0))
        func loaded(_ index: Int) -> Bool { model.meshState == .ready && model.drawing?.index == index }
        func asked() -> [String] { engine.requests.filter { $0.hasPrefix("/drawing/") } }

        model.applyBuiltPart(Self.set(["A-101", "A-201", "A-301"]), recipe: nil)
        await model.wait { loaded(0) }
        XCTAssertEqual(asked(), ["/drawing/d1?sheet=0"])
        model.showSheet(1)
        await model.wait { loaded(1) }
        model.showSheet(0)
        XCTAssertTrue(loaded(0))                                        // already here: shown at once
        model.showSheet(1)
        model.showSheet(3)                                              // there isn't one
        XCTAssertEqual(model.currentSheet?.number, "A-201")
        XCTAssertEqual(asked(), ["/drawing/d1?sheet=0", "/drawing/d1?sheet=1"])

        // Revised, with a sheet put in before this one: still at A-201, drawn afresh.
        model.applyBuiltPart(Self.set(["A-101", "A-102", "A-201", "A-301"], version: 2), recipe: nil)
        XCTAssertEqual(model.currentSheet?.number, "A-201")
        await model.wait { loaded(2) }
        XCTAssertEqual(asked().last, "/drawing/d1?sheet=2")
        XCTAssertEqual(model.drawing?.version, 2)
    }

    /// A single drawing asks as it always has, so that an older engine answers.
    @MainActor
    func testASingleDrawingHasNoSheetNumber() async throws {
        let engine = try await Self.engine()
        let model = await AppModel.connected(to: engine)
        model.session = PartSession(Self.set([], version: 0))
        model.applyBuiltPart(Self.set([]), recipe: nil)
        await model.wait { model.meshState == .ready }
        XCTAssertEqual(engine.requests.last, "/drawing/d1")
        XCTAssertNil(model.currentSheet)
    }

    func testTheChatSaysWhichSheetIsOpen() throws {
        let client = CadvertClient(baseURL: URL(string: "http://127.0.0.1:9999")!)
        func body(_ sheet: Int?) throws -> [String: Any] {
            let r = try client.chatRequest(sessionId: "d1", history: [["role": "user", "content": "hi"]], provider: .openai,
                                           apiKey: nil, model: "m", sheet: sheet)
            return try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(r.httpBody)) as? [String: Any])
        }
        XCTAssertEqual(try body(2)["sheet"] as? Int, 2)
        XCTAssertEqual(try body(0)["sheet"] as? Int, 0)
        let none = try body(nil)
        XCTAssertNil(none["sheet"])
        XCTAssertEqual(Set(none.keys), ["messages", "rich", "viewer"])
    }

    @MainActor
    func testSendingFromASetAndFromASingleDrawing() async throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["CADVERT_NO_KEYCHAIN"] != nil,
                          "Sending reads the saved keys; set CADVERT_NO_KEYCHAIN to leave the Keychain alone")
        let engine = try await Self.engine()
        let model = await AppModel.connected(to: engine)
        model.settings.provider = .openai
        model.session = PartSession(Self.set(["A-101", "A-201"], version: 0))
        model.applyBuiltPart(Self.set(["A-101", "A-201"]), recipe: nil)
        model.showSheet(1)
        model.send("Move this window")
        await model.wait { engine.body(of: "/chat/d1") != nil && !model.streaming }
        XCTAssertEqual(engine.body(of: "/chat/d1")?["sheet"] as? Int, 1)

        model.session = PartSession(Self.set([]))
        let before = engine.requests.filter { $0 == "/chat/d1" }.count
        model.send("Move this window")
        await model.wait { engine.requests.filter { $0 == "/chat/d1" }.count > before && !model.streaming }
        let single = try XCTUnwrap(engine.body(of: "/chat/d1"))
        XCTAssertNil(single["sheet"])
    }
}
