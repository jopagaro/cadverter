import CoreGraphics
import XCTest
@testable import CADVERT

final class DrawingPreviewTests: XCTestCase {
    private let json = #"""
    {"units": "mm", "bounds": [-60, -40, 60, 40],
     "strokes": [{"c": "#ffffff", "w": 0.5, "p": [[-60, -40, 60, -40, 60, 40], [0, 0, 1, 1]]},
                 {"c": "#ff0000", "w": 0.18, "p": [[-5, 0, 5, 0]]}],
     "fills": [{"c": "#808080", "p": [[0, 0, 10, 0, 10, 10, 0, 10], [2, 2, 4, 2, 4, 4]]}]}
    """#

    func testParsesStrokesAndFills() throws {
        let d = try DrawingPreview(data: Data(json.utf8), sessionId: "d1")
        XCTAssertEqual(d.units, "mm")
        XCTAssertEqual(d.bounds, CGRect(x: -60, y: -40, width: 120, height: 80))
        XCTAssertEqual(d.strokes.count, 2)
        XCTAssertTrue(d.strokes[0].color.isForeground)
        XCTAssertEqual(d.strokes[0].path.boundingBoxOfPath, CGRect(x: -60, y: -40, width: 120, height: 80))
        XCTAssertEqual(d.fills.count, 1)
        XCTAssertEqual(d.sizeLabel, "120 × 80 mm")
    }

    func testASheetIsWhitePaperInDarkMode() throws {
        let plain = try DrawingPreview(data: Data(json.utf8), sessionId: "d1")
        XCTAssertNil(plain.sheet)
        let onSheet = json.replacingOccurrences(of: #""strokes""#, with: #""sheet": {"box": [-60, -40, 60, 40], "mm": 240}, "strokes""#)
        let d = try DrawingPreview(data: Data(onSheet.utf8), sessionId: "d1")
        XCTAssertEqual(d.sheet, d.bounds)
        XCTAssertEqual(d.millimetre, 0.5)

        func corner(_ drawing: DrawingPreview) -> UInt8 {      // brightness near the drawing's lower right
            let ctx = CGContext(data: nil, width: 240, height: 160, bitsPerComponent: 8, bytesPerRow: 240,
                                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
            var camera = DrawingCamera()
            camera.fit(drawing.bounds, in: CGSize(width: 240, height: 160))
            DrawingRenderer.draw(drawing, in: ctx, size: CGSize(width: 240, height: 160), camera: camera, flipped: false,
                                 dark: true, foreground: CGColor(gray: 0.95, alpha: 1))
            return ctx.data!.load(fromByteOffset: 240 * 120 + 200, as: UInt8.self)
        }
        XCTAssertEqual(corner(plain), 0)
        XCTAssertEqual(corner(d), 255)
    }

    func testRejectsBadBounds() {
        let bad = #"{"bounds": [0, 0], "strokes": [], "fills": []}"#
        XCTAssertThrowsError(try DrawingPreview(data: Data(bad.utf8), sessionId: "x"))
    }

    func testColoursStayVisible() {
        let fg = CGColor(gray: 0.1, alpha: 1)
        XCTAssertEqual(DrawingColor(hex: "#ffffff").cgColor(dark: false, foreground: fg), fg)
        // Yellow is darkened on a light background, blue lightened on a dark one.
        let yellow = DrawingColor(hex: "#ffff00").cgColor(dark: false, foreground: fg).components!
        XCTAssertLessThan(yellow[0], 1)
        let blue = DrawingColor(hex: "#0000ff").cgColor(dark: true, foreground: fg).components!
        XCTAssertGreaterThan(blue[0], 0.3)
    }

    func testCameraFitsAndZoomsAboutThePointer() {
        var camera = DrawingCamera()
        let size = CGSize(width: 400, height: 200)
        camera.fit(CGRect(x: 0, y: 0, width: 100, height: 100), in: size)
        XCTAssertEqual(camera.center, CGPoint(x: 50, y: 50))
        XCTAssertEqual(camera.scale, 1.8, accuracy: 1e-9)          // 200 / 100 × 0.9

        let pointer = CGPoint(x: 300, y: 50)
        let t = camera.transform(size: size, flipped: true)
        let under = pointer.applying(t.inverted())
        camera.zoom(by: 2, at: pointer, size: size, flipped: true, limits: 0.01...1000)
        let after = pointer.applying(camera.transform(size: size, flipped: true).inverted())
        XCTAssertEqual(under.x, after.x, accuracy: 1e-9)
        XCTAssertEqual(under.y, after.y, accuracy: 1e-9)
        XCTAssertEqual(camera.scale, 3.6, accuracy: 1e-9)
    }
}
