import CoreGraphics
import Foundation

/// A 2D drawing as the engine flattened it for the drawing view (`GET /drawing/{session}`):
/// polylines grouped by colour and pen width, and filled areas, in drawing units with Y up.
/// Layout: `drawing_preview` in `src/cadvert/draw.py`.
struct DrawingPreview {
    struct Stroke {
        var color: DrawingColor
        /// Pen width in millimetres, as the drawing gives it (0.25 is a normal line).
        var width: Double
        var path: CGPath
    }

    struct Fill {
        var color: DrawingColor
        /// Every ring of one filled area; filled even-odd, so inner rings are holes.
        var path: CGPath
    }

    var sessionId: String
    /// Which drawing of the session this is: each redraw keeps the session and bumps it.
    var version = 0
    /// Which sheet of the set it is, counting from 0.
    var index = 0
    var units: String
    var bounds: CGRect
    /// The paper, when the drawing is on a sheet: shown white in either appearance.
    var sheet: CGRect?
    /// A millimetre on that paper, in drawing units.
    var millimetre = 1.0
    var strokes: [Stroke]
    var fills: [Fill]

    enum ParseError: Error { case badBounds }

    init(data: Data, sessionId: String) throws {
        struct Raw: Decodable {
            struct S: Decodable { var c: String; var w: Double; var p: [[Double]] }
            struct F: Decodable { var c: String; var p: [[Double]] }
            var units: String?
            var bounds: [Double]
            struct Sheet: Decodable { var box: [Double]; var mm: Double }
            var sheet: Sheet?
            var strokes: [S]
            var fills: [F]
        }
        let raw = try JSONDecoder().decode(Raw.self, from: data)
        guard raw.bounds.count == 4 else { throw ParseError.badBounds }
        self.sessionId = sessionId
        units = raw.units ?? "mm"
        let b = raw.bounds
        bounds = CGRect(x: b[0], y: b[1], width: max(b[2] - b[0], 1e-9), height: max(b[3] - b[1], 1e-9))
        if let s = raw.sheet, s.box.count == 4, s.mm > 0 {
            sheet = CGRect(x: s.box[0], y: s.box[1], width: s.box[2] - s.box[0], height: s.box[3] - s.box[1])
            millimetre = (s.box[2] - s.box[0]) / s.mm
        }
        strokes = raw.strokes.map { s in
            let path = CGMutablePath()
            for line in s.p { Self.add(line, to: path, closed: false) }
            return Stroke(color: DrawingColor(hex: s.c), width: s.w, path: path)
        }
        fills = raw.fills.map { f in
            let path = CGMutablePath()
            for ring in f.p { Self.add(ring, to: path, closed: true) }
            return Fill(color: DrawingColor(hex: f.c), path: path)
        }
    }

    private static func add(_ flat: [Double], to path: CGMutablePath, closed: Bool) {
        guard flat.count >= 4 else { return }
        path.move(to: CGPoint(x: flat[0], y: flat[1]))
        var i = 2
        while i + 1 < flat.count {
            path.addLine(to: CGPoint(x: flat[i], y: flat[i + 1]))
            i += 2
        }
        if closed { path.closeSubpath() }
    }

    /// "120 × 80 mm" — the drawing's overall size.
    var sizeLabel: String {
        func n(_ v: CGFloat) -> String {
            let d = Double(v)
            return d >= 100 ? String(format: "%.0f", d) : String(format: "%.4g", d)
        }
        return "\(n(bounds.width)) × \(n(bounds.height)) \(units)"
    }
}

/// A drawing colour. AutoCAD's colour 7 — white on a dark screen, black on paper — comes as
/// #ffffff and is drawn in the view's own text colour.
struct DrawingColor: Hashable {
    var r: Double, g: Double, b: Double

    init(hex: String) {
        let s = hex.hasPrefix("#") ? String(hex.dropFirst()) : hex
        let v = UInt32(s.prefix(6), radix: 16) ?? 0xFFFFFF
        r = Double((v >> 16) & 0xFF) / 255
        g = Double((v >> 8) & 0xFF) / 255
        b = Double(v & 0xFF) / 255
    }

    var isForeground: Bool { r == 1 && g == 1 && b == 1 }

    /// Perceived brightness, 0 (black) to 1 (white).
    var luminance: Double { 0.299 * r + 0.587 * g + 0.114 * b }

    /// The colour to draw with on this background: the text colour for the foreground, and
    /// colours too close to the background (yellow on white, blue on black) pulled away from it.
    func cgColor(dark: Bool, foreground: CGColor) -> CGColor {
        if isForeground { return foreground }
        var (r, g, b) = (r, g, b)
        if !dark, luminance > 0.6 {
            let k = 0.6 / luminance
            (r, g, b) = (r * k, g * k, b * k)
        } else if dark, luminance < 0.3 {
            (r, g, b) = (r + (1 - r) * 0.45, g + (1 - g) * 0.45, b + (1 - b) * 0.45)
        }
        return CGColor(srgbRed: r, green: g, blue: b, alpha: 1)
    }
}
