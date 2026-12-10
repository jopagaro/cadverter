import Foundation
import UniformTypeIdentifiers

/// What the part can be saved as — the kinds `GET /export/{session}/{kind}` writes.
enum PartExport: String, CaseIterable, Identifiable {
    case stl, threeMF = "3mf", obj, glb, step, bom = "bom.csv", features = "features.csv"
    case dxf, svg, pdf, zip

    var id: String { rawValue }

    /// The part as a file, then its tables.
    static let files: [PartExport] = [.stl, .threeMF, .obj, .glb, .step]
    static let tables: [PartExport] = [.bom, .features]
    /// What a drawing saves as.
    static let drawingFiles: [PartExport] = [.dxf, .svg]
    /// What a set of drawings saves as, all its sheets together.
    static let setFiles: [PartExport] = [.pdf, .zip]

    var menuTitle: String {
        switch self {
        case .stl: return "STL for 3D Printing…"
        case .threeMF: return "3MF for 3D Printing…"
        case .obj: return "OBJ…"
        case .glb: return "GLB for the Web…"
        case .step: return "STEP…"
        case .bom: return "Bill of Materials (CSV)…"
        case .features: return "Feature Table (CSV)…"
        case .dxf: return "DXF for AutoCAD and Other CAD…"
        case .svg: return "SVG for Printing or the Web…"
        case .pdf: return "PDF for Printing and Sharing…"
        case .zip: return "DXF of Each Sheet (Zip)…"
        }
    }

    /// The same, for every sheet of a set.
    var setTitle: String { self == .pdf ? "One PDF for Printing and Sharing…" : menuTitle }

    /// Names the file in "STL saved" and "Exporting STL…".
    var shortName: String {
        switch self {
        case .bom: return "Bill of materials"
        case .features: return "Feature table"
        case .threeMF: return "3MF"
        case .zip: return "DXF sheets"
        default: return rawValue.uppercased()
        }
    }

    /// *sheet* names the one sheet of a set that is saved ("Cabin A-101.dxf").
    func filename(for stem: String, sheet: String? = nil) -> String {
        // A sheet may be numbered "A/101"; a file can't be.
        let sheet = sheet?.components(separatedBy: CharacterSet(charactersIn: "/\\:")).joined(separator: "-")
        let stem = [stem, sheet ?? ""].filter { !$0.isEmpty }.joined(separator: " ")
        switch self {
        case .bom: return "\(stem) BOM.csv"
        case .features: return "\(stem) features.csv"
        case .zip: return "\(stem) DXF.zip"
        default: return "\(stem).\(rawValue)"
        }
    }

    var contentType: UTType {
        switch self {
        case .stl: return SupportedFormat.stlType
        case .obj: return SupportedFormat.objType
        case .step: return SupportedFormat.stepType
        case .bom, .features: return .commaSeparatedText
        case .threeMF, .glb, .dxf: return UTType(filenameExtension: rawValue, conformingTo: .data) ?? .data
        case .svg: return .svg
        case .pdf: return .pdf
        case .zip: return .zip
        }
    }

    /// Whether this part can be written this way: STEP only for a solid that didn't come in
    /// as STEP, the bill of materials only for an assembly, the feature table only when
    /// features were found. A drawing saves as PDF if the *engine* can, which it says by being
    /// able to make sets.
    func isAvailable(for session: PartSession, engine: ServerConfig? = nil) -> Bool {
        if session.isSet { return Self.drawingFiles.contains(self) || Self.setFiles.contains(self) }
        if session.isDrawing { return Self.drawingFiles.contains(self) || (self == .pdf && engine?.drawingSets == true) }
        switch self {
        case .dxf, .svg, .pdf, .zip: return false
        case .stl, .threeMF, .obj, .glb: return true
        case .step: return !session.isMesh && session.format.uppercased() != "STEP"
        case .bom: return session.partCount > 1
        case .features: return !session.isMesh && !(session.summary.features ?? [:]).isEmpty
        }
    }
}
