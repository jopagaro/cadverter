import Foundation
import UniformTypeIdentifiers

/// The formats the engine opens: solids get the full analysis, meshes shape and size, and a
/// DXF opens in the 2D view.
enum SupportedFormat: String, CaseIterable {
    case step, stp, iges, igs, brep, stl, obj, dxf

    /// Full B-REP analysis (features, spatial, GD&T) vs. mesh-only.
    var isFullAnalysis: Bool {
        switch self {
        case .step, .stp, .iges, .igs, .brep: return true
        case .stl, .obj, .dxf: return false
        }
    }

    /// A 2D drawing rather than a part.
    var isDrawing: Bool { self == .dxf }

    static var allExtensions: [String] { allCases.map(\.rawValue) }

    static func from(filename: String) -> SupportedFormat? {
        let ext = (filename as NSString).pathExtension.lowercased()
        return SupportedFormat(rawValue: ext)
    }

    // Uniform types for the file importer / drop targets.
    static let stepType = UTType(importedAs: "com.conviviumllc.cadvert.step")
    static let igesType = UTType(importedAs: "com.conviviumllc.cadvert.iges")
    static let brepType = UTType(importedAs: "com.conviviumllc.cadvert.brep")
    static let stlType  = UTType("public.standard-tesselated-geometry-format") ?? .data
    static let objType  = UTType("public.geometry-definition-format") ?? .data

    static let dxfType  = UTType(importedAs: "com.conviviumllc.cadvert.dxf")

    static var contentTypes: [UTType] { [stepType, igesType, brepType, stlType, objType, dxfType] }
}
