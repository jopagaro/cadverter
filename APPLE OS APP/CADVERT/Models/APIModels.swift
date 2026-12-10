import Foundation

// MARK: - Responses from cadvert-server (src/cadvert/server.py)

/// `GET /config`
struct ServerConfig: Decodable, Equatable {
    /// Every field is optional: the engine is versioned independently of the app, and a
    /// missing key must degrade rather than fail the whole connection.
    var localOnly: Bool?
    var providers: [String: ProviderInfo]?
    var tools: [String]?
    var maxFileMB: Int?
    /// The engine can make parts from a description (`POST /design`). Absent on older engines.
    var design: Bool?
    /// The engine can make 2D drawings (`POST /design` with `"kind": "drawing"`).
    var drawing: Bool?
    /// A design session can also build an assembly of several named parts.
    var assemblies: Bool?
    /// A drawing session can also make a set of sheets, and drawings save as PDF.
    var drawingSets: Bool?

    enum CodingKeys: String, CodingKey {
        case providers, tools, design, drawing, assemblies
        case localOnly = "local_only"
        case maxFileMB = "max_file_mb"
        case drawingSets = "drawing_sets"
    }

    func info(for provider: AIProvider) -> ProviderInfo? { providers?[provider.rawValue] }
}

struct ProviderInfo: Decodable, Equatable {
    var available: Bool?
    var keyPresent: Bool?
    var models: [String]?
    var defaultModel: String?

    enum CodingKeys: String, CodingKey {
        case available, models
        case keyPresent = "key_present"
        case defaultModel = "default_model"
    }
}

/// One rendered orthographic / isometric view returned by `/convert`.
struct ViewImage: Decodable, Identifiable, Equatable {
    var name: String
    var url: String?
    var data: String?

    var id: String { name }

    /// Short label like the web strip shows ("front", "iso"…): strips the part stem prefix.
    var label: String {
        if let idx = name.lastIndex(of: "_") {
            let tail = name[name.index(after: idx)...]
            if !tail.isEmpty { return String(tail) }
        }
        return name
    }

    func resolvedURL(base: URL) -> URL? {
        if let url { return URL(string: url, relativeTo: base)?.absoluteURL }
        if let data { return URL(string: data) }
        return nil
    }
}

/// `GET /face/{session}/{id}` — what a clicked face is and what it belongs to.
struct FaceInfo: Decodable, Equatable {
    var id: String              // "F212"
    var kind: String            // "Cylindrical face"
    var detail: String?         // "∅6.600 mm"
    var feature: String?        // "hole_7"
    var featureDetail: String?  // "Through hole ∅6.6 mm, 14 mm deep"
    var featureFaces: [Int]?
    var component: String?

    enum CodingKeys: String, CodingKey {
        case id, kind, detail, feature, component
        case featureDetail = "feature_detail"
        case featureFaces = "feature_faces"
    }

    var faceNumber: Int? { Int(id.dropFirst()) }
}

/// `summary` block of `/convert` (see `_build_summary`).
struct PartSummary: Decodable, Equatable {
    var format: String?
    var schema: String?
    var units: String?
    var isMesh: Bool?
    var faces: Int?
    var edges: Int?
    var bodies: Int?
    var triangles: Int?
    var gdtCount: Int?
    var features: [String: Int]?
    /// Set for an assembly: how many components, and how many distinct parts among them.
    var components: Int?
    var parts: Int?
    /// Set for a drawing: how many entities and layers, and the sheet and scale if it has one.
    var entities: Int?
    var layers: Int?
    var sheet: String?
    var scale: String?

    enum CodingKeys: String, CodingKey {
        case format, schema, units, faces, edges, bodies, triangles, features, components, parts
        case entities, layers, sheet, scale
        case isMesh = "is_mesh"
        case gdtCount = "gdt_count"
    }

    /// Feature rows in a stable order (most common first, then alphabetical).
    var sortedFeatures: [(name: String, count: Int)] {
        (features ?? [:])
            .map { (name: $0.key, count: $0.value) }
            .sorted { $0.count != $1.count ? $0.count > $1.count : $0.name < $1.name }
    }
}

/// One row of an assembly's parts list: a part, and how many copies of it are fitted.
struct AssemblyComponent: Decodable, Equatable {
    var name: String?
    var quantity: Int?
    var color: String?          // "#8aa0b4"
    var material: String?
}

/// One sheet of a set of drawings.
struct DrawingSheet: Decodable, Equatable {
    var number: String?         // "A-101"
    var title: String?          // "GROUND FLOOR PLAN"
    var size: String?           // "A3"
    var scale: String?          // "1:100"

    /// "A-101 · GROUND FLOOR PLAN"
    var label: String { [number, title].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · ") }

    /// "A3 at 1:100", or as much of it as is known.
    var paper: String? { Self.paper(size: size, scale: scale) }

    static func paper(size: String?, scale: String?) -> String? {
        let size = size.map { $0.replacingOccurrences(of: "_", with: " ") }
        let known = [size, scale].compactMap { $0 }.filter { !$0.isEmpty }
        return known.isEmpty ? nil : known.joined(separator: " at ")
    }

    /// Where to be in a set that has been redrawn: the sheet with the number that was open, or
    /// the one now in its place if that number is gone.
    static func index(keeping number: String?, at index: Int, in sheets: [DrawingSheet]) -> Int {
        if let number, let same = sheets.firstIndex(where: { $0.number == number }) { return same }
        return min(max(index, 0), max(sheets.count - 1, 0))
    }
}

/// `POST /convert` — and `POST /design`, and the `part` event a design chat streams each time
/// the model builds the part.
struct ConvertResponse: Decodable, Equatable {
    var sessionId: String
    var hsd: String
    /// Compact Tier-0 summary (the LLM system-prompt context). Absent on older servers.
    var tier0: String?
    var images: [ViewImage]
    var format: String
    var isMesh: Bool
    var filename: String
    var units: String
    var summary: PartSummary
    /// A part the model makes rather than a file: set by `/design` and its `part` events.
    var design: Bool?
    /// How many times the part has been built (0 before the first build).
    var version: Int?
    /// A design session that makes a 2D drawing (shown by `GET /drawing`) instead of a part.
    var drawing: Bool?
    /// Several named parts fitted together, and the list of them.
    var assembly: Bool?
    var components: [AssemblyComponent]?
    /// The sheets of a set of drawings, in order. A single drawing has none.
    var sheets: [DrawingSheet]?

    enum CodingKeys: String, CodingKey {
        case hsd, tier0, images, format, filename, units, summary, design, version, drawing
        case assembly, components, sheets
        case sessionId = "session_id"
        case isMesh = "is_mesh"
    }
}

/// FastAPI error bodies: `{"detail": "..."}` or `{"detail": {"error": "...", "message": "..."}}`.
struct APIErrorBody {
    var message: String
    var code: String?
    var messagesUsed: Int?

    init?(data: Data) {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        if let s = obj["detail"] as? String {
            message = s; code = nil; messagesUsed = nil
        } else if let d = obj["detail"] as? [String: Any] {
            message = (d["message"] as? String) ?? (d["error"] as? String) ?? "Request failed"
            code = d["error"] as? String
            messagesUsed = d["messages_used"] as? Int
        } else if let e = obj["error"] as? String {
            message = e; code = nil; messagesUsed = nil
        } else {
            return nil
        }
    }
}

// MARK: - Errors

enum CadvertError: LocalizedError, Equatable {
    case unauthorized(String)
    case fileLimit(String)
    case apiKeyRequired(String)
    case http(status: Int, message: String)
    case unsupportedFormat(String)
    case notConnected
    case invalidResponse
    case stream(String)
    case engine(String)

    var errorDescription: String? {
        switch self {
        case .unauthorized(let m), .fileLimit(let m),
             .apiKeyRequired(let m), .stream(let m), .engine(let m):
            return m
        case .http(_, let m): return m
        case .unsupportedFormat(let ext):
            return "Unsupported file type .\(ext) — supported: \(SupportedFormat.allExtensions.joined(separator: ", "))"
        case .notConnected: return "Not connected to a CADVERT engine — check Settings"
        case .invalidResponse: return "Unexpected response from server"
        }
    }

    /// Map an HTTP failure the way `index.html` does.
    static func from(status: Int, data: Data) -> CadvertError {
        let body = APIErrorBody(data: data)
        let msg = body?.message ?? HTTPURLResponse.localizedString(forStatusCode: status)
        switch (status, body?.code) {
        case (_, "api_key_required"):     return .apiKeyRequired(msg)
        case (401, _):                    return .unauthorized(msg)
        case (429, _):                    return .fileLimit(msg)
        default:                          return .http(status: status, message: msg)
        }
    }
}

// MARK: - Streaming chat events (`data: {...}` lines from `/chat/{session}`)

enum ChatEvent: Equatable {
    case content(String)
    case toolCall(String)
    case highlight(ViewerHighlight)
    /// A design session's part was (re)built: the new part, to show in place of the old one, and
    /// the recipe it was built from (JSON), which can rebuild it in a new session.
    case part(ConvertResponse, recipe: Data?)
    case error(String)
    case done
}


/// `GET /cache` — what the engine is holding on disk.
struct CacheUsage: Decodable, Equatable {
    var path: String?
    var sessions: Int
    var files: Int
    var megabytes: Double
    var ttlHours: Int?

    enum CodingKeys: String, CodingKey {
        case path, sessions, files, megabytes
        case ttlHours = "ttl_hours"
    }

    /// "26.4 MB across 15 parts", or a plain empty state.
    var summary: String {
        guard sessions > 0 else { return "No cached parts" }
        let size = megabytes >= 1024
            ? String(format: "%.1f GB", megabytes / 1024)
            : String(format: "%.0f MB", megabytes)
        return "\(size) across \(sessions) part\(sessions == 1 ? "" : "s")"
    }
}


/// `GET /models` — the picker's contents.
struct ModelListing: Decodable, Equatable {
    struct Entry: Decodable, Equatable, Identifiable {
        var id: String
        var label: String?
        var name: String { label ?? id }
    }

    /// True when this came from the provider rather than the built-in suggestions.
    var live: Bool
    var models: [Entry]
    var error: String?
}
