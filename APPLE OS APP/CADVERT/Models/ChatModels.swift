import Foundation

struct ChatMessage: Identifiable, Equatable {
    enum Role: String { case user, assistant }

    let id: UUID
    var role: Role
    var text: String
    var isTyping: Bool = false
    var toolLabel: String? = nil
    var isError: Bool = false
    /// How the answer was reached: the geometry lookups and any notes the model wrote
    /// between them. Shown collapsed under "Show working"; `text` holds only the answer.
    var work: [WorkStep] = []
    /// What the answer pointed to in the 3D view, so it can be shown again later.
    var highlight: ViewerHighlight? = nil

    init(id: UUID = UUID(), role: Role, text: String, isTyping: Bool = false, toolLabel: String? = nil,
         isError: Bool = false, work: [WorkStep] = []) {
        self.id = id; self.role = role; self.text = text
        self.isTyping = isTyping; self.toolLabel = toolLabel; self.isError = isError; self.work = work
    }

    static func user(_ text: String) -> ChatMessage { ChatMessage(role: .user, text: text) }
    static func typing() -> ChatMessage { ChatMessage(role: .assistant, text: "", isTyping: true) }
}

/// Faces an answer pointed to, and a few words saying what they are ("Thinnest wall · 1.6 mm").
struct ViewerHighlight: Equatable {
    var faces: [Int]
    var label: String
}

enum WorkStep: Equatable {
    case lookup(String)    // a tool call, by its human label ("Measuring distance")
    case note(String)      // text the model wrote before that call ("Let me check the bores…")
}

/// Turns a reply's stream of text and tool calls into an answer plus the working behind it.
/// Models write "Let me pull the hole list…", call a tool, write "Now the bores…", call
/// another, then answer. Joined, those notes ran straight into the answer ("…statistics.The
/// face search…"). Here, text that precedes a tool call becomes a note, and the answer is what
/// comes after the last call.
struct ReplyAssembler {
    private(set) var work: [WorkStep] = []
    private(set) var answer = ""

    mutating func content(_ chunk: String) { answer += chunk }

    mutating func toolCall(_ label: String) {
        let note = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        if !note.isEmpty { work.append(.note(note)) }
        answer = ""
        work.append(.lookup(label))
    }

    /// A step that isn't a lookup (showing something in the 3D view): it goes in the working,
    /// but the text around it is all answer. Models often write the answer, then show it.
    mutating func aside(_ label: String) {
        work.append(.lookup(label))
        if !answer.isEmpty, !answer.hasSuffix("\n") { answer += "\n\n" }
    }

    /// The reply once the stream ends. A model that wrote its whole answer and then made one
    /// last lookup leaves nothing after it, so that last note is promoted back to the answer.
    mutating func finish() {
        guard answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              let i = work.lastIndex(where: { if case .note = $0 { return true } else { return false } }),
              case .note(let text) = work[i] else { return }
        work.remove(at: i)
        answer = text
    }
}

/// One row of the transcript: the web UI mixes system pills, suggestion chips and bubbles.
enum ChatItem: Identifiable, Equatable {
    case system(id: UUID, text: String)
    case chips(id: UUID, questions: [String])
    case message(ChatMessage)

    var id: UUID {
        switch self {
        case .system(let id, _): return id
        case .chips(let id, _): return id
        case .message(let m): return m.id
        }
    }
}

/// Everything the app knows about the currently loaded part (one `/convert` result).
struct PartSession: Equatable {
    var id: String
    var filename: String
    var hsd: String
    var tier0: String?
    var images: [ViewImage]
    var format: String
    var isMesh: Bool
    var units: String
    var summary: PartSummary
    /// A part the model is designing (`POST /design`), not an opened file.
    var isDesign: Bool
    /// Builds so far in a design session; each one replaces the part.
    var version: Int
    /// A 2D drawing (a DXF) rather than a part: one the model is making, or one the user opened.
    var isDrawing: Bool
    /// What an assembly is made of, one row per part; empty for a single part.
    var components: [AssemblyComponent]
    /// Several parts fitted together, as the engine says or its product tree shows.
    var isAssembly: Bool
    /// The sheets of a set of drawings; empty for a single drawing.
    var sheets: [DrawingSheet]

    init(_ r: ConvertResponse) {
        id = r.sessionId; filename = r.filename; hsd = r.hsd; tier0 = r.tier0; images = r.images
        format = r.format; isMesh = r.isMesh; units = r.units; summary = r.summary
        isDesign = r.design ?? false; version = r.version ?? 0; isDrawing = r.drawing ?? false
        components = r.components ?? []; sheets = isDrawing ? r.sheets ?? [] : []
        isAssembly = !isDrawing && (r.assembly ?? ((r.summary.components ?? 0) > 1))
    }

    var isSet: Bool { !sheets.isEmpty }

    /// How many parts are fitted, counting every copy; 0 when it isn't an assembly.
    var partCount: Int {
        summary.components ?? (isAssembly ? components.reduce(0) { $0 + ($1.quantity ?? 1) } : 0)
    }

    var kind: DesignKind { isDrawing ? .drawing : .part }

    var stem: String { (filename as NSString).deletingPathExtension }

    /// Whether there is geometry to show, inspect and export — false only for a design that
    /// hasn't been built yet.
    var hasPart: Bool { !isDesign || version > 0 }

    /// The `.msg-system` line shown after a successful upload (or a design's first build).
    var systemSummaryLine: String {
        if !hasPart { return kind.introduction() }
        if isSet {
            return "\(filename) · \(sheets.count) sheet\(sheets.count == 1 ? "" : "s") · \(summary.entities ?? 0) entities · \(units)"
        }
        if isDrawing {
            return "\(filename) · \(summary.entities ?? 0) entities · \(summary.layers ?? 0) layers · \(units)"
        }
        if isMesh {
            return "\(filename) · \(format) (mesh) · Ask about shape and size."
        }
        var s = "\(filename) processed · "
        if isAssembly, partCount > 1 { s += "\(partCount) parts · " }
        s += "\(summary.faces ?? 0) faces · \(summary.edges ?? 0) edges · \(units)"
        let feats = summary.sortedFeatures
        if !feats.isEmpty {
            s += " · " + feats.map { "\($0.count) \($0.name.lowercased().replacingOccurrences(of: "_", with: " "))" }.joined(separator: ", ")
        }
        return s
    }
}

/// Copied from index.html — the questions offered as chips after an upload.
enum SuggestedQuestions {
    static let all = [
        "What are the hole diameters?",
        "What is the overall bounding box?",
        "List all detected features",
        "Is this part machinable from one side?",
        "What is the thinnest wall?",
    ]

    /// For a DXF the user opened.
    static let drawing = [
        "What does this drawing show?",
        "What is the overall size?",
        "List the dimensions",
        "What are the hole diameters?",
        "What does the text say?",
    ]

    /// For an assembly the user opened.
    static let assembly = [
        "What parts is this made of?",
        "Which screws does it use, and how many?",
        "What is the overall bounding box?",
        "What are the hole diameters?",
        "What would it weigh in steel?",
    ]

    static func `for`(_ session: PartSession) -> [String] {
        session.isDrawing ? drawing : session.isAssembly ? assembly : all
    }
}

/// Offered as chips when a design session starts.
enum SuggestedDesigns {
    static let all = [
        "An 80 × 50 × 6 mm mounting plate with four M5 clearance holes and rounded corners",
        "A NEMA 17 motor mount bracket, 4 mm thick",
        "A flange: 100 mm across, 30 mm bore, six M6 bolt holes",
        "An open-top enclosure 100 × 60 × 40 mm with 2.5 mm walls",
    ]
    /// For an engine that also makes threads, flowing shapes and assemblies.
    static let withAssemblies = [
        "An 80 × 50 × 6 mm mounting plate with four M5 clearance holes and rounded corners",
        "An M20 threaded bushing with a hex head and a 10 mm bore",
        "A computer mouse with smooth, flowing sides and a scroll wheel slot",
        "A door hinge: two leaves and the pin that joins them, with holes for M4 screws",
        "A box 100 × 60 × 40 mm with 2.5 mm walls and a lid held by four M3 screws",
    ]

    static func `for`(_ engine: ServerConfig?) -> [String] { engine?.assemblies == true ? withAssemblies : all }
}

/// What a design session makes: a solid part (or an assembly of them), or a 2D drawing (or a
/// set of them).
enum DesignKind: Equatable {
    case part, drawing

    /// The line that opens a session, saying what to ask for. An older engine makes only the
    /// single part or drawing.
    func introduction(_ engine: ServerConfig? = nil) -> String {
        switch self {
        case .part where engine?.assemblies == true:
            return "New part or assembly · Describe what you need — sizes, holes, threads, curves, the parts and how they fit — and it will be built as exact solids you can save as STEP."
        case .part:
            return "New part · Describe what you need — size, holes, material thickness — and it will be built as a solid you can save as STEP."
        case .drawing where engine?.drawingSets == true:
            return "New drawing or set of plans · Describe what to draw — a part with dimensions, a floor plan, every sheet for a house — and it will be drawn to scale, to print as a PDF or open as a DXF in AutoCAD or any CAD program."
        case .drawing:
            return "New drawing · Describe what to draw — a part with dimensions, a floor plan, a layout — and it will be drawn as a DXF you can open in AutoCAD or any CAD program."
        }
    }
}

/// Offered as chips when a drawing session starts.
enum SuggestedDrawings {
    static let all = [
        "A 120 × 80 mm gasket with four M6 holes and a 40 mm centre hole, dimensioned",
        "A 4 × 3 m bedroom floor plan with a door, a window and room labels",
        "A flange drawing on an A3 sheet with a title block",
        "A site plan: a 20 × 30 m plot with a 10 × 12 m house set 5 m back from the road",
    ]
    /// For an engine that also makes sets of plans.
    static let withSets = [
        "A full set of plans for a two-bedroom house: floor plan, elevations, a section, the roof and schedules",
    ] + all

    static func `for`(_ engine: ServerConfig?) -> [String] { engine?.drawingSets == true ? withSets : all }
}

/// Copied from index.html `_toolLabel`.
enum ToolLabels {
    static let map: [String: String] = [
        "build_part":        "Building the part",
        "build_assembly":    "Building the assembly",
        "make_drawing":      "Drawing",
        "make_drawing_set":  "Drawing the sheets",
        "get_feature":       "Fetching feature geometry",
        "get_face":          "Reading face geometry",
        "get_edge":          "Reading edge geometry",
        "measure_distance":  "Computing exact distance",
        "get_neighbors":     "Exploring adjacent faces",
        "search_faces":      "Searching geometry",
        "get_cross_section": "Computing cross section",
        "get_component":     "Looking up the component",
        "compute_mass":      "Computing mass",
        "show_in_viewer":    "Showing it in the 3D view",
    ]
    /// Not a lookup: it changes what the 3D view shows (see `ReplyAssembler.aside`).
    static let showInViewer = "show_in_viewer"
    static func label(for tool: String) -> String { map[tool] ?? "Calling \(tool)" }
}

/// Copied from index.html `uploadFile` — the staged messages shown while the engine works.
enum ProcessingStages {
    static let stages: [(at: Int, label: String)] = [
        (2,   "Loading geometry…"),
        (8,   "Building topology graph…"),
        (30,  "Detecting features…"),
        (35,  "Computing spatial relationships…"),
        (90,  "Rendering views…"),
        (110, "Still working… (large assembly)"),
        (150, "Almost there…"),
    ]

    static func label(elapsed: Int) -> String {
        stages.reduce("Uploading file…") { elapsed >= $1.at ? $1.label : $0 }
    }

    static func percent(elapsed: Int) -> Double {
        min(95, 5 + Double(elapsed) * 0.9)
    }
}

struct ProcessingState: Equatable {
    var stage: String = "Uploading file…"
    var percent: Double = 5
    var elapsed: Int = 0
}

/// Who answers questions. Apple = Foundation Models on-device (macOS 26 / iOS 26); the other
/// two go through the server's `/chat` with an `X-Provider` header.
enum AIProvider: String, CaseIterable, Identifiable {
    case apple, openai, anthropic
    var id: String { rawValue }

    var label: String {
        switch self {
        case .apple:     return "Apple Intelligence"
        case .openai:    return "OpenAI"
        case .anthropic: return "Claude"
        }
    }

    var shortLabel: String {
        switch self {
        case .apple:     return "On-device"
        case .openai:    return "OpenAI"
        case .anthropic: return "Claude"
        }
    }

    /// Vendor name used in key prompts ("Add your Anthropic key").
    var keyVendor: String {
        switch self {
        case .apple:     return ""
        case .openai:    return "OpenAI"
        case .anthropic: return "Anthropic"
        }
    }

    var keyPlaceholder: String { self == .anthropic ? "sk-ant-..." : "sk-..." }

    var keyHint: String {
        switch self {
        case .apple:     return ""
        case .openai:    return "Get a key at platform.openai.com → API keys."
        case .anthropic: return "Get a key at console.anthropic.com → API keys."
        }
    }

    var needsKey: Bool { self != .apple }

    /// Providers worth offering on this Mac. Apple appears only on hardware that can run
    /// the on-device model — never on an Intel Mac, which ships macOS 26 but is excluded
    /// from Apple Intelligence. It still appears when the model is merely switched off or
    /// downloading, so the user can turn it on.
    static var selectable: [AIProvider] {
        (AppleIntelligence.isDeviceCapable ? [.apple] : []) + [.openai, .anthropic]
    }
}

/// Model lists per hosted provider, in the order shown in the pickers. Must stay within the
/// server's allow-lists (`ALLOWED_MODELS` / `ALLOWED_ANTHROPIC_MODELS` in server.py).
enum ChatModel {
    /// Shown before a key is entered, and whenever the provider can't be reached.
    /// These go stale — the live list from `GET /models` replaces them as soon as a key
    /// exists, which is the only way a picker stays correct across provider releases.
    static let openAI: [(id: String, label: String)] = [
        ("gpt-6-astra",   "GPT-6 Astra"),
        ("gpt-5.6-sol",   "GPT-5.6 Sol"),
        ("gpt-5.6-terra", "GPT-5.6 Terra"),
        ("gpt-5.6-luna",  "GPT-5.6 Luna"),
        ("gpt-5.5",       "GPT-5.5"),
        ("gpt-5.4",       "GPT-5.4"),
    ]
    static let anthropic: [(id: String, label: String)] = [
        ("claude-fable-5-1", "Claude Fable 5.1"),
        ("claude-opus-5",    "Claude Opus 5"),
        ("claude-opus-4-8",  "Claude Opus 4.8"),
        ("claude-sonnet-5",  "Claude Sonnet 5"),
        ("claude-haiku-4-5", "Claude Haiku 4.5"),
    ]

    static func models(for provider: AIProvider) -> [(id: String, label: String)] {
        provider == .anthropic ? anthropic : openAI
    }

    static func defaultModel(for provider: AIProvider) -> String {
        provider == .anthropic ? "claude-opus-5" : "gpt-5.6-terra"
    }

    static let `default` = "gpt-5.6-terra"
}
