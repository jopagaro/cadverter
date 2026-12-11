import Foundation
import SwiftUI
import Observation
import UniformTypeIdentifiers

enum ConnectionState: Equatable {
    case idle
    case connecting(String)
    case ready
    case failed(String)

    var isReady: Bool { if case .ready = self { return true } else { return false } }
    var failureMessage: String? { if case .failed(let m) = self { return m } else { return nil } }
}

struct Toast: Equatable {
    var text: String
    var success: Bool = false
}

enum AppSheet: String, Identifiable {
    case hsd, about, developers, settings, keyNeeded, appleUnavailable, engineLog, acknowledgements
    var id: String { rawValue }
}

/// Central application state. Mirrors the globals + handlers in `index.html`
/// (sessionId, hsdText, chatHistory, streaming, messagesSent, byokKey …) as one observable object.
@MainActor
@Observable
final class AppModel {
    static let shared = AppModel()

    let settings: AppSettings

    // Connection / engine
    var connection: ConnectionState = .idle
    private(set) var client: CadvertClient?
    var serverConfig: ServerConfig?
    var engineLog: String = ""
    var engineTrail: String = ""

    // Part session + transcript
    var session: PartSession?
    var transcript: [ChatItem] = []
    var processing: ProcessingState?
    var streaming = false
    var messagesSent = 0
    var doneLabel: String?
    var draft = ""
    var pendingMessage: String?
    private var lastImport: (data: Data, filename: String)?
    /// The recipe the current design was last built from (JSON), to rebuild it if the engine restarts.
    private var designRecipe: Data?
    /// A file opened (Finder, Dock, drag) while the engine was still starting; imported once it's ready.
    private var queuedImport: (data: Data, filename: String)?

    // 3D view
    var mesh: PartMesh?
    /// A drawing session's drawing, for the 2D view. Its loading state is `meshState`, which
    /// stands for whichever view the session shows.
    var drawing: DrawingPreview?
    /// Which sheet of a set is open, counting from 0.
    var sheetIndex = 0
    /// The sheets loaded so far, of the set as it is now.
    private var loadedSheets: [Int: DrawingPreview] = [:]
    var meshState: MeshState = .none
    var selectedFace: FaceInfo?
    /// What the last answer pointed to in the view, until a click or the card's × clears it.
    var answerHighlight: ViewerHighlight?
    var highlightedFaces: [Int] = []
    /// An assembly's parts list, for the sidebar; empty for a single part.
    var parts: [AssemblyPart] = []
    /// The part chosen in the list, or the one the clicked face is on.
    var selectedPart: AssemblyPart?
    /// Parts (by their place in the list) not shown in the view.
    var hiddenParts: Set<AssemblyPart.ID> = []
    /// How far the assembly is pulled apart in the view: 0 together, 1 all the way.
    var explode = 0.0
    var viewCommand = ViewCommand(preset: .iso, animated: false)
    /// Bumped to move keyboard focus to the question field.
    var inputFocusRequest = 0
    /// Set to ask the 3D view for a picture of what it shows (`snapshotReady` gets it).
    var snapshotRequest: UUID?
    /// What the save panel is about to write — images of the view, or the part exported.
    var fileExport: ExportDocument?
    var showFileExporter = false
    /// The export being prepared, while the engine writes it.
    var exporting: PartExport?
    private var pendingPick: Int?

    // Models offered by each provider — live from the provider once a key exists.
    var modelListings: [AIProvider: ModelListing] = [:]

    // Storage
    var cacheUsage: CacheUsage?
    var clearingCache = false

    // UI
    var toast: Toast?
    var sheet: AppSheet?
    var showFileImporter = false
    var showHSDExporter = false
    var showPartSheet = false
    var isDropTargeted = false

    #if os(macOS)
    private let engine = LocalEngine()
    #endif
    private let appleChat = AppleIntelligence()
    private var connectTask: Task<Void, Never>?
    private var toastTask: Task<Void, Never>?
    private var didAutoConnect = false

    init(settings: AppSettings = AppSettings()) {
        self.settings = settings
    }

    // MARK: - Derived state

    var canChat: Bool { session != nil && !streaming && connection.isReady }

    /// Whether the engine can make a part from a description (`POST /design`).
    var canDesign: Bool { connection.isReady && serverConfig?.design == true && processing == nil }
    var canDraw: Bool { connection.isReady && serverConfig?.drawing == true && processing == nil }

    enum StatusTone { case ok, busy, bad, off }

    var engineStatus: (text: String, tone: StatusTone) {
        switch (settings.engineMode, connection) {
        case (.local, .idle):              return ("Engine off", .off)
        case (.local, .connecting(let s)): return (s, .busy)
        case (.local, .ready):             return ("Local engine · ready", .ok)
        case (.local, .failed):            return ("Engine failed", .bad)
        case (.remote, .idle):             return ("Not connected", .off)
        case (.remote, .connecting):       return ("Connecting…", .busy)
        case (.remote, .ready):            return ("Connected · \(settings.remoteURL?.host ?? "server")", .ok)
        case (.remote, .failed):           return ("Offline", .bad)
        }
    }

    var appVersion: String {
        let v = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0"
        let b = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1"
        return "\(v) (\(b))"
    }

    // MARK: - Connection

    func connectIfNeeded() async {
        guard !didAutoConnect else { return }
        didAutoConnect = true
        #if DEBUG && os(macOS)
        placeWindowForScreenshots()
        #endif
        // The keys load beside the engine, not before it: nothing at launch waits on the Keychain.
        Task {
            await settings.loadKeys()
            #if os(macOS)
            // First run: hosted providers need the user's key; Apple's on-device model needs nothing.
            if settings.engineMode == .local, settings.provider.needsKey, settings.currentKey == nil, !settings.hasSeenWelcome {
                settings.hasSeenWelcome = true
                sheet = .keyNeeded
            }
            #endif
        }
        await connect()
        #if DEBUG
        if connection.isReady { await importLaunchFileIfAny() }
        #endif
    }

    #if DEBUG
    #if os(macOS)
    /// `--window-frame x,y,w,h` (screen points, origin bottom left): put the window exactly
    /// there — so screenshots land on a Retina display at a known size.
    private func placeWindowForScreenshots() {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--window-frame"), i + 1 < args.count else { return }
        let v = args[i + 1].split(separator: ",").compactMap { Double($0) }
        guard v.count == 4 else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            NSApp.windows.first { $0.isVisible && $0.canBecomeMain }?
                .setFrame(NSRect(x: v[0], y: v[1], width: v[2], height: v[3]), display: true)
        }
    }
    #endif

    /// Developer/QA automation, compiled into Debug builds only — a shipped (Release) app never
    /// reads these, so it always starts empty. `CADVERT --open /path/to/part.step`
    /// (Terminal: `open -a CADVERT --args --open part.step`; Simulator:
    /// `xcrun simctl launch <udid> com.conviviumllc.cadvert --open <path>` or env CADVERT_OPEN_FILE).
    func importLaunchFileIfAny() async {
        #if os(macOS)
        if await runDemoScriptIfAny() { return }
        #endif
        let args = CommandLine.arguments
        var path: String?
        if let i = args.firstIndex(where: { $0 == "--open" || $0 == "-open" }), i + 1 < args.count { path = args[i + 1] }
        if path == nil, let env = ProcessInfo.processInfo.environment["CADVERT_OPEN_FILE"], !env.isEmpty { path = env }
        if let path {
            await importFile(url: URL(fileURLWithPath: (path as NSString).expandingTildeInPath))
        }
        // `--design recipe.json`: start with this design made, ready to be changed in the chat.
        if let i = args.firstIndex(of: "--design"), i + 1 < args.count,
           let recipe = try? Data(contentsOf: URL(fileURLWithPath: (args[i + 1] as NSString).expandingTildeInPath)) {
            await resumeDesign(.part, recipe: recipe, transcript: [
                .system(id: UUID(), text: DesignKind.part.introduction(serverConfig)),
            ])
        }
        // QA / automation helpers: `--ask "question"` sends a message once the part is loaded,
        // `--show hsd|about|developers|settings` opens that sheet.
        if let i = args.firstIndex(of: "--ask"), i + 1 < args.count, session != nil {
            send(args[i + 1])
        }
        if let i = args.firstIndex(of: "--show"), i + 1 < args.count, let s = AppSheet(rawValue: args[i + 1]) {
            sheet = s
        }
        // `--demo-reply reply.md`: a canned answer, with sample working, so the reply renderer
        // (tables, charts, "Show working") can be checked without a provider key.
        if let i = args.firstIndex(of: "--demo-reply"), i + 1 < args.count,
           let reply = try? String(contentsOfFile: (args[i + 1] as NSString).expandingTildeInPath, encoding: .utf8) {
            transcript.append(.message(.user("How many through holes and blind holes are there, and what are the most common diameters?")))
            transcript.append(.message(ChatMessage(role: .assistant, text: reply, work: [
                .note("I'll pull the cylindrical face population to get exact diameter statistics."),
                .lookup("Searching faces"),
                .note("The face search caps its listing at 50, so let me sample hole features across the ID range."),
                .lookup("Inspecting feature"), .lookup("Inspecting feature"), .lookup("Inspecting feature"),
            ])))
        }
    }
    #endif

    /// (Re)connects according to Settings: boots the local engine on macOS, or pings a remote server.
    func connect() async {
        connectTask?.cancel()
        let task = Task { await self.performConnect() }
        connectTask = task
        await task.value
        // A superseded attempt (cancelled by a newer connect) leaves the queue for the newer one.
        guard !task.isCancelled else { return }
        if let queued = queuedImport {
            if connection.isReady {
                queuedImport = nil
                await importData(queued.data, filename: queued.filename)
            } else if let failure = connection.failureMessage {
                queuedImport = nil
                showToast("Could not open \(queued.filename) — \(failure.split(separator: "\n").first ?? "")")
            }
        }
    }

    private func performConnect() async {
        client = nil
        serverConfig = nil
        switch settings.engineMode {
        case .remote:
            guard let url = settings.remoteURL else {
                connection = .failed("Enter a server address in Settings (e.g. https://cadvert.example.com)")
                return
            }
            connection = .connecting("Connecting to \(url.host ?? url.absoluteString)…")
            let c = CadvertClient(baseURL: url)
            do {
                let cfg = try await c.fetchConfig()
                guard !Task.isCancelled else { return }
                client = c
                serverConfig = cfg
                connection = .ready
            } catch {
                connection = .failed("Could not reach \(url.absoluteString): \(error.localizedDescription)")
            }

        case .local:
            #if os(macOS)
            engine.stop()
            connection = .connecting("Locating engine…")
            let (python, trail) = await EngineLocator.resolve(customPath: settings.pythonPath)
            engineTrail = trail
            guard let python else {
                if EngineLocator.bundleHasOtherArchEngineOnly() {
                    connection = .failed("This download is for a different kind of Mac. It has no \(EngineLocator.currentArch == "x86_64" ? "Intel" : "Apple silicon") engine — please download the \(EngineLocator.currentArch == "x86_64" ? "Intel" : "Apple silicon") build of CADVERT.")
                    return
                }
                #if DEBUG
                connection = .failed("No CADVERT engine found on this Mac.\n\nBundle one with scripts/bundle-engine.sh, install it to ~/.cadvert/engine, or point Settings at a Python that has `pip install cadvert[server]`.")
                #else
                connection = .failed("This copy of CADVERT is missing its analysis engine. Please reinstall CADVERT from the App Store.")
                #endif
                return
            }
            connection = .connecting("Starting local engine…")
            do {
                let base = try await engine.start(python: python,
                                                  openAIKey: settings.trimmedOpenAIKey,
                                                  anthropicKey: settings.trimmedAnthropicKey)
                guard !Task.isCancelled else { return }
                let c = CadvertClient(baseURL: base)
                serverConfig = try await c.fetchConfig()
                client = c
                connection = .ready
            } catch {
                engineLog = engine.snapshotLog()
                connection = .failed(error.localizedDescription)
            }
            #else
            connection = .failed("Local engine is macOS-only — choose a remote server.")
            #endif
        }
    }

    func stopEngine() {
        #if os(macOS)
        engine.stop()
        #endif
        connectTask?.cancel()
        if session != nil, let client, let session { Task { await client.deleteSession(session.id) } }
    }

    /// Ask the provider which models this key can use. Falls back to the built-in
    /// suggestions, which is what the engine returns when there is no key to ask with.
    func refreshModels(for provider: AIProvider) async {
        guard provider.needsKey, let client else { return }
        await settings.loadKeys()
        if let listing = try? await client.availableModels(provider: provider,
                                                           apiKey: settings.trimmedKey(for: provider)) {
            modelListings[provider] = listing
        }
    }

    /// What the picker should show for a provider.
    func models(for provider: AIProvider) -> [(id: String, label: String)] {
        if let live = modelListings[provider], !live.models.isEmpty {
            return live.models.map { (id: $0.id, label: $0.name) }
        }
        return ChatModel.models(for: provider)
    }

    /// True when the list came from the provider rather than the built-in suggestions.
    func modelsAreLive(for provider: AIProvider) -> Bool {
        modelListings[provider]?.live == true
    }

    /// Read what the engine is holding on disk. Cheap; safe to call whenever Settings opens.
    func refreshCacheUsage() async {
        guard let client else { cacheUsage = nil; return }
        cacheUsage = try? await client.cacheUsage()
    }

    /// Delete every cached part. Everything rebuilds from the original file, so the only
    /// visible effect is that the open part closes.
    func clearCache() async {
        guard let client, !clearingCache else { return }
        clearingCache = true
        defer { clearingCache = false }
        let freed = cacheUsage?.summary
        do {
            cacheUsage = try await client.clearCache()
            resetSession()
            showToast(freed.map { "Cleared \($0)" } ?? "Cache cleared", success: true)
        } catch {
            showToast("Could not clear the cache: \(error.localizedDescription)")
        }
    }

    func refreshEngineLog() {
        #if os(macOS)
        engineLog = engine.snapshotLog()
        #endif
    }

    // MARK: - Files

    func importFile(url: URL) async {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            let data = try Data(contentsOf: url)
            await importData(data, filename: url.lastPathComponent)
        } catch {
            showToast("Could not read \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }

    /// Upload + full pipeline. Mirrors `uploadFile()` in index.html, including the staged progress text.
    func importData(_ data: Data, filename: String) async {
        guard SupportedFormat.from(filename: filename) != nil else {
            let ext = (filename as NSString).pathExtension.lowercased()
            showToast(CadvertError.unsupportedFormat(ext.isEmpty ? "?" : ext).localizedDescription)
            return
        }
        switch connection {
        case .idle, .connecting:
            // Opening a file is what launches the app from Finder, so it lands before the engine is up.
            queuedImport = (data, filename)
            showToast("Starting the engine — \(filename) will open in a moment", success: true)
            return
        case .ready, .failed:
            break
        }
        guard let client, connection.isReady else {
            showToast(connection.failureMessage.map { "Engine unavailable — \($0.split(separator: "\n").first ?? "")" } ?? CadvertError.notConnected.localizedDescription)
            if case .failed = connection { sheet = .settings }
            return
        }
        if processing != nil { return }
        if let old = session { Task { await client.deleteSession(old.id) } }

        lastImport = (data, filename)
        resetSession()
        showPartSheet = false
        processing = ProcessingState()

        let ticker = Task { [weak self] in
            var elapsed = 0
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if Task.isCancelled { break }
                elapsed += 1
                guard let self else { break }
                self.processing?.elapsed = elapsed
                self.processing?.stage = ProcessingStages.label(elapsed: elapsed)
                self.processing?.percent = ProcessingStages.percent(elapsed: elapsed)
            }
        }
        defer { ticker.cancel() }

        do {
            let r = try await client.convert(fileData: data, filename: filename)
            processing?.stage = "Finalising document…"
            processing?.percent = 98
            let elapsed = processing?.elapsed ?? 0
            session = PartSession(r)
            listParts()
            transcript = [
                .system(id: UUID(), text: session!.systemSummaryLine),
                .chips(id: UUID(), questions: SuggestedQuestions.for(session!)),
            ]
            messagesSent = 0
            processing = nil
            if session!.isDrawing { loadDrawing() } else { loadMesh() }
            doneLabel = "Done in \(elapsed)s"
            let label = doneLabel
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: 2_500_000_000)
                if self?.doneLabel == label { self?.doneLabel = nil }
            }
            if let pending = pendingMessage { pendingMessage = nil; send(pending) }
        } catch let e as CadvertError {
            processing = nil
            switch e {
            default:            showToast(e.localizedDescription)
            }
        } catch {
            processing = nil
            showToast(error.localizedDescription)
        }
    }

    /// Finder / Files drag-and-drop.
    func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first else { return false }
        if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier) { item, _ in
                var url: URL?
                if let data = item as? Data { url = URL(dataRepresentation: data, relativeTo: nil) }
                else if let u = item as? URL { url = u }
                guard let url else { return }
                Task { @MainActor in await self.importFile(url: url) }
            }
            return true
        }
        for type in SupportedFormat.contentTypes where provider.hasItemConformingToTypeIdentifier(type.identifier) {
            let suggested = provider.suggestedName
            provider.loadFileRepresentation(forTypeIdentifier: type.identifier) { tmp, _ in
                guard let tmp, let data = try? Data(contentsOf: tmp) else { return }
                var name = tmp.lastPathComponent
                if SupportedFormat.from(filename: name) == nil, let s = suggested { name = s }
                Task { @MainActor in await self.importData(data, filename: name) }
            }
            return true
        }
        return false
    }

    func newSession() {
        if let client, let s = session { Task { await client.deleteSession(s.id) } }
        resetSession()
        lastImport = nil
    }

    private func resetSession() {
        appleChat.reset()
        session = nil
        designRecipe = nil
        transcript = []
        messagesSent = 0
        streaming = false
        draft = ""
        doneLabel = nil
        mesh = nil
        drawing = nil
        loadedSheets = [:]
        sheetIndex = 0
        meshState = .none
        parts = []
        hiddenParts = []
        explode = 0
        clearSelection()
    }

    // MARK: - Designing a part

    /// Start a part (or a 2D drawing) from a description: an empty design session the model
    /// builds into.
    func newDesign(_ kind: DesignKind = .part) async {
        guard let client, kind == .drawing ? canDraw : canDesign else {
            let what = kind == .drawing ? "make drawings" : "design parts"
            showToast(connection.isReady ? "This engine can't \(what) — update it to the latest CADVERT"
                                         : CadvertError.notConnected.localizedDescription)
            return
        }
        if streaming { return }
        if let old = session { Task { await client.deleteSession(old.id) } }
        lastImport = nil
        resetSession()
        showPartSheet = false
        do {
            let r = try await client.design(kind: kind)
            session = PartSession(r)
            transcript = [
                .system(id: UUID(), text: kind.introduction(serverConfig)),
                .chips(id: UUID(), questions: kind == .drawing ? SuggestedDrawings.for(serverConfig) : SuggestedDesigns.for(serverConfig)),
            ]
            inputFocusRequest += 1
        } catch {
            showToast("Couldn't start a new \(kind == .drawing ? "drawing" : "part") — \(error.localizedDescription)")
        }
    }

    /// The model built (or rebuilt) the design: show the new part in place of the old one.
    func applyBuiltPart(_ r: ConvertResponse, recipe: Data?) {
        guard session?.id == r.sessionId else { return }
        let sheet = currentSheet?.number
        session = PartSession(r)
        designRecipe = recipe
        clearSelection()
        // A set that was revised stays open at the sheet it was at; an assembly shows whole.
        loadedSheets = [:]
        sheetIndex = DrawingSheet.index(keeping: sheet, at: sheetIndex, in: session?.sheets ?? [])
        hiddenParts = []
        listParts()
        if session?.isDrawing == true { loadDrawing() } else { loadMesh() }
    }

    /// After the engine restarts (a key was saved), carry the design on in a new session: the
    /// part rebuilt from its last recipe, and the conversation kept.
    private func resumeDesign(_ kind: DesignKind, recipe: Data?, transcript kept: [ChatItem]) async {
        guard let client else { return }
        do {
            let r = try await client.design(kind: kind, recipe: recipe)
            resetSession()
            session = PartSession(r)
            designRecipe = recipe
            transcript = kept
            listParts()
            if session?.hasPart == true {
                if kind == .drawing { loadDrawing() } else { loadMesh() }
            }
        } catch {
            showToast("Couldn't restore the \(kind == .drawing ? "drawing" : "part") — \(error.localizedDescription)")
        }
    }

    // MARK: - 2D view

    func loadDrawing() {
        guard let client, let id = session?.id else { return }
        let version = session?.version ?? 0, index = sheetIndex, isSet = session?.isSet == true
        if let loaded = loadedSheets[index] {
            drawing = loaded
            meshState = .ready
            return
        }
        meshState = .loading
        Task {
            do {
                var d = try await client.drawing(sessionId: id, sheet: isSet ? index : nil)
                // A drawing redrawn while this was loading has a newer one on its way.
                guard session?.id == id, session?.version == version else { return }
                d.version = version
                d.index = index
                loadedSheets[index] = d
                guard sheetIndex == index else { return }      // another sheet was chosen meanwhile
                drawing = d
                meshState = .ready
            } catch {
                guard session?.id == id, session?.version == version, sheetIndex == index else { return }
                meshState = .failed(error.localizedDescription)
            }
        }
    }

    /// The sheet of a set that is open; nil for a single drawing.
    var currentSheet: DrawingSheet? {
        guard let sheets = session?.sheets, sheets.indices.contains(sheetIndex) else { return nil }
        return sheets[sheetIndex]
    }

    func showSheet(_ index: Int) {
        guard let session, session.sheets.indices.contains(index), index != sheetIndex else { return }
        sheetIndex = index
        loadDrawing()
    }

    // MARK: - 3D view

    func loadMesh() {
        guard let client, let id = session?.id else { return }
        let version = session?.version ?? 0
        meshState = .loading
        Task {
            do {
                var m = try await client.mesh(sessionId: id)
                // A design rebuilt while this was loading has a newer mesh on its way.
                guard session?.id == id, session?.version == version else { return }
                m.version = version
                mesh = m
                listParts()
                meshState = .ready
                viewCommand = ViewCommand(preset: .iso, animated: false)
            } catch {
                guard session?.id == id, session?.version == version else { return }
                meshState = .failed(error.localizedDescription)
            }
        }
    }

    /// A click in the 3D view: select the face (and the rest of its feature), or clear.
    func pickFace(_ face: Int?) {
        guard let face, let client, let s = session, !s.isMesh else { clearSelection(); return }
        pendingPick = face
        answerHighlight = nil
        highlightedFaces = [face]
        Task {
            let info = try? await client.faceInfo(sessionId: s.id, faceId: face)
            guard pendingPick == face, session?.id == s.id else { return }
            selectedFace = info
            selectedPart = part(ofFace: face)
            highlightedFaces = info?.featureFaces ?? [face]
        }
    }

    func clearSelection() {
        pendingPick = nil
        selectedFace = nil
        selectedPart = nil
        answerHighlight = nil
        highlightedFaces = []
    }

    /// Light up what an answer points to and turn the view to it.
    func show(_ highlight: ViewerHighlight) {
        clearSelection()
        // What an answer points to must show, whatever was hidden before.
        let components = Set(highlight.faces.compactMap { mesh?.component(ofFace: $0) })
        for part in parts where !components.isDisjoint(with: part.copies) { hiddenParts.remove(part.id) }
        answerHighlight = highlight
        highlightedFaces = highlight.faces
        viewCommand = ViewCommand(faces: highlight.faces)
    }

    // MARK: - An assembly's parts

    private func listParts() {
        guard session?.isAssembly == true || (mesh?.components.count ?? 0) > 1 else { parts = []; return }
        let current = mesh.flatMap { $0.sessionId == session?.id && $0.version == session?.version ? $0 : nil }
        parts = AssemblyPart.list(session?.components, mesh: current)
    }

    private func part(ofFace face: Int) -> AssemblyPart? {
        mesh?.component(ofFace: face).flatMap { c in parts.first { $0.copies.contains(c) } }
    }

    /// Whether there is anything to pull apart.
    var canExplode: Bool { (mesh?.components.count ?? 0) > 1 && !parts.isEmpty }
    /// The same for the view: an engine with no components leaves the slider out and this at 0.
    var exploded: Double { canExplode ? explode : 0 }

    /// The hidden parts' copies, as the view counts them.
    var hiddenComponents: Set<Int> { Set(parts.filter { hiddenParts.contains($0.id) }.flatMap(\.copies)) }

    /// The overall size of what shows, at the size it is (not as exploded).
    var shownSize: SIMD3<Float> {
        guard let box = mesh?.bounds(hiding: hiddenComponents) else { return .zero }
        return box.max - box.min
    }

    var shownSizeNote: String? {
        switch (!hiddenParts.isEmpty, exploded > 0) {
        case (true, _): return "Of the parts shown, as assembled"
        case (false, true): return "As assembled"
        default: return nil
        }
    }

    /// Choose a part in the list: light up every copy of it. Choosing it again lets go.
    func select(_ part: AssemblyPart) {
        let again = selectedPart?.id == part.id && selectedFace == nil
        clearSelection()
        guard !again, let mesh else { return }
        selectedPart = part
        hiddenParts.remove(part.id)
        highlightedFaces = part.copies.flatMap { c in mesh.components[c].faces.map { $0 + 1 } }
    }

    func setHidden(_ part: AssemblyPart, _ hidden: Bool) {
        if hidden { hiddenParts.insert(part.id) } else { hiddenParts.remove(part.id) }
        if hidden, selectedPart?.id == part.id { clearSelection() }
    }

    /// Show one part (all its copies) by itself, close up.
    func isolate(_ part: AssemblyPart) {
        hiddenParts = Set(parts.map(\.id)).subtracting([part.id])
        clearSelection()
        viewCommand = .visible
    }

    func showAllParts() {
        hiddenParts = []
        viewCommand = .visible
    }

    /// Save exactly what the 3D view shows, at twice its on-screen size.
    func saveCurrentView() { snapshotRequest = UUID() }

    func snapshotReady(_ png: Data?) {
        guard let png, let s = session else { showToast("Couldn't capture the 3D view"); return }
        let name = "\(s.stem) 3D view.png"
        fileExport = ExportDocument(name: name, files: [(name, png)], type: .png, saved: "Image saved")
        showFileExporter = true
    }

    /// The seven standard views the engine rendered (front, back, left, right, top, bottom,
    /// iso), saved together as a folder of PNGs.
    func exportStandardViews() async {
        guard let client, let s = session, !s.images.isEmpty else {
            showToast("This part has no rendered views to export"); return
        }
        do {
            var files: [(String, Data)] = []
            for image in s.images {
                files.append(("\(s.stem) \(image.label).png", try await client.viewImage(image)))
            }
            fileExport = ExportDocument(name: "\(s.stem) views", files: files, type: .png, saved: "Views saved")
            showFileExporter = true
        } catch {
            showToast("Couldn't fetch the views — \(error.localizedDescription)")
        }
    }

    /// The part as a file for another program — a slicer, a web page, a spreadsheet. *sheet*
    /// is the one sheet of a set to save, rather than all of them.
    func export(_ kind: PartExport, sheet: Int? = nil) async {
        guard let client, let s = session, exporting == nil else { return }
        exporting = kind
        defer { exporting = nil }
        do {
            let data = try await client.export(sessionId: s.id, kind: kind, sheet: sheet)
            guard session?.id == s.id else { return }
            let name = kind.filename(for: s.stem, sheet: sheet.flatMap { s.sheets.indices.contains($0) ? s.sheets[$0].number ?? "\($0 + 1)" : nil })
            fileExport = ExportDocument(name: name, files: [(name, data)], type: kind.contentType,
                                        saved: "\(kind.shortName) saved")
            showFileExporter = true
        } catch {
            showToast("Couldn't export the \(kind.shortName) — \(error.localizedDescription)")
        }
    }

    /// Start a question about the selected face; the user can send it as is or edit it.
    func askAboutSelection() {
        if let f = selectedFace {
            let subject = f.feature.map { "\($0) (\(f.id))" } ?? "face \(f.id)"
            draft = "Tell me about \(subject)" + ((f.component ?? selectedPart?.name).map { " in \($0)" } ?? "") + "."
        } else if let part = selectedPart {
            draft = "Tell me about the \(part.name)."
        } else {
            return
        }
        inputFocusRequest += 1
    }

    // MARK: - Chat

    func sendDraft() { send(draft) }

    /// Mirrors `_sendText()` in index.html: optimistic user bubble, typing dots, SSE stream with tool indicators.
    func send(_ rawText: String) {
        let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        guard let session else { showToast("Upload a CAD file first"); return }
        guard !streaming, let client else { return }

        let provider = settings.provider

        // The on-device model can't call build_part; making a part needs a hosted model.
        if provider == .apple, session.isDesign {
            draft = text
            showToast(session.isDrawing ? "Making a drawing needs Claude or OpenAI — choose one in Settings"
                                        : "Designing a part needs Claude or OpenAI — choose one in Settings")
            sheet = .settings
            return
        }
        if provider.needsKey, !settings.keysLoaded {
            Task { await settings.loadKeys(); send(text) }
            return
        }
        // The offline Mac engine can only call a hosted provider with the user's own key.
        if provider.needsKey, settings.engineMode == .local, settings.currentKey == nil {
            pendingMessage = text
            sheet = .keyNeeded
            return
        }
        if provider == .apple, !AppleIntelligence.status.available {
            // Explain why and what to do instead — a toast is too small to carry it.
            pendingMessage = text
            sheet = .appleUnavailable
            return
        }

        pendingMessage = nil
        draft = ""
        hideChips()

        let userMsg = ChatMessage.user(text)
        let typing = ChatMessage.typing()
        transcript.append(.message(userMsg))
        let history = serverHistory()
        transcript.append(.message(typing))
        streaming = true

        let stream: AsyncThrowingStream<ChatEvent, Error>
        if provider == .apple {
            stream = appleChat.stream(question: text, part: session, client: client)
        } else {
            stream = client.chat(sessionId: session.id, history: history, provider: provider,
                                 apiKey: settings.currentKey, model: settings.currentModel,
                                 sheet: currentSheet == nil ? nil : sheetIndex)
        }
        Task { await self.consume(stream, text: text, userId: userMsg.id, typingId: typing.id) }
    }

    private func consume(_ stream: AsyncThrowingStream<ChatEvent, Error>, text: String, userId: UUID, typingId: UUID) async {
        var reply = ReplyAssembler()
        defer { streaming = false }
        do {
            for try await event in stream {
                switch event {
                case .toolCall(let name) where name == ToolLabels.showInViewer:
                    reply.aside(ToolLabels.label(for: name))
                    let work = reply.work
                    update(typingId) { $0.work = work }
                case .highlight(let shown):
                    update(typingId) { $0.highlight = shown }
                    show(shown)
                case .part(let built, let recipe):
                    applyBuiltPart(built, recipe: recipe)
                case .toolCall(let name):
                    let label = ToolLabels.label(for: name)
                    reply.toolCall(label)
                    let (answer, work) = (reply.answer, reply.work)
                    update(typingId) { $0.isTyping = false; $0.toolLabel = label; $0.text = answer; $0.work = work }
                case .content(let chunk):
                    reply.content(chunk)
                    let answer = reply.answer
                    update(typingId) { $0.isTyping = false; $0.toolLabel = nil; $0.text = answer }
                case .error(let m):
                    throw CadvertError.stream(m)
                case .done:
                    break
                }
            }
            messagesSent += 1
            reply.finish()
            let (answer, work) = (reply.answer, reply.work)
            // Never let a turn vanish: an empty reply says so and can be asked again.
            guard !answer.isEmpty else {
                failMessage(userId: userId, typingId: typingId,
                            message: "No answer came back. Try asking again, or ask something more specific.")
                return
            }
            update(typingId) { $0.isTyping = false; $0.toolLabel = nil; $0.text = answer; $0.work = work }
        } catch let e as CadvertError {
            switch e {
            case .apiKeyRequired:
                remove(typingId); remove(userId); pendingMessage = text; sheet = .keyNeeded
            default:
                failMessage(userId: userId, typingId: typingId, message: e.localizedDescription)
            }
        } catch {
            failMessage(userId: userId, typingId: typingId, message: error.localizedDescription)
        }
    }

    private func failMessage(userId: UUID, typingId: UUID, message: String) {
        remove(typingId)
        update(userId) { $0.isError = true }   // dropped from history, like chatHistory.pop()
        transcript.append(.message(ChatMessage(role: .assistant, text: "Error: \(message)", isError: true)))
    }

    /// `chatHistory` as the server expects it: user/assistant turns, no typing rows, no failed turns.
    private func serverHistory() -> [[String: String]] {
        transcript.compactMap { item in
            guard case .message(let m) = item, !m.isTyping, !m.isError, !m.text.isEmpty else { return nil }
            return ["role": m.role.rawValue, "content": m.text]
        }
    }

    private func hideChips() {
        transcript.removeAll { if case .chips = $0 { return true } else { return false } }
    }

    private func update(_ id: UUID, _ change: (inout ChatMessage) -> Void) {
        guard let idx = transcript.firstIndex(where: { $0.id == id }), case .message(var m) = transcript[idx] else { return }
        change(&m)
        transcript[idx] = .message(m)
    }

    private func remove(_ id: UUID) {
        transcript.removeAll { $0.id == id }
    }

    // MARK: - Keys

    /// Save a provider key. The local engine reads keys from its environment, so it is restarted
    /// (and the last part re-processed) — then any pending message is sent.
    /// False, with the reason told, if it isn't a key.
    @discardableResult
    func saveAPIKey(_ key: String, for provider: AIProvider) async -> Bool {
        let found: String
        switch PastedKey.read(key, for: provider) {
        case .key(let k): found = k
        case .problem(let what): showToast(what); return false
        }
        settings.setKey(found, for: provider)
        if settings.provider != provider, provider.needsKey { settings.provider = provider }
        sheet = nil
        if settings.engineMode == .local {
            let reimport = lastImport
            // The restart loses the engine's sessions; a design is rebuilt from its recipe.
            let design = session?.isDesign == true
                ? (kind: session?.kind ?? .part, recipe: designRecipe, transcript: transcript) : nil
            await connect()
            if connection.isReady, let (data, name) = reimport {
                await importData(data, filename: name)   // resends pendingMessage when done
            } else if connection.isReady, let design {
                await resumeDesign(design.kind, recipe: design.recipe, transcript: design.transcript)
                if let pending = pendingMessage { pendingMessage = nil; send(pending) }
            } else if !connection.isReady {
                showToast(connection.failureMessage ?? "Engine failed to restart")
            }
        } else {
            showToast("Key saved — continuing with your API key", success: true)
            if let pending = pendingMessage { pendingMessage = nil; send(pending) }
        }
        await refreshModels(for: provider)
        return true
    }

    // MARK: - HSD / images / misc

    func copyHSD() {
        guard let hsd = session?.hsd else { return }
        #if os(macOS)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(hsd, forType: .string)
        #else
        UIPasteboard.general.string = hsd
        #endif
        showToast("HSD copied to clipboard", success: true)
    }

    func copyToClipboard(_ s: String, toast: String? = nil) {
        #if os(macOS)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(s, forType: .string)
        #else
        UIPasteboard.general.string = s
        #endif
        if let toast { showToast(toast, success: true) }
    }

    func showToast(_ text: String, success: Bool = false) {
        toast = Toast(text: text, success: success)
        toastTask?.cancel()
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            if !Task.isCancelled { self?.toast = nil }
        }
    }
}

/// Plain-text document used by the "Save HSD…" exporter.
struct HSDDocument: FileDocument {
    static var readableContentTypes: [UTType] { [.plainText] }
    var text: String
    init(text: String) { self.text = text }
    init(configuration: ReadConfiguration) throws {
        text = String(decoding: configuration.file.regularFileContents ?? Data(), as: UTF8.self)
    }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: Data(text.utf8))
    }
}

/// One file, or several saved together as a folder.
struct ExportDocument: FileDocument {
    static var readableContentTypes: [UTType] { [.data, .folder] }
    var name: String
    var files: [(name: String, data: Data)]
    /// The type of one file; several are saved as a folder.
    var type: UTType
    /// The toast once it's written ("STL saved").
    var saved: String

    var contentType: UTType { files.count == 1 ? type : .folder }

    init(name: String, files: [(name: String, data: Data)], type: UTType, saved: String) {
        self.name = name; self.files = files; self.type = type; self.saved = saved
    }
    init(configuration: ReadConfiguration) throws { throw CocoaError(.featureUnsupported) }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        if files.count == 1 { return FileWrapper(regularFileWithContents: files[0].data) }
        var children: [String: FileWrapper] = [:]
        for file in files {
            let wrapper = FileWrapper(regularFileWithContents: file.data)
            wrapper.preferredFilename = file.name
            children[file.name] = wrapper
        }
        return FileWrapper(directoryWithFileWrappers: children)
    }
}
