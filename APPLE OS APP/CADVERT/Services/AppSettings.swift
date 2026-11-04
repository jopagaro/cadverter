import Foundation
import Observation

enum EngineMode: String, CaseIterable, Identifiable {
    /// macOS only: run the Python engine bundled in the app as a child process
    /// (Debug builds also accept ~/.cadvert/engine or a custom Python).
    case local
    /// Connect to a `cadvert-server` elsewhere — iPhone/iPad, and Mac Debug builds.
    case remote
    var id: String { rawValue }

    /// A shipped Mac app runs only its own engine: remote mode would send CAD files off the Mac,
    /// which the product promises never happens. It stays in Debug builds for development.
    static var available: [EngineMode] {
        #if os(macOS)
        #if DEBUG
        return [.local, .remote]
        #else
        return [.local]
        #endif
        #else
        return [.remote]
        #endif
    }
}

/// User preferences (UserDefaults) + API keys (Keychain).
@Observable
final class AppSettings {
    private let defaults: UserDefaults

    var engineMode: EngineMode { didSet { defaults.set(engineMode.rawValue, forKey: "engineMode") } }
    var remoteURLString: String { didSet { defaults.set(remoteURLString, forKey: "remoteURL") } }
    var pythonPath: String { didSet { defaults.set(pythonPath, forKey: "pythonPath") } }
    var theme: ThemePreference { didSet { defaults.set(theme.rawValue, forKey: "theme") } }
    var hasSeenWelcome: Bool { didSet { defaults.set(hasSeenWelcome, forKey: "hasSeenWelcome") } }

    /// Which AI answers questions: Apple's on-device model, OpenAI, or Claude.
    var provider: AIProvider { didSet { defaults.set(provider.rawValue, forKey: "provider") } }
    var openAIModel: String { didSet { defaults.set(openAIModel, forKey: "openAIModel") } }
    var anthropicModel: String { didSet { defaults.set(anthropicModel, forKey: "anthropicModel") } }

    /// The user's own keys (BYOK on the web; the only keys the offline Mac app can use).
    /// Empty until `loadKeys()` has read them from the Keychain.
    var openAIKey = "" { didSet { if !restoringKeys { KeychainStore.save(openAIKey, account: "openai_api_key") } } }
    var anthropicKey = "" { didSet { if !restoringKeys { KeychainStore.save(anthropicKey, account: "anthropic_api_key") } } }
    /// Whether `loadKeys()` has finished.
    private(set) var keysLoaded = false
    @ObservationIgnored private var restoringKeys = false
    @ObservationIgnored private var keyLoad: Task<Void, Never>?

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        #if os(macOS)
        let defaultMode = EngineMode.local
        #else
        let defaultMode = EngineMode.remote
        #endif
        engineMode      = EngineMode(rawValue: defaults.string(forKey: "engineMode") ?? "") ?? defaultMode
        remoteURLString = defaults.string(forKey: "remoteURL") ?? "http://localhost:8000"
        pythonPath      = defaults.string(forKey: "pythonPath") ?? ""
        theme           = ThemePreference(rawValue: defaults.string(forKey: "theme") ?? "") ?? .system
        hasSeenWelcome  = defaults.bool(forKey: "hasSeenWelcome")
        openAIModel     = defaults.string(forKey: "openAIModel") ?? defaults.string(forKey: "model") ?? ChatModel.defaultModel(for: .openai)
        anthropicModel  = defaults.string(forKey: "anthropicModel") ?? ChatModel.defaultModel(for: .anthropic)
        // Default provider: Apple's free on-device model only when it would actually answer
        // right now. An Intel Mac (no Apple Intelligence, ever) or a Mac with it switched off
        // falls back to OpenAI rather than defaulting to a provider that errors on first use.
        let storedProvider = AIProvider(rawValue: defaults.string(forKey: "provider") ?? "")
        provider = storedProvider ?? (AppleIntelligence.isReadyNow ? .apple : .openai)
        // A stored choice of Apple is honoured while the hardware allows it (the model may just
        // be off or downloading), but dropped on hardware that can never run it.
        if provider == .apple, !AppleIntelligence.isDeviceCapable { provider = .openai }
        // A mode this build doesn't offer (say, remote saved by a Debug build) falls back.
        if !EngineMode.available.contains(engineMode) { engineMode = EngineMode.available[0] }
    }

    /// Reads the saved keys from the Keychain, once, away from the main thread.
    ///
    /// macOS can stop a Keychain read to ask the user first — for a key saved by a differently
    /// signed copy of the app, or a locked keychain. Read at launch on the main thread, that
    /// held the whole app, with no window, until someone found and answered the dialog.
    @MainActor
    func loadKeys() async {
        #if DEBUG
        // Screenshot and QA copies built under another bundle ID would otherwise ask the
        // Keychain for the developer's real keys.
        if ProcessInfo.processInfo.environment["CADVERT_NO_KEYCHAIN"] != nil { keysLoaded = true; return }
        #endif
        if keyLoad == nil {
            keyLoad = Task { @MainActor in
                let (openAI, anthropic) = await Task.detached(priority: .userInitiated) {
                    (KeychainStore.read("openai_api_key"), KeychainStore.read("anthropic_api_key"))
                }.value
                restoringKeys = true
                if openAIKey.isEmpty { openAIKey = openAI ?? "" }           // keep one typed meanwhile
                if anthropicKey.isEmpty { anthropicKey = anthropic ?? "" }
                restoringKeys = false
                keysLoaded = true
            }
        }
        await keyLoad?.value
    }

    var remoteURL: URL? {
        var s = remoteURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.isEmpty { return nil }
        if !s.contains("://") { s = "http://" + s }
        guard let url = URL(string: s), url.host != nil else { return nil }
        return url
    }

    // MARK: Keys / models per provider

    func key(for provider: AIProvider) -> String {
        switch provider {
        case .openai:    return openAIKey
        case .anthropic: return anthropicKey
        case .apple:     return ""
        }
    }

    func setKey(_ key: String, for provider: AIProvider) {
        switch provider {
        case .openai:    openAIKey = key
        case .anthropic: anthropicKey = key
        case .apple:     break
        }
    }

    /// Trimmed key for a provider, or nil when empty.
    func trimmedKey(for provider: AIProvider) -> String? {
        let k = key(for: provider).trimmingCharacters(in: .whitespacesAndNewlines)
        return k.isEmpty ? nil : k
    }

    var trimmedOpenAIKey: String? { trimmedKey(for: .openai) }
    var trimmedAnthropicKey: String? { trimmedKey(for: .anthropic) }

    /// Key for the selected provider (nil for Apple's on-device model, which needs none).
    var currentKey: String? { trimmedKey(for: provider) }

    var currentModel: String {
        switch provider {
        case .openai:    return openAIModel
        case .anthropic: return anthropicModel
        case .apple:     return "apple-on-device"
        }
    }

    func model(for provider: AIProvider) -> String {
        provider == .anthropic ? anthropicModel : openAIModel
    }

    func setModel(_ id: String, for provider: AIProvider) {
        if provider == .anthropic { anthropicModel = id } else if provider == .openai { openAIModel = id }
    }
}
