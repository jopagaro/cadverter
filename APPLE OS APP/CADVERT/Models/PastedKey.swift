import Foundation

/// The API key in what someone pasted: people copy it with quotes, a line of a settings file
/// (`OPENAI_API_KEY="sk-…"`), or characters that can't be seen.
enum PastedKey: Equatable {
    case key(String)
    case problem(String)

    static func read(_ pasted: String, for provider: AIProvider) -> PastedKey {
        let vendor = provider.keyVendor
        // Zero-width spaces and the like come along from web pages, and can be anywhere.
        let text = String(String.UnicodeScalarView(pasted.unicodeScalars.filter { $0.properties.generalCategory != .format }))
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return .problem("Paste your \(vendor) key first")
        }
        let keys = text.matches(of: /sk-[A-Za-z0-9_-]*/).map { String($0.output) }
        guard !keys.isEmpty else {
            return .problem("That isn't \(article(vendor)) \(vendor) key. Keys start with sk-")
        }
        guard let key = keys.first(where: { $0.hasPrefix("sk-ant-") == (provider == .anthropic) }) else {
            return .problem(provider == .anthropic ? "That isn't an Anthropic key. Those start with sk-ant-"
                                                   : "That's an Anthropic key. Choose Claude to use it")
        }
        // Lists of keys show them shortened ("sk-...a1B2"), and the whole key only once.
        guard key.count >= 20 else {
            return .problem("That key isn't complete. \(vendor) shows it in full only when you create it, so make a new one")
        }
        return .key(key)
    }

    private static func article(_ vendor: String) -> String { "AEIOU".contains(vendor.prefix(1)) ? "an" : "a" }
}
