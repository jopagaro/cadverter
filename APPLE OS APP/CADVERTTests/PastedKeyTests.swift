import XCTest
@testable import CADVERT

final class PastedKeyTests: XCTestCase {
    private let openAI = "sk-proj-Ab1_cdefghijklmnopqrstuvwx-yz"
    private let claude = "sk-ant-api03-Abcdefghijklmnopqrstuvwx_yz-AA"

    func testAKeyIsFoundHoweverItWasCopied() {
        for pasted in [openAI, " \(openAI)\n", "\"\(openAI)\"", "OPENAI_API_KEY=\(openAI)", "export OPENAI_API_KEY='\(openAI)'",
                       "“\(openAI)”", "\u{200B}\(openAI)\u{FEFF}", "Key: \(openAI), my own",
                       "ANTHROPIC_API_KEY=\(claude)\nOPENAI_API_KEY=\(openAI)\nPORT=80"] {
            XCTAssertEqual(PastedKey.read(pasted, for: .openai), .key(openAI), pasted)
        }
        XCTAssertEqual(PastedKey.read("ANTHROPIC_API_KEY=\(claude)", for: .anthropic), .key(claude))
    }

    func testWhatIsWrongIsSaid() {
        func problem(_ pasted: String, _ provider: AIProvider) -> String {
            if case .problem(let what) = PastedKey.read(pasted, for: provider) { return what }
            return "accepted"
        }
        XCTAssertTrue(problem("  ", .openai).contains("Paste your OpenAI key"))
        XCTAssertTrue(problem("my password", .openai).contains("That isn't an OpenAI key"))
        XCTAssertTrue(problem("sk-...a1B2", .openai).contains("isn't complete"))
        XCTAssertTrue(problem("sk-proj-…a1B2", .openai).contains("isn't complete"))
        XCTAssertTrue(problem(claude, .openai).contains("Choose Claude"))
        XCTAssertTrue(problem(openAI, .anthropic).contains("sk-ant-"))
    }
}
