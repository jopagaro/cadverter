#if DEBUG && os(macOS)
import AppKit
import Foundation

/// Developer automation for recording product videos, compiled into Debug builds only.
///
/// `CADVERT --demo script.json` runs a list of steps in order and prints `DEMO <seconds> <step>`
/// (seconds since the script started) for each, so a screen recording can be cut to them:
///
///     [{"open": "~/parts/housing.step"}, {"wait": 1}, {"orbit": 360, "seconds": 8},
///      {"preset": "top"}, {"grid": true}, {"dimensions": true}, {"pick": 12},
///      {"ask": "What size tap do the blind holes need?"}, {"sheet": "hsd"}, {"sheet": "none"},
///      {"export": "3mf"}, {"theme": "light"}, {"quit": true}]
///
/// `ask` types the question into the box (unless `"type": false`) and waits for the reply.
extension AppModel {
    func runDemoScriptIfAny() async -> Bool {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--demo"), i + 1 < args.count else { return false }
        let url = URL(fileURLWithPath: (args[i + 1] as NSString).expandingTildeInPath)
        guard let data = try? Data(contentsOf: url),
              let steps = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            print("DEMO error: can't read \(url.path)"); fflush(stdout)
            return true
        }
        // The launch-time placement can run before the window shows; place it again for the recording.
        if let f = args.firstIndex(of: "--window-frame"), f + 1 < args.count {
            let v = args[f + 1].split(separator: ",").compactMap { Double($0) }
            if v.count == 4, let window = NSApp.windows.first(where: { $0.isVisible && $0.canBecomeMain }) {
                window.setFrame(NSRect(x: v[0], y: v[1], width: v[2], height: v[3]), display: true)
                try? await Task.sleep(for: .milliseconds(400))
            }
        }
        let began = Date()
        print(String(format: "DEMO epoch %.3f", began.timeIntervalSince1970)); fflush(stdout)
        func log(_ text: String) {
            print(String(format: "DEMO %.2f %@", Date().timeIntervalSince(began), text)); fflush(stdout)
        }
        func pause(_ seconds: Double) async { try? await Task.sleep(for: .milliseconds(Int(seconds * 1000))) }
        func wait(upTo seconds: Double, until done: () -> Bool) async {
            let end = Date().addingTimeInterval(seconds)
            while !done(), Date() < end { await pause(0.1) }
        }

        for step in steps {
            log(step.map { "\($0.key)=\($0.value)" }.sorted().joined(separator: " "))
            if let path = step["open"] as? String {
                await importFile(url: URL(fileURLWithPath: (path as NSString).expandingTildeInPath))
                await wait(upTo: 180) { session != nil && processing == nil && meshState == .ready }
                log("opened")
            }
            if let preset = (step["preset"] as? String).flatMap(ViewPreset.init(rawValue:)) {
                viewCommand = ViewCommand(preset: preset)
            }
            if let degrees = step["orbit"] as? Double {
                let seconds = step["seconds"] as? Double ?? 6
                viewCommand = ViewCommand(orbit: Float(degrees), seconds: seconds)
                await pause(seconds)
            }
            if let on = step["grid"] as? Bool { UserDefaults.standard.set(on, forKey: "viewerShowGrid") }
            if let on = step["dimensions"] as? Bool { UserDefaults.standard.set(on, forKey: "viewerShowDimensions") }
            if let face = step["pick"] as? Int { pickFace(face) }
            if let faces = step["highlight"] as? [Int] {
                show(ViewerHighlight(faces: faces, label: step["label"] as? String ?? "Selected"))
            }
            if step["clear"] as? Bool == true { clearSelection() }
            if let theme = (step["theme"] as? String).flatMap(ThemePreference.init(rawValue:)) { settings.theme = theme }
            if let name = step["sheet"] as? String { sheet = AppSheet(rawValue: name) }
            if let question = step["ask"] as? String {
                if step["type"] as? Bool ?? true {
                    draft = ""
                    for ch in question { draft.append(ch); await pause(step["typing"] as? Double ?? 0.03) }
                    await pause(0.3)
                }
                send(question)
                await wait(upTo: 0.5) { streaming }
                await wait(upTo: step["timeout"] as? Double ?? 150) { !streaming }
                log("answered")
            }
            if let kind = (step["export"] as? String).flatMap(PartExport.init(rawValue:)) {
                await export(kind)
                await pause(step["hold"] as? Double ?? 2.5)
                showFileExporter = false
            }
            if let seconds = step["wait"] as? Double { await pause(seconds) }
            if step["quit"] as? Bool == true { log("quit"); NSApp.terminate(nil) }
        }
        log("done")
        return true
    }
}
#endif
