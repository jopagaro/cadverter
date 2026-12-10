import Foundation
import Network
@testable import CADVERT

/// Stands in for the engine: answers requests on this machine with whatever a test gives it, and
/// remembers what was asked for.
final class FakeEngine: @unchecked Sendable {
    /// The answer to a path with its query ("/drawing/d1?sheet=2"); nil is a 404.
    typealias Answers = @Sendable (String) -> Data?

    private let listener: NWListener
    private let queue = DispatchQueue(label: "fake-engine")
    private let lock = NSLock()
    private var asked: [(path: String, body: Data)] = []
    private var answers: Answers

    var requests: [String] { lock.withLock { asked.map(\.path) } }

    /// What was sent with the last request for a path.
    func body(of path: String) -> [String: Any]? {
        let data = lock.withLock { asked.last { $0.path == path }?.body }
        return data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    }

    init(_ answers: @escaping Answers) async throws {
        self.answers = answers
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { return }
            connection.start(queue: self.queue)
            self.read(connection, so: Data())
        }
        await withCheckedContinuation { (ready: CheckedContinuation<Void, Never>) in
            listener.stateUpdateHandler = { [listener] state in
                if case .ready = state { listener.stateUpdateHandler = nil; ready.resume() }
            }
            listener.start(queue: queue)
        }
    }

    deinit { listener.cancel() }

    var url: URL { URL(string: "http://127.0.0.1:\(listener.port!.rawValue)")! }

    func answer(_ answers: @escaping Answers) { lock.withLock { self.answers = answers } }

    private func read(_ connection: NWConnection, so far: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, _, error in
            guard let self, let data, error == nil else { return connection.cancel() }
            let request = far + data
            guard let end = request.range(of: Data("\r\n\r\n".utf8)) else { return self.read(connection, so: request) }
            let head = String(decoding: request[..<end.lowerBound], as: UTF8.self)
            let length = head.lowercased().components(separatedBy: "content-length: ").dropFirst().first
                .flatMap { Int($0.prefix(while: \.isNumber)) } ?? 0
            let body = request[end.upperBound...]
            guard body.count >= length else { return self.read(connection, so: request) }
            let path = head.split(separator: " ").dropFirst().first.map(String.init) ?? "/"
            let answer = self.lock.withLock { () -> Answers in self.asked.append((path, Data(body))); return self.answers }(path)
            var reply = Data("HTTP/1.1 \(answer == nil ? "404 Not Found" : "200 OK")\r\nContent-Length: \(answer?.count ?? 0)\r\nConnection: close\r\n\r\n".utf8)
            reply.append(answer ?? Data())
            connection.send(content: reply, completion: .contentProcessed { _ in connection.cancel() })
        }
    }
}

extension AppModel {
    /// A model connected to a stand-in engine, with settings of its own.
    @MainActor
    static func connected(to engine: FakeEngine) async -> AppModel {
        let settings = AppSettings(defaults: UserDefaults(suiteName: "CADVERTTests.\(UUID().uuidString)")!)
        settings.engineMode = .remote
        settings.remoteURLString = engine.url.absoluteString
        let model = AppModel(settings: settings)
        await model.connect()
        return model
    }

    /// Wait until something holds (up to five seconds).
    @MainActor
    func wait(until done: () -> Bool) async {
        let end = Date().addingTimeInterval(5)
        while !done(), Date() < end { try? await Task.sleep(for: .milliseconds(5)) }
    }
}
