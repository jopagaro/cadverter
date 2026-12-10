import Foundation

/// Thin client for the cadvert REST API (`src/cadvert/server.py`).
/// Works against the bundled local engine or any remote `cadvert-server`.
struct CadvertClient {
    var baseURL: URL

    /// Long timeouts: `/convert` can legitimately take minutes on large assemblies (server cap is 10 min).
    static let session: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 660
        cfg.timeoutIntervalForResource = 3600
        // Never wait for connectivity: while the local engine is still booting, a request must fail fast
        // (connection refused) so the readiness poll can retry instead of hanging.
        cfg.waitsForConnectivity = false
        return URLSession(configuration: cfg)
    }()

    // MARK: Requests

    private func request(_ path: String, method: String = "GET") -> URLRequest {
        var req = URLRequest(url: URL(string: path, relativeTo: baseURL)!.absoluteURL)
        req.httpMethod = method
        return req
    }

    /// `GET /config`
    func fetchConfig() async throws -> ServerConfig {
        var req = request("/config")
        req.timeoutInterval = 10
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return try JSONDecoder().decode(ServerConfig.self, from: data)
    }

    /// `POST /design` — start a session for a part the model will build from a description,
    /// or with *recipe* (JSON from a `part` event) already built.
    func design(kind: DesignKind = .part, recipe: Data? = nil) async throws -> ConvertResponse {
        var req = request("/design", method: "POST")
        var body: [String: Any] = [:]
        if kind == .drawing { body["kind"] = "drawing" }
        if let recipe, let object = try? JSONSerialization.jsonObject(with: recipe) {
            body["recipe"] = object
            req.timeoutInterval = 120
        }
        if !body.isEmpty {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        do {
            return try JSONDecoder().decode(ConvertResponse.self, from: data)
        } catch {
            throw CadvertError.invalidResponse
        }
    }

    /// `POST /convert` — multipart upload of one CAD file.
    func convert(fileData: Data, filename: String) async throws -> ConvertResponse {
        var req = request("/convert", method: "POST")
        let boundary = "cadvert-\(UUID().uuidString)"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        body.append("--\(boundary)\r\n")
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"\(Self.sanitize(filename))\"\r\n")
        body.append("Content-Type: application/octet-stream\r\n\r\n")
        body.append(fileData)
        body.append("\r\n--\(boundary)--\r\n")

        let (data, resp) = try await Self.session.upload(for: req, from: body)
        try Self.check(resp, data)
        do {
            return try JSONDecoder().decode(ConvertResponse.self, from: data)
        } catch {
            throw CadvertError.invalidResponse
        }
    }

    /// Builds the `/chat` request — provider, model and BYOK key travel as headers.
    /// `sheet` is the one on screen when a set of drawings is open, so that "this window" means
    /// something to the model.
    func chatRequest(sessionId: String, history: [[String: String]], provider: AIProvider, apiKey: String?, model: String,
                     sheet: Int? = nil) throws -> URLRequest {
        var req = request("/chat/\(sessionId)", method: "POST")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        req.setValue(provider == .anthropic ? "anthropic" : "openai", forHTTPHeaderField: "X-Provider")
        req.setValue(model, forHTTPHeaderField: "X-Model")
        if let apiKey, !apiKey.isEmpty {
            req.setValue(apiKey, forHTTPHeaderField: provider == .anthropic ? "X-Anthropic-Key" : "X-OpenAI-Key")
        }
        // "rich": this app renders tables and ```chart blocks, so the engine may ask for them.
        // "viewer": it has a 3D view, so the model may point at faces in it (show_in_viewer).
        var body: [String: Any] = ["messages": history, "rich": true, "viewer": true]
        body["sheet"] = sheet
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        return req
    }

    /// `POST /chat/{session}` — streams `ChatEvent`s until `[DONE]`.
    func chat(sessionId: String, history: [[String: String]], provider: AIProvider, apiKey: String?, model: String,
              sheet: Int? = nil) -> AsyncThrowingStream<ChatEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let req = try chatRequest(sessionId: sessionId, history: history, provider: provider, apiKey: apiKey, model: model, sheet: sheet)

                    let (bytes, resp) = try await Self.session.bytes(for: req)
                    guard let http = resp as? HTTPURLResponse else { throw CadvertError.invalidResponse }
                    if http.statusCode != 200 {
                        var errData = Data()
                        for try await b in bytes { errData.append(b) }
                        throw CadvertError.from(status: http.statusCode, data: errData)
                    }
                    for try await line in bytes.lines {
                        if Task.isCancelled { break }
                        guard let event = SSEParser.parse(line: line) else { continue }
                        switch event {
                        case .done:
                            continuation.yield(.done)
                            continuation.finish()
                            return
                        case .error(let msg):
                            throw CadvertError.stream(msg)
                        default:
                            continuation.yield(event)
                        }
                    }
                    continuation.yield(.done)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// `POST /tool/{session}` — run one geometry tool; returns the JSON result as text
    /// (what a model wants to read). Used by the Apple on-device provider.
    func executeTool(sessionId: String, name: String, arguments: [String: Any]) async throws -> String {
        var req = request("/tool/\(sessionId)", method: "POST")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 120
        req.httpBody = try JSONSerialization.data(withJSONObject: ["name": name, "arguments": arguments])
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return String(decoding: data, as: UTF8.self)
    }

    /// `GET /mesh/{session}` — the part tessellated for the 3D view (built on first request).
    func mesh(sessionId: String) async throws -> PartMesh {
        var req = request("/mesh/\(sessionId)")
        req.timeoutInterval = 300
        // A designed part is rebuilt under the same URL; never answer from a cached copy.
        req.cachePolicy = .reloadIgnoringLocalCacheData
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        do { return try PartMesh(data: data, sessionId: sessionId) } catch { throw CadvertError.invalidResponse }
    }

    /// `GET /drawing/{session}` — a drawing session's drawing as lines and fills for the 2D view.
    /// *sheet* picks one of a set, counting from 0.
    func drawing(sessionId: String, sheet: Int? = nil) async throws -> DrawingPreview {
        var req = request("/drawing/\(sessionId)" + Self.query(sheet))
        req.timeoutInterval = 120
        // Redrawn under the same URL each time; never answer from a cached copy.
        req.cachePolicy = .reloadIgnoringLocalCacheData
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        do { return try DrawingPreview(data: data, sessionId: sessionId) } catch { throw CadvertError.invalidResponse }
    }

    /// `GET /export/{session}/{kind}` — the part written as a file to save (see `PartExport`),
    /// or one *sheet* of a set of drawings.
    func export(sessionId: String, kind: PartExport, sheet: Int? = nil) async throws -> Data {
        var req = request("/export/\(sessionId)/\(kind.rawValue)" + Self.query(sheet))
        req.timeoutInterval = 600
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return data
    }

    /// `GET /face/{session}/{id}` — a clicked face, described.
    func faceInfo(sessionId: String, faceId: Int) async throws -> FaceInfo {
        var req = request("/face/\(sessionId)/\(faceId)")
        req.timeoutInterval = 30
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return try JSONDecoder().decode(FaceInfo.self, from: data)
    }

    /// One of the standard views the engine rendered, as PNG data.
    func viewImage(_ image: ViewImage) async throws -> Data {
        guard let url = image.resolvedURL(base: baseURL) else { throw CadvertError.invalidResponse }
        var req = URLRequest(url: url)
        req.timeoutInterval = 30
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return data
    }

    /// `GET /models` — what this key can actually use, asked of the provider.
    func availableModels(provider: AIProvider, apiKey: String?) async throws -> ModelListing {
        var req = request("/models?provider=\(provider.rawValue)")
        req.timeoutInterval = 30
        if let apiKey, !apiKey.isEmpty {
            req.setValue(apiKey, forHTTPHeaderField: provider == .anthropic ? "X-Anthropic-Key" : "X-OpenAI-Key")
        }
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return try JSONDecoder().decode(ModelListing.self, from: data)
    }

    /// `GET /cache` — how much disk the cached parts use.
    func cacheUsage() async throws -> CacheUsage {
        var req = request("/cache")
        req.timeoutInterval = 30
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        return try JSONDecoder().decode(CacheUsage.self, from: data)
    }

    /// `DELETE /cache` — remove every cached part. Safe: all of it rebuilds from the file.
    @discardableResult
    func clearCache() async throws -> CacheUsage {
        var req = request("/cache", method: "DELETE")
        req.timeoutInterval = 60
        let (data, resp) = try await Self.session.data(for: req)
        try Self.check(resp, data)
        struct Cleared: Decodable { let now: CacheUsage }
        return try JSONDecoder().decode(Cleared.self, from: data).now
    }

    /// `DELETE /session/{id}` — best effort cleanup.
    func deleteSession(_ id: String) async {
        var req = request("/session/\(id)", method: "DELETE")
        req.timeoutInterval = 10
        _ = try? await Self.session.data(for: req)
    }

    // MARK: Helpers

    private static func query(_ sheet: Int?) -> String { sheet.map { "?sheet=\($0)" } ?? "" }

    private static func check(_ resp: URLResponse, _ data: Data) throws {
        guard let http = resp as? HTTPURLResponse else { throw CadvertError.invalidResponse }
        guard (200..<300).contains(http.statusCode) else {
            throw CadvertError.from(status: http.statusCode, data: data)
        }
    }

    private static func sanitize(_ name: String) -> String {
        name.replacingOccurrences(of: "\"", with: "_").replacingOccurrences(of: "\r", with: "").replacingOccurrences(of: "\n", with: "")
    }
}

private extension Data {
    mutating func append(_ s: String) { append(s.data(using: .utf8)!) }
}
