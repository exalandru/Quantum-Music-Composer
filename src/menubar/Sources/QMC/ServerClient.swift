import Foundation

/// `/health`: whether the server answers, and what it holds in memory.
struct Health: Decodable {
    var status: String
    var version: String
    /// What is resident, e.g. `ACE-Step 1.5: XL sft · planner 4B`; nil when nothing is loaded.
    var loaded: String?
}

/// `/api/status`: what the worker is doing right now.
struct Progress: Decodable {
    var state: String
    var model: String?
    var stage: String?
    var step: Int
    var total: Int

    var isGenerating: Bool { state == "running" }
}

/// `/admin/jobs`: the download in flight, if any.
struct JobStatus: Decodable {
    var state: String
    var label: String?

    var isActive: Bool { state == "running" }
}

/// The tray's view of the server: a handful of reads and two commands.
///
/// Reads need no credential on a loopback-only server, but `/admin/*` does once a password is set, and `/api/*` does
/// once the composer password applies (reachable from the network, or asked for here too), so both carry the local
/// token the server writes at every start. The token is re-read at most every few seconds and again after a refusal, because a
/// restart issues a new one.
actor ServerClient {
    private var config: ServerConfig
    private let session: URLSession
    private let tokenFile: URL
    private var cachedToken: String?
    private var tokenReadAt: Date = .distantPast

    init(config: ServerConfig, tokenFile: URL) {
        self.config = config
        self.tokenFile = tokenFile
        let configuration = URLSessionConfiguration.ephemeral
        // A stalled request must not outlive the poll interval that issued it.
        configuration.timeoutIntervalForRequest = 10
        self.session = URLSession(configuration: configuration)
    }

    func update(config: ServerConfig) {
        self.config = config
    }

    private func adminToken(force: Bool = false) -> String? {
        if !force, let cached = cachedToken, Date().timeIntervalSince(tokenReadAt) < 5 {
            return cached
        }
        cachedToken = (try? String(contentsOf: tokenFile, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        tokenReadAt = Date()
        return cachedToken?.isEmpty == false ? cachedToken : nil
    }

    private func request(_ path: String, method: String = "GET") -> URLRequest {
        var request = URLRequest(url: config.baseURL.appendingPathComponent(path))
        request.httpMethod = method
        if path.hasPrefix("admin/") || path.hasPrefix("api/"), let token = adminToken() {
            request.setValue(token, forHTTPHeaderField: "X-QMC-Admin-Token")
        }
        return request
    }

    private func send(_ path: String, method: String = "GET") async throws -> Data {
        let (data, response) = try await session.data(for: request(path, method: method))
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            // The server's own words, when it has any: "no generation is running or queued" says more than a status.
            if let body = try? JSONDecoder().decode(ErrorBody.self, from: data), let message = body.error?.message {
                throw QMCError(message)
            }
            throw QMCError("HTTP \(status) from \(path)")
        }
        return data
    }

    private func decode<T: Decodable>(_ type: T.Type, _ path: String, method: String = "GET") async throws -> T {
        try JSONDecoder().decode(T.self, from: try await send(path, method: method))
    }

    func health() async throws -> Health { try await decode(Health.self, "health") }

    func progress() async throws -> Progress { try await decode(Progress.self, "api/status") }

    func jobs() async throws -> JobStatus {
        do {
            return try await decode(JobStatus.self, "admin/jobs")
        } catch {
            // A restart issues a new token; read it again and try once more.
            _ = adminToken(force: true)
            return try await decode(JobStatus.self, "admin/jobs")
        }
    }

    /// Takes effect at the next diffusion step: MLX cannot be interrupted from outside.
    func cancelGeneration() async throws {
        _ = try await send("admin/cancel-generation", method: "POST")
    }

    func freeMemory() async throws {
        _ = try await send("admin/free-memory", method: "POST")
    }
}

private struct ErrorBody: Decodable {
    struct Detail: Decodable { var message: String? }
    var error: Detail?
}
