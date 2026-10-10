import Darwin
import Foundation

/// The connection facts the menubar app takes from `server-config.json`.
///
/// **The server owns that file.** This app reads it and never writes it: a port, and how long to wait for a graceful
/// stop. Everything else in there is the dashboard's business. A missing or unreadable file is a valid state, and every
/// property then has the server's own default, so a first launch can start a server before any file exists.
struct ServerConfig {
    var host: String = "127.0.0.1"
    var port: Int = 8870
    /// How long `Supervisor.stop` waits after SIGTERM before it escalates. The server's own graceful shutdown is 5 s.
    var shutdownGrace: TimeInterval = 10

    static func read(at url: URL) -> ServerConfig {
        var config = ServerConfig()
        guard
            let data = try? Data(contentsOf: url),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let server = root["server"] as? [String: Any]
        else {
            return config
        }
        if let host = server["host"] as? String, !host.isEmpty { config.host = host }
        if let port = server["port"] as? Int, port > 0, port < 65536 { config.port = port }
        return config
    }

    /// The address to *connect* to. A wildcard bind address is not one: `0.0.0.0` is where the server listens, and
    /// loopback is where it is reached from here.
    var connectHost: String {
        if ["0.0.0.0", "::", ""].contains(host) { return "127.0.0.1" }
        return inet_addr(host) == INADDR_NONE ? "127.0.0.1" : host
    }

    var baseURL: URL {
        URL(string: "http://\(connectHost):\(port)")!
    }
}
