import Foundation

/// A JSON value, for the free-form parts of the model (generation params, planner meta, timings).
public enum JSONValue: Codable, Equatable, Hashable, Sendable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int64.self) { self = .int(v) }
        else if let v = try? c.decode(Double.self) { self = .double(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONValue].self) { self = .array(v) }
        else { self = .object(try c.decode([String: JSONValue].self)) }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let v): try c.encode(v)
        case .int(let v): try c.encode(v)
        case .double(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        }
    }

    public var stringValue: String? { if case .string(let s) = self { return s }; return nil }
    public var doubleValue: Double? {
        switch self { case .double(let d): return d; case .int(let i): return Double(i); default: return nil }
    }
    public var intValue: Int? {
        switch self { case .int(let i): return Int(i); case .double(let d): return Int(d); default: return nil }
    }
    public var boolValue: Bool? { if case .bool(let b) = self { return b }; return nil }

    /// Foundation form, for `JSONSerialization`.
    public var any: Any {
        switch self {
        case .null: return NSNull()
        case .bool(let v): return v
        case .int(let v): return v
        case .double(let v): return v
        case .string(let v): return v
        case .array(let v): return v.map(\.any)
        case .object(let v): return v.mapValues(\.any)
        }
    }

    public static func from(any: Any) -> JSONValue {
        switch any {
        case is NSNull: return .null
        case let n as NSNumber:
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return .bool(n.boolValue) }
            if CFNumberIsFloatType(n) { return .double(n.doubleValue) }
            return .int(n.int64Value)
        case let s as String: return .string(s)
        case let a as [Any]: return .array(a.map(from(any:)))
        case let o as [String: Any]: return .object(o.mapValues(from(any:)))
        default: return .null
        }
    }

    /// Canonical text (sorted keys): equal values give equal text. Used for grouping keys and DB columns.
    public func canonical() -> String {
        guard JSONSerialization.isValidJSONObject([any]),
              let d = try? JSONSerialization.data(withJSONObject: [any], options: [.sortedKeys, .fragmentsAllowed]),
              let s = String(data: d, encoding: .utf8) else { return "null" }
        return String(s.dropFirst().dropLast())
    }
}

public typealias JSONObject = [String: JSONValue]

public enum JobStatus: String, Codable, Sendable, CaseIterable {
    case queued, running, done, failed, cancelled
    public var isActive: Bool { self == .queued || self == .running }
}

public struct Project: Equatable, Sendable, Identifiable {
    public var id: String
    public var title: String
    public var createdAt: Double
    public init(id: String, title: String, createdAt: Double) {
        self.id = id; self.title = title; self.createdAt = createdAt
    }
}

/// What the rail draws for a project.
public struct ProjectSummary: Equatable, Sendable, Identifiable {
    public var project: Project
    public var id: String { project.id }
    public var requestCount: Int
    public var takeCount: Int
    /// Seed of the latest take (the gradient cover); `nil` for an empty project.
    public var coverSeed: UInt64?
    public var isGenerating: Bool
    public var updatedAt: Double
}

/// One composer request: what the user asked for once; its takes are the different seeds.
public struct ComposeRequest: Equatable, Sendable, Identifiable {
    public var id: String
    public var projectID: String
    public var family: Family
    /// Catalogue variant (`turbo`, `sft`, …); `nil` for a legacy take of a dropped model.
    public var variant: String?
    public var prompt: String
    public var lyrics: String
    public var instrumental: Bool
    public var bpm: Int?
    public var key: String
    public var timeSignature: Int?
    public var duration: Double?
    public var language: String
    public var params: JSONObject
    public var format: AudioFormat
    public var createdAt: Double
    public var status: JobStatus
    public var error: String?
    /// For imported takes of a dropped model: its 0.3 label (`acestep-1.5|base`, `stable-audio-3|small-music`, …).
    public var legacyModel: String?
    /// Import only: the 0.3 track carried no model; this variant is the engine's 0.3 default, recorded as such.
    public var modelDefaulted: Bool

    public init(id: String = UUID().uuidString.lowercased(), projectID: String, family: Family, variant: String?,
                prompt: String, lyrics: String = "", instrumental: Bool = false, bpm: Int? = nil, key: String = "",
                timeSignature: Int? = nil, duration: Double? = nil, language: String = "",
                params: JSONObject = [:], format: AudioFormat = .wav, createdAt: Double = Date().timeIntervalSince1970,
                status: JobStatus = .queued, error: String? = nil, legacyModel: String? = nil,
                modelDefaulted: Bool = false) {
        self.id = id; self.projectID = projectID; self.family = family; self.variant = variant
        self.prompt = prompt; self.lyrics = lyrics; self.instrumental = instrumental; self.bpm = bpm; self.key = key
        self.timeSignature = timeSignature; self.duration = duration; self.language = language
        self.params = params; self.format = format; self.createdAt = createdAt; self.status = status
        self.error = error; self.legacyModel = legacyModel; self.modelDefaulted = modelDefaulted
    }

    /// A song without sung words, by the 0.3 rule (`isInstrumental`, inventory #73): the Instrumental toggle, OR no
    /// lyrics typed, OR a model family that cannot sing at all. The feed's "Instrumental" / "With vocals" filter uses it.
    public var isInstrumental: Bool {
        instrumental || lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !Catalogue.info(family).fields.contains(.lyrics)
    }
}

public struct Take: Equatable, Sendable, Identifiable {
    public var id: String
    public var requestID: String
    /// Position inside the request (0-based).
    public var index: Int
    public var seed: UInt64
    public var status: JobStatus
    /// File name inside `audio/`.
    public var audioFile: String?
    public var duration: Double?
    public var sampleRate: Int?
    /// Planner output: written `lyrics`, `bpm`, `key`, `caption`, … (as the engine's `planned` event).
    public var meta: JSONObject
    public var favourite: Bool
    public var error: String?
    /// Seconds per phase, e.g. `{"generate": 12.3}`.
    public var timings: JSONObject
    public var createdAt: Double

    public init(id: String = UUID().uuidString.lowercased(), requestID: String, index: Int, seed: UInt64,
                status: JobStatus = .queued, audioFile: String? = nil, duration: Double? = nil,
                sampleRate: Int? = nil, meta: JSONObject = [:], favourite: Bool = false, error: String? = nil,
                timings: JSONObject = [:], createdAt: Double = Date().timeIntervalSince1970) {
        self.id = id; self.requestID = requestID; self.index = index; self.seed = seed; self.status = status
        self.audioFile = audioFile; self.duration = duration; self.sampleRate = sampleRate; self.meta = meta
        self.favourite = favourite; self.error = error; self.timings = timings; self.createdAt = createdAt
    }
}

/// A request with its takes, as the feed shows it.
public struct RequestEntry: Equatable, Sendable, Identifiable {
    public var request: ComposeRequest
    public var takes: [Take]
    public var id: String { request.id }
    public init(request: ComposeRequest, takes: [Take]) { self.request = request; self.takes = takes }
}

public enum VocalFilter: String, Sendable { case all, instrumental, vocals }

/// The feed's filter bar. `Store.entries` applies it: a queued or running request is never filtered out (0.3 `passes()`).
public struct FeedFilter: Equatable, Sendable {
    public var families: Set<Family>
    public var vocal: VocalFilter
    public var favouritesOnly: Bool
    public init(families: Set<Family> = [], vocal: VocalFilter = .all, favouritesOnly: Bool = false) {
        self.families = families; self.vocal = vocal; self.favouritesOnly = favouritesOnly
    }
}

public struct SearchHit: Equatable, Sendable {
    public var project: Project
    public var titleMatches: Bool
    /// Number of requests of the project whose prompt matches ("in N prompts").
    public var promptMatches: Int
}
