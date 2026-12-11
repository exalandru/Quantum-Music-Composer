import CryptoKit
import Foundation
import QMCCore
import QuantumModels
import QuantumStore

/// An in-memory model store for the app tests: a temp store root, QuantumKit's in-memory transport serving a synthetic catalogue
/// that mirrors the published layout of the seven models QMC requires (logical paths as `PROTOCOL.md` names them), and a
/// `ModelSource` on them. Tiny files, real SHA-256 manifests. Never the network, never the user's store.
@MainActor
public struct StoreFixture {
    public let root: URL
    public let store: ModelStore
    public let transport: MemoryTransport
    public let source: ModelSource
    public let bundleId = "com.exalandru.qmc"

    public static let repo = "quantum-suite/Fake-QMC-MLX"
    public static let revision = String(repeating: "c", count: 40)
    public static func remote(_ path: String) -> String { "https://huggingface.co/\(repo)/resolve/\(revision)/\(path)" }

    /// Deterministic bytes that differ per tag.
    public static func data(_ tag: String, _ count: Int = 600) -> Data {
        var d = Data(); var i = 0
        while d.count < count { d.append(contentsOf: SHA256.hash(data: Data("\(tag)#\(i)".utf8))); i += 1 }
        return d.prefix(count)
    }

    /// `qmc-model.json` of a part, as the converters write it (only the facts the engine reads).
    public static func partManifest(family: String, part: String, variant: String?, bits: Int, estimatorDType: String? = nil) -> Data {
        var m: [String: Any] = ["format": 1, "family": family, "part": part, "bits": bits, "group": 64]
        if let variant { m["variant"] = variant }
        if let estimatorDType { m["estimatorDType"] = estimatorDType }
        return try! JSONSerialization.data(withJSONObject: m, options: [.sortedKeys])
    }

    /// Logical path -> bytes of each store model at a variant. The same paths the engine's `JobContractTests` fixtures use.
    static func files(_ modelId: String, _ variant: QuantumStore.Variant) -> [(logical: String, data: Data)] {
        let bits = ["q8": 8, "q6": 6, "q4": 4][variant.rawValue] ?? 0
        let tag = "\(modelId)-\(variant.rawValue)"
        func f(_ p: String) -> (String, Data) { (p, data("\(tag)/\(p)")) }
        switch modelId {
        case StoreModels.aceStepTurbo, StoreModels.aceStepSFT:
            let v = modelId == StoreModels.aceStepTurbo ? "turbo" : "sft"
            return [f("dit/config.json"), f("dit/model-00001.safetensors"), f("dit/model-00002.safetensors"),
                    ("dit/qmc-model.json", partManifest(family: "acestep", part: "dit", variant: v, bits: bits)),
                    f("condition/model-00001.safetensors"), f("text_encoder/model-00001.safetensors"), f("text_encoder/tokenizer.json"),
                    f("text_encoder/tokenizer_config.json"), f("vae/config.json"), f("vae/diffusion_pytorch_model-00001.safetensors"),
                    f("silence_latent/silence_latent.safetensors"),
                    ("shared/qmc-model.json", partManifest(family: "acestep", part: "shared", variant: nil, bits: bits)),
                    f("planner/config.json"), f("planner/model-00001.safetensors"), f("planner/tokenizer.json"), f("planner/tokenizer_config.json")]
        case StoreModels.stableAudio3:
            return [f("dit/model_config.json"), f("dit/model-00001.safetensors"),
                    ("dit/qmc-model.json", partManifest(family: "stableaudio3", part: "dit", variant: nil, bits: bits)),
                    f("decoder/model-00001.safetensors"), f("text_encoder/model-00001.safetensors"), f("text_encoder/tokenizer.json"),
                    f("text_encoder/tokenizer_config.json"),
                    ("shared/qmc-model.json", partManifest(family: "stableaudio3", part: "shared", variant: nil, bits: bits))]
        case StoreModels.heartMuLa:
            return [f("lm/config.json"), f("lm/model-00001.safetensors"),
                    ("lm/qmc-model.json", partManifest(family: "heartmula", part: "lm", variant: nil, bits: bits)),
                    f("codec/config.json"), f("codec/model-00001.safetensors"),
                    ("codec/qmc-model.json", partManifest(family: "heartmula", part: "codec", variant: nil, bits: 0, estimatorDType: "fp32"))]
        case StoreModels.heartMuLaTokenizer:
            return [f("tokenizer/tokenizer.json")]
        case StoreModels.miniMax:
            return [f("lm/config.json"), f("lm/model-00001.safetensors"), ("lm/qmc-model.json", partManifest(family: "minimax3", part: "lm", variant: nil, bits: bits)),
                    f("dit/config.json"), f("dit/model-00001.safetensors"), ("dit/qmc-model.json", partManifest(family: "minimax3", part: "dit", variant: nil, bits: max(bits, 6))),
                    f("depth/config.json"), f("depth/model-00001.safetensors"), f("cond/model-00001.safetensors"), f("vocoder/model-00001.safetensors"),
                    f("tokenizer/tokenizer.json")]
        case StoreModels.rewriter:
            return [f("model/config.json"), f("model/model-00001.safetensors"), f("model/model.safetensors.index.json"), f("model/stylus.json"),
                    f("tokenizer/tokenizer.json"), f("tokenizer/tokenizer_config.json")]
        default: return []
        }
    }

    /// The catalogue of the fixture: variants as the live catalogue (q8 q6 q4 for the quantized models, native for the two upstream ones).
    public static let models: [(id: String, name: String, variants: [QuantumStore.Variant], license: (id: String, name: String, accept: Acceptance), release: Int)] = [
        (StoreModels.aceStepTurbo, "ACE-Step 1.5 XL Turbo", [.q8, .q6, .q4], ("mit", "MIT License", .none), 2),
        (StoreModels.aceStepSFT, "ACE-Step 1.5 XL SFT", [.q8, .q6, .q4], ("mit", "MIT License", .none), 2),
        (StoreModels.stableAudio3, "SA3 Medium", [.q8, .q6, .q4], ("stable-audio-community", "Stability AI Community License", .clickThrough), 1),
        (StoreModels.heartMuLa, "HeartMuLa 3B", [.q8, .q6, .q4], ("apache-2.0", "Apache License 2.0", .none), 2),
        (StoreModels.heartMuLaTokenizer, "HeartMuLa tokenizer (Llama-3)", [.native], ("apache-2.0", "Apache License 2.0", .none), 1),
        (StoreModels.miniMax, "MiniMax-Music3", [.q8, .q6, .q4], ("minimax-music3-community", "MiniMax-Music3 Community License", .clickThrough), 1),
        (StoreModels.rewriter, "Stylus 4B", [.q8, .q6, .q4], ("apache-2.0", "Apache License 2.0", .none), 1),
    ]

    public static func make(root: URL? = nil, sequence: Int = 1, freeBytes: Int64? = nil, requirements: AppRequirements = ModelSource.bundledRequirements(),
                            skip: Set<String> = []) async throws -> StoreFixture {
        let root = root ?? FileManager.default.temporaryDirectory.appendingPathComponent("qmc-store-\(UUID().uuidString)", isDirectory: true)
        let transport = MemoryTransport()
        var entries: [CatalogueEntry] = []
        for m in models where !skip.contains(m.id) {
            var refs: [String: CatalogueVariant] = [:]
            for variant in m.variants {
                var comps: [String: ComponentManifest] = [:]
                var total: Int64 = 0
                for f in files(m.id, variant) {
                    let rpath = "\(m.id)/\(variant.rawValue)/\(f.logical)"
                    transport.register(remote(rpath), f.data)
                    let comp = String(f.logical.split(separator: "/").first ?? "files")
                    var c = comps[comp] ?? ComponentManifest(precision: variant == .native ? .fp16 : (Precision(rawValue: variant.rawValue) ?? .q8), files: [])
                    c.files.append(FileEntry(path: f.logical, remote: rpath, bytes: Int64(f.data.count), sha256: CanonicalJSON.sha256Hex(f.data)))
                    comps[comp] = c
                    total += Int64(f.data.count)
                }
                let bits = ["q8": 8, "q6": 6, "q4": 4][variant.rawValue]
                let manifest = ModelManifest(
                    modelId: m.id, displayName: m.name, variant: variant, release: m.release, origin: .published,
                    engine: Engine(family: "fake", formatVersion: 1, predicateVersion: 1),
                    quantization: bits.map { Quantization(recipe: "r", bits: $0, groupSize: 64, componentPrecision: [:]) },
                    provenance: Provenance(sources: [ProvenanceSource(repo: "org/upstream", revision: revision)], createdAt: "2026-12-01T00:00:00Z"),
                    license: License(id: m.license.id, name: m.license.name, acceptance: m.license.accept, contentFilter: .none),
                    source: SourcePin(repo: repo, revision: revision), requires: Requires(storeClient: 1),
                    components: comps, files: [:], totalBytes: total)
                try manifest.validate()
                let bytes = try manifest.canonicalData
                let path = "\(m.id)/\(variant.rawValue)/quantum-model.json"
                transport.register(remote(path), bytes)
                refs[variant.rawValue] = CatalogueVariant(
                    manifest: ManifestReference(repo: repo, revision: revision, path: path, sha256: CanonicalJSON.sha256Hex(bytes), bytes: Int64(bytes.count)),
                    totalBytes: total)
            }
            entries.append(CatalogueEntry(modelId: m.id, displayName: m.name, origin: .published,
                                          license: CatalogueLicense(id: m.license.id, name: m.license.name, acceptance: m.license.accept), release: m.release, variants: refs))
        }
        let catalogue = QuantumStore.Catalogue(sequence: sequence, generatedAt: "2026-12-06T00:00:00Z", models: entries)
        try catalogue.validate()
        let url = try HuggingFaceURL.resolveDataset(repo: "quantum-suite/quantum-catalog", revision: "main", path: "catalog.json").absoluteString
        transport.register(url, try catalogue.canonicalData)
        let store = ModelStore(layout: StoreLayout(root: root), bundleId: "test.qmc.\(UUID().uuidString)")
        let free = freeBytes ?? (1 << 50)
        let source = ModelSource(store: store, transport: transport, requirements: requirements, freeSpace: { _ in free })
        return StoreFixture(root: root, store: store, transport: transport, source: source)
    }

    /// A source over an empty store under `root/store` and a transport with nothing on it (no catalogue, never the network).
    public static func emptySource(root: URL) -> ModelSource {
        ModelSource(store: ModelStore(layout: StoreLayout(root: root.appendingPathComponent("store", isDirectory: true)), bundleId: "test.qmc.\(UUID().uuidString)"),
                    transport: MemoryTransport(), freeSpace: { _ in 1 << 50 })
    }

    public func cleanUp() { try? FileManager.default.removeItem(at: root) }

    /// Installs `modelId` at `variant` for QMC the way the Portal would (the store's install with the app's requirement key and the
    /// bundled `minRelease`), then refreshes the source.
    public func install(_ modelId: String, _ variant: QuantumStore.Variant = .q8, accept: Bool = true) async throws {
        await source.refreshCatalogue()
        let cached = try await source.models.catalogueClient.cached(store: store)
        let entry = try XCTUnwrapEntry(cached?.models.first { $0.modelId == modelId }, modelId)
        let minRelease = source.models.requirements.models.first { $0.modelId == modelId }?.minRelease ?? 1
        _ = try await store.install(entry: entry, variant: variant, app: bundleId, minRelease: minRelease, transport: transport, acceptLicense: { _ in accept })
        await source.reload()
    }

    /// The default variant of each requirement: q8 for the quantized models, native for the two upstream ones.
    public func installAll() async throws {
        for m in Self.models { try await install(m.id, m.variants.contains(.q8) ? .q8 : .native) }
    }

    struct MissingEntry: Error, CustomStringConvertible { var description: String }
    private func XCTUnwrapEntry(_ e: CatalogueEntry?, _ id: String) throws -> CatalogueEntry {
        guard let e else { throw MissingEntry(description: "\(id) is not in the fixture catalogue") }
        return e
    }
}
