import Foundation
import QuantumStore
import XCTest

/// The real-weight suites' source of weights: the models Quantum Music Composer installed into the shared store at `QP_STORE_ROOT`
/// (the store QMC's `ModelSource` installs into: `acestep-15-xl-*`, `sa3-medium`, `heartmula-3b` + `heartmula-tokenizer`, `gemma-4-e4b-it`,
/// all at q8). Resolved through QuantumStore under the app's requirement key, so the files are the store's blobs under a lease; the
/// `weights` object is exactly what the app sends (`{models: [{modelId, variant, bits, groupSize, files}]}`, PROTOCOL.md § weights).
/// Nothing here knows a blob path. A model that is not installed (or no `QP_STORE_ROOT`) skips the test with the reason.
enum StoreWeights {
    static let appKey = "com.exalandru.qmc"

    private static let state = LeaseState()

    private final class LeaseState: NSObject, @unchecked Sendable, XCTestObservation {
        private let lock = NSLock()
        private var store: ModelStore?
        private var held: [ResolvedModel] = []
        private var observing = false

        func store(root: URL) -> ModelStore {
            lock.withLock {
                if let store { return store }
                let s = ModelStore(layout: StoreLayout(root: root), bundleId: StoreWeights.appKey)
                store = s
                if !observing { observing = true; XCTestObservationCenter.shared.addTestObserver(self) }
                return s
            }
        }
        func keep(_ r: ResolvedModel) { lock.withLock { held.append(r) } }

        /// Leases are held for the whole test run and released when the test bundle ends (the store's GC cannot take the blobs meanwhile).
        func testBundleDidFinish(_ testBundle: Bundle) {
            let (s, items) = lock.withLock { (store, held) }
            guard let s else { return }
            let done = DispatchSemaphore(value: 0)
            Task { for r in items { try? await s.release(r) }; done.signal() }
            _ = done.wait(timeout: .now() + 30)
        }
    }

    /// The scratch / dev store root named by `QP_STORE_ROOT`.
    static var root: URL? {
        guard let p = TestSupport.env["QP_STORE_ROOT"], !p.isEmpty else { return nil }
        return URL(fileURLWithPath: p, isDirectory: true)
    }

    /// One `weights.models` entry of a store model at `variant`, resolved under a lease.
    static func entry(_ modelId: String, variant: String = "q8") throws -> [String: Any] {
        guard let root else { throw XCTSkip("QP_STORE_ROOT is not set: real-weight suites read the models QMC installed into the store") }
        guard let v = Variant(rawValue: variant) else { throw XCTSkip("unknown variant \(variant)") }
        let store = state.store(root: root)
        let box = ResultBox()
        let done = DispatchSemaphore(value: 0)
        Task {
            do { box.value = .success(try await store.resolve(modelId: modelId, variant: v, app: appKey)) } catch { box.value = .failure(error) }
            done.signal()
        }
        done.wait()
        let r: ResolvedModel
        switch box.value {
        case .success(let x?): r = x
        case .failure(let e): throw XCTSkip("\(modelId) \(variant) is not installed in \(root.path) for \(appKey): \(e)")
        default: throw XCTSkip("\(modelId) \(variant) did not resolve")
        }
        state.keep(r)
        let q = r.manifest.quantization
        return ["modelId": modelId, "variant": variant, "bits": q?.bits ?? 0, "groupSize": q?.groupSize ?? 0, "files": r.allFiles.mapValues(\.path)]
    }

    private final class ResultBox: @unchecked Sendable { var value: Result<ResolvedModel?, Error> = .success(nil) }

    static func models(_ entries: [[String: Any]]) -> [String: Any] { ["models": entries] }

    /// `acestep-15-xl-turbo` or `acestep-15-xl-sft` at q8.
    static func ace(variant: String) throws -> [String: Any] { models([try entry("acestep-15-xl-\(variant)")]) }
    static func sa3() throws -> [String: Any] { models([try entry("sa3-medium")]) }
    /// The LM + codec and the tokenizer model (`heartmula-tokenizer`, native).
    static func heart() throws -> [String: Any] { models([try entry("heartmula-3b"), try entry("heartmula-tokenizer", variant: "native")]) }
    static func gemma() throws -> [String: Any] { models([try entry("gemma-4-e4b-it")]) }
}
