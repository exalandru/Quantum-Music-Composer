import Darwin
import Foundation
import MLX
import QMCEngine

// qmc-engine — the Quantum Music Composer engine.
//
//   qmc-engine --self-check                    one `self-check` line (the bundled resources load) or `error`, exit 0 / 1; no weights
//   qmc-engine --serve                         protocol v1 over stdin/stdout (src/engine/PROTOCOL.md; generate and enhance only)
//   qmc-engine convert --family stableaudio3 --part dit|shared|all --bits 8|6|4 --out DIR [--snapshot DIR]
//   qmc-engine convert --family minimax3 --part variant|shared|all [--bits 8|6|4] --out DIR [--snapshot DIR]
//   qmc-engine convert --family heartmula --part lm|codec|all --bits 8|6|4 --out DIR [--mula DIR --codec DIR --gen DIR]
//   qmc-engine convert --variant turbo|sft --part dit|shared|all --bits 8|6|4 --out DIR
//                      [--root Ace-Step1.5-snapshot] [--dit variant-snapshot] [--planner lm-4B-snapshot]
//                      one conversion, `convert_progress` / `converted` / `error` lines on stdout: the OFFLINE publishing tool
//                      (QuantumPublish uses it); `--serve` has no convert op
//
// Environment: QMC_MLX_METALLIB (optional non-fast-math metallib), QMC_HF_HOME (default for the convert sources).

setvbuf(stdout, nil, _IOLBF, 0)
signal(SIGPIPE, SIG_IGN)
configureMetalLibrary()
// MLX keeps freed Metal buffers in a cache whose default limit is a large part of RAM: a 30 s request with the planner reached a
// 33.9 GB footprint at an 11.9 GB MLX peak and took 10.8 s; with a 512 MB cache the footprint is 13.0 GB and the request 8.3 s.
// `QMC_MLX_CACHE_MB` overrides the 512 MB.
Memory.cacheLimit = (ProcessInfo.processInfo.environment["QMC_MLX_CACHE_MB"].flatMap { Int($0) } ?? 512) << 20

let args = CommandLine.arguments
func arg(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func snapshot(_ repo: String) -> URL? {
    let home = ProcessInfo.processInfo.environment["QMC_HF_HOME"] ?? ProcessInfo.processInfo.environment["HF_HOME"]
    guard let home else { return nil }
    let dir = URL(fileURLWithPath: home).appendingPathComponent("hub/models--" + repo.replacingOccurrences(of: "/", with: "--") + "/snapshots")
    guard let first = try? FileManager.default.contentsOfDirectory(atPath: dir.path).sorted().first else { return nil }
    return dir.appendingPathComponent(first, isDirectory: true)
}

if args.contains("--serve") {
    // the view directories of folder-only APIs (the rewriter's) live under this process's temp dir and go with it
    atexit { ViewDirectory.removeAll() }
    // SIGTERM: remove the take being written, then leave (the host kills the whole group after `quit`)
    let server = Server()
    signal(SIGTERM, SIG_IGN)
    let src = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
    src.setEventHandler { server.abandon(); exit(0) }
    src.resume()
    server.run()
} else if args.contains("--self-check") {
    // no weights, no GPU: proves the packaged engine finds its resource bundle (`QMCEngine_QMCEngine.bundle` next to the executable)
    do {
        let n = try bundledResourceCheck()
        Out.emit(["event": "self-check", "genres": n])
    } catch {
        Out.emit(["event": "error", "code": "runtime", "message": "\(error)", "completed": [Int]()])
        exit(1)
    }
} else if args.count > 1, args[1] == "convert", arg("--family") == "minimax3" {
    guard let part = arg("--part").flatMap({ MiniMaxPart(rawValue: $0) }), let out = arg("--out"),
          let bits = arg("--bits").flatMap({ Int($0) }) ?? (arg("--part") == "shared" ? 0 : nil),
          let snap = (arg("--snapshot") ?? snapshot("MiniMaxAI/MiniMax-Music3")?.path)
    else {
        FileHandle.standardError.write(Data("usage: qmc-engine convert --family minimax3 --part variant|shared|all [--bits 8|6|4] --out DIR [--snapshot DIR]\n".utf8))
        exit(2)
    }
    do {
        let r = try MiniMaxConverter.convert(
            MiniMaxConvertRequest(snapshot: URL(fileURLWithPath: snap, isDirectory: true), bits: bits, out: URL(fileURLWithPath: out), part: part),
            progress: { p in
                if p.tensor % 100 == 0 || p.tensor == p.tensors {
                    Out.emit(["event": "convert_progress", "id": "cli", "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                }
            })
        Out.emit(["event": "converted", "id": "cli", "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB, "peakFootprintGB": r.peakFootprintGB])
    } catch {
        let code: String
        switch error as? QMCError {
        case .weights?: code = "weights"
        case .invalid?: code = "invalid"
        default: code = "runtime"
        }
        Out.emit(["event": "error", "id": "cli", "code": code, "message": "\(error)", "completed": [Int]()])
        exit(1)
    }
} else if args.count > 1, args[1] == "convert", arg("--family") == "heartmula" {
    guard let part = arg("--part").flatMap({ HeartPart(rawValue: $0) }), let bits = arg("--bits").flatMap({ Int($0) }), let out = arg("--out"),
          let mula = (arg("--mula") ?? snapshot("HeartMuLa/HeartMuLa-oss-3B-happy-new-year")?.path),
          let codec = (arg("--codec") ?? snapshot("HeartMuLa/HeartCodec-oss-20260123")?.path),
          let gen = (arg("--gen") ?? snapshot("HeartMuLa/HeartMuLaGen")?.path)
    else {
        FileHandle.standardError.write(Data("usage: qmc-engine convert --family heartmula --part lm|codec|all --bits 8|6|4 --out DIR [--mula DIR --codec DIR --gen DIR]\n".utf8))
        exit(2)
    }
    do {
        let r = try HeartConverter.convert(
            HeartConvertRequest(
                mula: URL(fileURLWithPath: mula, isDirectory: true), codec: URL(fileURLWithPath: codec, isDirectory: true),
                gen: URL(fileURLWithPath: gen, isDirectory: true), bits: bits, out: URL(fileURLWithPath: out), part: part),
            progress: { p in
                if p.tensor % 100 == 0 || p.tensor == p.tensors {
                    Out.emit(["event": "convert_progress", "id": "cli", "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                }
            })
        Out.emit(["event": "converted", "id": "cli", "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB, "peakFootprintGB": r.peakFootprintGB])
    } catch {
        let code: String
        switch error as? QMCError {
        case .weights?: code = "weights"
        case .invalid?: code = "invalid"
        default: code = "runtime"
        }
        Out.emit(["event": "error", "id": "cli", "code": code, "message": "\(error)", "completed": [Int]()])
        exit(1)
    }
} else if args.count > 1, args[1] == "convert", arg("--family") == "stableaudio3" {
    guard let part = arg("--part").flatMap({ ConvertPart(rawValue: $0) }), let bits = arg("--bits").flatMap({ Int($0) }), let out = arg("--out"),
          let snap = (arg("--snapshot") ?? snapshot("stabilityai/stable-audio-3-medium")?.path)
    else {
        FileHandle.standardError.write(Data("usage: qmc-engine convert --family stableaudio3 --part dit|shared|all --bits 8|6|4 --out DIR [--snapshot DIR]\n".utf8))
        exit(2)
    }
    do {
        let r = try SA3Converter.convert(
            SA3ConvertRequest(snapshot: URL(fileURLWithPath: snap, isDirectory: true), bits: bits, out: URL(fileURLWithPath: out), part: part),
            progress: { p in
                if p.tensor % 100 == 0 || p.tensor == p.tensors {
                    Out.emit(["event": "convert_progress", "id": "cli", "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                }
            })
        Out.emit(["event": "converted", "id": "cli", "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB, "peakFootprintGB": r.peakFootprintGB])
    } catch {
        let code: String
        switch error as? QMCError {
        case .weights?: code = "weights"
        case .invalid?: code = "invalid"
        default: code = "runtime"
        }
        Out.emit(["event": "error", "id": "cli", "code": code, "message": "\(error)", "completed": [Int]()])
        exit(1)
    }
} else if args.count > 1, args[1] == "convert" {
    guard let v = arg("--variant").flatMap({ ACEVariant(rawValue: $0) }), let part = arg("--part").flatMap({ ConvertPart(rawValue: $0) }),
          let bits = arg("--bits").flatMap({ Int($0) }), let out = arg("--out")
    else {
        FileHandle.standardError.write(Data("usage: qmc-engine convert --variant turbo|sft --part dit|shared|all --bits 8|6|4 --out DIR [--root DIR] [--dit DIR] [--planner DIR]\n".utf8))
        exit(2)
    }
    let repo = v == .turbo ? "ACE-Step/acestep-v15-xl-turbo" : "ACE-Step/acestep-v15-xl-sft"
    let sources = ConvertSources(
        root: (arg("--root") ?? snapshot("ACE-Step/Ace-Step1.5")?.path).map { URL(fileURLWithPath: $0, isDirectory: true) },
        dit: (arg("--dit") ?? snapshot(repo)?.path).map { URL(fileURLWithPath: $0, isDirectory: true) },
        planner: (arg("--planner") ?? snapshot("ACE-Step/acestep-5Hz-lm-4B")?.path).map { URL(fileURLWithPath: $0, isDirectory: true) })
    do {
        let r = try QMCConverter.convert(
            ConvertRequest(variant: v, sources: sources, bits: bits, out: URL(fileURLWithPath: out), part: part),
            progress: { p in
                if p.tensor % 50 == 0 || p.tensor == p.tensors {
                    Out.emit(["event": "convert_progress", "id": "cli", "component": p.component, "tensor": p.tensor, "tensors": p.tensors, "bytesWritten": p.bytesWritten])
                }
            })
        Out.emit(["event": "converted", "id": "cli", "out": r.out.path, "bytes": r.bytes, "seconds": r.seconds, "peakMemoryGB": r.peakMemoryGB, "peakFootprintGB": r.peakFootprintGB])
    } catch {
        let code: String
        switch error as? QMCError {
        case .weights?: code = "weights"
        case .invalid?: code = "invalid"
        default: code = "runtime"
        }
        Out.emit(["event": "error", "id": "cli", "code": code, "message": "\(error)", "completed": [Int]()])
        exit(1)
    }
} else {
    FileHandle.standardError.write(Data("usage: qmc-engine --serve | --self-check | convert ...\n".utf8))
    exit(2)
}
