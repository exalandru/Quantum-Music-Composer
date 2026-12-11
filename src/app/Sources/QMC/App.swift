import AppKit
import QMCCore
import QMCUI
import SwiftUI

@MainActor
enum Boot {
    /// `QMC_DATA_ROOT` redirects the library. The engine is the `qmc-engine` bundled in `Contents/Helpers/` (with its MLX
    /// metallib and `mm-synth` next to it); `QMC_ENGINE_PATH` overrides it for development (a stub then needs no weights).
    /// The model store root is `QP_STORE_ROOT`, else the per-user location decided by QuantumKit (`StoreLocation`).
    static let model: AppModel = {
        let env = ProcessInfo.processInfo.environment
        let source = ModelSource.standard(env: env)
        if let o = env["QMC_ENGINE_PATH"], !o.isEmpty {
            return AppModel(paths: .standard(), engineURL: URL(fileURLWithPath: o), modelSource: source)
        }
        let helpers = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers", isDirectory: true)
        let engine = helpers.appendingPathComponent("qmc-engine")
        guard FileManager.default.isExecutableFile(atPath: engine.path) else { return AppModel(paths: .standard(), modelSource: source) }
        let metallib = helpers.appendingPathComponent("mlx.metallib")
        var environment = ["QMC_MLX_METALLIB": metallib.path]
        // MiniMax Music 3 (interim): the engine runs the bundled `mm-synth` as a child; the app only says where it is.
        let synth = helpers.appendingPathComponent("mm-synth")
        if FileManager.default.isExecutableFile(atPath: synth.path) { environment["QMC_MM_SYNTH"] = synth.path }
        return AppModel(paths: .standard(), engineURL: engine, modelSource: source, requireInstalledModels: true, engineEnvironment: environment)
    }()
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var signalSources: [DispatchSourceSignal] = []

    /// SIGTERM / SIGINT / SIGHUP quit the app the normal way, so the engine is stopped and nothing is left running.
    func applicationDidFinishLaunching(_ notification: Notification) {
        for sig in [SIGTERM, SIGINT, SIGHUP] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            src.setEventHandler { NSApp.terminate(nil) }
            src.resume()
            signalSources.append(src)
        }
    }

    /// A model downloading: warn first (Quit pauses it, the next launch offers Resume; Keep downloading stays).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated { Boot.model.models.terminateReply() }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { Boot.model.shutdown() }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct QMCApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = Boot.model

    var body: some Scene {
        Window("Quantum Music Composer", id: "main") {
            MainView(app: model)
                .frame(minWidth: 1024, minHeight: 680)
                .onAppear {
                    model.installKeyMonitor()
                    model.ensureProject()
                    model.reloadFeed()
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1440, height: 900)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Project") { model.createProject() }.keyboardShortcut("n", modifiers: .command)
            }
            CommandGroup(after: .sidebar) {
                Button(model.railCollapsed ? "Show Rail" : "Hide Rail") { model.toggleRail() }
                    .keyboardShortcut("0", modifiers: .command)
            }
            CommandGroup(after: .textEditing) {
                Button("Search Projects") { model.focusSearch() }.keyboardShortcut("f", modifiers: .command)
            }
            CommandMenu("Generation") {
                Button("Generate") { model.generate() }.keyboardShortcut(.return, modifiers: .command)
                Button(model.queuePaused ? "Resume Queue" : "Pause Queue") { model.togglePause() }
                    .keyboardShortcut(".", modifiers: [.command, .shift])
            }
        }

        Settings { SettingsView(app: model) }
    }
}
