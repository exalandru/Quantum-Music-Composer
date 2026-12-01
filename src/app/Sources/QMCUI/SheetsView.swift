import AppKit
import QMCCore
import SwiftUI

private struct SheetScrim<Content: View>: View {
    var width: CGFloat
    var dismiss: (() -> Void)?
    @ViewBuilder let content: () -> Content
    var body: some View {
        ZStack {
            Color.black.opacity(0.5).ignoresSafeArea().onTapGesture { dismiss?() }  // backdrop: not a control
            content()
                .frame(width: width)
                .background(RoundedRectangle(cornerRadius: Theme.radiusXl).fill(Theme.panel))
                .overlay(RoundedRectangle(cornerRadius: Theme.radiusXl).stroke(Theme.line, lineWidth: 1))
                .shadow(color: .black.opacity(0.6), radius: 30, y: 12)
        }
    }
}

/// A card of label / value rows (sunken), as in the import and install sheets.
private struct Card<Content: View>: View {
    @ViewBuilder let content: () -> Content
    var body: some View {
        VStack(alignment: .leading, spacing: Theme.s2, content: content)
            .padding(Theme.s3)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
    }
}

// MARK: - Import sheet

struct ImportSheet: View {
    @Bindable var app: AppModel

    var body: some View {
        if let s = app.importSheet {
            SheetScrim(width: 600, dismiss: nil) {
                VStack(alignment: .leading, spacing: Theme.s3) {
                    Text("Bring your music from Quantum Music Composer 0.3")
                        .font(.system(size: 17, weight: .semibold))
                    Text("Projects and tracks are copied from the backup of the 0.3 library into the new one. The backup is only read, never changed.")
                        .font(Theme.fontSM()).foregroundStyle(Theme.muted)
                        .fixedSize(horizontal: false, vertical: true)
                    Card {
                        row("Projects", s.scan.map { String($0.projects) } ?? "–")
                        row("Tracks (audio, prompts, lyrics, seeds, favourites)",
                            s.scan.map { "\($0.tracks) · \(Fmt.bytes($0.bytes))" } ?? "–")
                        row("From", s.source.path)
                        row("Model weights", "not copied: models are downloaded from the model picker")
                    }
                    if s.running {
                        VStack(alignment: .leading, spacing: Theme.s1) {
                            ProgressBar(fraction: s.total > 0 ? Double(s.done) / Double(s.total) : 0)
                            Text("Importing \(s.done) of \(s.total) tracks…").font(Theme.fontXS()).foregroundStyle(Theme.muted)
                        }
                    }
                    if let e = s.error { Text(e).font(Theme.fontXS()).foregroundStyle(Theme.down) }
                    HStack(spacing: Theme.s2) {
                        Spacer(minLength: 0)
                        Button { app.chooseImportFolder() } label: { Text("Choose another folder…").fixedSize() }
                            .buttonStyle(QMCButtonStyle(label: "choose folder")).disabled(s.running)
                        Button { app.declineImport() } label: { Text("Start with an empty library").fixedSize() }
                            .buttonStyle(QMCButtonStyle(label: "empty library")).disabled(s.running)
                        Button { Task { await app.startImport() } } label: { Text("Import \(s.scan?.tracks ?? 0) tracks") }
                            .buttonStyle(QMCButtonStyle(kind: .primary, label: "import"))
                            .disabled(s.running || (s.scan?.tracks ?? 0) == 0)
                    }
                }
                .padding(Theme.s4)
            }
        }
    }

    private func row(_ k: String, _ v: String) -> some View {
        HStack(alignment: .top, spacing: Theme.s3) {
            Text(k).font(Theme.fontSM()).frame(maxWidth: 190, alignment: .leading)
            Spacer(minLength: 0)
            Text(v).font(Theme.mono).foregroundStyle(Theme.muted).multilineTextAlignment(.trailing)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct ProgressBar: View {
    var fraction: Double
    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.line)
                Capsule().fill(Theme.accent).frame(width: g.size.width * CGFloat(min(1, max(0, fraction))))
            }
        }
        .frame(height: 4)
    }
}

// MARK: - Install sheet (UI over the catalogue's sizes; Install says it is not available yet)

struct InstallSheet: View {
    @Bindable var app: AppModel

    var body: some View {
        if let s = app.installSheet {
            SheetScrim(width: 600, dismiss: { app.installSheet = nil }) {
                VStack(alignment: .leading, spacing: Theme.s3) {
                    header(s)
                    if let p = s.progress {
                        installingSection(s, p)
                    } else {
                        section("What gets installed") { componentTable(s) }
                        if !s.isInterim { section("Precision") { precision(s) } }
                        section("Disk · \(volume(s)) (models folder) · \(Fmt.gb(s.freeBytes)) free") { disk(s) }
                        notice(s)
                        if let g = s.gate { gateNote(s, g) }
                    }
                    footer(s)
                }
                .padding(Theme.s4)
            }
        }
    }

    private func volume(_ s: InstallSheetState) -> String {
        let u = app.settings.modelsURL(in: app.paths)
        var probe = u
        while !FileManager.default.fileExists(atPath: probe.path), probe.path != "/" { probe.deleteLastPathComponent() }
        return ((try? probe.resourceValues(forKeys: [.volumeNameKey]))?.volumeName ?? "Disk").uppercased()
    }

    private func header(_ s: InstallSheetState) -> some View {
        HStack(alignment: .top, spacing: Theme.s3) {
            Text(String(s.info.label.prefix(1)))
                .font(.system(size: 18, weight: .semibold))
                .foregroundStyle(Theme.modelColor(s.family))
                .frame(width: 40, height: 40)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.modelColor(s.family).opacity(0.18)))
            VStack(alignment: .leading, spacing: 2) {
                Text("Install \(ModelNames.name(family: s.family, variant: s.variant))").font(.system(size: 17, weight: .semibold))
                Text(ModelNames.oneLine(family: s.family, variant: s.variant))
                    .font(Theme.fontXS()).foregroundStyle(Theme.muted).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            Tag(text: s.headerTagText, mono: true)
        }
    }

    private func section<C: View>(_ title: String, @ViewBuilder _ c: () -> C) -> some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: title)
            c()
        }
    }

    private func componentTable(_ s: InstallSheetState) -> some View {
        Card {
            HStack {
                Text("Component").font(Theme.fontXS()).foregroundStyle(Theme.faint)
                Spacer()
                Text("download").font(Theme.mono).foregroundStyle(Theme.faint).frame(width: 90, alignment: .trailing)
                Text("kept (\(s.bits) bits)").font(Theme.mono).foregroundStyle(Theme.faint).frame(width: 130, alignment: .trailing)
            }
            // The model first, the parts it shares with its sibling after it, as drawn (install order is the reverse).
            ForEach(s.components.filter { !$0.isShared } + s.components.filter { $0.isShared }) { c in
                let have = s.have(c)
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(have && c.id != "heartmula-codec" && !s.isInterim ? "Shared parts" : c.label).font(Theme.fontSM()).foregroundStyle(have ? Theme.muted : Theme.text)
                        if !have && !c.caption.isEmpty {
                            Text(c.caption + (c.approximate ? " · size approximate" : ""))
                                .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                        }
                    }
                    Spacer()
                    if have {
                        Tag(text: alreadyInstalled(s), style: .live)
                    } else {
                        Text(Fmt.gb(s.downloadBytes(of: c))).font(Theme.mono).frame(width: 90, alignment: .trailing)
                        Text((s.sizesMeasured ? "" : "~") + Fmt.gb(s.keptBytes(of: c, bits: s.bits))).font(Theme.mono)
                            .frame(width: 130, alignment: .trailing)
                    }
                }
            }
        }
    }

    /// "already installed with SFT": the other model(s) of the family whose parts these are.
    private func alreadyInstalled(_ s: InstallSheetState) -> String {
        // "XL SFT" → "SFT": the family heading already says XL.
        let with = s.sharedInstalledWith.map { $0.replacingOccurrences(of: "XL ", with: "") }
        return with.isEmpty ? "already installed" : "already installed with " + with.joined(separator: " and ")
    }

    private func precision(_ s: InstallSheetState) -> some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            ForEach([8, 6], id: \.self) { b in
                Button { app.installSheet?.bits = b } label: {
                    HStack(alignment: .center, spacing: Theme.s2) {
                        ZStack {
                            Circle().stroke(s.bits == b ? Theme.accent : Theme.faint, lineWidth: 1.5).frame(width: 16, height: 16)
                            if s.bits == b { Circle().fill(Theme.accent).frame(width: 8, height: 8) }
                        }
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: Theme.s1) {
                                Text("\(b) bits").font(Theme.fontSM(.semibold))
                                if s.recommendedBits == b, s.doesNotFitSentence == nil { Tag(text: "Recommended for this Mac", style: .live) }
                            }
                            Text(b == 8 ? "Closest to the original." : "Smaller; differences are hard to hear.")
                                .font(Theme.fontXS()).foregroundStyle(Theme.muted)
                        }
                        Spacer()
                        VStack(alignment: .trailing, spacing: 2) {
                            Text((s.sizesMeasured ? "" : "~") + Fmt.gb(s.keptBytes(bits: b)) + " on disk")
                            if let m = s.variantInfo.memoryGB[b] {
                                Text((s.variantInfo.memoryMeasured ? "" : "~") + "\(Int(m.rounded())) GB while generating")
                            }
                        }
                        .font(Theme.mono).foregroundStyle(Theme.muted)
                    }
                    .padding(Theme.s2)
                    .frame(maxWidth: .infinity)
                    .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(s.bits == b ? Theme.accentTint.opacity(0.6) : Theme.sunken))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(s.bits == b ? Theme.accentLine : Theme.lineSoft, lineWidth: 1))
                    .contentShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
                }
                .buttonStyle(.qmcPlain)
            }
            Text("This Mac has \(Int((Double(s.ramBytes) / 1_073_741_824).rounded())) GB of memory."
                 + (s.sizesMeasured ? " Sizes and memory were measured." : " Sizes marked ~ are estimates until measured."))
                .font(Theme.fontXS()).foregroundStyle(Theme.muted)
        }
    }

    private func disk(_ s: InstallSheetState) -> some View {
        Card {
            diskRow(s.isInterim ? "Download (published weights, used as they are)" : "Download (official weights, deleted after conversion)", s.downloadRowText)
            let tilde = s.sizesMeasured ? "" : "~"
            diskRow(s.isInterim ? "Weights, kept" : "Converted model, kept", tilde + Fmt.gb(s.keptBytes(bits: s.bits)))
            Rectangle().fill(Theme.line).frame(height: 1)
            diskRow("Needed during installation", tilde + Fmt.gb(s.neededBytes(bits: s.bits)))
            diskRow("Used once installed", tilde + Fmt.gb(s.keptBytes(bits: s.bits)))
        }
    }

    private func diskRow(_ k: String, _ v: String) -> some View {
        HStack { Text(k).font(Theme.fontSM()); Spacer(); Text(v).font(Theme.mono) }
    }

    @ViewBuilder private func notice(_ s: InstallSheetState) -> some View {
        if let sentence = s.doesNotFitSentence {
            VStack(alignment: .leading, spacing: 2) {
                (Text("This model does not fit this Mac: ").bold() + Text(sentence + ".")).font(Theme.fontXS())
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(Theme.s3)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.down.opacity(0.22)))
        } else if let e = s.error {
            Text(e).font(Theme.fontXS()).frame(maxWidth: .infinity, alignment: .leading).padding(Theme.s3)
                .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.down.opacity(0.22)))
        } else if s.diskShort {
            let other = s.bits == 8 ? 6 : 8
            let volumeName = volume(s).capitalized
            VStack(alignment: .leading, spacing: 2) {
                (Text("Not enough space on \(volumeName): \(Fmt.gb(s.neededBytes(bits: s.bits))) needed, \(Fmt.gb(s.freeBytes)) free. ").bold()
                 + Text("Free \(Fmt.gb(s.shortBy)), choose another models folder in Settings"
                        + (s.bits == 8 && !s.isInterim ? ", or pick \(other) bits (\(Fmt.gb(s.neededBytes(bits: other))) needed)." : ".")))
                    .font(Theme.fontXS())
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(Theme.s3)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.down.opacity(0.22)))
        } else {
            HStack(alignment: .top, spacing: Theme.s2) {
                Image(systemName: "info.circle").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.muted)
                Text(s.message ?? s.info.interimNote ?? "The official weights are converted on this Mac, once. Nothing is uploaded. Converting takes a few minutes and little memory.")
                    .font(Theme.fontXS()).fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(Theme.s3)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.accentLine.opacity(0.25)))
        }
    }

    // State E: a licence-gated model. Says what to do, takes the token, checks a weight file of the pinned revision.
    @ViewBuilder private func gateNote(_ s: InstallSheetState, _ g: Gate) -> some View {
        let vendor = s.info.licence.name.replacingOccurrences(of: " Community", with: "")
        let ok = s.accessState == .ok
        let tint: Color = ok ? Theme.live : (s.accessState == .checking || s.accessState == .unchecked ? Theme.warn : Theme.down)
        VStack(alignment: .leading, spacing: Theme.s2) {
            HStack(alignment: .top, spacing: Theme.s2) {
                Image(systemName: ok ? "checkmark.seal" : "key").font(.system(size: Theme.iconSm)).foregroundStyle(tint)
                VStack(alignment: .leading, spacing: 4) {
                    switch s.accessState {
                    case .ok:
                        Text("Access confirmed. ").bold() + Text("This token can download the \(s.info.label) weights.")
                    case .checking:
                        Text("Checking access…").bold()
                    case .licenceNotAccepted:
                        Text("Access refused (403) for this token. ").bold()
                            + Text("The token is valid but the licence has not been accepted on the model page yet. Accept it, then check again.")
                    case .tokenInvalid:
                        Text("The token was not accepted (401). ").bold()
                            + Text("Hugging Face does not know it. Paste a valid access token (read) and check again.")
                    case .network(let m):
                        Text("Could not reach Hugging Face. ").bold() + Text("\(m) Check the connection, then check again.")
                    case .unexpected(let status, let host):
                        Text("Unexpected answer (\(status)) from \(host). ").bold() + Text("Try again in a moment.")
                    case .unchecked, .noToken:
                        Text("\(vendor) asks every user to accept its licence before downloading. ").bold()
                            + Text("1. Open the model page and accept the \(s.info.licence.name) Licence with your Hugging Face account. "
                                   + "2. Paste an access token (read) below; it is kept in the macOS Keychain.")
                    }
                    if s.accessState != .ok {
                        Button { app.openLink(g.modelPage) } label: {
                            Text("Open the model page").font(Theme.fontXS()).foregroundStyle(Theme.accent).underline()
                        }.buttonStyle(.qmcPlain).help(g.modelPage)
                    }
                    if s.accessState == .noToken {
                        Text("Paste your Hugging Face access token first: \(s.info.label) is licence-gated.").foregroundStyle(Theme.down)
                    }
                }
                .font(Theme.fontXS()).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
            }
            if !ok {
                HStack(spacing: Theme.s2) {
                    FieldBox(invalid: s.tokenOutlined) {
                        SecureField(app.tokenIsSet ? "hf_… (a token is in the Keychain)" : "hf_…", text: Binding(get: { s.tokenField }, set: { app.installSheet?.tokenField = $0 }))
                            .textFieldStyle(.plain).font(Theme.mono)
                            .onSubmit { app.checkAccess() }
                    }
                    Button { app.checkAccess() } label: { Text(s.accessState == .checking ? "Checking…" : "Check access") }
                        .buttonStyle(QMCButtonStyle(label: "check access"))
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(Theme.s3)
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(tint.opacity(0.16)))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(s.tokenOutlined ? Theme.down : Color.clear, lineWidth: 1))
    }

    // State C: three steps with real numbers.
    private func installingSection(_ s: InstallSheetState, _ p: InstallProgress) -> some View {
        let bits = s.bits
        let phaseIndex: Int = { switch p.phase { case .preparing, .downloading: return 0; case .converting: return 1; case .finishing, .done: return 2 } }()
        let parts = s.missing.map { $0.isShared ? $0.sharedSummary : $0.label }.joined(separator: " · ")
        let downloadRight = p.downloadTotal == 0 && p.phase != .preparing ? "nothing to download"
            : "\(Fmt.gb(min(p.downloadedBytes, p.downloadTotal))) / \(Fmt.gb(p.downloadTotal))"
        let convertSub = s.isInterim ? (p.tensors > 0 ? "file \(p.tensor) / \(p.tensors)" : "")
            : p.tensors > 0 ? "\(p.component.replacingOccurrences(of: "_", with: " ")) · \(p.tensor) / \(p.tensors) tensors" : "starting the engine…"
        let convertRight = p.convertedBytes > 0 ? Fmt.gb(p.convertedBytes) + " written" : ""
        let overall: Double = {
            let dl = p.downloadTotal > 0 ? Double(min(p.downloadedBytes, p.downloadTotal)) / Double(p.downloadTotal) : 1
            let cv = p.tensors > 0 ? Double(p.tensor) / Double(p.tensors) : 0
            switch p.phase {
            case .preparing: return 0
            case .downloading: return dl * 0.6
            case .converting: return 0.6 + cv * 0.38
            case .finishing: return 0.98
            case .done: return 1
            }
        }()
        return section(s.isInterim ? "Installing" : "Installing · \(bits) bits") {
            Card {
                stepRow(state: phaseIndex > 0 ? .done : .run, title: s.isInterim ? "Download the published weights" : "Download official weights", sub: parts, right: downloadRight)
                stepRow(state: phaseIndex > 1 ? .done : (phaseIndex == 1 ? .run : .todo), title: s.isInterim ? "Place the weights (no conversion)" : "Convert to \(bits) bits",
                        sub: phaseIndex >= 1 ? convertSub : (s.isInterim ? "used as published" : "on this Mac, nothing is uploaded"), right: convertRight)
                stepRow(state: phaseIndex == 2 ? .run : .todo, title: s.isInterim ? "Check the files and clean up" : "Check and delete the downloaded originals",
                        sub: "", right: p.freedBytes > 0 ? "\(Fmt.gb(p.freedBytes)) freed" : "")
                ProgressBar(fraction: overall)
                Text("You can close this sheet and keep working: progress stays in the status bar.")
                    .font(Theme.fontXS()).foregroundStyle(Theme.muted)
            }
        }
    }

    private enum StepState { case done, run, todo }

    private func stepRow(state: StepState, title: String, sub: String, right: String) -> some View {
        HStack(alignment: .top, spacing: Theme.s2) {
            Image(systemName: state == .done ? "checkmark.circle.fill" : (state == .run ? "circle.dotted" : "circle"))
                .font(.system(size: Theme.iconSm))
                .foregroundStyle(state == .done ? Theme.accent : (state == .run ? Theme.text : Theme.faint))
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(Theme.fontSM()).foregroundStyle(state == .todo ? Theme.faint : Theme.text)
                if !sub.isEmpty { Text(sub).font(Theme.fontXS()).foregroundStyle(Theme.faint) }
            }
            Spacer(minLength: 0)
            Text(right).font(Theme.mono).foregroundStyle(Theme.muted)
        }
    }

    /// "Licence: Stability AI Community · read", or, with several, "Licences: A · read · B · read" on a row of its own.
    private func licenceRow(_ s: InstallSheetState) -> some View {
        HStack(spacing: 6) {
            Text(s.info.licences.count > 1 ? "Licences:" : "Licence:").font(Theme.fontXS()).foregroundStyle(Theme.faint)
            ForEach(Array(s.info.licences.enumerated()), id: \.offset) { i, l in
                if i > 0 { Text("·").font(Theme.fontXS()).foregroundStyle(Theme.faint) }
                Text(l.name).font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(1)
                Button { app.openLink(l.url) } label: { Text("read").font(Theme.fontXS()).foregroundStyle(Theme.accent) }
                    .buttonStyle(.qmcPlain)
                    .help(l.url)
            }
        }
        .fixedSize()
    }

    private func footer(_ s: InstallSheetState) -> some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            if s.info.licences.count > 1 { licenceRow(s) }
            footerButtons(s)
        }
    }

    private func footerButtons(_ s: InstallSheetState) -> some View {
        HStack(spacing: Theme.s2) {
            if s.info.licences.count == 1 { licenceRow(s) }
            Spacer()
            if s.isInstalling {
                Button { app.cancelInstall() } label: { Text("Cancel installation") }
                    .buttonStyle(QMCButtonStyle(kind: .danger, label: "cancel installation"))
                Button { app.continueInBackground() } label: { Text("Continue in background") }
                    .buttonStyle(QMCButtonStyle(kind: .primary, label: "continue in background"))
            } else {
            Button { app.installSheet = nil } label: { Text("Cancel") }.buttonStyle(QMCButtonStyle(label: "cancel"))
            if s.diskShort {
                Button { app.chooseModelsFolder(); app.openInstall(s.family, s.variant) } label: { Text("Choose another folder…") }
                    .buttonStyle(QMCButtonStyle(kind: .primary, label: "choose folder"))
            } else {
                Button { app.install() } label: { Text(s.isInterim ? "Install" : (s.changing ? "Reinstall · \(s.bits) bits" : "Install · \(s.bits) bits")) }
                    .buttonStyle(QMCButtonStyle(kind: .primary, label: "install"))
            }
            }
        }
    }
}

// MARK: - Settings window

public struct SettingsView: View {
    @Bindable var app: AppModel
    public init(app: AppModel) { self.app = app }

    /// The enhancer row's second line: size on disk, or the installation in progress, or what went wrong.
    private var enhancerSub: String {
        if let e = app.rewriterError { return e }
        if let s = app.rewriterInstallStatus { return s + " · Apache-2.0" }
        if let n = app.installedModels.rewriterBytes { return "\(Fmt.gb(n)) on disk · Apache-2.0 · the Enhance button" }
        return "Not installed · \(Fmt.gb(ModelSources.rewriter.totalBytes)) · Apache-2.0 · the Enhance button"
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            group("Library") {
                row("Library", sub: "\(app.paths.root.path) · \(Fmt.gb(app.libraryBytes))") {
                    Button { app.showLibraryInFinder() } label: { Text("Show in Finder") }.buttonStyle(QMCButtonStyle(label: "show library"))
                }
                row("Models folder", sub: "\(app.settings.modelsURL(in: app.paths).path) · \(Fmt.gb(ModelFiles.directorySize(app.settings.modelsURL(in: app.paths)))) used · \(Fmt.gb(app.freeBytes)) free") {
                    Button { app.chooseModelsFolder() } label: { Text("Choose…") }.buttonStyle(QMCButtonStyle(label: "choose models"))
                }
                row("Import from Quantum Music Composer 0.3…", sub: importSub) {
                    Button { app.chooseImportFolder() } label: { Text("Import…") }.buttonStyle(QMCButtonStyle(label: "import"))
                }
            }
            group("Generation") {
                row("Default format for new tracks", sub: "Each model's settings can still change it per request") {
                    SegmentedPill(options: AudioFormat.allCases, label: { $0.rawValue.uppercased() },
                                  selection: Binding(get: { app.settings.defaultFormat }, set: { app.setDefaultFormat($0) }))
                }
                row("Release memory when idle", sub: "The loaded model is unloaded after this long without a generation") {
                    idleStepper
                }
            }
            group("Prompt enhancer") {
                row("Qwen3-4B Instruct · 4 bits", sub: enhancerSub) {
                    if app.rewriterInstall != nil {
                        Button { app.cancelEnhancerInstall() } label: { Text("Cancel") }.buttonStyle(QMCButtonStyle(label: "cancel enhancer install"))
                    } else if app.rewriterInstalled {
                        Button { app.removeEnhancer() } label: { Text("Remove") }.buttonStyle(QMCButtonStyle(kind: .danger, label: "remove enhancer"))
                    } else {
                        Button { app.installEnhancer() } label: { Text("Install") }.buttonStyle(QMCButtonStyle(label: "install enhancer"))
                    }
                }
            }
            group("Hugging Face") {
                if let draft = app.tokenDraft {
                    HStack(spacing: Theme.s2) {
                        FieldBox {
                            SecureField("Access token (read)", text: Binding(get: { draft }, set: { app.tokenDraft = $0 }))
                                .textFieldStyle(.plain).font(Theme.mono)
                        }
                        Button { app.saveToken(draft) } label: { Text("Save") }.buttonStyle(QMCButtonStyle(kind: .primary, label: "save token"))
                        Button { app.tokenDraft = nil } label: { Text("Cancel") }.buttonStyle(QMCButtonStyle(label: "cancel token"))
                    }
                    .padding(Theme.s3)
                } else {
                    row("Access token", sub: "For licence-gated models (Stable Audio 3) · in the Keychain") {
                        HStack(spacing: Theme.s2) {
                            Tag(text: app.tokenIsSet ? (app.tokenAccess == .ok ? "Set · access ok" : "Set") : "Not set",
                                style: app.tokenIsSet ? .live : .plain)
                            Button { app.tokenDraft = "" } label: { Text("Change…") }.buttonStyle(QMCButtonStyle(label: "change token"))
                        }
                    }
                }
            }
        }
        .padding(Theme.s4)
        .frame(width: 680, alignment: .topLeading)
        .background(Theme.panel)
        .foregroundStyle(Theme.text)
        .preferredColorScheme(.dark)
        .coordinateSpace(name: "qmc-root")
    }

    private var importSub: String {
        if let i = app.settings.lastImport {
            let d = Date(timeIntervalSince1970: i.date).formatted(.dateTime.day().month(.abbreviated).year())
            return "Last import: \(i.takes) tracks from the backup, \(d)"
        }
        return "No import yet"
    }

    private var idleStepper: some View {
        let m = app.settings.idleUnloadSeconds / 60
        return HStack(spacing: 0) {
            Button { app.setIdleMinutes(m - 1) } label: {
                Image(systemName: "minus").font(.system(size: Theme.iconSm)).frame(width: 36, height: Theme.controlH)
            }.buttonStyle(.qmcPlain).disabled(m <= 0)
            Text(m == 0 ? "Never" : "\(m) min").font(Theme.fontSM()).frame(width: 64)
            Button { app.setIdleMinutes(m + 1) } label: {
                Image(systemName: "plus").font(.system(size: Theme.iconSm)).frame(width: 36, height: Theme.controlH)
            }.buttonStyle(.qmcPlain).disabled(m >= 240)
        }
        .frame(height: Theme.controlH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
        .trackControl("stepper", pointer: true)
    }

    private func group<C: View>(_ title: String, @ViewBuilder _ c: () -> C) -> some View {
        VStack(alignment: .leading, spacing: Theme.s1) {
            HeaderLabel(text: title)
            VStack(spacing: 0, content: c)
                .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
        }
    }

    private func row<T: View>(_ title: String, sub: String, @ViewBuilder _ trailing: () -> T) -> some View {
        HStack(spacing: Theme.s3) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(Theme.fontSM(.medium))
                Text(sub).font(Theme.mono).foregroundStyle(Theme.faint).lineLimit(2).truncationMode(.middle)
            }
            Spacer(minLength: Theme.s2)
            trailing()
        }
        .padding(.horizontal, Theme.s3).padding(.vertical, Theme.s2)
        .frame(minHeight: 56)
    }
}
