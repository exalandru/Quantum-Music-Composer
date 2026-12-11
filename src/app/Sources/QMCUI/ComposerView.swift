import QMCCore
import SwiftUI

// MARK: - Composer column

struct ComposerView: View {
    @Bindable var app: AppModel
    @FocusState private var promptFocused: Bool
    @FocusState private var lyricsFocused: Bool

    private var promptInvalid: Bool { app.generateProblem?.field == "prompt" }

    var body: some View {
        VStack(spacing: 0) {
            header
            Rectangle().fill(Theme.line).frame(height: 1)
            GeometryReader { geo in
                ScrollView {
                    content
                        .frame(minHeight: geo.size.height, alignment: .top)
                }
                .scrollIndicators(.automatic)
            }
            Rectangle().fill(Theme.line).frame(height: 1)
            footer
        }
        .background(Theme.panel.opacity(0.0))
        .background(Theme.bg)
    }

    // Model picker + one line

    private var header: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            Button { app.popup = app.popup == .models ? .none : .models } label: {
                HStack(spacing: Theme.s2) {
                    ModelDot(color: Theme.modelColor(app.draft.family))
                    Text(app.modelName).font(Theme.fontSM())
                    Spacer(minLength: 0)
                    StateTag(state: app.modelState(app.draft.family, app.draft.variant))
                    Image(systemName: "chevron.down").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.muted)
                }
            }
            .buttonStyle(QMCButtonStyle(fill: true, leading: true, label: "model picker"))
            Text(ModelNames.oneLine(family: app.draft.family, variant: app.draft.variant))
                .font(Theme.fontXS()).foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 2)
            if let note = Catalogue.info(app.draft.family).usageNote {
                Text(note)
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 2)
                    .accessibilityIdentifier("composer.usageNote")
            }
        }
        .padding(Theme.s3)
        .anchorFrame("modelHeader")
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: Theme.s3) {
            promptSection
            musicSection
            lyricsSection
        }
        .padding(Theme.s3)
    }

    private var promptSection: some View {
        VStack(alignment: .leading, spacing: Theme.s2) {
            HStack {
                Text(app.family.promptLabel).font(Theme.fontSM()).foregroundStyle(Theme.muted)
                Spacer()
                Text(verbatim: "\(app.draft.prompt.count) / \(app.family.maxPrompt)")
                    .font(Theme.mono)
                    .foregroundStyle(app.draft.prompt.count > app.family.maxPrompt ? Theme.down : Theme.faint)
            }
            TextField(app.family.promptPlaceholder, text: $app.draft.prompt, axis: .vertical)
                .textFieldStyle(.plain)
                .font(Theme.fontSM())
                .lineLimit(4...8)
                .focused($promptFocused)
                .padding(Theme.s2)
                .frame(maxWidth: .infinity, minHeight: 104, alignment: .topLeading)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius)
                    .stroke(promptInvalid ? Theme.down : (promptFocused ? Theme.accentLine : Theme.line), lineWidth: promptInvalid ? 1.5 : 1))
                .accessibilityIdentifier("composer.prompt")
            if let p = app.generateProblem, p.field == "prompt" {
                Text(p.message.hasSuffix(".") ? p.message : p.message + ".")
                    .font(Theme.fontXS()).foregroundStyle(Theme.down)
            }
            HStack(spacing: Theme.s2) {
                if app.enhanceBusy {
                    ProgressView().controlSize(.small)
                        .accessibilityIdentifier("composer.enhance.busy")
                    Button { app.cancelEnhance() } label: { Text("Cancel") }
                        .buttonStyle(QMCButtonStyle(label: "cancel enhance"))
                } else {
                    Button { app.enhance() } label: {
                        HStack(spacing: Theme.s1) { Image(systemName: "sparkles").font(.system(size: Theme.iconSm)); Text("Enhance") }
                    }
                    .buttonStyle(QMCButtonStyle(label: "enhance"))
                    .help("Rewrite the description the way \(ModelNames.name(family: app.draft.family, variant: app.draft.variant)) likes it")
                    .accessibilityIdentifier("composer.enhance")
                    if app.draft.undoPrompt != nil {
                        Button { app.undoEnhance() } label: {
                            HStack(spacing: Theme.s1) { Image(systemName: "arrow.uturn.backward").font(.system(size: Theme.iconSm)); Text("Undo") }
                        }
                        .buttonStyle(QMCButtonStyle(label: "undo"))
                        .accessibilityIdentifier("composer.enhance.undo")
                    }
                }
                if let n = app.enhanceNote {
                    Text(n).font(Theme.fontXS()).foregroundStyle(app.enhanceNoteIsError ? Theme.down : Theme.faint)
                        .accessibilityIdentifier("composer.enhance.note")
                }
            }
        }
    }

    private var musicSection: some View {
        let f = app.family
        let greyed = ComposeField.allCases.filter { [.bpm, .key, .duration, .language].contains($0) && !f.fields.contains($0) }
        return VStack(alignment: .leading, spacing: Theme.s2) {
            HeaderLabel(text: "Music")
            Grid(alignment: .leading, horizontalSpacing: Theme.s2, verticalSpacing: Theme.s2) {
                GridRow {
                    labelled("Tempo", .bpm) {
                        FieldBox(trailing: "BPM", disabled: !app.fieldEnabled(.bpm)) {
                            TextField("Auto", text: $app.draft.bpmText).textFieldStyle(.plain).font(Theme.monoSM)
                                .disabled(!app.fieldEnabled(.bpm))
                        }
                    }
                    labelled("Key", .key) {
                        Button { app.popup = app.popup == .key ? .none : .key } label: {
                            HStack {
                                Text(app.draft.key.isEmpty ? "Auto" : app.draft.key)
                                Spacer(minLength: 0)
                                Image(systemName: "chevron.down").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.muted)
                            }
                        }
                        .buttonStyle(QMCButtonStyle(fill: true, leading: true, label: "key"))
                        .disabled(!app.fieldEnabled(.key))
                        .anchorFrame("key")
                    }
                }
                GridRow {
                    labelled("Length", .duration) {
                        FieldBox(trailing: "max \(Catalogue.clock(app.variant.maxDuration))", disabled: !app.fieldEnabled(.duration)) {
                            TextField("Auto", text: $app.draft.lengthText).textFieldStyle(.plain).font(Theme.monoSM)
                                .disabled(!app.fieldEnabled(.duration))
                        }
                    }
                    labelled("Vocal language", .language) {
                        Menu {
                            ForEach(ModelNames.languages, id: \.code) { l in
                                Button(l.label) { app.draft.language = l.code }
                            }
                        } label: {
                            HStack {
                                Text(ModelNames.languageLabel(app.draft.language))
                                Spacer(minLength: 0)
                                Image(systemName: "chevron.down").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.muted)
                            }
                        }
                        .menuStyle(.button)
                        .menuIndicator(.hidden)
                        .buttonStyle(QMCButtonStyle(fill: true, leading: true, label: "language"))
                        .disabled(!app.fieldEnabled(.language))
                    }
                }
            }
            if !greyed.isEmpty {
                Text("Greyed: \(app.modelName) has no control for it; the value is kept for other models.")
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func labelled<C: View>(_ title: String, _ field: ComposeField, @ViewBuilder _ c: () -> C) -> some View {
        let on = app.fieldEnabled(field)
        return VStack(alignment: .leading, spacing: 4) {
            Text(title).font(Theme.fontXS()).foregroundStyle(Theme.muted)
            c()
        }
        .opacity(on ? 1 : 0.4)
        .help(on ? "" : "\(app.modelName) has no control for it; the value is kept for other models.")
    }

    private var lyricsSection: some View {
        let hasSwitch = app.fieldEnabled(.instrumental)
        return VStack(alignment: .leading, spacing: Theme.s2) {
            HStack {
                Text("Lyrics").font(Theme.fontSM()).foregroundStyle(Theme.muted)
                Spacer()
                Text("Instrumental").font(Theme.fontSM()).foregroundStyle(Theme.muted)
                QMCSwitch(isOn: $app.draft.instrumental, disabled: !hasSwitch)
                    .help(hasSwitch ? "" : "\(app.modelName) has no control for it; the value is kept for other models.")
            }
            TextField("[Verse 1]\nWrite the words here…", text: $app.draft.lyrics, axis: .vertical)
                .textFieldStyle(.plain)
                .font(Theme.monoSM)
                .lineLimit(5...400)
                .focused($lyricsFocused)
                .padding(Theme.s2)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .frame(minHeight: 120)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(lyricsFocused ? Theme.accentLine : Theme.line, lineWidth: 1))
                .opacity(app.lyricsGreyed ? 0.45 : 1)
                .disabled(app.lyricsGreyed)
                .accessibilityIdentifier("composer.lyrics")
            if app.family.instrumentalOnly {
                Text("\(app.modelName) makes instrumentals only: these lyrics are kept but not used.")
                    .font(Theme.fontXS()).foregroundStyle(Theme.warn)
                    .fixedSize(horizontal: false, vertical: true)
            } else if app.draft.lyrics.isEmpty && app.draft.family == .acestep && !app.draft.instrumental {
                Text("Empty: no lyrics are sent; the planner sets tempo, key and length.").font(Theme.fontXS()).foregroundStyle(Theme.faint)
            }
        }
        .frame(maxHeight: .infinity, alignment: .top)
    }

    // Footer

    private var footer: some View {
        VStack(spacing: Theme.s2) {
            if let p = app.generateProblem, p.field != "prompt" {
                Text(p.message).font(Theme.fontXS()).foregroundStyle(Theme.down)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Button { app.popup = app.popup == .settings ? .none : .settings } label: {
                HStack(spacing: Theme.s2) {
                    Image(systemName: "slider.horizontal.3").font(.system(size: Theme.iconSm))
                    Text(app.settingsSummary).lineLimit(1).truncationMode(.tail)
                    Spacer(minLength: 0)
                }
            }
            .buttonStyle(QMCButtonStyle(fill: true, leading: true, label: "generation settings"))
            .anchorFrame("settings")
            .help("Generation settings of \(app.modelName)")

            HStack(spacing: Theme.s2) {
                HStack(spacing: 0) {
                    Button { app.draft.takes = max(Catalogue.takesRange.lowerBound, app.draft.takes - 1) } label: {
                        Image(systemName: "minus").font(.system(size: Theme.iconSm)).frame(width: 36, height: Theme.controlH)
                    }
                    .buttonStyle(.qmcPlain)
                    .disabled(app.draft.takes <= Catalogue.takesRange.lowerBound)
                    Text("\(app.draft.takes) take\(app.draft.takes == 1 ? "" : "s")").font(Theme.fontSM())
                        .frame(maxWidth: .infinity)
                    Button { app.draft.takes = min(Catalogue.takesRange.upperBound, app.draft.takes + 1) } label: {
                        Image(systemName: "plus").font(.system(size: Theme.iconSm)).frame(width: 36, height: Theme.controlH)
                    }
                    .buttonStyle(.qmcPlain)
                    .disabled(app.draft.takes >= Catalogue.takesRange.upperBound)
                }
                .frame(width: 127, height: Theme.controlH)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                .trackControl("stepper", pointer: true)

                Button { app.generate() } label: {
                    HStack(spacing: Theme.s2) {
                        Text(app.generateLabel)
                        if app.modelAvailable(app.draft.family, app.draft.variant) { KbdBadge(text: "⌘↩", dark: true) }
                    }
                }
                .buttonStyle(QMCButtonStyle(kind: .primary, fill: true, label: "generate"))
                .accessibilityIdentifier("composer.generate")
            }
        }
        .padding(Theme.s3)
        .background(Theme.bg)
    }
}

struct StateTag: View {
    let state: ModelState
    var body: some View {
        switch state {
        case .loaded: Tag(text: "Loaded", style: .live)
        case .onDisk: Tag(text: "On disk", style: .acc)
        case .notDownloaded: Tag(text: "Not downloaded")
        }
    }
}

// MARK: - Popovers

struct PopoverSurface<Content: View>: View {
    var width: CGFloat
    @ViewBuilder let content: () -> Content
    var body: some View {
        content()
            .frame(width: width)
            .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.raised))
            .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.line, lineWidth: 1))
            .clipShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
            .shadow(color: .black.opacity(0.55), radius: 18, y: 8)
    }
}

struct PopoverHost: View {
    @Bindable var app: AppModel

    var body: some View {
        let a = AnchorStore.shared.frames
        ZStack(alignment: .topLeading) {
            switch app.popup {
            case .models:
                let h = a["modelHeader"] ?? .zero
                ModelPickerPopover(app: app)
                    .offset(x: h.minX + Theme.s3, y: h.maxY - 4)
            case .key:
                let k = a["key"] ?? .zero
                KeyPopover(app: app)
                    .offset(x: k.minX, y: k.maxY + 8)
            case .settings:
                let s = a["settings"] ?? .zero
                GenSettingsPopover(app: app)
                    .frame(height: max(0, s.minY - 8), alignment: .bottom)
                    .offset(x: s.minX, y: 0)
            case .queue:
                let q = a["queue"] ?? .zero
                QueuePopover(app: app)
                    .offset(x: max(8, q.minX - 42), y: q.maxY + 8)
            case .none: EmptyView()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

struct ModelPickerPopover: View {
    @Bindable var app: AppModel

    var body: some View {
        PopoverSurface(width: 438) {
            VStack(alignment: .leading, spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: Theme.s2) {
                        ForEach(Catalogue.families) { f in
                            Text(f.label.uppercased())
                                .font(.system(size: 12, weight: .semibold)).tracking(0.96).foregroundStyle(Theme.faint)
                                .padding(.horizontal, Theme.s2).padding(.top, Theme.s2)
                            ForEach(f.variants) { v in ModelRow(app: app, family: f.family, variant: v) }
                        }
                    }
                    .padding(Theme.s2)
                }
                .frame(maxHeight: 600)
                Text("Models are installed from Models in the toolbar. The row menu opens it on this one.")
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, Theme.s3).padding(.vertical, Theme.s2)
            }
        }
    }
}

private struct ModelRow: View {
    @Bindable var app: AppModel
    let family: Family
    let variant: Variant
    @State private var hover = false

    private var selected: Bool { app.draft.family == family && app.draft.variant == variant.id }
    private var state: ModelState { app.modelState(family, variant.id) }

    var body: some View {
        ZStack(alignment: .topTrailing) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: Theme.s2) {
                    ModelDot(color: Theme.modelColor(family))
                    Text(ModelNames.name(family: family, variant: variant.id)).font(Theme.fontSM())
                    Spacer(minLength: 0)
                    if hover {
                        Color.clear.frame(width: Theme.controlSm, height: Theme.controlSm)
                    } else {
                        switch state {
                        case .notDownloaded(let b):
                            Text("Not downloaded · \(ModelNames.approxGB(b))").font(Theme.fontXS()).foregroundStyle(Theme.faint)
                        default: StateTag(state: state)
                        }
                    }
                }
                Text(ModelNames.oneLine(family: family, variant: variant.id))
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.leading, 18)
            }
            .padding(.horizontal, Theme.s2).padding(.vertical, Theme.s2)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(selected ? Theme.hoverOnRaised : (hover ? Theme.fieldset : .clear)))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .pointerCursor()
            .onTapGesture { app.selectModel(family, variant.id) }

            if hover {
                Menu {
                    Button("Manage in Models…") { app.openModels(forMusic: family, variant.id) }
                } label: {
                    Image(systemName: "ellipsis").font(.system(size: Theme.iconSm)).frame(width: Theme.controlSm, height: Theme.controlSm)
                }
                .menuStyle(.button).menuIndicator(.hidden)
                .buttonStyle(QMCButtonStyle(size: .s, iconOnly: true, label: "row menu"))
                .padding(.top, 6).padding(.trailing, 6)
            }
        }
        .onHover { hover = $0 }
    }
}

struct KeyPopover: View {
    @Bindable var app: AppModel

    private var parts: (root: String, mode: String) {
        let p = app.draft.key.split(separator: " ").map(String.init)
        return (p.first ?? "", p.count > 1 ? p[1] : "minor")
    }

    var body: some View {
        PopoverSurface(width: 335) {
            VStack(alignment: .leading, spacing: Theme.s2) {
                HStack {
                    HeaderLabel(text: "Key")
                    Spacer()
                    SegmentedPill(options: ["minor", "major"], label: { $0.capitalized },
                                  selection: Binding(get: { parts.mode }, set: { m in
                        if !parts.root.isEmpty { app.draft.key = "\(parts.root) \(m)" } else { modeOnly = m }
                    }), compact: true)
                }
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: 6), spacing: 6) {
                    ForEach(Catalogue.roots, id: \.self) { r in
                        Button { app.draft.key = "\(r) \(parts.root.isEmpty ? modeOnly : parts.mode)"; app.popup = .none } label: { Text(r) }
                            .buttonStyle(QMCButtonStyle(kind: parts.root == r ? .on : .normal, fill: true, label: "key root"))
                    }
                }
                Button { app.draft.key = ""; app.popup = .none } label: { Text("Auto: the model chooses") }
                    .buttonStyle(QMCButtonStyle(fill: true, label: "key auto"))
            }
            .padding(Theme.s3)
        }
    }
    @State private var modeOnly = "minor"
}

struct GenSettingsPopover: View {
    @Bindable var app: AppModel

    var body: some View {
        PopoverSurface(width: 420) {
            VStack(alignment: .leading, spacing: Theme.s2) {
                HeaderLabel(text: "\(app.modelName) · generation settings")
                ForEach(app.variant.controls, id: \.key) { c in controlRow(c) }
                HStack(spacing: Theme.s2) {
                    Text("Seed").font(Theme.fontSM()).foregroundStyle(Theme.text)
                    Spacer()
                    Text("Random").font(Theme.fontSM()).foregroundStyle(Theme.muted)
                    QMCSwitch(isOn: $app.draft.randomSeed)
                    FieldBox(disabled: app.draft.randomSeed) {
                        TextField("drawn at generate", text: $app.draft.seedText).textFieldStyle(.plain).font(Theme.mono)
                            .disabled(app.draft.randomSeed)
                    }
                    .frame(width: 150)
                }
                .frame(minHeight: Theme.controlH)
                HStack {
                    Text("Format").font(Theme.fontSM())
                    Spacer()
                    SegmentedPill(options: AudioFormat.allCases, label: { $0.rawValue.uppercased() }, selection: $app.draft.format)
                }
                Text("Defaults come from the model. Every value is saved with the track and restored by Reuse settings.")
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(Theme.s3)
        }
    }

    @ViewBuilder
    private func controlRow(_ c: ParamControl) -> some View {
        let current = (app.draft.currentParams[c.key] ?? app.variant.defaults[c.key])
        if c.kind == .bool {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(c.label).font(Theme.fontSM())
                    Spacer()
                    QMCSwitch(isOn: Binding(get: { current?.boolValue ?? false },
                                            set: { app.draft.currentParams[c.key] = .bool($0) }))
                }
                .frame(minHeight: Theme.controlH)
                if !c.help.isEmpty { Text(c.help).font(Theme.fontXS()).foregroundStyle(Theme.faint).fixedSize(horizontal: false, vertical: true) }
            }
        } else if let lo = c.min, let hi = c.max {
            HStack(spacing: Theme.s2) {
                Text(c.label).font(Theme.fontSM()).foregroundStyle(Theme.muted).frame(width: 132, alignment: .leading)
                QMCSlider(value: Binding(get: { current?.doubleValue ?? lo },
                                         set: { v in
                    app.draft.currentParams[c.key] = c.kind == .int ? .int(Int64(v.rounded())) : .double(v)
                }), range: lo...hi, step: c.step, valueText: valueText(c, current), label: c.label)
            }
            .frame(minHeight: Theme.controlH)
            .help(c.help)
        }
    }

    private func valueText(_ c: ParamControl, _ v: JSONValue?) -> String {
        guard let d = v?.doubleValue else { return "–" }
        return c.kind == .int ? String(Int(d)) : (d == d.rounded() ? String(Int(d)) : String(format: "%.2f", d))
    }
}

struct QueuePopover: View {
    @Bindable var app: AppModel

    var body: some View {
        PopoverSurface(width: 418) {
            VStack(alignment: .leading, spacing: Theme.s2) {
                HeaderLabel(text: "Queue · all projects")
                if app.queueRows.isEmpty {
                    Text(app.queuePaused ? "Paused. Nothing is running." : "Nothing is queued.")
                        .font(Theme.fontSM()).foregroundStyle(Theme.muted)
                }
                ForEach(app.queueRows) { row in QueueRowView(app: app, row: row) }
                Text("One generation at a time; the queue keeps running when you switch projects. Pause stops after the current take.")
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(Theme.s3)
        }
    }
}

private struct QueueRowView: View {
    @Bindable var app: AppModel
    let row: QueueRow

    private var detail: String {
        var s = "\(row.model) · take \(row.takeIndex + 1) / \(row.takeCount)"
        if row.running, let p = app.progress, p.take == row.takeIndex || p.take == nil {
            if p.steps > 0 { s += " · step \(p.step) / \(p.steps)" } else { s += " · \(Display.stageLabel(p.stage))" }
            if let left = p.secondsLeft() { s += " · ~\(Int(left.rounded())) s left" }
        } else if !row.running { s += " · waiting" }
        return s
    }

    var body: some View {
        HStack(spacing: Theme.s2) {
            CoverView(seed: row.seed)
            VStack(alignment: .leading, spacing: 2) {
                Text(row.title).font(Theme.fontSM(.semibold)).lineLimit(1)
                HStack(spacing: 5) {
                    ModelDot(color: Theme.modelColor(row.family))
                    Text(detail).font(Theme.fontXS()).foregroundStyle(Theme.muted).lineLimit(1)
                }
            }
            Spacer(minLength: 0)
            if !row.running && !app.isRunning(row.requestID) {
                OverlayIconButton(symbol: "arrow.up", help: "Move up", id: "queue.up") { app.moveUp(row.requestID) }
                OverlayIconButton(symbol: "xmark", help: "Remove from the queue", danger: true, id: "queue.remove") {
                    app.removeFromQueue(row.requestID)
                }
            } else if row.running {
                OverlayIconButton(symbol: "xmark", help: "Cancel", danger: true, id: "queue.cancel") { app.cancelRunning() }
            }
        }
        .padding(Theme.s2)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.fieldset))
    }
}
