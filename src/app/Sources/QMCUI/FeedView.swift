import AppKit
import QMCCore
import SwiftUI

// MARK: - Waveform

/// Bars from peaks. `progress` colours the played part; hover shows a time tip; click seeks.
struct WaveformView: View {
    let peaks: [Double]?
    var progress: Double = 0
    var duration: Double
    var height: CGFloat = 36
    var onSeek: (Double) -> Void
    @State private var hoverX: CGFloat?

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            ZStack(alignment: .topLeading) {
                Canvas { ctx, size in
                    let n = max(1, Int(size.width / 4))
                    let bw = size.width / CGFloat(n)
                    let src = (peaks?.isEmpty == false) ? peaks! : Array(repeating: 0.08, count: 200)
                    for i in 0..<n {
                        let a = i * src.count / n
                        let b = max(a + 1, (i + 1) * src.count / n)
                        let v = src[a..<min(b, src.count)].max() ?? 0
                        let h = max(2, CGFloat(min(1, v)) * size.height)
                        let rect = CGRect(x: CGFloat(i) * bw + 0.5, y: (size.height - h) / 2, width: max(1, bw - 1.5), height: h)
                        let played = (CGFloat(i) + 0.5) / CGFloat(n) <= CGFloat(progress)
                        ctx.fill(Path(roundedRect: rect, cornerRadius: 1), with: .color(played ? Theme.accent : Theme.bar))
                    }
                }
                if let x = hoverX {
                    Rectangle().fill(Theme.text.opacity(0.35)).frame(width: 1, height: geo.size.height).offset(x: x)
                    Text(Fmt.clock(Double(x / max(1, w)) * duration))
                        .font(Theme.kbdMono).foregroundStyle(Theme.text)
                        .padding(.horizontal, 5).padding(.vertical, 2)
                        .background(RoundedRectangle(cornerRadius: 4).fill(Theme.raised))
                        .offset(x: min(max(0, x + 6), max(0, w - 40)), y: -20)
                }
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                switch phase {
                case .active(let p): hoverX = p.x
                case .ended: hoverX = nil
                }
            }
            .pointerCursor()
            .gesture(SpatialTapGesture().onEnded { v in onSeek(Double(v.location.x / max(1, w))) })
        }
        .frame(height: height)
    }
}

// MARK: - Feed

struct FeedView: View {
    @Bindable var app: AppModel

    var body: some View {
        VStack(spacing: 0) {
            filterBar
            Rectangle().fill(Theme.line).frame(height: 1)
            if app.entries.isEmpty {
                emptyState
            } else {
                ScrollView {
                    LazyVStack(spacing: Theme.s3) {
                        ForEach(app.entries) { e in
                            EntryCard(app: app, entry: e)
                                .trackControl("entry", e.id == app.entries.first?.id ? "entry.first" : "entry")
                                .frame(maxWidth: Theme.entryMaxW)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    // As in the mockup: the feed's width is the column's, an entry stops at 1100 pt (`.entry { max-width }`)
                    // and sits at the left edge.
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(Theme.s4)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.bg)
    }

    private var filterBar: some View {
        HStack(spacing: Theme.s2) {
            if app.counts.total > 0 || app.filterIsActive {
                Menu {
                    Button("All models") { app.filter.families = [] }
                    Divider()
                    ForEach(Catalogue.families) { f in
                        Toggle(f.label, isOn: Binding(
                            get: { app.filter.families.contains(f.family) },
                            set: { on in
                                if on { app.filter.families.insert(f.family) } else { app.filter.families.remove(f.family) }
                            }))
                    }
                } label: {
                    HStack(spacing: Theme.s2) {
                        ModelDot(color: app.filter.families.count == 1 ? Theme.modelColor(app.filter.families.first!) : Theme.faint)
                        Text(app.filter.families.isEmpty ? "All models"
                             : app.filter.families.map { Catalogue.info($0).label }.sorted().joined(separator: ", "))
                            .lineLimit(1)
                        Spacer(minLength: 0)
                        Image(systemName: "chevron.down").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.muted)
                    }
                }
                .menuStyle(.button).menuIndicator(.hidden)
                .buttonStyle(QMCButtonStyle(fill: true, leading: true, label: "model filter"))
                .frame(width: 220)

                SegmentedPill(options: [VocalFilter.all, .instrumental, .vocals],
                              label: { $0 == .all ? "All" : ($0 == .instrumental ? "Instrumental" : "With vocals") },
                              selection: $app.filter.vocal)

                Button { app.filter.favouritesOnly.toggle() } label: {
                    HStack(spacing: Theme.s1) {
                        Image(systemName: app.filter.favouritesOnly ? "star.fill" : "star").font(.system(size: Theme.iconSm))
                        Text("Favorites")
                    }
                }
                .buttonStyle(QMCButtonStyle(kind: app.filter.favouritesOnly ? .on : .normal, label: "favorites"))

                if app.filterIsActive {
                    Button { app.filter = FeedFilter() } label: { Text("Clear filters") }
                        .buttonStyle(QMCButtonStyle(label: "clear filters"))
                }
                Spacer(minLength: 0)
                Text(app.filterIsActive ? "\(app.counts.shown) of \(app.counts.total) tracks" : "\(app.counts.total) tracks")
                    .font(Theme.fontXS()).foregroundStyle(Theme.faint)
            } else {
                Spacer(minLength: 0)
            }
        }
        .padding(.horizontal, Theme.s4)
        .frame(height: 56)
    }

    private var emptyState: some View {
        VStack(spacing: Theme.s2) {
            Image(systemName: "music.note").font(.system(size: 28)).foregroundStyle(Theme.muted)
                .frame(width: 64, height: 64)
                .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.raised))
            if app.filterIsActive && app.counts.total > 0 {
                Text("No track matches these filters").font(Theme.fontMD(.semibold))
                Button { app.filter = FeedFilter() } label: { Text("Clear filters") }
                    .buttonStyle(QMCButtonStyle(label: "clear filters"))
            } else {
                Text("\(app.selectedProject?.project.title ?? "This project") is empty").font(Theme.fontMD(.semibold))
                Text("Describe a song in the composer and press Generate (⌘↩): its takes appear here.")
                    .font(Theme.fontSM()).foregroundStyle(Theme.muted)
                    .multilineTextAlignment(.center).frame(maxWidth: 360)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - Entry

struct EntryCard: View {
    @Bindable var app: AppModel
    let entry: RequestEntry
    private var r: ComposeRequest { entry.request }
    private var color: Color { Theme.modelColor(r.family) }
    private var expanded: Bool { app.expandedPrompts.contains(r.id) }
    private var lyrics: (text: String, written: Bool)? {
        for t in entry.takes { if let l = Display.lyricsOf(request: r, take: t) { return l } }
        return Display.lyricsOf(request: r, take: nil)
    }

    var body: some View {
        ZStack(alignment: .topTrailing) {
            HStack(spacing: 0) {
                Rectangle().fill(color).frame(width: 3)
                VStack(alignment: .leading, spacing: Theme.s2) {
                    Text(r.prompt.isEmpty ? "Lyrics only" : r.prompt)
                        .font(Theme.fontSM())
                        .lineLimit(expanded ? nil : 2)
                        .multilineTextAlignment(.leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                        .pointerCursor()
                        .onTapGesture {
                            if expanded { app.expandedPrompts.remove(r.id) } else { app.expandedPrompts.insert(r.id) }
                        }
                    FlowTags { tags }
                    if let l = lyrics { lyricsBlock(l) }
                    VStack(spacing: Theme.s1) {
                        ForEach(entry.takes) { t in TakeRow(app: app, entry: entry, take: t) }
                    }
                }
                .padding(Theme.s3)
            }
            if app.showsEntryActions(r.id) {
                HStack(spacing: Theme.s1) {
                    Button { app.reusePrompt(entry) } label: { Text("Reuse prompt") }
                        .buttonStyle(QMCButtonStyle(size: .s, label: "reuse prompt"))
                    Button { app.reuseSettings(entry) } label: { Text("Reuse settings") }
                        .buttonStyle(QMCButtonStyle(size: .s, label: "reuse settings"))
                    Button { app.confirmDelete(request: entry) } label: { Text("Delete") }
                        .buttonStyle(QMCButtonStyle(kind: .danger, size: .s, label: "delete request"))
                }
                .padding(.top, Theme.s2).padding(.trailing, Theme.s2)
            }
        }
        .background(RoundedRectangle(cornerRadius: Theme.radiusLg).fill(Theme.panel))
        .clipShape(RoundedRectangle(cornerRadius: Theme.radiusLg))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLg).stroke(Theme.lineSoft, lineWidth: 1))
        .onHover { h in
            if h { app.hoveredEntryID = r.id } else if app.hoveredEntryID == r.id { app.hoveredEntryID = nil }
        }
    }

    /// What the planner decided for a request that left tempo / key / length / language on auto (`planned` meta of its takes).
    private var planned: JSONObject { entry.takes.first { !$0.meta.isEmpty }?.meta ?? [:] }

    @ViewBuilder private var tags: some View {
        let meta = planned
        let bpm = r.bpm ?? meta["bpm"]?.intValue
        let key = r.key.isEmpty ? (meta["key"]?.stringValue ?? "") : r.key
        let length = r.duration ?? entry.takes.first { $0.status == .done && $0.duration != nil }?.duration
        let language = r.language.isEmpty ? (meta["language"]?.stringValue ?? "") : r.language
        Tag(text: ModelNames.name(of: r), dotColor: color)
        if let b = bpm { Tag(text: "\(b) bpm", mono: true) }
        if !key.isEmpty { Tag(text: key, mono: true) }
        if let d = length { Tag(text: Fmt.clock(d), mono: true) }
        if !language.isEmpty, !["unknown", "auto"].contains(language.lowercased()) { Tag(text: language, mono: true) }
        if r.instrumental { Tag(text: "instrumental", mono: true) }
        if let s = r.params["steps"]?.intValue { Tag(text: "\(s) steps", mono: true) }
        if entry.takes.count > 1 { Tag(text: "\(entry.takes.count) takes", mono: true) }
    }

    private func lyricsBlock(_ l: (text: String, written: Bool)) -> some View {
        let open = app.expandedLyrics.contains(r.id)
        return VStack(alignment: .leading, spacing: Theme.s1) {
            Button {
                if open { app.expandedLyrics.remove(r.id) } else { app.expandedLyrics.insert(r.id) }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: open ? "chevron.down" : "chevron.right").font(.system(size: 9, weight: .semibold))
                    Text(l.written ? "LYRICS · WRITTEN BY THE MODEL" : "LYRICS")
                        .font(.system(size: 11, weight: .semibold)).tracking(0.9)
                }
                .foregroundStyle(Theme.faint)
                .frame(height: 20)
            }
            .buttonStyle(.qmcPlain)
            if open {
                Text(l.text).font(Theme.mono).foregroundStyle(Theme.muted)
                    .textSelection(.enabled)
                    .padding(Theme.s2).frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            }
        }
    }
}

// MARK: - Take row

struct TakeRow: View {
    @Bindable var app: AppModel
    let entry: RequestEntry
    let take: Take
    @State private var coverHover = false

    private var isCurrent: Bool { app.player.take?.id == take.id }
    private var hover: Bool { app.showsTakeActions(take.id) }

    var body: some View {
        Group {
            switch take.status {
            case .done: doneRow
            case .running: runningRow
            case .queued: waitingRow
            case .failed: failedRow
            case .cancelled: failedRow
            }
        }
        .onHover { h in
            if h { app.hoveredTakeID = take.id } else if app.hoveredTakeID == take.id { app.hoveredTakeID = nil }
        }
    }

    private var rowBox: some ShapeStyle { hover ? Theme.takeHover : Theme.sunken }

    private var doneRow: some View {
        HStack(spacing: Theme.s2) {
            Button { app.playTake(take) } label: {
                ZStack {
                    CoverView(seed: take.seed)
                    if coverHover || (isCurrent && app.player.isPlaying) {
                        RoundedRectangle(cornerRadius: Theme.radius).fill(Color.black.opacity(0.45)).frame(width: 40, height: 40)
                        Image(systemName: isCurrent && app.player.isPlaying ? "pause.fill" : "play.fill")
                            .font(.system(size: Theme.iconSm)).foregroundStyle(.white)
                    }
                }
            }
            .buttonStyle(.qmcPlain)
            .onHover { coverHover = $0 }
            .trackControl("cover", "play", pointer: true)
            .help(isCurrent && app.player.isPlaying ? "Pause" : "Play")

            let _ = app.peaksVersion
            WaveformView(peaks: app.peaks(for: take), progress: isCurrent && app.player.duration > 0 ? app.player.position / app.player.duration : 0,
                         duration: take.duration ?? 0) { f in
                if !isCurrent { app.playTake(take) }
                app.player.seek(fraction: f)
            }

            if let note = Display.earlyEnd(family: entry.request.family, requested: entry.request.duration, actual: take.duration) {
                Text(note).font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(1).fixedSize()
                    .help("The model ended this song itself; the length asked for is an upper bound.")
            }
            Text(Fmt.clock(take.duration ?? 0)).font(Theme.mono).foregroundStyle(Theme.muted)

            if hover {
                OverlayIconButton(symbol: "folder", help: "Show in Finder", id: "take.finder.\(take.id)") { app.showInFinder(take) }
                OverlayIconButton(symbol: "trash", help: "Delete take", danger: true, id: "take.delete.\(take.id)") { app.confirmDelete(take: take) }
            }

            Button { app.reuseSeed(take) } label: { Tag(text: String(take.seed), mono: true) }
                .buttonStyle(.qmcPlain)
                .help("Reuse this seed")
            Button { app.toggleFavourite(take) } label: {
                Image(systemName: take.favourite ? "star.fill" : "star").font(.system(size: Theme.iconSm))
                    .foregroundStyle(take.favourite ? Theme.warn : Theme.muted)
                    .frame(width: Theme.controlSm, height: Theme.controlSm)
            }
            .buttonStyle(.qmcPlain)
            .help(take.favourite ? "Remove from favorites" : "Add to favorites")
        }
        .padding(.horizontal, 6)
        .frame(height: Theme.takeRowH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(rowBox))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(isCurrent ? Theme.accentLine : .clear, lineWidth: 1))
        .onDrag { app.dragProvider(for: take) }
    }

    private var runningRow: some View {
        let p = app.progress
        let live = p?.take == take.index || p?.take == nil
        return HStack(spacing: Theme.s2) {
            ZStack {
                RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.cover(seed: take.seed)).frame(width: 40, height: 40)
                QMCSpinner(size: 18)
            }
            HStack(spacing: Theme.s1) {
                Text(Display.stageLabel(p?.stage)).font(Theme.fontXS(.semibold))
                if let p, p.steps > 0 { Text("step \(p.step) / \(p.steps)").font(Theme.fontXS()).foregroundStyle(Theme.muted) }
            }
            .padding(.horizontal, 9).frame(height: Theme.tagH)
            .background(Capsule().fill(Theme.raised)).fixedSize()
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(Theme.line).frame(height: 4)
                    Capsule().fill(Theme.accent).frame(width: g.size.width * CGFloat(live ? fraction(p) : 0), height: 4)
                }
                .frame(maxHeight: .infinity)
            }
            if let left = p?.secondsLeft() { Tag(text: "~\(Int(left.rounded())) s left", mono: true) }
            Tag(text: String(take.seed), mono: true)
            OverlayIconButton(symbol: "xmark", help: "Cancel this request", id: "take.cancel") { app.cancelRunning() }
        }
        .padding(.horizontal, 6)
        .frame(height: Theme.takeRowH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
    }

    private func fraction(_ p: TakeProgress?) -> Double {
        guard let p, p.steps > 0 else { return 0 }
        return min(1, Double(p.step) / Double(p.steps))
    }

    private var waitingRow: some View {
        Text("Waiting · take \(take.index + 1) of \(entry.takes.count)")
            .font(Theme.fontSM()).foregroundStyle(Theme.faint)
            .frame(maxWidth: .infinity).frame(height: Theme.takeRowH)
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, style: StrokeStyle(lineWidth: 1, dash: [4, 4])))
    }

    private var failedRow: some View {
        HStack(spacing: Theme.s2) {
            CoverView(seed: take.seed).opacity(0.5)
            Text(take.status == .cancelled ? "Cancelled" : (take.error ?? "Failed"))
                .font(Theme.fontXS()).foregroundStyle(take.status == .cancelled ? Theme.faint : Theme.down)
                .lineLimit(2).frame(maxWidth: .infinity, alignment: .leading)
            Tag(text: String(take.seed), mono: true)
            if hover {
                OverlayIconButton(symbol: "trash", help: "Delete take", danger: true, id: "take.delete.\(take.id)") { app.confirmDelete(take: take) }
            }
        }
        .padding(.horizontal, 6)
        .frame(height: Theme.takeRowH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(rowBox))
    }
}

// MARK: - Player

struct PlayerBarView: View {
    @Bindable var app: AppModel
    private var p: PlayerModel { app.player }

    var body: some View {
        HStack(spacing: Theme.s2) {
            if let t = p.take {
                CoverView(seed: t.seed)
                VStack(alignment: .leading, spacing: 2) {
                    Text(Display.titleOf(prompt: p.request?.prompt ?? "")).font(Theme.fontSM(.semibold)).lineLimit(1)
                    HStack(spacing: 5) {
                        if let r = p.request {
                            ModelDot(color: Theme.modelColor(r.family))
                            Text(subtitle(r)).font(Theme.fontXS()).foregroundStyle(Theme.muted).lineLimit(1)
                        }
                    }
                }
                .frame(minWidth: 160, idealWidth: Theme.playerTitleW, maxWidth: Theme.playerTitleW, alignment: .leading)
            }
            HStack(spacing: 6) {
                OverlayIconButton(symbol: "backward.fill", help: "Previous take", size: .s, ghost: true, id: "player.prev") { p.previous() }
                Button { p.toggle() } label: {
                    Image(systemName: p.isPlaying ? "pause.fill" : "play.fill").font(.system(size: Theme.iconSm))
                        .foregroundStyle(Color(hex: 0x0d1117))
                        .frame(width: Theme.controlH, height: Theme.controlH)
                        .background(Circle().fill(Theme.text))
                }
                .buttonStyle(.qmcPlain)
                .trackControl("icon", "play", pointer: true)
                .help(p.isPlaying ? "Pause (Space)" : "Play (Space)")
                OverlayIconButton(symbol: "forward.fill", help: "Next take", size: .s, ghost: true, id: "player.next") { p.next() }
            }
            Text(Fmt.clock(p.position)).font(Theme.mono).foregroundStyle(Theme.muted).frame(width: 40, alignment: .trailing)
            if p.failed {
                Text("This track's audio could not be played").font(Theme.fontXS()).foregroundStyle(Theme.down).frame(maxWidth: .infinity)
            } else if let t = p.take {
                WaveformView(peaks: app.peaks(for: t), progress: p.duration > 0 ? p.position / p.duration : 0, duration: p.duration) { f in
                    p.seek(fraction: f)
                }
            }
            Text(Fmt.clock(p.duration)).font(Theme.mono).foregroundStyle(Theme.muted).frame(width: 40, alignment: .leading)
            OverlayIconButton(symbol: "repeat", help: "Loop", size: .l, active: p.loop, ghost: true, id: "player.loop") {
                p.loop.toggle(); app.persistPrefs()
            }
            Image(systemName: "speaker.wave.2").font(.system(size: Theme.icon)).foregroundStyle(Theme.muted)
            QMCSlider(value: Binding(get: { p.volume }, set: { p.volume = $0 }), range: 0...1, step: nil, valueText: nil, label: "volume")
                .frame(width: 84)
            OverlayIconButton(symbol: "folder", help: "Show in Finder", size: .l, ghost: true, id: "player.finder") {
                if let t = p.take { app.showInFinder(t) }
            }
            OverlayIconButton(symbol: "xmark", help: "Close the player", size: .l, ghost: true, id: "player.close") { app.closePlayer() }
        }
        .padding(.horizontal, Theme.s3)
        .frame(height: Theme.playerH)
        .background(Theme.panel)
    }

    private func subtitle(_ r: ComposeRequest) -> String {
        var parts = [ModelNames.name(of: r)]
        if let b = r.bpm { parts.append("\(b) bpm") }
        if !r.key.isEmpty { parts.append(r.key) }
        if !p.projectTitle.isEmpty { parts.append(p.projectTitle) }
        return parts.joined(separator: " · ")
    }
}
