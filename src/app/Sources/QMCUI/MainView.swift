import AppKit
import QMCCore
import QuantumUpdates
import SwiftUI

/// Frames of popover anchors, in window coordinates (read when a popover opens).
@MainActor
final class AnchorStore {
    static let shared = AnchorStore()
    var frames: [String: CGRect] = [:]
}

extension View {
    func anchorFrame(_ name: String) -> some View {
        background(GeometryReader { geo in
            Color.clear
                .onAppear { AnchorStore.shared.frames[name] = geo.frame(in: .named("qmc-root")) }
                .onChange(of: geo.frame(in: .named("qmc-root"))) { _, f in AnchorStore.shared.frames[name] = f }
        })
    }
}

public struct WindowConfigurator: NSViewRepresentable {
    public init() {}
    public func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            guard let w = view.window else { return }
            Self.configure(w)
        }
        return view
    }

    @MainActor public static func configure(_ w: NSWindow) {
        w.titlebarAppearsTransparent = true
        w.titleVisibility = .hidden
        w.isMovableByWindowBackground = false
        w.backgroundColor = NSColor(Theme.bg)
        w.appearance = NSAppearance(named: .darkAqua)
        w.title = "Quantum Music Composer"
        centreLights(w)
        NotificationCenter.default.addObserver(forName: NSWindow.didResizeNotification, object: w, queue: .main) { _ in
            Task { @MainActor in centreLights(w) }
        }
        NotificationCenter.default.addObserver(forName: NSWindow.didExitFullScreenNotification, object: w, queue: .main) { _ in
            Task { @MainActor in centreLights(w) }
        }
    }

    /// Re-centres the traffic lights vertically inside the 52 pt title-bar row.
    @MainActor public static func centreLights(_ w: NSWindow) {
        guard let close = w.standardWindowButton(.closeButton), let bar = close.superview else { return }
        let targetY = bar.bounds.height - (Theme.toolbarH / 2.0)
        for kind in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            guard let b = w.standardWindowButton(kind) else { continue }
            b.setFrameOrigin(NSPoint(x: b.frame.origin.x, y: targetY - b.frame.height / 2.0))
        }
    }

    public func updateNSView(_ nsView: NSView, context: Context) {}
}

/// Title-bar backdrop: a drag moves the window, a double-click applies the system action.
struct TitleBarDrag: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { DragView() }
    func updateNSView(_ nsView: NSView, context: Context) {}

    final class DragView: NSView {
        override var mouseDownCanMoveWindow: Bool { true }
        override func mouseDown(with event: NSEvent) {
            guard let w = window else { return super.mouseDown(with: event) }
            guard event.clickCount == 2 else { w.performDrag(with: event); return }
            switch UserDefaults.standard.string(forKey: "AppleActionOnDoubleClick") {
            case "None": break
            case "Minimize": w.miniaturize(nil)
            default: w.zoom(nil)
            }
        }
    }
}

/// 9 pt grab zone on the rail divider: drag resizes, double-click resets; the width is remembered.
struct RailResizeHandle: View {
    @Bindable var app: AppModel
    @State private var start: CGFloat?
    @State private var hover = false

    var body: some View {
        Rectangle()
            .fill(hover || start != nil ? Theme.accentLine : .clear)
            .frame(width: 2)
            .frame(width: 9)
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .padding(.top, Theme.toolbarH)
            .onHover { hover = $0 }
            .horizontalResizeCursor()
            .onTapGesture(count: 2) { app.resetRail() }
            .gesture(
                DragGesture(minimumDistance: 1, coordinateSpace: .global)
                    .onChanged { v in
                        let s = start ?? app.railWidth
                        if start == nil { start = s }
                        app.resizeRail(to: s + v.translation.width)
                    }
                    .onEnded { _ in start = nil; app.commitRail() }
            )
    }
}

public struct MainView: View {
    @Bindable var app: AppModel
    @Environment(\.openSettings) private var openSettings

    public init(app: AppModel) { self.app = app }

    public var body: some View {
        ZStack(alignment: .topLeading) {
            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    RailView(app: app)
                        .frame(width: app.railCollapsed ? Theme.railWCollapsed : app.railWidth)
                    Rectangle().fill(Theme.line).frame(width: 1)
                        .overlay { if !app.railCollapsed { RailResizeHandle(app: app) } }
                        .zIndex(10)
                    VStack(spacing: 0) {
                        ToolbarView(app: app, openSettings: { openSettings() })
                        Rectangle().fill(Theme.line).frame(height: 1)
                        HStack(spacing: 0) {
                            ComposerView(app: app)
                                .frame(width: Theme.composerW)
                            Rectangle().fill(Theme.line).frame(width: 1)
                            FeedView(app: app)
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        if app.player.isLoaded {
                            Rectangle().fill(Theme.line).frame(height: 1)
                            PlayerBarView(app: app)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                Rectangle().fill(Theme.line).frame(height: 1)
                StatusBarView(app: app)
            }
            .onAppear { app.updates.start() }
            .blur(radius: ModelsOverlay.blur(open: app.showModels))

            if app.popup != .none {
                Color.black.opacity(0.001)
                    .contentShape(Rectangle())
                    .onTapGesture { app.popup = .none }  // backdrop: not a control
                    .zIndex(15)
                PopoverHost(app: app).zIndex(20)
            }

            if let toast = app.toast {
                VStack {
                    Text(toast)
                        .font(Theme.fontSM())
                        .foregroundStyle(Theme.text)
                        .padding(.horizontal, 14)
                        .frame(height: Theme.controlH)
                        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.raised.opacity(0.95))
                            .shadow(color: .black.opacity(0.55), radius: 14, y: 6))
                        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
                        .padding(.top, Theme.toolbarH + Theme.s2)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
                .allowsHitTesting(false)
                .zIndex(30)
            }

            if app.showModels { ModelsOverlay(app: app).zIndex(50) }
        }
        .coordinateSpace(name: "qmc-root")
        .background(Theme.bg)
        .background(WindowConfigurator())
        .foregroundStyle(Theme.text)
        .preferredColorScheme(.dark)
        .ignoresSafeArea(.container, edges: .top)
        .alert("Delete project?", isPresented: Binding(get: { app.pendingDeleteProject != nil },
                                                      set: { if !$0 { app.pendingDeleteProject = nil } }),
               presenting: app.pendingDeleteProject) { s in
            Button("Delete", role: .destructive) { app.performDeleteProject(s) }
            Button("Cancel", role: .cancel) { app.pendingDeleteProject = nil }
        } message: { s in
            Text("Delete “\(s.project.title)” and its \(s.takeCount) tracks? This cannot be undone.")
        }
        .alert("Delete request?", isPresented: Binding(get: { app.pendingDeleteRequest != nil },
                                                      set: { if !$0 { app.pendingDeleteRequest = nil } }),
               presenting: app.pendingDeleteRequest) { e in
            Button("Delete", role: .destructive) { app.performDelete(request: e) }
            Button("Cancel", role: .cancel) { app.pendingDeleteRequest = nil }
        } message: { e in
            Text("Delete this request and its \(e.takes.count) take\(e.takes.count == 1 ? "" : "s")? The audio files are removed.")
        }
        .alert("Delete take?", isPresented: Binding(get: { app.pendingDeleteTake != nil },
                                                   set: { if !$0 { app.pendingDeleteTake = nil } }),
               presenting: app.pendingDeleteTake) { t in
            Button("Delete", role: .destructive) { app.performDelete(take: t) }
            Button("Cancel", role: .cancel) { app.pendingDeleteTake = nil }
        } message: { t in
            Text("Delete this take (seed \(t.seed))? The audio file is removed.")
        }
    }
}

// MARK: - Toolbar

struct ToolbarView: View {
    @Bindable var app: AppModel
    let openSettings: () -> Void

    var body: some View {
        HStack(spacing: Theme.s2) {
            Button { app.toggleRail() } label: {
                Image(systemName: "sidebar.left").font(.system(size: Theme.icon))
            }
            .buttonStyle(QMCButtonStyle(iconOnly: true, label: "sidebar"))
            .help("Show or hide the rail (⌘0)")

            Text(app.selectedProject?.project.title ?? "Quantum Music Composer")
                .font(Theme.fontMD(.semibold))
                .lineLimit(1)
            Tag(text: "\(app.selectedProject?.takeCount ?? 0) tracks", mono: true)

            Spacer(minLength: Theme.s2)

            if app.queueActive { QueuePill(app: app) }
            if app.queueActive {
                Button { app.togglePause() } label: {
                    HStack(spacing: Theme.s1) {
                        Image(systemName: app.queuePaused ? "play.fill" : "pause.fill").font(.system(size: Theme.iconSm))
                        Text(app.queuePaused ? "Resume" : "Pause")
                    }
                }
                .buttonStyle(QMCButtonStyle(label: "pause"))
                .help(app.queuePaused ? "Resume the queue" : "Pause the queue after the current take")
            }
            Button { app.openModels() } label: {
                HStack(spacing: Theme.s1) {
                    Image(systemName: "shippingbox").font(.system(size: Theme.iconSm))
                    Text("Models")
                }
            }
            .buttonStyle(QMCButtonStyle(label: "models"))
            .help("Models: install, switch or remove the models of the shared store")
            .accessibilityIdentifier("toolbar.models")
            Button { openSettings() } label: {
                Image(systemName: "gearshape").font(.system(size: Theme.icon))
            }
            .buttonStyle(QMCButtonStyle(iconOnly: true, label: "settings"))
            .help("Settings (⌘,)")
        }
        .padding(.horizontal, Theme.s3)
        .frame(height: Theme.toolbarH)
        .background(Theme.bg)
        .background(TitleBarDrag())
    }
}

struct QueuePill: View {
    @Bindable var app: AppModel
    var body: some View {
        Button { app.popup = app.popup == .queue ? .none : .queue } label: {
            HStack(spacing: Theme.s2) {
                if app.generatingCount > 0 { QMCSpinner() }
                Text(pillText).font(Theme.fontSM())
                if let est = app.queueEstimate { Tag(text: est, mono: true) }
                Image(systemName: "chevron.down").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.muted)
            }
        }
        .buttonStyle(QMCButtonStyle(label: "queue"))
        .anchorFrame("queue")
        .help("The queue, across all projects")
    }

    private var pillText: String {
        var parts: [String] = []
        if app.queuePaused { parts.append("Paused") }
        if app.generatingCount > 0 { parts.append("\(app.generatingCount) generating") }
        if app.waitingCount > 0 || parts.isEmpty { parts.append("\(app.waitingCount) waiting") }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Status bar

struct StatusBarView: View {
    @Bindable var app: AppModel

    private var models: [(Family, Variant)] {
        Catalogue.families.flatMap { f in f.variants.map { (f.family, $0) } }
    }

    var body: some View {
        HStack(spacing: Theme.s3) {
            HStack(spacing: Theme.s1) {
                Circle().fill(app.engineProcessID != nil ? Theme.live : Theme.faint).frame(width: 8, height: 8)
                Text(engineText).font(Theme.fontXS()).foregroundStyle(Theme.muted).lineLimit(1)
            }
            HStack(spacing: Theme.s3) {
                ForEach(models, id: \.1.id) { f, v in
                    let present: Bool = { if case .notDownloaded = app.modelState(f, v.id) { return false }; return true }()
                    HStack(spacing: 5) {
                        ModelDot(color: Theme.modelColor(f))
                        Text(ModelNames.shortName(family: f, variant: v.id)).font(Theme.fontXS())
                    }
                    .foregroundStyle(present ? Theme.muted : Theme.faint)
                    .opacity(present ? 1 : 0.7)
                }
            }
            .lineLimit(1)
            Spacer(minLength: 0)
            if let update = app.updates.available { UpdateNotice(notifier: app.updates, update: update) }
            Text("Library · \(Fmt.gb(app.libraryBytes)) · \(Fmt.gb(app.freeBytes)) free")
                .font(Theme.fontXS()).foregroundStyle(Theme.muted)
        }
        .padding(.horizontal, Theme.s3)
        .frame(height: Theme.statusH)
        .background(Theme.panel)
    }

    private var engineText: String {
        var s = app.engineLine
        if let m = app.loadedModel { s += " · \(m) loaded" }
        if let g = app.peakFootprintGB, app.loadedModel != nil { s += String(format: " · peak %.1f GB", g) }
        if let i = app.installStatusText { s += " · " + i }
        return s
    }
}

// MARK: - Rail

struct RailView: View {
    @Bindable var app: AppModel
    @FocusState private var searchFocused: Bool

    var body: some View {
        VStack(spacing: 0) {
            Color.clear.frame(height: Theme.toolbarH).background(TitleBarDrag())
            if app.railCollapsed { collapsed } else { expanded }
        }
        .background(Theme.panel)
        .onChange(of: app.searchFocusToken) { _, _ in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { searchFocused = true }
        }
    }

    private var expanded: some View {
        VStack(spacing: 0) {
            HStack(spacing: Theme.s2) {
                HeaderLabel(text: "Projects")
                Spacer(minLength: 0)
                Button { app.createProject() } label: { Image(systemName: "plus").font(.system(size: Theme.icon)) }
                    .buttonStyle(QMCButtonStyle(iconOnly: true, label: "new project"))
                    .help("New project (⌘N)")
            }
            .padding(.horizontal, Theme.s3)
            .frame(height: 44)

            HStack(spacing: Theme.s1) {
                Image(systemName: "magnifyingglass").font(.system(size: Theme.icon)).foregroundStyle(Theme.faint)
                TextField("Search projects", text: $app.searchQuery)
                    .textFieldStyle(.plain)
                    .font(Theme.fontSM())
                    .focused($searchFocused)
                if app.searchQuery.isEmpty {
                    KbdBadge(text: "⌘F")
                } else {
                    Button { app.searchQuery = "" } label: {
                        Image(systemName: "xmark.circle.fill").font(.system(size: Theme.iconSm)).foregroundStyle(Theme.faint)
                    }
                    .buttonStyle(.qmcPlain)
                    .help("Clear search")
                }
            }
            .padding(.horizontal, Theme.s2)
            .frame(height: Theme.controlH)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(searchFocused ? Theme.accentLine : Theme.line, lineWidth: 1))
            .trackControl("field", "search")
            .padding(.horizontal, Theme.s3)
            .padding(.bottom, Theme.s3)

            ScrollView {
                LazyVStack(spacing: 2) {
                    if app.visibleProjects.isEmpty {
                        let q = app.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
                        Text(q.isEmpty ? "No projects yet" : "No project matches “\(q)”")
                            .font(Theme.fontSM()).foregroundStyle(Theme.faint)
                            .multilineTextAlignment(.center).padding(Theme.s3).frame(maxWidth: .infinity)
                    }
                    ForEach(app.visibleProjects) { s in ProjectRow(app: app, summary: s) }
                }
                .padding(.horizontal, Theme.s2)
                .padding(.bottom, Theme.s3)
            }
        }
    }

    private var collapsed: some View {
        VStack(spacing: Theme.s2) {
            Button { app.createProject() } label: { Image(systemName: "plus").font(.system(size: Theme.icon)) }
                .buttonStyle(QMCButtonStyle(iconOnly: true, label: "new project"))
                .help("New project (⌘N)")
            Button { app.focusSearch() } label: { Image(systemName: "magnifyingglass").font(.system(size: Theme.icon)) }
                .buttonStyle(QMCButtonStyle(iconOnly: true, label: "search"))
                .help("Search projects (⌘F)")
            ScrollView {
                LazyVStack(spacing: Theme.s1) {
                    ForEach(app.visibleProjects) { s in CollapsedProjectRow(app: app, summary: s) }
                }
                .padding(.bottom, Theme.s3)
            }
            .padding(.top, Theme.s1)
        }
        .padding(.top, Theme.s2)
    }
}

struct ProjectCover: View {
    let summary: ProjectSummary
    var body: some View {
        ZStack(alignment: .topTrailing) {
            CoverView(seed: summary.coverSeed ?? Theme.seed(ofID: summary.id))
            if summary.isGenerating {
                Circle().fill(Theme.accent).frame(width: 8, height: 8)
                    .overlay(Circle().stroke(Theme.panel, lineWidth: 1.5)).offset(x: 3, y: -3)
            }
        }
    }
}

private struct ProjectRow: View {
    @Bindable var app: AppModel
    let summary: ProjectSummary
    @State private var draft = ""
    @FocusState private var renameFocused: Bool

    private var selected: Bool { app.selectedProjectID == summary.id }
    private var renaming: Bool { app.renamingProjectID == summary.id }

    var body: some View {
        ZStack(alignment: .trailing) {
            HStack(spacing: Theme.s2) {
                ProjectCover(summary: summary)
                VStack(alignment: .leading, spacing: 2) {
                    if renaming {
                        TextField("Project name", text: $draft)
                            .textFieldStyle(.plain).font(Theme.fontSM(.medium))
                            .padding(.horizontal, 6).padding(.vertical, 3)
                            .background(RoundedRectangle(cornerRadius: 6).fill(Theme.sunken))
                            .overlay(RoundedRectangle(cornerRadius: 6).stroke(Theme.accentLine, lineWidth: 1))
                            .focused($renameFocused)
                            .onSubmit { app.renameProject(id: summary.id, to: draft); app.renamingProjectID = nil }
                            .onExitCommand { app.renamingProjectID = nil }
                            .onAppear { draft = summary.project.title; renameFocused = true }
                    } else {
                        title.font(Theme.fontSM(.medium)).lineLimit(1)
                    }
                    HStack(spacing: Theme.s1) {
                        if summary.isGenerating {
                            Circle().fill(Theme.accent).frame(width: 8, height: 8).shadow(color: Theme.accent.opacity(0.6), radius: 3)
                        }
                        Text(subtitle).font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(1)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 8)
            .frame(height: Theme.projectRowH)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(selected || app.hoveredProjectID == summary.id ? Theme.raised : .clear))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(selected ? Theme.accentLine : .clear, lineWidth: 1))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .pointerCursor(!renaming)
            .onTapGesture { if !renaming { app.selectProject(summary.id) } }

            if app.showsProjectActions(summary.id) {
                HStack(spacing: 4) {
                    OverlayIconButton(symbol: "pencil", help: "Rename", id: "project.rename") { app.renamingProjectID = summary.id }
                    OverlayIconButton(symbol: "trash", help: "Delete project", danger: true, id: "project.delete") {
                        app.confirmDeleteProject(summary)
                    }
                }
                .padding(.trailing, 8)
            }
        }
        .onHover { h in
            if h { app.hoveredProjectID = summary.id } else if app.hoveredProjectID == summary.id { app.hoveredProjectID = nil }
        }
    }

    private var subtitle: String {
        if !app.searchQuery.isEmpty, let hit = app.searchHits[summary.id], hit.promptMatches > 0 {
            return "in \(hit.promptMatches) prompt\(hit.promptMatches == 1 ? "" : "s")"
        }
        let n = summary.takeCount
        return "\(n) track\(n == 1 ? "" : "s") · \(n == 0 ? "today" : Fmt.age(since: summary.updatedAt))"
    }

    private var title: Text {
        let t = summary.project.title
        let q = app.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, let r = t.range(of: q, options: [.caseInsensitive, .diacriticInsensitive]) else {
            return Text(t).foregroundColor(Theme.text)
        }
        var a = AttributedString(t)
        a.foregroundColor = Theme.text
        if let ar = Range(r, in: a) { a[ar].foregroundColor = Theme.accent; a[ar].backgroundColor = Theme.accentTint }
        return Text(a)
    }
}

private struct CollapsedProjectRow: View {
    @Bindable var app: AppModel
    let summary: ProjectSummary
    @State private var hover = false
    var body: some View {
        ProjectCover(summary: summary)
            .frame(width: 56, height: 56)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(app.selectedProjectID == summary.id || hover ? Theme.raised : .clear))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(app.selectedProjectID == summary.id ? Theme.accentLine : .clear, lineWidth: 1))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .onHover { hover = $0 }
            .pointerCursor()
            .onTapGesture { app.selectProject(summary.id) }
            .help(summary.project.title)
    }
}

/// "Update available": one small accent item in the status bar, no window. Click opens Quantum Portal when installed, else the
/// app's download page; right-click hides this release's notice.
struct UpdateNotice: View {
    let notifier: UpdateNotifier
    let update: AvailableUpdate

    var body: some View {
        Button {
            switch notifier.destination {
            case .portal:
                if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: QuantumPortal.bundleId) {
                    NSWorkspace.shared.openApplication(at: url, configuration: NSWorkspace.OpenConfiguration())
                }
            case .downloadPage(let url): NSWorkspace.shared.open(url)
            }
        } label: {
            HStack(spacing: Theme.s1) {
                Image(systemName: "arrow.down.circle").font(.system(size: 11))
                Text("Update available · \(update.version)").font(Theme.fontXS())
            }
            .foregroundStyle(Theme.accent)
        }
        .buttonStyle(.qmcPlain)
        .help("Quantum Music Composer \(update.version) is available. Opens \(notifier.destination == .portal ? "Quantum Portal" : "the download page").")
        .contextMenu { Button("Hide this notice") { notifier.dismiss() } }
        .fixedSize().layoutPriority(2)   // never the part that gets truncated
        .accessibilityIdentifier("status.update")
    }
}
