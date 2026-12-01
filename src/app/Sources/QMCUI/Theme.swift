import AppKit
import QMCCore
import SwiftUI

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xff) / 255, green: Double((hex >> 8) & 0xff) / 255,
                  blue: Double(hex & 0xff) / 255, opacity: opacity)
    }

    /// CSS `hsl(h s% l%)`.
    init(h: Double, s: Double, l: Double) {
        let b = l + s * min(l, 1 - l)
        let sb = b == 0 ? 0 : 2 * (1 - l / b)
        self.init(hue: h / 360, saturation: sb, brightness: b)
    }
}

// MARK: - Measured frames (the verify tool dumps these)

/// What a rendered control reports about itself: kind, frame, whether the pointing hand is on.
public struct ControlRecord: Equatable {
    public var kind: String
    public var frame: CGRect
    public var pointer: Bool
    public var label: String
}

/// Records the rendered frames of controls so `QMCVerify` can assert sizes, hover reveals and cursors.
@MainActor
public final class ControlFrameRegistry {
    public static let shared = ControlFrameRegistry()
    public private(set) var records: [String: ControlRecord] = [:]
    public func set(_ id: String, _ r: ControlRecord) { records[id] = r }
    public func remove(_ id: String) { records[id] = nil }
    public func reset() { records = [:] }
    /// Heights allowed for a control (UI-DIRECTION size system).
    public static let allowedHeights: [CGFloat] = [32, 28]
    /// Kinds that are measured: every one of them is 32 or 28 pt tall.
    public static let measuredKinds: Set<String> = ["button", "icon", "field", "picker", "stepper", "segmented", "switch", "slider"]
}

private struct TrackControl: ViewModifier {
    let kind: String
    let label: String
    let pointer: Bool
    @State private var id = UUID().uuidString
    func body(content: Content) -> some View {
        content.background(
            GeometryReader { geo in
                Color.clear
                    .onAppear { record(geo) }
                    .onChange(of: geo.size) { _, _ in record(geo) }
                    .onDisappear { Task { @MainActor in ControlFrameRegistry.shared.remove(id) } }
            }
        )
    }
    private func record(_ geo: GeometryProxy) {
        let r = ControlRecord(kind: kind, frame: geo.frame(in: .named("qmc-root")), pointer: pointer, label: label)
        let key = id
        Task { @MainActor in ControlFrameRegistry.shared.set(key, r) }
    }
}

extension View {
    /// Registers this view's frame (in window coordinates) as a control of `kind`.
    func trackControl(_ kind: String, _ label: String = "", pointer: Bool = false) -> some View {
        modifier(TrackControl(kind: kind, label: label, pointer: pointer))
    }

    /// Pointing-hand cursor over a clickable control (the mockups' `cursor: pointer`).
    @ViewBuilder
    func pointerCursor(_ enabled: Bool = true) -> some View {
        if #available(macOS 15.0, *) {
            pointerStyle(enabled ? .link : nil)
        } else {
            onContinuousHover { phase in
                guard enabled else { return }
                switch phase {
                case .active: NSCursor.pointingHand.set()
                case .ended: NSCursor.arrow.set()
                }
            }
        }
    }

    @ViewBuilder
    func horizontalResizeCursor() -> some View {
        if #available(macOS 15.0, *) {
            pointerStyle(.columnResize)
        } else {
            onContinuousHover { phase in
                switch phase {
                case .active: NSCursor.resizeLeftRight.set()
                case .ended: NSCursor.arrow.set()
                }
            }
        }
    }
}

/// Bare clickable control with the pointing hand (never `.plain`: a source test forbids it).
struct QMCPlainButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        QMCPlainButtonBody(configuration: configuration)
    }
}

private struct QMCPlainButtonBody: View {
    let configuration: ButtonStyle.Configuration
    @Environment(\.isEnabled) private var isEnabled
    var body: some View {
        configuration.label
            .opacity(configuration.isPressed ? 0.75 : 1.0)
            .pointerCursor(isEnabled)
    }
}

extension ButtonStyle where Self == QMCPlainButtonStyle {
    static var qmcPlain: QMCPlainButtonStyle { QMCPlainButtonStyle() }
}

// MARK: - Tokens

/// Tokens from `.hermes/mockups/qmc-main.html` `:root` and `UI-DIRECTION.md`.
enum Theme {
    static let bg = Color(hex: 0x0d1117)
    static let panel = Color(hex: 0x151b24)
    static let raised = Color(hex: 0x1c242f)
    static let sunken = Color(hex: 0x10151c)
    static let line = Color(hex: 0x232c3a)
    static let lineSoft = Color(hex: 0x1a212b)
    static let fieldset = Color(hex: 0x1b2330)
    static let hoverOnRaised = Color(hex: 0x2a3546)
    static let takeHover = Color(hex: 0x121923)
    static let bar = Color(hex: 0x3a4658)

    static let text = Color(hex: 0xe8edf5)
    static let muted = Color(hex: 0x93a1b5)
    static let faint = Color(hex: 0x5f6d80)

    static let accent = Color(hex: 0x5eb8ff)
    static let accentLine = Color(hex: 0x1d6fb8)
    static let live = Color(hex: 0x4ade80)
    static let warn = Color(hex: 0xfbbf24)
    static let down = Color(hex: 0xf87171)

    static let liveTint = Color(hex: 0x4ade80, opacity: 0.15)
    static let warnTint = Color(hex: 0xfacc15, opacity: 0.15)
    static let downTint = Color(hex: 0xf87171, opacity: 0.15)
    static let accentTint = Color(hex: 0x5eb8ff, opacity: 0.16)

    // Spacing 6 / 10 / 16 / 24 / 36
    static let s1: CGFloat = 6
    static let s2: CGFloat = 10
    static let s3: CGFloat = 16
    static let s4: CGFloat = 24
    static let s5: CGFloat = 36

    // Radii 8 / 12 / 18
    static let radius: CGFloat = 8
    static let radiusLg: CGFloat = 12
    static let radiusXl: CGFloat = 18

    static let controlH: CGFloat = 32
    static let controlSm: CGFloat = 28
    static let icon: CGFloat = 18
    static let iconSm: CGFloat = 14
    static let tagH: CGFloat = 22
    static let toolbarH: CGFloat = 52
    static let statusH: CGFloat = 30
    static let projectRowH: CGFloat = 56
    static let railW: CGFloat = 280
    static let railWCollapsed: CGFloat = 80
    static let railWRange: ClosedRange<CGFloat> = 220...420
    static let composerW: CGFloat = 384
    static let takeRowH: CGFloat = 52
    static let playerH: CGFloat = 64
    /// The mockup's player grid: `280px auto 1fr auto`; the title column is 280 pt, the waveform takes the rest.
    static let playerTitleW: CGFloat = 280
    /// `.entry { max-width: 1100px }`
    static let entryMaxW: CGFloat = 1100

    static func fontXS(_ w: Font.Weight = .regular) -> Font { .system(size: 12, weight: w) }
    static func fontSM(_ w: Font.Weight = .regular) -> Font { .system(size: 13, weight: w) }
    static func fontMD(_ w: Font.Weight = .regular) -> Font { .system(size: 14, weight: w) }
    static let mono = Font.system(size: 12, design: .monospaced)
    static let monoSM = Font.system(size: 13, design: .monospaced)
    static let kbdMono = Font.system(size: 11, design: .monospaced)

    // Model colours (mockup `--m-*`)
    static func modelColor(_ family: Family) -> Color {
        switch family {
        case .acestep: return Color(hex: 0x5eb8ff)
        case .stableaudio3: return Color(hex: 0xa78bfa)
        case .minimax3: return Color(hex: 0xf472b6)
        case .heartmula: return Color(hex: 0xfbbf24)
        case .yue2: return Color(hex: 0x4ade80)
        }
    }

    /// Cover of a seed: `linear-gradient(135deg, hsl(a 60% 38%), hsl(b 65% 24%))` (0.3 `gradient()`).
    static func cover(seed: UInt64) -> LinearGradient {
        let h = Display.coverHues(seed: seed)
        return LinearGradient(colors: [Color(h: Double(h.a), s: 0.60, l: 0.38), Color(h: Double(h.b), s: 0.65, l: 0.24)],
                              startPoint: .topLeading, endPoint: .bottomTrailing)
    }

    /// An empty project has no seed: a stable one from its id.
    static func seed(ofID id: String) -> UInt64 {
        var h: UInt64 = 1469598103934665603
        for b in id.utf8 { h = (h ^ UInt64(b)) &* 1099511628211 }
        return h % (1 << 31)
    }
}

// MARK: - Controls (L = 32 pt, S = 28 pt, tag = 22 pt)

enum TagStyle { case plain, live, warn, down, acc }

struct Tag: View {
    let text: String
    var style: TagStyle = .plain
    var mono = false
    var dotColor: Color? = nil

    var body: some View {
        HStack(spacing: Theme.s1) {
            if let dotColor { ModelDot(color: dotColor) }
            Text(text)
                .font(mono ? Theme.mono : Theme.fontXS())
                .foregroundStyle(fg)
                .lineLimit(1)
        }
        .padding(.horizontal, 9)
        .frame(height: Theme.tagH)
        .background(Capsule().fill(bg))
        .fixedSize()
    }

    private var fg: Color {
        switch style {
        case .plain: return Theme.muted
        case .live: return Theme.live
        case .warn: return Theme.warn
        case .down: return Theme.down
        case .acc: return Theme.accent
        }
    }
    private var bg: Color {
        switch style {
        case .plain: return Theme.raised
        case .live: return Theme.liveTint
        case .warn: return Theme.warnTint
        case .down: return Theme.downTint
        case .acc: return Theme.accentTint
        }
    }
}

struct ModelDot: View {
    let color: Color
    var body: some View { RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 8, height: 8) }
}

struct HeaderLabel: View {
    let text: String
    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 12, weight: .semibold))
            .tracking(0.96)
            .foregroundStyle(Theme.faint)
            .lineLimit(1)
    }
}

struct KbdBadge: View {
    let text: String
    var dark = false
    var body: some View {
        Text(text)
            .font(Theme.kbdMono)
            .foregroundStyle(dark ? Color(hex: 0x06121f, opacity: 0.65) : Theme.faint)
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .overlay(RoundedRectangle(cornerRadius: 5)
                .stroke(dark ? Color(hex: 0x06121f, opacity: 0.25) : Theme.line, lineWidth: 1))
    }
}

struct QMCButtonStyle: ButtonStyle {
    enum Kind { case normal, primary, on, danger }
    enum Size { case l, s }
    var kind: Kind = .normal
    var size: Size = .l
    var iconOnly = false
    var fill = false
    var leading = false
    var label = ""

    func makeBody(configuration: Configuration) -> some View {
        QMCButtonBody(configuration: configuration, style: self)
    }
}

private struct QMCButtonBody: View {
    let configuration: ButtonStyle.Configuration
    let style: QMCButtonStyle
    @State private var hover = false
    @Environment(\.isEnabled) private var isEnabled

    private var height: CGFloat { style.size == .l ? Theme.controlH : Theme.controlSm }
    private var hPad: CGFloat { style.iconOnly ? 0 : (style.size == .l ? 14 : Theme.s2) }

    var body: some View {
        configuration.label
            .font(style.size == .l ? Theme.fontSM(style.kind == .primary ? .semibold : .regular) : Theme.fontXS())
            .foregroundStyle(fg)
            .padding(.horizontal, hPad)
            .frame(width: style.iconOnly ? height : nil, height: height)
            .frame(maxWidth: style.fill ? .infinity : nil, alignment: style.leading ? .leading : .center)
            .background(RoundedRectangle(cornerRadius: Theme.radius).fill(bg))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(border, lineWidth: style.kind == .primary ? 0 : 1))
            .contentShape(RoundedRectangle(cornerRadius: Theme.radius))
            .opacity(isEnabled ? 1 : 0.45)
            .onHover { hover = $0 }
            .pointerCursor(isEnabled)
            .trackControl(style.iconOnly ? "icon" : "button", style.label, pointer: isEnabled)
    }

    private var fg: Color {
        switch style.kind {
        case .primary: return Color(hex: 0x06121f)
        case .on: return Theme.accent
        case .danger: return (hover || configuration.isPressed) ? Color(hex: 0x1a0606) : Theme.down
        case .normal: return Theme.text
        }
    }
    private var bg: Color {
        switch style.kind {
        case .primary:
            if configuration.isPressed { return Theme.accent.opacity(0.85) }
            return hover ? Theme.accent.opacity(0.92) : Theme.accent
        case .on: return Theme.accentTint
        case .danger: return (hover || configuration.isPressed) ? Theme.down : Theme.sunken
        case .normal: return (hover || configuration.isPressed) ? Theme.raised : Theme.sunken
        }
    }
    private var border: Color {
        switch style.kind {
        case .primary: return Theme.accent
        case .on: return Theme.accentLine
        case .danger: return Theme.down.opacity(0.35)
        case .normal: return Theme.line
        }
    }
}

/// A 32 pt icon button for toolbar/player use without a box (player controls) or the S size over covers.
struct OverlayIconButton: View {
    let symbol: String
    var help: String
    var size: QMCButtonStyle.Size = .s
    var danger = false
    var active = false
    var disabled = false
    /// No box until hovered (the player's transport and tools, the mockup's `.btn.ghost`).
    var ghost = false
    var id: String = ""
    let action: () -> Void
    @State private var hover = false

    private var dim: CGFloat { size == .l ? Theme.controlH : Theme.controlSm }
    private var iconSize: CGFloat { size == .l ? Theme.icon : Theme.iconSm }

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: iconSize, weight: .regular))
                .foregroundStyle(fg)
                .frame(width: dim, height: dim)
                .background(RoundedRectangle(cornerRadius: Theme.radius).fill(bg))
                .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(active ? Theme.accentLine : .clear, lineWidth: 1))
        }
        .buttonStyle(.qmcPlain)
        .disabled(disabled)
        .opacity(disabled ? 0.35 : 1)
        .onHover { hover = $0 }
        .help(help)
        .trackControl("icon", id.isEmpty ? help : id, pointer: !disabled)
    }

    private var fg: Color {
        if danger && hover && !disabled { return Color(hex: 0x1a0606) }
        if active { return Theme.accent }
        return danger ? Theme.down : (ghost && !hover ? Theme.muted : Theme.text)
    }
    private var bg: Color {
        if danger && hover && !disabled { return Theme.down }
        if active { return Theme.accentTint }
        if hover && !disabled { return Theme.raised }
        return ghost ? .clear : Theme.bg.opacity(0.78)
    }
}

struct QMCSwitch: View {
    @Binding var isOn: Bool
    var disabled = false
    var body: some View {
        Button { isOn.toggle() } label: {
            ZStack(alignment: isOn ? .trailing : .leading) {
                Capsule().fill(isOn ? Theme.accentLine : Theme.line).frame(width: 34, height: 20)
                Circle().fill(isOn ? Color.white : Theme.muted).frame(width: 14, height: 14).padding(3)
            }
            .animation(.easeOut(duration: 0.15), value: isOn)
        }
        .buttonStyle(.qmcPlain)
        .disabled(disabled)
        .opacity(disabled ? 0.45 : 1)
        .accessibilityAddTraits(.isButton)
    }
}

struct SegmentedPill<T: Hashable>: View {
    let options: [T]
    let label: (T) -> String
    @Binding var selection: T
    var compact = false
    var disabled = false
    var fixed = true

    var body: some View {
        HStack(spacing: 0) {
            ForEach(options, id: \.self) { option in
                Button { selection = option } label: {
                    Text(label(option))
                        .font(Theme.fontSM())
                        .lineLimit(1)
                        .foregroundStyle(selection == option ? Theme.text : Theme.muted)
                        .padding(.horizontal, compact ? 9 : 12)
                        .frame(maxHeight: .infinity)
                        .background(RoundedRectangle(cornerRadius: 6)
                            .fill(selection == option ? Theme.raised : .clear)
                            .shadow(color: selection == option ? .black.opacity(0.4) : .clear, radius: 1, y: 1))
                }
                .buttonStyle(.qmcPlain)
                .disabled(disabled)
            }
        }
        .padding(2)
        .frame(height: Theme.controlH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius).stroke(Theme.line, lineWidth: 1))
        .opacity(disabled ? 0.4 : 1)
        .fixedSize()
        .trackControl("segmented", pointer: !disabled)
    }
}

/// The one slider of the app (generation settings, player volume): a 4 pt track filled up to the value, a small thumb,
/// the value at the right when `valueText` is given. 32 pt tall like every control.
struct QMCSlider: View {
    @Binding var value: Double
    var range: ClosedRange<Double>
    var step: Double?
    /// Text at the right ("32", "0.85"); `nil` for a bare slider (volume).
    var valueText: String?
    var label = "slider"

    static let thumb: CGFloat = 12
    static let trackH: CGFloat = 4
    static let valueW: CGFloat = 56

    private var fraction: Double {
        let span = range.upperBound - range.lowerBound
        return span <= 0 ? 0 : min(1, max(0, (value - range.lowerBound) / span))
    }

    var body: some View {
        HStack(spacing: Theme.s1 + 2) {
            GeometryReader { geo in
                let w = max(1, geo.size.width - Self.thumb)
                ZStack(alignment: .leading) {
                    Capsule().fill(Theme.line).frame(height: Self.trackH)
                    Capsule().fill(Theme.accent).frame(width: Self.thumb / 2 + w * CGFloat(fraction), height: Self.trackH)
                    Circle().fill(Theme.text).frame(width: Self.thumb, height: Self.thumb)
                        .shadow(color: .black.opacity(0.4), radius: 1, y: 1)
                        .offset(x: w * CGFloat(fraction))
                }
                .frame(maxHeight: .infinity)
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { g in
                    set(Double(min(1, max(0, (g.location.x - Self.thumb / 2) / w))))
                })
            }
            if let valueText {
                Text(valueText).font(Theme.mono).foregroundStyle(Theme.muted)
                    .frame(width: Self.valueW, alignment: .trailing)
            }
        }
        .frame(height: Theme.controlH)
        .pointerCursor()
        .trackControl("slider", label, pointer: true)
        .accessibilityElement()
        .accessibilityLabel(label)
        .accessibilityValue(valueText ?? String(format: "%.2f", value))
        .accessibilityAdjustableAction { dir in
            let inc = step ?? (range.upperBound - range.lowerBound) / 20
            set(fractionFor(value + (dir == .increment ? inc : -inc)))
        }
    }

    private func fractionFor(_ v: Double) -> Double {
        let span = range.upperBound - range.lowerBound
        return span <= 0 ? 0 : (v - range.lowerBound) / span
    }

    private func set(_ f: Double) {
        var v = range.lowerBound + min(1, max(0, f)) * (range.upperBound - range.lowerBound)
        if let step, step > 0 { v = (range.lowerBound + ((v - range.lowerBound) / step).rounded() * step) }
        value = min(range.upperBound, max(range.lowerBound, (v * 1e6).rounded() / 1e6))
    }
}

struct QMCSpinner: View {
    var size: CGFloat = 12
    @State private var angle: Double = 0
    var body: some View {
        Circle()
            .trim(from: 0.15, to: 1.0)
            .stroke(Theme.accent, style: StrokeStyle(lineWidth: 2, lineCap: .round))
            .frame(width: size, height: size)
            .rotationEffect(.degrees(angle))
            .onAppear { withAnimation(.linear(duration: 0.8).repeatForever(autoreverses: false)) { angle = 360 } }
    }
}

/// A 32 pt text field box: label-free, with an optional trailing unit ("BPM", "max 10:00").
struct FieldBox<Content: View>: View {
    var trailing: String = ""
    var focused = false
    var invalid = false
    var disabled = false
    @ViewBuilder let content: () -> Content

    var body: some View {
        HStack(spacing: Theme.s1) {
            content()
            if !trailing.isEmpty {
                Text(trailing).font(Theme.fontXS()).foregroundStyle(Theme.faint).lineLimit(1)
            }
        }
        .padding(.horizontal, Theme.s2)
        .frame(height: Theme.controlH)
        .background(RoundedRectangle(cornerRadius: Theme.radius).fill(Theme.sunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius)
            .stroke(invalid ? Theme.down : (focused ? Theme.accentLine : Theme.line), lineWidth: 1))
        .opacity(disabled ? 0.4 : 1)
        .trackControl("field")
    }
}

/// Wrapping layout for tag rows.
struct FlowTags<Content: View>: View {
    var spacing: CGFloat = Theme.s1
    @ViewBuilder let content: () -> Content
    var body: some View { QMCWrapLayout(spacing: spacing) { content() } }
}

private struct QMCWrapLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(width: proposal.width ?? 600, subviews: subviews).size
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let layout = arrange(width: bounds.width, subviews: subviews)
        for (i, frame) in layout.frames.enumerated() {
            subviews[i].place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY), proposal: .init(frame.size))
        }
    }
    private func arrange(width: CGFloat, subviews: Subviews) -> (size: CGSize, frames: [CGRect]) {
        var x: CGFloat = 0, y: CGFloat = 0, rowH: CGFloat = 0
        var frames: [CGRect] = []
        for s in subviews {
            var sz = s.sizeThatFits(.init(width: width, height: nil))
            sz.width = min(sz.width, width)
            if x > 0 && x + sz.width > width { x = 0; y += rowH + spacing; rowH = 0 }
            frames.append(CGRect(x: x, y: y, width: sz.width, height: sz.height))
            x += sz.width + spacing
            rowH = max(rowH, sz.height)
        }
        return (CGSize(width: width, height: y + rowH), frames)
    }
}

/// A gradient square (project row, take cover, player cover).
struct CoverView: View {
    let seed: UInt64
    var size: CGFloat = 40
    var radius: CGFloat = Theme.radius
    var body: some View {
        RoundedRectangle(cornerRadius: radius).fill(Theme.cover(seed: seed)).frame(width: size, height: size)
    }
}
