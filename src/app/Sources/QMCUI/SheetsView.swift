import AppKit
import QMCCore
import SwiftUI

public struct SettingsView: View {
    @Bindable var app: AppModel
    public init(app: AppModel) { self.app = app }

    public var body: some View {
        VStack(alignment: .leading, spacing: Theme.s4) {
            group("Library") {
                row("Library", sub: "\(app.paths.root.path) · \(Fmt.gb(app.libraryBytes))") {
                    Button { app.showLibraryInFinder() } label: { Text("Show in Finder") }.buttonStyle(QMCButtonStyle(label: "show library"))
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
        }
        .padding(Theme.s4)
        .frame(width: 680, alignment: .topLeading)
        .background(Theme.panel)
        .foregroundStyle(Theme.text)
        .preferredColorScheme(.dark)
        .coordinateSpace(name: "qmc-root")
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
