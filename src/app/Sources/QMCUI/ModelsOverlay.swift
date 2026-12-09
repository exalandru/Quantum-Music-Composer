import QMCCore
import QuantumModels
import QuantumUI
import SwiftUI

/// The in-app Models sheet (QuantumModels), attached under the toolbar over the dimmed window: `QuantumUI.Theme.sheetBackdrop`
/// and a 3 pt blur of the window (`UI-DIRECTION.md`, "In-app Models sheet rules"). The sheet's content is the suite's.
struct ModelsOverlay: View {
    /// The sheet sits under the toolbar.
    static let topInset: CGFloat = Theme.toolbarH

    static func blur(open: Bool) -> CGFloat { open ? QuantumUI.Theme.sheetBackdropBlur : 0 }

    @Bindable var app: AppModel

    var body: some View {
        ZStack(alignment: .top) {
            QuantumUI.Theme.sheetBackdrop
                .ignoresSafeArea()
                .onTapGesture { app.closeModels() }  // backdrop: not a control
            ModelsSheet(models: app.models, focus: app.models.focus, portalLink: .automatic, onDone: { app.closeModels() })
                .padding(.top, Self.topInset)
        }
    }
}
