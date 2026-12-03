# Native tab states

[Dark state sheet](state-sheet-dark.png) · [Light state sheet](state-sheet-light.png)

The first row puts BrainBar's page tabs and Activity range switch side by side at the same small control size and 2× scale. The swipe row shows the page tabs at 25%, 50%, and 75% of an Overview-to-Backups swipe. The selection changes to Backups at halfway. The bottom rows exercise the shared control's VoiceBar `.automatic` mode with three text tabs and the five Settings icon tabs at `.large`.

The captures come from offscreen AppKit and SwiftUI views. Offscreen drawing doesn't show the press lens. On this macOS version it also composites the selected pill as a dark mask and omits its label or icon. The sheet identifies each selected segment in its caption. The installed M1 recording covers the native material, press-drag and real trackpad input.

The proof images use the same fixture, appearance, and viewport on the baseline and candidate. The desktop image shows the native toolbar at rest. The 390 px image shows the hosted control at rest in a 390 pt layout. The pixel diffs use ImageMagick absolute error with 0% and 5% tolerance.

From `brain-bar/`, set `W440_STATE_SHEET_OUT` to an absolute output directory and run `swift test --filter BrainBarNativeTabSelectionTests/testWriteNativeTabStateSheets`. For the two proof stills, set `W429_PROOF_OUT` and run `swift test --filter GlassTabVisualProofTests`.

To replay the baseline, copy `BrainBarNativeTabSelectionTests.swift` into a detached worktree at `35f29a5f8169852a99be485bcec45eca0e0191b6`. In that worktree's `brain-bar/`, run `swift test -Xswiftc -DW440_MAIN --filter BrainBarNativeTabSelectionTests`. The flag lets the width test call the baseline's tab wrapper.
