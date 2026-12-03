# Native tab states

[Dark state sheet](state-sheet-dark.png) · [Light state sheet](state-sheet-light.png)

The first row puts BrainBar's page tabs and Activity range switch side by side at the same small control size and 2× scale. The swipe row shows the page tabs at 25%, 50%, and 75% of an Overview-to-Backups swipe. The selection changes to Backups at halfway. The bottom rows exercise the shared control's VoiceBar `.automatic` mode with three text tabs and the five Settings icon tabs at `.large`.

The captures render the SwiftUI views without a window, the way every BrainBar render does. A window-less render draws each selected label but not the press lens or the selected pill's glass. Main's own Activity range switch renders the same way here. A view captured from an offscreen window loses more: AppKit draws the selected segment there as a blank pill with no label, and main's range switch is no exception. The sheets and proofs therefore avoid windows. The installed M1 recording is pending. It will cover the native material, press-drag and real trackpad input.

Look round 2 fixed a real defect behind the blank label. The control laid itself out to measure its new labels before AppKit laid it out. After that, AppKit drew its selected segment as a blank pill, even without a window. The control now measures a twin that's never drawn. `GlassTabSelectedLabelContrastTests` checks that the label's pixels stand out from the pill in the selected segment. It covers the range switch and the page tabs in dark and light. At 944b36f4 all four cases fail with 0 label pixels.

The proof images use the same fixture, appearance, viewport and test on the baseline (main, 35f29a5f8) and the candidate. The desktop image is the top of the BrainBar window at its desktop width. The 390 px image shows the hosted control at rest in a 390 pt layout. The pixel diffs use ImageMagick absolute error with 0% and 5% tolerance. The swipe GIF steps from Overview to Backups in 21 window-less frames.

From `brain-bar/`, set `W440_STATE_SHEET_OUT` to an absolute output directory and run `swift test --filter BrainBarNativeTabSelectionTests/testWriteNativeTabStateSheets`. For the two proof stills, set `W429_PROOF_OUT` and run `swift test --filter GlassTabVisualProofTests`. To render the baseline stills, copy that test to 35f29a5f8 and drop its `capsule:` argument.

To replay the baseline, copy `BrainBarNativeTabSelectionTests.swift` into a detached worktree at `35f29a5f8169852a99be485bcec45eca0e0191b6`. In that worktree's `brain-bar/`, run `swift test -Xswiftc -DW440_MAIN --filter BrainBarNativeTabSelectionTests`. The flag lets the width test call the baseline's tab wrapper.
