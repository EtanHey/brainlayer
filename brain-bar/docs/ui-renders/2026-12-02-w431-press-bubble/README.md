# Press bubble prototype

The press spring grows the selection to 1.20× the capsule height. The BrainBar 1.6.17 reference shows 84 px of lens over a 72 px capsule at 2×, with the lens cut by the crop. The selection follows the existing pager during the drag. Release springs back and Reduce Motion applies the size and material change immediately.

## Round 2

The r1 fixture measured a 43.2 pt held lens inside a 36 pt bezel. In the 2× native crop, the bezel spans y=24–96 px and the lens frame spans y≈17–103 px. Comparing the held frame with the 0.3 s rest frame, the press highlight starts at y=23 and ends at y=96, within a pixel of the bezel. The crop and window gave the lens room on both sides. The toolbar item and glass ancestor reported disabled view and layer clipping, and the r1 offscreen sheet drew the nested lens past the bezel. This localizes the loss to the native glass compositing path at the capsule boundary. The specific private mask remains unidentified.

The held lens now composites above the capsule from the window frame, with hit testing passed through to the tabs. It uses untinted `NSGlassEffectView.Style.clear`, declared in the Xcode 27.2 macOS SDK and available from macOS 26. The spring drives both geometry and the crossfade with the original indicator.

[State sheet](state-sheet.png) shows rest, pressed and dragging in dark and light for BrainBar's three-tab toolbar, the three-tab self-hosted capsule and the five-tab self-hosted capsule with icons. Offscreen drawing shows the geometry. The cached bitmap uses an opaque fallback for the clear glass and hides the labels beneath it. Native refraction, label clarity and the removal of the corner artifact need the r2 M1 capture.

The w429 Desktop and 390 pt rest renders both matched byte for byte and had ImageMagick absolute error of **0 px** at 0% fuzz. The M4 focused run passed 98 of 100 XCTest cases with two opt-in skips. The new test verified the lens frame outside the capsule, the clear style, drag tracking, release under Reduce Motion and ordinary swipe in all three hosts.

Set `W431_STATE_SHEET_OUT` and run `GlassTabStateSheetTests.testPressBubbleStateSheet` to regenerate the sheet. Set `W429_PROOF_OUT` and run `GlassTabVisualProofTests.testWriteRestingCaptures` for the rest comparison.

## M1 capture

[PressBubbleCapture.swift](PressBubbleCapture.swift) compiles alongside GlassTabPager.swift. The r2 fixture moves the window to the upper-left of the primary display and centers a fixed 488 × 120 native-pixel crop on the capsule. It logs the lens bounds and host while held.

The [r1 toolbar recording](tabs.mov), [r1 held frame](pressed.png) and [r1 comparison with installed 1.6.17](press-comparison.png) remain as evidence of the first prototype. The five-second display capture encoded 4.575 seconds at 488 × 120. The held frame comes from 1.75 seconds. The older crop trims the lens vertically.

The [r2 recording](r2/tabs.mov) captures Backups held, the drag to Jobs and release on Jobs. The [held frame](r2/pressed.png) and [same-scale 1.6.17 comparison](r2/press-comparison.png) come from the native M1 toolbar fixture built at `09615360`. The five-second recorder setting yielded 4.075 seconds at 488 × 120. Held pixels extend past both bezel edges. The bottom-right corner stayed constant across all 179 frames. The look review found blurred labels, a bright rim and a thin desktop strip at the top.

## Round 3

While the lens is visible, a foreground view draws the segmented cell's labels and icons above the glass. The control underneath handles the gesture. The clear lens reaches 55% opacity at full press to soften its own rim, with the existing spring driving the material transition and size. The fixture keeps the 488 × 120 native crop inside its plain background and checks that both edges of the expanded lens fit.

The [r3 state sheet](r3/state-sheet.png) shows rest, pressed and dragging in both appearances for the toolbar and both self-hosted layouts. Offscreen drawing shows the lens geometry and foreground labels. The focused M4 run passed 98 cases with two opt-in skips. Desktop and 390 pt rest renders matched the w429 after images byte for byte, with exact AE 0 for both. The [M1 recording](r3/tabs.mov) shows Backups held, the drag to Jobs and release. The [held comparison with installed 1.6.17](r3/press-comparison.png) and [mid-drag frame](r3/mid-drag.png) preserve native pixel scale. The 488 × 120 crop stayed on the fixture throughout all 178 frames. The five-second recorder setting produced a 4.042-second clip. Claude’s look verdict is pending.
