# Press bubble prototype

The same AppKit glass selection expands when the pointer is held. Its height aims for 1.20× the capsule. The BrainBar 1.6.17 reference shows 84 px of lens over a 72 px capsule at 2×. The source crop trims the lens, so 1.17× is a lower bound. The selection follows the existing pager during the drag. Release springs back and Reduce Motion applies the size change immediately.

## M4 offscreen proof

[State sheet](state-sheet.png) shows rest, pressed and dragging in dark and light for BrainBar's three-tab toolbar, the three-tab self-hosted capsule and the five-tab self-hosted capsule with icons. Offscreen drawing cannot capture window-server glass refraction. Use the sheet to review geometry and the M1 capture to review material.

The w429 Desktop capture was byte-identical to the checked-in after PNG. ImageMagick absolute error was **0 px** at 0% and 2% fuzz. The 390 pt self-hosted rest capture was also byte-identical. The pointer geometry test covers stationary centre while growing, drag tracking, Reduce Motion release, and ordinary swipe height in the three hosts.

Set `W431_STATE_SHEET_OUT` and run `GlassTabStateSheetTests.testPressBubbleStateSheet` to regenerate the sheet. Set `W429_PROOF_OUT` and run `GlassTabVisualProofTests.testWriteRestingCaptures` for the rest comparison.

## M1 harness

[PressBubbleCapture.swift](PressBubbleCapture.swift) is a standalone capture fixture compiled with GlassTabPager.swift. In the toolbar fixture, live pointer input grew the selection from 27 pt at rest to 43.2 pt while held, then settled on Jobs at 27 pt. The immediate toolbar ancestors reported that they allow drawing beyond their bounds. The window frame clips at the window boundary.

The [local M1 toolbar recording](tabs.mov) shows Backups held, the drag toward Jobs and Jobs selected on release. The five-second display capture encoded 4.575 seconds at 488 × 120. The [held frame](pressed.png) comes from 1.75 seconds. The [comparison with installed 1.6.17](press-comparison.png) preserves source pixel scale. The older crop trims the lens vertically. Claude visual review is pending.
