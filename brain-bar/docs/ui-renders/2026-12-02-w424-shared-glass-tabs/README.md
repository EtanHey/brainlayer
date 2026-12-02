# w424: one glass tab control for BrainBar and VoiceBar

`state-sheet.png` is the state sheet for `GlassTabPager.swift` (`GlassTabSegments`).

- **Top strips, same 2× zoom:** BrainBar 1.6.17 as installed (Etan's confirmed reference) and VoiceBar 2.4.8's Settings row.
- **Rows, dark then light:**
  1. BrainBar's toolbar, 3 tabs: the reference, `capsule: .system`, unchanged.
  2. The bar's own capsule, 3 tabs: `capsule: .automatic`, outside any toolbar.
  3. The bar's own capsule, 5 tabs, each icon above its title (VoiceBar's Settings row; a 46 pt capsule by default, 2.4.8's row height).
  4. The default off a toolbar (`.system`): the system's segmented look, with dividers. This is the look Etan rejected. It is kept as the contrast row and is what main draws there.
- **Columns:** rest, hover, pressed, dragging, mid-swipe, released. Across a row every tab is selected at least once; each cell's caption names its state.

## How it is drawn

All offscreen on the M4. No window is ordered in, nothing takes the pointer, and no event is posted to the window server.
Presses go straight to the control's `mouseDown`/`mouseDragged`/`mouseUp`, and windows are drawn with `cacheDisplay`.

To regenerate: `W424_STATE_SHEET_OUT=<dir> swift test --filter GlassTabStateSheetTests`, run in `brain-bar/`.

## Reading it

- **The toolbar row's selected label looks dim.** That is how offscreen drawing renders `NSGlassEffectView`: it dims the
  ink under the glass. `BrainBarTabsGlassRenderTests.testTheGlassSitsBehindTheLabels` documents it, and the installed
  strip at the top shows the real on-screen look. The bar's own capsule draws its labels through its cell, so they are
  not dimmed offscreen.
- **The bar's own capsule** is an `NSGlassEffectView` holding the same glass selection as the toolbar.
  - Capsule height: 36 pt with titles alone; 46 pt with icons over titles (2.4.8's row height).
  - Segment width: its content plus 8.5 pt of padding plus the 4.5 pt inset, on each side.
  - The selection is the segment inset by the toolbar's 4.5 pt, which keeps it concentric with the capsule.
  - Its cell, `GlassTabCapsuleCell`, draws each segment's content centred in its rect, so every selection holds its icon and title (or title) with at least 4 pt on every side, centred (r2, `testTheSelectionHoldsItsContentCentredOnEveryTab`).
  - It draws only labels and icons: no dividers in any state, and the glass is visible at rest.
  - In the icon row every icon is centred in one shared box (the row's tallest symbol), so all titles share one baseline (r3, `testTheTitlesUnderTheIconsShareOneBaseline`).
- **No stroke of our own.** Nothing in the capsule path draws a stroke or border. A grep of `GlassTabPager.swift` for stroke and border finds only `strokeBorder` in `GlassTabBar`, the hand-drawn bar that BrainBar's range switch still uses, which is not part of the tab bar.
  - The hairline edge on the selection and on the capsule in this sheet is `NSGlassEffectView`'s own material rim, drawn offscreen. The toolbar row shows the same edge.
  - Whether it reads as a stroke on screen is decided by voicelayer-lead's capture on the M1.
- **Hover** is a fill on the hovered tab's rest frame (dark: white 0.05; light: black 0.035). That is half the glass selection's tint (0.14), so on screen a hovered tab is always weaker than the selected one.
  - AppKit draws the same kind of hover in the toolbar, but tracks none off a toolbar, so the own capsule draws its own.
  - Offscreen, the glass selection shows only its rim, so hover can look stronger in this sheet than it does on screen.
