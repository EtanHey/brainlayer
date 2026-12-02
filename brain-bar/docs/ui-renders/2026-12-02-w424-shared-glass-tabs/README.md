# w424: one glass tab control for BrainBar and VoiceBar

`state-sheet.png` is the state sheet for `GlassTabPager.swift` (`GlassTabSegments`).

- **Top strips, same 2× zoom:** BrainBar 1.6.17 as installed (Etan's confirmed reference) and VoiceBar 2.4.8's Settings row.
- **Rows, dark then light:**
  1. BrainBar's toolbar, 3 tabs: the reference, `capsule: .system`, unchanged.
  2. The bar's own capsule, 3 tabs: `capsule: .automatic`, outside any toolbar.
  3. The bar's own capsule, 5 tabs, each icon above its title (VoiceBar's Settings row; 38 pt capsule by default).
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
  - It keeps the toolbar's metrics: a 36 pt capsule, or 38 pt with icons, and a concentric 1/8 inset (4.5 pt).
  - Its cell, `GlassTabCapsuleCell`, draws only each segment's label or icon. So it has no dividers and no stroke in any state, and the glass is visible at rest.
  - Hover is a soft fill on the hovered tab's rest frame. That matches AppKit's hover in the toolbar, which AppKit does not track off a toolbar.
