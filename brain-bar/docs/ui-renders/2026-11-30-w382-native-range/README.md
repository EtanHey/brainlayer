# w382: the range switch on the system's segmented control

M4, macOS 27.0. Every `before-*`/`after-*` PNG is a crop of a real BrainBar window captured at 2× by window id (`screencapture -l`), never the screen. The app ran in design-capture mode (`BRAINBAR_DESIGN_FIXTURE=calm BRAINBAR_DESIGN_TAB=overview BRAINBAR_DESIGN_RANGE=<1h|3h> BRAINBAR_DESIGN_OPEN=window`, no services), active window. The SwiftPM debug binary records SDK 14.0, which makes AppKit draw its pre-glass controls, so each captured copy had its build version set to SDK 26.2 (`vtool -set-build-version macos 14.0 26.2`, ad-hoc re-signed), the version the installed 1.6.16 records. That is w360's recipe.

| File | What |
| --- | --- |
| `before-activity-{dark,light}-{1h,3h}.png` | main at 13c3a251: the hand-drawn `GlassTabBar` pill (the range switch from #1900). The page tabs above are still the hand-drawn pill on main too. #1920 moves them to the system control. |
| `after-activity-{dark,light}-{1h,3h}.png` | This branch: `NSSegmentedControl`, small, `.fit` segments, capsule `borderShape`, tabs role. A neutral selection sits concentric inside the capsule, the look of the same control in the toolbar (#1920). |
| `options-spike-{dark,light}.png` | A standalone AppKit window (SDK 27.2, app active). The same 1 h / 3 h / 24 h control in window content, rendered with each style AppKit offers. |

What the spike shows: in window content, AppKit's default is an accent-blue selection, flush with a rounded track. That holds for every `segmentStyle`, for SwiftUI's `Picker(.segmented)`, and inside an `NSGlassEffectView`. It would be a second selection style next to the toolbar's neutral one. `borderShape = .capsule` (macOS 26) gives the capsule. Only the tabs role (`NSSegmentedControl.Role.tabs`, macOS 27) draws the neutral selection concentric inside it. A neutral `selectedSegmentBezelColor` gives a neutral selection flush with the capsule, and that is the macOS 26 fallback.

Measured from the 3 h window captures (2× px, the selection on the middle range):

| Build | Control width × height | Room before "1 h" / after "24 h" |
| --- | --- | --- |
| main, dark and light | 234 × 44 | 22 / 22 |
| this branch, dark and light | 259 × 40 | 25 / 26 |

`BrainBarRangeSwitchGlassTests.testTheSwitchDrawsEvenEndsOnTheSystemCapsule` takes the same measurement offscreen (`[w382-range-ink]` lines): 25 / 26 px in dark and light.
