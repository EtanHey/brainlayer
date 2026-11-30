# w360: page tabs on the system's segmented control

M4, macOS 27.0 (26A428). Every PNG here is a real window captured at 2× by window id (`screencapture -l`), never the screen.

| File | What |
| --- | --- |
| `before-1917-window-{dark,light}-overview.png` | BrainBar's window on #1917's base (634d3aa9): the hand-drawn track inside the toolbar's own glass capsule, so two tones. The selection sits 4 px from the side and 12 to 13 px from the top and bottom. |
| `after-window-{dark,light}-{overview,backups,jobs}.png` | This branch: the built BrainBar in its design-capture mode (`BRAINBAR_DESIGN_FIXTURE=calm BRAINBAR_DESIGN_OPEN=window`, no services started). The window is active and the tabs are on `NSSegmentedControl` with `.fit` segments. The SwiftPM debug binary records SDK 14.0, which makes AppKit draw the pre-glass look. The captured copy had its build version set to SDK 26.2 (`vtool -set-build-version`, ad-hoc re-signed), the version the installed 1.6.16 binary records. |
| `after-window-{dark,light}-overview-counts.png` | The same build with `BRAINBAR_DESIGN_FIXTURE=two-faults`: one problem on Backups and one on Jobs, so the labels read "Backups 1" and "Jobs 1". The capsule grows to fit the counts (from 409 to 447 px at 2×) and stays centred. The selection inset is unchanged (9/8/8 dark, 9/9/9 light). The trailing gap is 29 px against 26 px leading because of the "1" glyph's own right side bearing. |
| `plain-system-control-{dark,light}.png` | A bare `NSSegmentedControl` (`.automatic`, `.fit`) in a plain unified toolbar, from a standalone AppKit window. It is the reference for the after stills. |
| `swipe-dark-p*.png`, `swipe-dark-released.png` | A two-finger swipe Overview → Backups, frame by frame at progress 0, 0.25, 0.45, 0.49, 0.51, 0.55, 0.75, 0.9, then the release once the spring is at rest, driven through the pager's tracking calls in the real window configuration from `BrainBarPageTabInkTests`. The pages follow the fingers. The system's selection holds Overview through 0.49, is on Backups at 0.51, and stays there on release. The xctest host cannot become the active app, so the control is drawn in its inactive (dimmed) style. |
| `swipe-dark.gif` | The same swipe frames as a GIF (0.49 and 0.51 held longer). |

Measured from these PNGs with `TabInk` (2× pixels):

| Window | Gap before Overview / after Jobs | Selection inset side / top / bottom | Second surface inside the capsule |
| --- | --- | --- | --- |
| #1917 base, dark | 30 / 31 (Backups selected) | 4 / 13 / 13 | yes, at both ends |
| #1917 base, light | 30 / 31 | 4 / 12 / 12 | yes, at both ends |
| This branch, dark | 26 / 27 | 9 / 8 / 8 | no |
| This branch, light | 26 / 27 | 9 / 9 / 9 | no |
| Etan's 1.6.16 screenshot | 31 / 31 (by eye: Overview ink at x≈60 with its selection, Jobs ink ends at 451) | 4 / 12 / 11 | (track and glass close in colour there) |

The ink measurements behind these stills are printed by `BrainBarPageTabInkTests` (`[tab-ink]`, `[tab-material]` and `[tab-inset]` lines). The PR body has the numbers for both builds.
