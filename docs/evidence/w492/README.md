# BrainBar tab drag release evidence

The candidate leaves one highlight on the release tab in the delivered frames. An off-end release lands on Jobs. The native glass lens still changes abruptly to the resting pill on that release, so this draft leaves the glass continuity requirement open.

| Take | Installed BrainBar 1.6.23 | Candidate |
| --- | --- | --- |
| T1. Hold on Backups, release | The pill returns to Overview, then slides toward Backups. Two shapes overlap. | The lens contracts on Backups. The delivered frames show one shape. There is a gap in fresh captures at mouse-up. An accessibility query sampled both old and new elements as selected once during the handoff. |
| T2. Release past Jobs | The lens returns across Backups to Overview. | Jobs stays selected. The glass lens at +67 ms gives way to the resting pill at +75 ms. These are consecutive frames. |
| T3. Hover Jobs with Backups selected | A second pill appears on Jobs. | The Backups pill remains the only highlight in the hover samples. |
| T4. Drag Backups to Overview | A flat pill returns to Backups, then overlaps the Overview pill. | One lens contracts over Overview. All 84 callback opportunities in the release window were captured. |

The tabs use the system glass toolbar on macOS 27.0. The candidate was a separate debug fixture. Its SwiftPM executable reported SDK 14.0 in the Mach-O header, so the capture copy advertised SDK 26.2 to match the installed app's AppKit compatibility mode. The installed binary stayed running.

The display reported 120 Hz. The image writer dropped no frames. ScreenCaptureKit marked some callbacks idle and skipped some callback opportunities. The native-rate sheets retain every fresh frame in the three release windows and show 100 ms hover samples. The annotated frame table covers the hover-entry window too. The comparison GIFs hold the last decoded image between samples.

- [T1 before](before-t1.png) · [T1 after](after-t1.png) · [comparison](compare-t1.gif)
- [T2 before](before-t2.png) · [T2 after](after-t2.png) · [comparison](compare-t2.gif)
- [T3 before](before-t3.png) · [T3 after](after-t3.png) · [comparison](compare-t3.gif)
- [T4 before](before-t4.png) · [T4 after](after-t4.png) · [comparison](compare-t4.gif)
- [Candidate frame annotations](generated/release-frames.tsv) · [Before callback cadence](generated/before-cadence.json) · [After callback cadence](generated/after-cadence.json)

The offscreen [dark](after-dark.png) and [light](after-light.png) renders match their [dark](before-dark.png) and [light](before-light.png) baselines pixel for pixel. The requested light-mode live take still used the system's dark appearance. The dark live takes are the interaction evidence.

The three original pointer tests failed with 32 assertions at base `30211972b`. The focused candidate suite executed 64 tests with two opt-in skips and zero failures. Moving the clamp before AppKit's tracking-end callback also passed the tests but left the same abrupt off-end appearance, so the draft retains the simpler release handoff. [Red receipt](generated/red-on-main.txt) · [Candidate XCTest receipt](generated/candidate-tests.txt)
