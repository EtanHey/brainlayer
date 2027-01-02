# BrainBar tab drag release evidence

The candidate leaves one visible highlight on the release tab. Releasing past the strip lands on Jobs, and hovering another tab adds no pill. The one open item is the off-end release transition. The lens changes directly into the resting pill between consecutive frames.

| Take | Installed BrainBar 1.6.23 | Candidate |
| --- | --- | --- |
| T1. Hold on Backups, release | The pill returns to Overview, then slides toward Backups. Two shapes overlap. | The retake shows one lens on Backups at −7.409 ms, +0.924 ms and during the contraction that follows. It never returns to Overview. The original after take had a 208 ms gap across mouse-up and was replaced. |
| T2. Release past Jobs | The lens returns across Backups to Overview. | Jobs stays selected. The glass lens at +71.724 ms gives way to the resting pill at +80.058 ms. These are consecutive frames 34–35. The first recording showed the same cut at about +67 to +75 ms. |
| T3. Hover Jobs with Backups selected | A second pill appears on Jobs. | The Backups pill remains the only highlight through the hover samples. |
| T4. Drag Backups to Overview | A flat pill returns to Backups, then overlaps the Overview pill. | One lens contracts over Overview. |

## Coverage

T1 and T2 are the first qualifying complete retake of each gesture. The timings include the frames bracketing the window from −200 to +500 ms. Each clip comes from one ScreenCaptureKit stream. The T1 and T2 retakes wiggled the screen cursor vertically by a few points with Core Graphics calls that generate no mouse events. This kept the WindowServer capture active through the hold and rest without changing the horizontal tab target or adding input to the fixture. The comparison GIFs hold the latest decoded image between samples.

| Candidate take | Complete frames in window | Coverage |
| --- | ---: | --- |
| T1 retake 1 | 84 | Every 120 Hz callback. The 86 frames including brackets span −207.409 to +500.924 ms, with a maximum decoded gap of 8.334 ms. |
| T2 retake 1 | 84 | Every 120 Hz callback. The 86 frames including brackets span −203.276 to +505.058 ms, with a maximum decoded gap of 8.334 ms. |
| T3 original | 25 | First 1.5 s of hover. ScreenCaptureKit recorded 109 idle callbacks and skipped 46 callback opportunities. The strip samples the hover every 100 ms. |
| T4 original | 84 | Every 120 Hz callback in the release window, with a maximum gap of 8.334 ms. |

The bounded experiment passed the focused tests and captured 84 complete frames in the T2 release window, from −204.131 to +504.202 ms including the brackets. Clamping the coordinates passed to the native cell during tracking and mouse-up retained the rim longer, but the lens still dropped directly from its expanded width at +104.202 ms to a much narrower pill at +112.535 ms. The published source keeps the original handoff. [Consecutive transition frames](t2-tracking-clamp.png) · [All retake measurements](generated/retake-coverage.tsv)

- [T1 before](before-t1.png) · [T1 after](after-t1.png) · [comparison](compare-t1.gif)
- [T2 before](before-t2.png) · [T2 after](after-t2.png) · [comparison](compare-t2.gif)
- [T3 before](before-t3.png) · [T3 after](after-t3.png) · [comparison](compare-t3.gif)
- [T4 before](before-t4.png) · [T4 after](after-t4.png) · [comparison](compare-t4.gif)
- [Candidate frame annotations](generated/release-frames.tsv) · [Before callback cadence](generated/before-cadence.json) · [After callback cadence](generated/after-cadence.json)

The tabs use the system glass toolbar on macOS 27.0. The retained candidate was a separate debug fixture and the installed 1.6.23 binary stayed running. Its SwiftPM executable reported SDK 14.0 in the Mach-O header, so the capture copy advertised SDK 26.2 to match the installed app's AppKit compatibility mode. The retakes use the very same capture executable as the original after recordings.

The offscreen [dark](after-dark.png) and [light](after-light.png) renders match their [dark](before-dark.png) and [light](before-light.png) baselines pixel for pixel. The requested light-mode live take still used the system's dark appearance. The dark live takes are the interaction evidence.

The three original pointer tests failed with 32 assertions at base `30211972b`. The focused suite for the retained candidate executed 64 tests with two opt-in skips and zero failures. [Red receipt](generated/red-on-main.txt) · [Candidate XCTest receipt](generated/candidate-tests.txt)
