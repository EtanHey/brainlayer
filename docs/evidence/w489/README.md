# BrainBar page tab padding

The shots use the real AppKit toolbar, with native selection cleared for capture so all three labels appear offscreen. Distances are pixels at 2×. The ends exclude the rim and label pixels.

| Appearance | Window width | Before ends | Before gaps | After ends | After gaps | Renders |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| dark | 900 pt | 67 / 68 | 45 / 44 | 26 / 27 | 45 / 44 | [before](before-dark-900.png) · [after](after-dark-900.png) |
| dark | 390 pt | 67 / 68 | 45 / 44 | 26 / 27 | 45 / 44 | [before](before-dark-390.png) · [after](after-dark-390.png) |
| light | 900 pt | 67 / 68 | 45 / 45 | 26 / 27 | 45 / 45 | [before](before-light-900.png) · [after](after-light-900.png) |
| light | 390 pt | 67 / 68 | 45 / 45 | 26 / 27 | 45 / 45 | [before](before-light-390.png) · [after](after-light-390.png) |

The same test run measured the Activity range switch before and after.

| Appearance | Ends before | Ends after | Fitting size before and after |
| --- | ---: | ---: | ---: |
| dark | 25 / 26 px | 25 / 26 px | 130.0 × 20.0 pt |
| light | 25 / 26 px | 25 / 26 px | 130.0 × 20.0 pt |

## Selected end tabs on screen

AppKit drew this window on screen. The test checks the native hit view and segment
4 pt inside each capsule end, then selects each end tab for its capture.
The images crop the window capture around the toolbar. Insets are measured in pixels at 2×.

| Appearance | Selected tab | Side / top / bottom | Capture |
| --- | --- | --- | --- |
| dark | Overview | 10 / 9 / 9 | [render](selected-dark-overview.png) |
| dark | Jobs | 10 / 9 / 9 | [render](selected-dark-jobs.png) |
| light | Overview | 10 / 9 / 9 | [render](selected-light-overview.png) |
| light | Jobs | 10 / 9 / 9 | [render](selected-light-jobs.png) |
