# w357: range switch keeps one range on the chart

After-weave item 15 (installed 1.6.15, M1, 29 Nov): after a click on 24 h, the pill reached 24 h over the fading 1 h
plot, then the totals read "—" until the 24 h read came back.

Offscreen fixture renders from `BrainBarRangeSwitchWaitTests.testRangeSwitchFrames`
(`BRAINBAR_W357_FRAMES_DIR`, `BRAINBAR_W357_FRAMES_PREFIX`). The store has read only the 1 h wave; the 24 h read is
held by a gate the test opens between f1 and f2. `before` = origin/main 8baabb0c7 sources with a test-only seam
(`chartRange` = `range`, never waiting); `after` = this branch.

- f0: 1 h at rest.
- f1: the pill has arrived on 24 h (store `range` = 24 h) and the 24 h read is still held. This is the stretch the
  M1 recording showed (about a second on the M1).
- f2: the 24 h wave is here.

`frames-dark.png`, `frames-light.png`: rows before / after, columns f0 / f1 / f2.

Measured per frame. "Plot ink" counts pixels in the plot more than 24 levels off the card colour (every 2nd pixel
on a 2x render). "Mean diff" is their mean channel difference, which stands in for the plot's opacity.

| frame | appearance | pill | chart range | waiting | header totals (saved) | plot ink px | plot mean diff |
|---|---|---|---|---|---|---|---|
| before-f0-1h-rest-dark | dark | 1 h | 1 h | false | 60 | 39623 | 0.608 |
| before-f1-pill-24h-read-held-dark | dark | 24 h | 24 h | false | — | 365 | 0.509 |
| before-f2-24h-wave-here-dark | dark | 24 h | 24 h | false | 1440 | 39623 | 0.608 |
| before-f0-1h-rest-light | light | 1 h | 1 h | false | 60 | 39085 | 0.429 |
| before-f1-pill-24h-read-held-light | light | 24 h | 24 h | false | — | 365 | 0.577 |
| before-f2-24h-wave-here-light | light | 24 h | 24 h | false | 1440 | 39085 | 0.429 |
| after-f0-1h-rest-dark | dark | 1 h | 1 h | false | 60 | 39623 | 0.608 |
| after-f1-pill-24h-read-held-dark | dark | 24 h | 1 h | true | 60 | 36673 | 0.289 |
| after-f2-24h-wave-here-dark | dark | 24 h | 24 h | false | 1440 | 39623 | 0.608 |
| after-f0-1h-rest-light | light | 1 h | 1 h | false | 60 | 39085 | 0.429 |
| after-f1-pill-24h-read-held-light | light | 24 h | 1 h | true | 60 | 35805 | 0.172 |
| after-f2-24h-wave-here-light | light | 24 h | 24 h | false | 1440 | 39085 | 0.429 |

Before f1: totals "—" and an empty 24 h plot (365 ink px, just the baseline), under a 24 h pill.
After f1: the 1 h plot, 1 h totals (60) and 1 h axis stay, dimmed (mean diff 0.608 to 0.289 dark, 0.429 to 0.172
light), so the 24 h pill never sits over an unmarked 1 h chart. f2 is the same on both sides.
