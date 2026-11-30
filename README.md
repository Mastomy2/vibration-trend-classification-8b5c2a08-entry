# Vibration Trend Classification and Onset Estimation

[![make.fun competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Mastomy2/vibration-trend-classification-8b5c2a08-entry/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Mastomy2/vibration-trend-classification-8b5c2a08-entry/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python 3 standard-library-only classifier for vibration-monitoring time
series. Given `timestamps` (elapsed days) and `values` (positive vibration
amplitudes), it reports the trend label — `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data` — and, for a change,
the estimated onset time.

## How it works

All fitting is done in log10 amplitude, where the generator's noise is
additive:

- **Floor separation** — inactive periods log a tight low cluster of floor
  readings. The floor/active boundary is the largest value gap (≥0.15 dex)
  that dwarfs the gaps inside the lower cluster, so a sparse rise is never
  mistaken for floor. Two guards keep genuine structure: a concentrated
  high burst bracketed by the low level (a spike, not floor) and a low
  cluster sitting cleanly before the high one at a non-floor level (a
  pre-step baseline, not floor).
- **Insufficient data** — rules A (<15 active readings), B (active span
  <14 days), and C (a clear departure only in the last 2–5 readings, judged
  on the active series with glitches kept) are checked first.
- **Change models** — flat / single drift line / step (two levels) / log
  hinge (flat then rising) / spike (elevated run with recovery), each
  fitted with O(n) prefix sums. A change must beat the drift and flat
  models, clear a noise-based significance bar, and leave ≥7 readings
  spanning ≥14 days after the refined onset. A step whose segments trend
  is re-read as a rise.
- **Onset** — steps use the step scan's changepoint itself (the
  trailing-median refine waited for the median to clear the threshold
  and landed late); rises fit raw-linear and log-linear hinges in a
  local window, pick by the post-segment curvature (raw-linear rises
  are concave in log), and shift +2.5 days, because the hinge refine
  lands ~2.5 days early on average (measured on synthetic rises and
  the dev-1 example); spikes use the first reading halfway to the run
  level. Isolated sensor glitches are flagged by a neighbour-median test
  and excluded from fitting only — they still count for rules A/B.
- **Temporary effects** — inactive gaps, restart transients, recurring
  operating levels, daily/weekly cycles and heavy-tailed noise are
  handled by the floor split, the glitch flagger and the robust (median /
  MAD) statistics throughout.

## Running it

`main.py` reads one JSON line per `.in` file from `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line per matching `.out` file to
`MAKEFUN_OUTPUT_DIR` (default `/output`):

```json
{"label": "step_stable", "onset_time": 74.088}
```

No third-party dependencies; runs in ~45 ms per dev case and ~0.3 s on a
30,000-reading series (1.2 s cap) — the floor split is O(n) throughout
(two-pointer densest window, prefix-max gaps, hoisted max/min), so a
large series never times out.

## Files

- `main.py` — the whole entry point.
- `LICENSE` — MIT.
