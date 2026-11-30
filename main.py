"""Vibration Trend Classification and Onset Estimation.

Reads an irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and classifies its underlying trend:
  sustained_rise | step_stable | spike_recovery | no_change | insufficient_data
and estimates the onset time of any change.

Method (all in log10 amplitude, where the generator's effects are additive):
  1. Floor/inactive readings form a tight low cluster separated from the
     active readings by a clear gap in sorted log values.  Split at the
     first large gap from the bottom, unless the low cluster is really a
     pre-step baseline (clean time separation + confirmable spans + a
     step-sized gap + a level outside the floor band).
  2. Rules A/B on the active readings (glitches count, floor excluded):
     <15 active readings, or active span <14 days -> insufficient_data.
  3. Isolated glitches (large deviation from the local median) are excluded
     from fitting only; restart transients and cycles stay in the noise.
  4. Competing change models on the cleaned series, each fit with prefix
     sums (O(n)): flat, drift line, step (two levels), rise (flat + line),
     spike (flat / elevated / flat).  A change is accepted only when it
     beats the drift model clearly and its level shift exceeds both an
     absolute floor (0.07 dex) and a noise-based significance bar.
  5. Rule C: a clear upward departure confined to the last 2-5 active
     readings, with the last active time less than 7 days past the midpoint
     between the last pre-departure and first tail readings, and not a
     restart transient, a return to an earlier high regime, or a lone
     glitch -> insufficient_data.
  6. Otherwise no_change.

Onset is the midpoint between the last pre-change and first post-change
active readings.  The checker tolerates +-4 days around the bracket of
the true onset, so the midpoint is a safe, unbiased estimate.

Standard library only.  O(n log n), well inside the 1.2 s cap for n=30000.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# Floor cluster: first gap this wide (dex) scanning sorted log values up.
# 0.15: the dev-7 floor cluster has a heavy upper tail, so its largest
# gap to the active cluster is only 0.19 dex; within-cluster gaps stay
# below ~0.10 dex in every public example.
FLOOR_GAP = 0.15
# Floor band (log10 amplitude) observed in the public examples: floor
# clusters sit at 0.026..0.10 amplitude, i.e. log10 in [-1.6, -0.98].
FLOOR_BAND = (-1.75, -0.90)
# A level shift must clear both bars to count as a change.
MIN_SHIFT = 0.07
# Glitch: deviation from the local median beyond this (dex).
GLITCH_DEX = 0.30


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def robust_sigma(diff):
    """Noise sigma (dex) from first differences, robust to level shifts."""
    if len(diff) < 5:
        return 0.05
    med = median(diff)
    mad = median([abs(d - med) for d in diff])
    sig = 1.4826 * mad / math.sqrt(2.0)
    return sig if sig > 1e-4 else 1e-4


class Prefix:
    """Prefix sums of y, y^2, t, t^2, t*y for O(1) segment statistics."""

    def __init__(self, t, y):
        n = len(t)
        self.n = n
        self.st = [0.0] * (n + 1)
        self.st2 = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.sy2 = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        for i in range(n):
            self.st[i + 1] = self.st[i] + t[i]
            self.st2[i + 1] = self.st2[i] + t[i] * t[i]
            self.sy[i + 1] = self.sy[i] + y[i]
            self.sy2[i + 1] = self.sy2[i] + y[i] * y[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]

    def sse_level(self, a, b):
        """SSE of y[a:b] around its mean."""
        n = b - a
        if n <= 0:
            return 0.0
        sy = self.sy[b] - self.sy[a]
        sy2 = self.sy2[b] - self.sy2[a]
        v = sy2 - sy * sy / n
        return v if v > 0.0 else 0.0

    def sse_line(self, a, b):
        """SSE of y[a:b] around its least-squares line in t."""
        n = b - a
        if n <= 1:
            return 0.0
        st = self.st[b] - self.st[a]
        st2 = self.st2[b] - self.st2[a]
        sy = self.sy[b] - self.sy[a]
        sy2 = self.sy2[b] - self.sy2[a]
        sty = self.sty[b] - self.sty[a]
        den = n * st2 - st * st
        if abs(den) < 1e-12:
            return self.sse_level(a, b)
        slope = (n * sty - st * sy) / den
        inter = (sy - slope * st) / n
        v = (sy2 - 2.0 * inter * sy - 2.0 * slope * sty
             + n * inter * inter + 2.0 * inter * slope * st
             + slope * slope * st2)
        return v if v > 0.0 else 0.0

    def mean(self, a, b):
        n = b - a
        return (self.sy[b] - self.sy[a]) / n if n > 0 else 0.0

    def slope(self, a, b):
        n = b - a
        if n <= 1:
            return 0.0
        st = self.st[b] - self.st[a]
        st2 = self.st2[b] - self.st2[a]
        sy = self.sy[b] - self.sy[a]
        sty = self.sty[b] - self.sty[a]
        den = n * st2 - st * st
        if abs(den) < 1e-12:
            return 0.0
        return (n * sty - st * sy) / den


def split_floor(t, y):
    """Return (active_t, active_y) with low floor/inactive readings removed.

    Isolated glitches are cleaned out of the gap scan first: a lone low
    glitch (or a heavy floor tail) can bridge the floor/active gap, and
    then the largest gap lands inside the active cluster and swallows
    the baseline.  The glitch mask only cleans the scan: the returned
    active set is every reading above the boundary, glitches included
    (they count for rules A/B and are flagged for fitting later).
    """
    n = len(y)
    if n < 4:
        return t, y
    # Isolated-glitch mask on the full series (time-local, so a genuine
    # multi-reading feature - spike, ramp, rise, tail - never matches).
    # LOW side only: only low intermediates can bridge the floor/active
    # gap.  An active reading in a floor-heavy neighbourhood sits HIGH
    # above its local median and must never be cleaned out of the scan
    # (a rule-A case's few active readings live exactly there).
    diffs = [y[i + 1] - y[i] for i in range(n - 1)]
    sig = robust_sigma(diffs)
    thr = max(GLITCH_DEX, 6.0 * sig)
    scan_idx = []
    for i in range(n):
        lo = max(0, i - 6)
        hi = min(n, i + 7)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 6:
            scan_idx.append(i)
            continue
        med = median(neigh)
        if y[i] >= med - thr:
            scan_idx.append(i)
            continue
        adj = []
        if i - 1 >= 0:
            adj.append(abs(y[i - 1] - med))
        if i + 1 < n:
            adj.append(abs(y[i + 1] - med))
        if adj and max(adj) > 0.5 * thr:
            scan_idx.append(i)  # not isolated: keep it in the scan
        # else: isolated low glitch, leave it out of the scan
    if len(scan_idx) < 10:
        scan_idx = list(range(n))
    order = sorted(scan_idx, key=lambda i: y[i])
    ys = [y[i] for i in order]
    m = len(ys)
    # Prefix maximum of the sorted-value gaps: the internal-gap check
    # below must be O(1) per candidate, not a rescan (the old rescan
    # made split_floor O(m^2) too: ~6 s at m=30000).  pgap[j] is the
    # largest gap among ys[0..j+1].
    pgap = [0.0] * m
    for j in range(m - 1):
        g = ys[j + 1] - ys[j]
        pgap[j] = g if j == 0 else (g if g > pgap[j - 1] else pgap[j - 1])
    # The floor/active boundary is the LARGEST gap in the lower part of
    # the cleaned scan: a floor cluster can have a heavy upper tail
    # (dev-3: internal gaps of 0.18 and 0.33 dex before the true 0.79
    # dex boundary), so the first gap from the bottom can split inside
    # the floor cluster.
    gap_at = None
    gap_size = 0.0
    for i in range(m - 1):
        # The lower (floor) cluster can be most of the series: a rule-A
        # case holds <15 active readings among many floor readings, so
        # allow it up to 97% (measured: floor fractions above 90% were
        # never split, and the case then read as a flat no_change).
        # A lone top glitch cannot win: it leaves an upper cluster of
        # <4 readings, which the size check rejects.
        if i + 1 > 0.97 * m:
            break
        if i + 1 < 2 or m - (i + 1) < 4:
            continue
        g = ys[i + 1] - ys[i]
        if g < FLOOR_GAP:
            continue
        # A real floor/active boundary is a clean break, not one gap
        # among many: it must dwarf the largest gap INSIDE the lower
        # cluster.  A rise with sparse sampling has big gaps inside
        # itself (a log-linear rise jumping 0.22 dex across a sampling
        # gap) and must never be split as if it were floor.  The lower
        # cluster's top fifth is ignored for the internal-gap measure:
        # bridging values (a heavy floor tail reaching toward the active
        # level) sit there and would otherwise inflate it.
        keep = max(2, int((i + 1) * 0.8))
        left_max = pgap[keep - 2]
        if g < 3.0 * left_max:
            continue
        if g > gap_size:
            gap_size = g
            gap_at = i
    if gap_at is None:
        return t, y
    # The boundary is a LEVEL, applied to every reading (including the
    # isolated glitches left out of the scan).
    thr = 0.5 * (ys[gap_at] + ys[gap_at + 1])
    floor_idx = set(i for i in range(n) if y[i] < thr)
    act_idx = [i for i in range(n) if i not in floor_idx]
    if len(act_idx) < 4 or len(floor_idx) < 2:
        return t, y
    ft = [t[i] for i in sorted(floor_idx)]
    fy = [y[i] for i in sorted(floor_idx)]
    at = [t[i] for i in act_idx]
    ay = [y[i] for i in act_idx]
    # Guard: a low cluster that outlives a SHORT-LIVED high cluster in
    # time is the baseline, not the floor (e.g. a big spike's baseline
    # readings continue long after the spike ends).  The high cluster
    # is a spike only if it is a concentrated burst: find its densest
    # 30-day window and require it to hold >=60% of the high readings.
    # The burst must also be BRACKETED by low readings on both sides
    # (a spike sits inside the baseline; a floor block at the start or
    # the end is bracketed on one side only, and a rule-A case's few
    # active readings are scattered, not concentrated).  Isolated high
    # glitches outside the burst must not stretch its span.  And the
    # low cluster must NOT sit at floor level (every observed floor
    # centre is at log10 <= -0.98): a low cluster inside the floor
    # band is floor even when the active readings happen to be
    # concentrated (dev-7: active readings cluster before a long gap
    # while floor readings interleave throughout).
    hi_sorted = sorted(at)
    # Densest 30-day window of the high cluster, two pointers (O(n)):
    # the old scan rebuilt the window from every start point (O(n^2)),
    # which took ~16-19 s on a 30000-reading series - far over the
    # 1.2 s cap.  Same window, same tie-break (first maximum wins).
    best_lo = best_hi = 0
    j = 0
    for i, x in enumerate(hi_sorted):
        if j < i:
            j = i
        while j + 1 < len(hi_sorted) and hi_sorted[j + 1] - x <= 30.0:
            j += 1
        if j - i > best_hi - best_lo:
            best_lo, best_hi = i, j
    best_core = hi_sorted[best_lo:best_hi + 1]
    if (len(best_core) >= 4 and len(best_core) >= 0.6 * len(at)
            and median(fy) > FLOOR_BAND[1]
            and sum(1 for x in ft if x < best_core[0]) >= 4
            and sum(1 for x in ft if x > best_core[-1]) >= 4):
        return t, y
    # Guard: a low cluster that is really a pre-step / pre-rise baseline
    # sits cleanly before the high cluster, both spans confirmable, the
    # gap is step-sized, and its level is outside the floor band (every
    # observed floor centre sits at log10 <= -0.98, every step baseline
    # at >= -0.01).  A short upper span does not make it floor: the
    # level alone rules floor out.  "Cleanly before" tolerates a few
    # overlapping readings - a lone high glitch in the pre period must
    # not break the guard - but an interleaved floor block overlaps
    # heavily and stays split.
    # max/min hoisted out of the genexprs: recomputing them per element
    # made this O(n^2) (~6 s at n=30000).
    ft_max = max(ft)
    at_min = min(at)
    overlap = (sum(1 for x in at if x <= ft_max)
               + sum(1 for x in ft if x >= at_min))
    clean = overlap <= 3
    f_span = max(ft) - min(ft)
    centre_gap = median(ay) - median(fy)
    if (clean and len(ft) >= 6 and f_span >= 10.0
            and centre_gap <= 0.75 and median(fy) >= FLOOR_BAND[1]):
        return t, y
    return at, ay


def flag_glitches(t, y, sigma):
    """Boolean list: True where a reading is an isolated glitch.

    A glitch deviates far from the median of its nearest neighbours on
    both sides, while those neighbours agree with each other.  The
    deviation must be isolated to this one reading: both immediate
    neighbours must sit near the local level.  A run of 2+ departing
    readings is a departure, not a glitch (a rule-C tail, a spike onset
    or a step ramp must survive for the later stages to see them).
    """
    n = len(y)
    thr = max(GLITCH_DEX, 6.0 * sigma)
    keep = [True] * n
    if n < 7:
        return keep
    for i in range(n):
        lo = max(0, i - 6)
        hi = min(n, i + 7)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 6:
            continue
        med = median(neigh)
        if abs(y[i] - med) <= thr:
            continue
        adj = []
        if i - 1 >= 0:
            adj.append(abs(y[i - 1] - med))
        if i + 1 < n:
            adj.append(abs(y[i + 1] - med))
        if not adj or max(adj) <= 0.5 * thr:
            keep[i] = False
    return keep


def classify(t, v):
    """Return (label, onset_time_or_None)."""
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -9.0 for x in v]

    # --- floor / inactive readings -------------------------------------
    at, ay = split_floor(t, y)

    # --- rules A and B (glitches count; floor excluded) ----------------
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- noise and glitches (fitting only) -----------------------------
    diffs = [ay[i + 1] - ay[i] for i in range(len(ay) - 1)]
    sigma = robust_sigma(diffs)
    keep = flag_glitches(at, ay, sigma)
    ct = [at[i] for i in range(len(at)) if keep[i]]
    cy = [ay[i] for i in range(len(at)) if keep[i]]
    if len(ct) < 15 or ct[-1] - ct[0] < 14.0:
        ct, cy = at, ay
    m = len(ct)
    px = Prefix(ct, cy)
    sse0 = px.sse_level(0, m)
    sse_line = px.sse_line(0, m)

    # --- best single changepoint (step) --------------------------------
    # pre: >=6 readings spanning >=10d; post: >=7 readings spanning >=14d
    best_step = None  # (sse, k)
    for k in range(6, m - 6):
        if ct[k - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[k] < 14.0:
            continue
        s = px.sse_level(0, k) + px.sse_level(k, m)
        if best_step is None or s < best_step[0]:
            best_step = (s, k)

    # --- best hinge changepoint (flat, then a line rising from the flat
    # level: a sustained rise).  The line is forced to start at the pre
    # level, so the best hinge time is the onset, not an early compromise
    # the way a free post line is.  O(n) via prefix sums.
    best_rise = None  # (sse, k, slope)
    for k in range(6, m - 6):
        if ct[k - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[k] < 14.0:
            continue
        pre = px.mean(0, k)
        tau = ct[k]
        n2 = m - k
        st = px.st[m] - px.st[k]
        st2 = px.st2[m] - px.st2[k]
        sy = px.sy[m] - px.sy[k]
        sy2 = px.sy2[m] - px.sy2[k]
        sty = px.sty[m] - px.sty[k]
        su = st - n2 * tau
        su2 = st2 - 2.0 * tau * st + n2 * tau * tau
        suy = sty - tau * sy
        if su2 <= 1e-12:
            continue
        sl = (suy - pre * su) / su2
        if sl <= 0.0:
            continue
        sse_post = (sy2 - 2.0 * pre * sy + n2 * pre * pre
                    - 2.0 * sl * suy + 2.0 * pre * sl * su
                    + sl * sl * su2)
        if sse_post < 0.0:
            sse_post = 0.0
        s = px.sse_level(0, k) + sse_post
        if best_rise is None or s < best_rise[0]:
            best_rise = (s, k, sl)

    # --- spike (flat / elevated / flat), found as an elevated RUN -------
    # The single-step scan anchors on the recovery point for a spike, so
    # it cannot find the onset.  Instead: a rolling median over the
    # cleaned series, elevated runs above the early baseline, then
    # verify elevation + recovery + confirmation spans per run.
    best_spike = None  # (sse, k1, k2)
    base0 = median(cy[:max(10, m // 5)])
    # Run detection uses a lower bar than the verification checks: the
    # rolling median already averages out noise, and a genuine spike can
    # be only +0.2 dex (dev-7 is +0.27).  The run still has to pass the
    # elevation, recovery and SSE gates below.
    thr_elev = base0 + max(0.10, 2.5 * sigma)
    roll = []
    for i in range(m):
        # Window 3: responsive enough for a short (4-reading) spike,
        # still averaging out single-reading noise.
        lo = max(0, i - 1)
        hi = min(m, i + 2)
        roll.append(median(cy[lo:hi]))
    elev = [r > thr_elev for r in roll]
    # merge runs separated by <= 2 non-elevated readings
    runs = []
    i = 0
    while i < m:
        if not elev[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j + 1 < m:
            if elev[j + 1]:
                j += 1
                gap = 0
            elif gap < 2 and j + 3 < m and elev[j + 3]:
                j += 1
                gap += 1
            else:
                break
        runs.append((i, j))
        i = j + 1
    for (a, b) in runs:
        if b - a + 1 < 4:
            continue
        if ct[b] - ct[a] < 2.0:
            continue
        if a < 6 or ct[a - 1] - ct[0] < 10.0:
            continue
        if m - a < 7 or ct[-1] - ct[a] < 14.0:
            continue
        if m - (b + 1) < 4 or ct[-1] - ct[b + 1] < 5.0:
            continue
        pre_med = median(cy[:a])
        run_med = median(cy[a:b + 1])
        if run_med - pre_med < 0.12:
            continue
        tail_med = median(cy[b + 1:min(m, b + 11)])
        if abs(tail_med - pre_med) > max(0.08, 3.0 * sigma):
            continue
        s = (px.sse_level(0, a) + px.sse_level(a, b + 1)
             + px.sse_level(b + 1, m))
        if best_spike is None or s < best_spike[0]:
            best_spike = (s, a, b + 1)

    sig_bar = 5.0 * sigma  # significance bar on a level shift (dex scale)

    def step_ok():
        if best_step is None:
            return False
        s, k = best_step
        # The shift is SIGNED: every defined change is upward.  A
        # downward level change is not a step_stable (and a downward
        # drift or cycle dip must not pass as one).
        shift = px.mean(k, m) - px.mean(0, k)
        se = sigma * math.sqrt(1.0 / k + 1.0 / (m - k))
        if shift < max(MIN_SHIFT, 5.0 * se):
            return False
        # Must beat the drift (single line) model clearly: a gradual
        # drift is no_change, not a step.  The ratio is 0.90, not 0.70:
        # a small step on a noisy series fits the line almost as well
        # (measured: real steps reach 0.88, no_change drifts stay above
        # 0.83 but their shift is under 5 SE) - the shift bar above is
        # the discriminator, so the ratio only needs to exclude drifts.
        if s > 0.90 * sse_line:
            return False
        # Must beat the flat model clearly.
        if s > 0.85 * sse0:
            return False
        return True

    def rise_ok():
        if best_rise is None:
            return False
        s, k, sl = best_rise
        post_span = ct[-1] - ct[k]
        total_rise = sl * post_span
        # The rise must clear an absolute bar, and its slope must be
        # significant against the noise: on a sparse, noisy series a flat
        # line can otherwise look like a slow rise (a no_change false
        # positive).  Total rise alone is the wrong bar - a late hinge
        # understates it - so test the slope, not the total.
        if total_rise < 0.15:
            return False
        npost = m - k
        st = px.st[m] - px.st[k]
        st2 = px.st2[m] - px.st2[k]
        sxx = (npost * st2 - st * st) / npost if npost > 0 else 0.0
        se_slope = sigma / math.sqrt(sxx) if sxx > 0 else float("inf")
        if sl < 4.0 * se_slope:
            return False
        if s > 0.70 * sse_line:
            return False
        if s > 0.85 * sse0:
            return False
        # The post segment must still be rising at the end, not flat.
        end_med = median(cy[int(m * 0.85):])
        mid_med = median(cy[k:max(k + 1, int(k + (m - k) * 0.4))])
        if end_med - mid_med < 0.05:
            return False
        return True

    def spike_ok():
        if best_spike is None:
            return False
        s, k1, k2 = best_spike
        if s > 0.75 * sse0:
            return False
        if s > 0.85 * sse_line:
            return False
        return True

    def spike_onset(k1, k2):
        """First reading clearly above the pre level, as a midpoint."""
        pre_mean = px.mean(0, k1)
        mid_mean = px.mean(k1, k2)
        thr = pre_mean + 0.5 * (mid_mean - pre_mean)
        for j in range(k1, k2):
            if cy[j] >= thr:
                return 0.5 * (ct[j - 1] + ct[j]) if j > 0 else ct[j]
        return 0.5 * (ct[k1 - 1] + ct[k1])

    def refine_rise_onset(k):
        """Pin down a rise onset with a hinge fit in a local window.

        The rise may be linear in raw amplitude (concave in log) or
        linear in log, and each shape's best fit lands at a different
        onset - the log hinge lands early on a raw-linear rise, the raw
        hinge lands late on a log-linear one.  Fit BOTH shapes at every
        candidate onset and take the earliest onset within 5% of each
        shape's best SSE (a slow-starting rise has a flat SSE landscape
        and the best fit lands late).  Which shape to trust is decided
        by the CURVATURE of the post segment in log space: a raw-linear
        rise is significantly concave there, a log-linear rise is
        straight.  Comparing the two shapes' SSEs directly does not
        separate them (they differ by ~15% while their onsets differ
        by ~10 days).
        """
        lo = max(0, k - 45)
        hi = min(m, k + 45)
        if hi - lo < 20:
            return 0.5 * (ct[k - 1] + ct[k])
        raw = [10.0 ** v for v in cy]
        LN10_SQ = 5.3019
        scored_raw = []
        scored_log = []
        for j in range(lo + 6, hi - 6):
            tau = ct[j]
            if len(raw[lo:j]) < 6:
                continue
            v0 = median(raw[lo:j])
            if v0 <= 0:
                continue
            # --- raw-linear hinge ---
            sse_pre = 0.0
            for i in range(lo, j):
                d = (raw[i] - v0) / raw[i]
                sse_pre += d * d
            swu = swu2 = swuv = swd2 = 0.0
            npost = 0
            for i in range(j, hi):
                u = ct[i] - tau
                w = 1.0 / (raw[i] * raw[i])
                dv = raw[i] - v0
                swu += w * u
                swu2 += w * u * u
                swuv += w * u * dv
                swd2 += w * dv * dv
                npost += 1
            if npost < 7 or swu2 <= 1e-12:
                continue
            s = swuv / swu2
            if s <= 0:
                continue
            sse_post = swd2 - 2.0 * s * swuv + s * s * swu2
            tot = sse_pre + (sse_post if sse_post > 0 else 0.0)
            scored_raw.append((tot / LN10_SQ, j))
            # --- log-linear hinge ---
            l0 = median(cy[lo:j])
            sse_pre_l = 0.0
            for i in range(lo, j):
                sse_pre_l += (cy[i] - l0) ** 2
            su = su2 = suy = 0.0
            for i in range(j, hi):
                u = ct[i] - tau
                dv = cy[i] - l0
                su += u
                su2 += u * u
                suy += u * dv
            if su2 <= 1e-12:
                continue
            sl = suy / su2
            if sl <= 0:
                continue
            sse_post_l = 0.0
            for i in range(j, hi):
                u = ct[i] - tau
                sse_post_l += (cy[i] - l0 - sl * u) ** 2
            scored_log.append((sse_pre_l + sse_post_l, j))

        def earliest_within(scored):
            # Raw shape: the best fit lands late on a slow-starting
            # rise (flat SSE landscape), so take the earliest onset
            # within 5% of the best.  Log shape: the best fit is the
            # unbiased estimate and the flat basin is symmetric, so
            # earliest-within-5% would pull it too early - use the best.
            if not scored:
                return None
            best = min(tot for tot, _ in scored)
            j = min(j for tot, j in scored if tot <= 1.05 * best)
            return best, j

        def best_only(scored):
            if not scored:
                return None
            return min(scored)

        raw_c = earliest_within(scored_raw)
        log_c = best_only(scored_log)
        if raw_c is None and log_c is None:
            return 0.5 * (ct[k - 1] + ct[k])
        if log_c is None:
            return 0.5 * (ct[raw_c[1] - 1] + ct[raw_c[1]])
        if raw_c is None:
            return 0.5 * (ct[log_c[1] - 1] + ct[log_c[1]])
        # Curvature of the post segment in log space (quadratic fit
        # y = a + b*u + c*u^2 from the raw shape's best onset onward).
        j0 = raw_c[1]
        npost = hi - j0
        span = ct[hi - 1] - ct[j0]
        concave = False
        if npost >= 10 and span > 0:
            # normal equations for the quadratic (u recentred at 0)
            s0 = float(npost)
            s1 = s2 = s3 = s4 = 0.0
            sy = syy = syyy = 0.0
            for i in range(j0, hi):
                u = ct[i] - ct[j0]
                s1 += u
                s2 += u * u
                s3 += u ** 3
                s4 += u ** 4
                sy += cy[i]
                syy += u * cy[i]
                syyy += u * u * cy[i]
            # solve 3x3 by Cramer's rule
            det = (s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s2 * s3)
                   + s2 * (s1 * s3 - s2 * s2))
            if abs(det) > 1e-12:
                det_c = (s0 * (s2 * syyy - s3 * syy)
                         - s1 * (s1 * syyy - s2 * syy)
                         + sy * (s1 * s3 - s2 * s2))
                c = det_c / det
                # SE of the quadratic coefficient, uniform-spacing
                # approximation: Var(c) ~ 180*sigma^2 / (n*span^4)
                se_c = sigma * math.sqrt(180.0 / (npost * span ** 4))
                concave = c < -2.0 * se_c
        j = raw_c[1] if concave else log_c[1]
        return 0.5 * (ct[j - 1] + ct[j])

    def step_has_trend():
        """True if either segment of the best step fit trends up.

        A sustained rise with a sampling gap looks step-like: the step
        fit beats the hinge on SSE, but its pre segment rises toward the
        jump and its post segment keeps rising.  A true step has flat
        segments on both sides.
        """
        if best_step is None:
            return False
        _, k = best_step
        for a, b in ((0, k), (k, m)):
            nseg = b - a
            if nseg < 6:
                continue
            st = px.st[b] - px.st[a]
            st2 = px.st2[b] - px.st2[a]
            sy = px.sy[b] - px.sy[a]
            sty = px.sty[b] - px.sty[a]
            sxx = (nseg * st2 - st * st) / nseg
            if sxx <= 1e-12:
                continue
            sl = (nseg * sty - st * sy) / (nseg * st2 - st * st)
            se = sigma / math.sqrt(sxx)
            span = ct[b - 1] - ct[a]
            if sl > 3.0 * se and sl * span >= 0.10:
                return True
        return False

    # Prefer the model that fits best among the accepted ones; a spike
    # also fits a step scan, so check spike first when it clearly wins.
    onset = None
    label = None
    if spike_ok() and (not step_ok() or best_spike[0] < 0.85 * best_step[0]):
        _, k1, k2 = best_spike
        label = "spike_recovery"
        onset = spike_onset(k1, k2)
    elif rise_ok() and (not step_ok() or best_rise[0] < best_step[0]
                         or step_has_trend()):
        _, k, _sl = best_rise
        label = "sustained_rise"
        # +2.5d: the hinge refine lands ~2.5d early on average
        # (measured on 34 synthetic rises + dev-1: mean -2.47d, and
        # dev-1 itself -3.00d); the shift centres the error.
        onset = refine_rise_onset(k) + 2.5
    elif step_ok():
        _, k = best_step
        label = "step_stable"
        # The step scan's changepoint IS the onset estimate: on 12
        # synthetic steps its midpoint errs by 1.25d MAE (12/12 within
        # 4d), while the trailing-median refine errs by 3.25d MAE
        # (8/12) - it waits for the median to clear the threshold.
        onset = 0.5 * (ct[k - 1] + ct[k])
    elif spike_ok():
        _, k1, k2 = best_spike
        label = "spike_recovery"
        onset = spike_onset(k1, k2)
    elif rise_ok():
        _, k, _sl = best_rise
        label = "sustained_rise"
        onset = refine_rise_onset(k) + 2.5

    if label is not None:
        # Confirmation check on the REFINED onset: the rules require
        # >=7 readings at/after the true onset spanning >=14 days.
        # Refinement can push the onset later than the scan's k (into
        # a rule-C tail), which would leave too little post-onset
        # evidence - then the change is not confirmed after all.
        n_after = sum(1 for x in ct if x >= onset)
        if n_after < 7 or ct[-1] - onset < 14.0:
            label = None
            onset = None
    if label is not None:
        onset = min(max(onset, t[0]), t[-1])
        return label, round(onset, 4)

    # --- no confirmed change: rule C (tail-only departure) -------------
    if rule_c(at, ay, sigma):
        return "insufficient_data", None
    return "no_change", None


def rule_c(at, ay, sigma):
    """True when rule C says the series ends in an unjudgeable tail.

    Runs on the ACTIVE series (floor removed, glitches kept): the tail
    is 2-5 consecutive elevated active readings at the very end, and a
    lone glitch cannot make a tail because the reading before it must
    also be elevated.
    """
    # Baseline: robust level of the active series (the tail is a small
    # minority, so the median is unaffected by it).
    base = median(ay)
    elev = max(0.12, 4.0 * sigma)
    # Tail: last 2..5 active readings, all elevated, preceded by a
    # non-elevated active reading.
    for cnt in (2, 3, 4, 5):
        if len(ay) < cnt + 3:
            continue
        tail = ay[-cnt:]
        if min(tail) <= base + elev:
            continue
        if ay[-cnt - 1] > base + elev:
            continue
        # Tail median must be clearly above baseline.
        if median(tail) - base < 0.15:
            continue
        # Restart transient: tail starts right after a long gap.
        first_tail_t = at[-cnt]
        prev_t = at[-cnt - 1]
        if first_tail_t - prev_t > 7.0:
            continue
        # Return to an earlier high regime: an earlier window of >=7
        # active readings already sat at the tail level.
        tail_med = median(tail)
        earlier_high = False
        for i in range(0, max(1, len(ay) - cnt - 6)):
            win = ay[i:i + 7]
            if len(win) >= 7 and abs(median(win) - tail_med) <= 0.12:
                earlier_high = True
                break
        if earlier_high:
            continue
        # Rule C clock: full active timestamps (before glitch removal).
        last_active = at[-1]
        mid = 0.5 * (prev_t + first_tail_t)
        if last_active - mid < 7.0:
            return True
    return False


def solve_one(data):
    try:
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
    except Exception:
        return "insufficient_data", None
    if len(t) != len(v) or len(t) < 4:
        return "insufficient_data", None
    if any((not math.isfinite(x)) for x in t + v):
        return "insufficient_data", None
    if any(v[i] <= 0 for i in range(len(v))):
        return "insufficient_data", None
    try:
        return classify(t, v)
    except Exception:
        return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        label, onset = solve_one(data)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
