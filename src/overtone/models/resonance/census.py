"""Per-run census of narrow lines (violin modes) in the partial residual, outside the protected window.

Rule (all thresholds are settings; the significance threshold is derived, not tuned):
1. Spectrum: Welch with ``seg`` s Blackman-Harris segments (sidelobes < -92 dB, so a 1e8 x floor violin mode leaks
   nothing above threshold), 50 % overlap, using only segments whose samples are all usable (weight 1 after the fade:
   no protected, faded or end sample). Mean average of K segments.
2. Floor: running median over ``floor_hz`` Hz of that spectrum, divided by the median bias of the Gamma(K_eff)
   distribution (so that z = P / floor has mean 1 on noise). z ~ Gamma(K_eff) / K_eff on noise, K_eff = K / 1.06
   (Blackman-Harris, 50 % overlap; checked on white noise in the tests).
3. Significant bins: z above the level whose false-alarm probability over all searched bins is ``alpha``
   (Bonferroni: Gamma(K_eff) isf of alpha / n_bins). Bins inside an ``exclude`` band are dropped.
4. Groups: significant bins closer than ``merge`` Hz join a group; a group wider than ``max_span`` Hz is split at its
   widest internal gap (or, for a contiguous forest, at the lowest z between its lines) until every piece fits. A group's
   excess is sum(z - 1) df over its bins (Hz-eq of the floor); groups below ``min_excess`` are dropped (before splitting).
   Groups wider than ``max_group`` Hz whose centre lies outside ``forest_regions`` are broadband features (a hump
   of the floor, e.g. GW150914 H1 74-79 Hz, L1 15-16 Hz), not lines: dropped and reported in ``Census.broad``.
   Inside ``forest_regions`` (the violin families: dense forests of narrow modes) they are split as above.
5. Bands: each group padded by ``margin`` Hz (less where a neighbouring group is closer: bands never overlap; never
   into an ``exclude`` band), kind
   ``kind``. The modes inside a band are found and accepted by the fit (``build_cluster``).
6. Cost cap: bands are taken in decreasing excess until the estimated cost sum(fsd * T * (m + 1)^2), m the number of
   significant local maxima (capped at ``max_modes``), exceeds ``budget`` (in units of one single-mode 1 Hz-band fit,
   fsd = 1 Hz, m = 1, over 3840 s); the rest are reported as skipped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal.windows import blackmanharris
from scipy.stats import gamma as gamma_dist

ENBW_OVERLAP = 1.06     # variance inflation of a 50 %-overlap Blackman-Harris Welch average (K_eff = K / 1.06)


@dataclass
class CensusBand:
    lo: float
    hi: float
    excess: float          # Hz-eq of the floor in the census spectrum
    peaks: int             # significant local maxima
    cost: float            # estimated relative fit cost
    kept: bool             # inside the budget


@dataclass
class Census:
    bands: list[CensusBand]
    threshold: float       # z threshold (derived from alpha, K_eff, n_bins)
    k_segments: int
    n_bins: int
    seconds: float         # segment length
    broad: list = None     # (lo, hi, excess) of the dropped broadband groups (max_group)


def _bh_welch(x, w, fs, seg):
    L = int(round(seg * fs))
    win = blackmanharris(L)
    norm = fs * np.sum(win ** 2)
    acc, k = None, 0
    good = w >= 1.0
    # usable-run test per segment, vectorised with a cumulative sum of bad samples
    bad = np.concatenate([[0], np.cumsum(~good)])
    for s0 in range(0, len(x) - L + 1, L // 2):
        if bad[s0 + L] - bad[s0]:
            continue
        P = np.abs(np.fft.rfft(x[s0:s0 + L] * win)) ** 2
        acc = P if acc is None else acc + P
        k += 1
    if k == 0:
        raise ValueError("resonance census: no usable segment of the census length")
    f = np.fft.rfftfreq(L, 1 / fs)
    return f, 2 * acc / (k * norm), k


def census(x, w, fs, regions, exclude=(), seg=64.0, floor_hz=4.0, alpha=1e-3, merge=0.2, max_span=0.4,
           margin=0.15, min_excess=0.1, max_modes=8, budget=np.inf, T=None, max_group=np.inf,
           forest_regions=()) -> Census:
    f, P, K = _bh_welch(x, w, fs, seg)
    df = f[1] - f[0]
    keff = K / ENBW_OVERLAP
    med_bias = gamma_dist.median(keff) / keff
    floor = median_filter(P, size=int(floor_hz / df) | 1, mode="nearest") / med_bias
    z = P / floor
    sel = np.zeros(len(f), bool)
    for lo, hi in regions:
        sel |= (f >= lo) & (f <= hi)
    for lo, hi in exclude:
        sel &= ~((f >= lo) & (f <= hi))
    nb = int(sel.sum())
    thr = float(gamma_dist.isf(alpha / max(nb, 1), keff) / keff)
    sig = np.flatnonzero(sel & (z > thr))
    groups = []
    if len(sig):
        cur = [sig[0]]
        for j in sig[1:]:
            if (j - cur[-1]) * df <= merge and sel[cur[-1]:j + 1].all():
                cur.append(j)
            else:
                groups.append(np.array(cur)); cur = [j]
        groups.append(np.array(cur))
    pieces = []

    def split(g):
        """Split a group wider than max_span: at its widest internal gap if it has one (> 1 bin), else (a contiguous
        forest of lines) at the lowest z between the outer quarters, i.e. between two lines."""
        if (g[-1] - g[0]) * df <= max_span or len(g) < 4:
            pieces.append(g); return
        d = np.diff(g)
        if d.max() > 1:
            i = int(np.argmax(d))
        else:
            q = max(1, len(g) // 4)
            i = q + int(np.argmin(z[g[q:len(g) - q]]))
            i = min(max(i, 1), len(g) - 2)
        split(g[:i + 1]); split(g[i + 1:])

    broad = []
    for g in groups:
        exc_g = float(np.sum(z[g] - 1) * df)
        if exc_g < min_excess:                              # the excess test is on the whole group
            continue
        fc = 0.5 * (f[g[0]] + f[g[-1]])
        if (f[g[-1]] - f[g[0]]) > max_group and not any(lo <= fc <= hi for lo, hi in forest_regions):
            broad.append((float(f[g[0]]), float(f[g[-1]]), exc_g))
            continue
        split(g)
    T = T if T is not None else len(x) / fs
    out = []
    lo_all = [f[g[0]] for g in pieces]
    hi_all = [f[g[-1]] for g in pieces]
    for i, g in enumerate(pieces):
        exc = float(np.sum(z[g] - 1) * df)
        left = margin if i == 0 else min(margin, 0.5 * (lo_all[i] - hi_all[i - 1]))
        right = margin if i == len(pieces) - 1 else min(margin, 0.5 * (lo_all[i + 1] - hi_all[i]))
        lo, hi = lo_all[i] - left, hi_all[i] + right
        # the padding never reaches into an excluded band (another model's line: the band's template would share
        # it, and the two would trade it between backfitting passes)
        for a, b in exclude:
            if a < hi and b > lo:
                if a >= hi_all[i]:
                    hi = min(hi, a)
                elif b <= lo_all[i]:
                    lo = max(lo, b)
        zz = z[g[0]:g[-1] + 1]
        pk = int(np.sum((zz[1:-1] > zz[:-2]) & (zz[1:-1] >= zz[2:]) & (zz[1:-1] > thr))) if len(zz) > 2 else 1
        m = min(max(pk, 1), max_modes)
        fsd = 1.0
        while hi - lo > 0.7 * fsd:
            fsd *= 2
        out.append(CensusBand(float(lo), float(hi), exc, m, fsd * T / 3840.0 * (m + 1) ** 2 / 4.0, False))
    spent = 0.0
    for b in sorted(out, key=lambda b: -b.excess):
        if spent + b.cost <= budget:
            b.kept = True
            spent += b.cost
    return Census(out, thr, K, nb, seg, broad)
