"""Per-run comb search: candidate (spacing, offset) pairs from the narrow lines of this segment.

The fold's presence test (model.py) decides whether a candidate is a comb; the search only has to propose
candidates precise enough to fold (spacing to ~0.1 / (k_max T), offset to << 1 / (2 T)). Rule:

1. Lines: the resonance census spectrum (64 s Blackman-Harris Welch over fully usable segments, 4 Hz running-median
   floor), bins above the Bonferroni threshold of ``alpha`` over the searched bins, local maxima at least
   ``min_gap`` bins apart, outside ``exclude``. The ``max_lines`` strongest are kept.
2. Each line's frequency is refined on the hour: the largest DFT bin of the usable data within +-1 census bin,
   then the peak of a 1/(8T)-step zoom DFT around it (precision ~1/(T SNR)).
3. Seeds: every pair of lines (f_i < f_j) closer than ``max_spacing`` Hz, spacing f_j - f_i. A seed grows by
   alternating a least-squares fit of (spacing, offset) to the matched lines and a re-match of every line within
   ``tol`` Hz of a predicted tooth, over a tooth range that doubles each round.
4. A candidate needs ``min_teeth`` matched lines, and at least ``min_fill`` of its teeth between its lowest and
   highest matched line must be matched (a comb's teeth are mostly visible; a spacing that only strings together
   a few lines of a lattice, e.g. 0.6 Hz across the L1 0.1 Hz grid, fills < 2 %); candidates are de-duplicated (the same teeth, or a spacing that is
   a multiple of a better candidate's with the same teeth) and ranked by matched lines; at most ``max_combs``.

Only fully usable samples are read (the caller passes the prepared, zeroed data and its usable mask), so a protected
sample cannot change the candidates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import gamma as gamma_dist


@dataclass
class Candidate:
    spacing: float
    offset: float            # in [0, spacing)
    teeth: int               # matched lines
    fmin: float
    fmax: float
    rms: float               # rms of the matched lines' offsets from their teeth (Hz)


def lines(z, use, fs, fmin, fmax, exclude=(), alpha=1e-3, seconds=64.0, floor_hz=4.0, min_gap=4, max_lines=400):
    """Refined frequencies (Hz) and census z of the narrow lines of the zeroed data ``z`` (``use``: usable)."""
    from overtone.models.resonance.census import ENBW_OVERLAP, _bh_welch
    f, P, K = _bh_welch(z, use.astype(float), fs, seconds)
    df = f[1] - f[0]
    keff = K / ENBW_OVERLAP
    floor = median_filter(P, size=int(floor_hz / df) | 1, mode="nearest") / (gamma_dist.median(keff) / keff)
    zz = P / np.where(floor > 0, floor, np.inf)
    sel = (f >= fmin) & (f <= fmax)
    for a, b in exclude:
        sel &= ~((f >= a) & (f <= b))
    thr = float(gamma_dist.isf(alpha / max(int(sel.sum()), 1), keff) / keff)
    cand = np.flatnonzero(sel & (zz > thr))
    peaks = []
    for j in cand[np.argsort(zz[cand])[::-1]]:
        if all(abs(j - p) >= min_gap for p in peaks):
            peaks.append(j)
        if len(peaks) >= max_lines:
            break
    peaks = np.sort(np.array(peaks, int))
    if not len(peaks):
        return np.array([]), np.array([])
    n = len(z)
    T = n / fs
    X = np.fft.rfft(z)
    out = []
    for j in peaks:
        k0 = int(round(f[j] * T))
        r = int(np.ceil(df * T))
        lo, hi = max(k0 - r, 1), min(k0 + r, len(X) - 2)
        k = lo + int(np.argmax(np.abs(X[lo:hi + 1])))
        # zoom DFT at k/T + m/(8T), m = -4..4, on the usable data (direct sum via phase-shifted FFT bins:
        # interpolate the DFT with the Dirichlet kernel of the nearest bins)
        fz = (k + np.arange(-4, 5) / 8.0) / T
        out.append(_zoom_peak(X, k, T, n, fz))
    return np.array(out), zz[peaks]


def _zoom_peak(X, k, T, n, fz, half=8):
    """Peak of |DFT|^2 at the frequencies fz near bin k, by band-limited (sinc) interpolation of the rfft bins
    k - half .. k + half; parabolic refinement of the best."""
    kk = np.arange(k - half, k + half + 1)
    kk = kk[(kk >= 0) & (kk < len(X))]
    d = fz[:, None] * T - kk[None, :]
    # periodic sinc (Dirichlet) for an n-point DFT, ~ sinc for n >> 1; phase factor of a half-sample shift
    W = np.sinc(d) * np.exp(-1j * np.pi * d * (n - 1) / n)
    A = np.abs(W @ X[kk]) ** 2
    i = int(np.argmax(A))
    step = fz[1] - fz[0]
    f = fz[i]
    if 0 < i < len(A) - 1:
        a, b, c = A[i - 1:i + 2]
        den = a - 2 * b + c
        if den < 0:
            f += 0.5 * (a - c) / den * step
    return float(f)


def _grow(F, i, j, tol, rounds=12):
    sp = F[j] - F[i]
    off = F[i]
    kmax = 2
    matched = None
    for _ in range(rounds):
        k = np.rint((F - off) / sp)
        ok = (np.abs(F - (off + k * sp)) < tol) & (np.abs(k) <= kmax)
        if ok.sum() < 2:
            return None
        A = np.c_[k[ok], np.ones(ok.sum())]
        (sp_new, off_new), *_ = np.linalg.lstsq(A, F[ok], rcond=None)
        if sp_new <= 0:
            return None
        sp, off = float(sp_new), float(off_new)
        new = frozenset(np.flatnonzero(ok))
        if new == matched and kmax > (F.max() - F.min()) / sp:
            break
        matched = new
        kmax *= 2
    k = np.rint((F - off) / sp)
    ok = np.abs(F - (off + k * sp)) < tol
    if ok.sum() < 2:
        return None
    A = np.c_[k[ok], np.ones(ok.sum())]
    (sp, off), *_ = np.linalg.lstsq(A, F[ok], rcond=None)
    res = F[ok] - (off + k[ok] * sp)
    return float(sp), float(off), frozenset(np.flatnonzero(ok)), float(np.sqrt(np.mean(res ** 2)))


def search(F, min_spacing=0.5, max_spacing=40.0, tol=2e-3, min_teeth=5, min_fill=0.25, max_combs=8, neighbours=12):
    """Comb candidates from refined line frequencies ``F`` (see the module docstring)."""
    F = np.sort(np.asarray(F, float))
    found = {}
    for i in range(len(F)):
        for j in range(i + 1, min(len(F), i + 1 + neighbours)):
            d = F[j] - F[i]
            if d > max_spacing:
                break
            if d < min_spacing:
                continue
            g = _grow(F, i, j, tol)
            if g is None or len(g[2]) < min_teeth or g[0] < min_spacing:
                continue
            sp, off, teeth, rms = g
            fl = F[list(teeth)]
            if len(teeth) < min_fill * (np.ptp(fl) / sp + 1):
                continue
            if teeth not in found or found[teeth][3] > rms:
                found[teeth] = (sp, off, teeth, rms)
    cands = sorted(found.values(), key=lambda c: (-len(c[2]), c[3]))
    out: list[Candidate] = []
    used: list[frozenset] = []
    for sp, off, teeth, rms in cands:
        # the same lines (or most of them) already explain a better candidate: skip
        if any(len(teeth & u) >= 0.5 * len(teeth) for u in used):
            continue
        fl = F[list(teeth)]
        out.append(Candidate(sp, float(np.mod(off, sp)), len(teeth), float(fl.min()), float(fl.max()), rms))
        used.append(teeth)
        if len(out) >= max_combs:
            break
    return out
