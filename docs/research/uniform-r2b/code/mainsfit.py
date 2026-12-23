"""Mains fits for round 2B: the v1.2 component with the edge fix (2 s end taper on the 50-190 Hz band-limit), with
optional settings overrides and extra held-out gaps; AM/PM spectra of the line residue in the model's frame; a
held-out gap score."""
import pickle
import sys

import numpy as np
from scipy.signal import welch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r2b import *  # noqa
import overtone.models.mains.model as mm
from overtone.models.mains.tracker import refit_coupling
from a3_variants import bandlimit_taper
from a2_edges import proj_power

mm.bandlimit = bandlimit_taper            # the edge fix (part 1a)


def gap_mask(n, every=64.0, length=8.0, first=20.0, guard=40.0):
    """Full-rate mask, True inside held-out gaps of ``length`` s every ``every`` s (none near the merger/edges)."""
    t = np.arange(n) / FS
    g = ((t - first) % every) < length
    g &= (t > first) & (t < n / FS - 64) & (np.abs(t - TC) > guard)
    return g


def fit(ifo, x, settings=None, gaps=None, extra=True):
    """MainsComponent.fit with the edge fix; ``gaps`` (full-rate bool) are excluded from the fit as well."""
    comp = mm.MainsComponent(settings) if settings else mm.MainsComponent()
    seg = segment(ifo, x)
    xx, use = comp._prepare(seg)
    if gaps is not None:
        use = use & ~gaps
    s = comp._ifo_settings(ifo)
    track = comp._track(xx, FS, s, exclude=~use)
    coeffs = np.array([refit_coupling(track, xx, FS, n)[0] for n in track.harmonics])
    ex = comp._fit_extra(track, xx, FS, s) if extra else []
    from dataclasses import replace
    state = replace(track, coeffs=coeffs, params={**track.params, "extra": ex})
    return comp, seg, state, comp.template(state, seg)


def gap_score(res, ifo, state, gaps, harmonics=((60, 1), (120, 2), (180, 3)), win=8.0):
    """Held-out line residue: in each gap, Hann-weighted LS projection on the tracked phase minus the same at
    +-1.5 Hz (control), Hz-eq; mean over gaps (in noise-normalised units: E=0 for no residue)."""
    z = np.load(UNI + "cache/psd_smooth.npz")
    d = np.diff(np.r_[0, gaps.astype(int), 0])
    starts = np.flatnonzero(d == 1)
    out = {}
    for f0, n in harmonics:
        S = np.interp(f0, z["f"], z[ifo])
        p = proj_power(res, starts, f0, lambda t: n * state.phase_at(t), win) / S
        pc = np.mean([proj_power(res, starts, f0 + dd, None, win) / S for dd in (-1.5, 1.5)], axis=0)
        out[f0] = (np.mean(p - pc), np.std(p - pc) / np.sqrt(len(p)), np.mean(pc))
    return out


def ampm(res, tpl, ifo, f0, n, state, nperseg=512):
    """Residue at a mains line in the model's frame (1 Hz band at 1 Hz): in-phase (AM) and quadrature (PM)
    spectra normalised to the off-line floor (|nu| > 0.4 Hz -> 1). Returns nu, Sa, Sp and summary excesses
    (Hz-eq: integral of S - 1 over the band, one-sided AM + PM)."""
    t, yr = baseband1(res, f0)
    _, ym = baseband1(tpl, f0)
    ph = np.exp(-1j * n * state.phase_at(t))
    yr, ym = yr * ph, ym * ph
    good = (np.abs(t - TC) > 30) & (t > 64) & (t < t[-1] - 64)
    u = yr * np.conj(ym) / np.abs(ym)
    nn = noise_norm(ifo, f0)
    a, p = np.where(good, u.real / nn, 0), np.where(good, u.imag / nn, 0)
    seg = slice(np.flatnonzero(good)[0], np.flatnonzero(good)[-1])
    nu, Sa = welch(a[seg], fs=1, nperseg=nperseg)
    _, Sp = welch(p[seg], fs=1, nperseg=nperseg)
    off = nu > 0.4
    fa, fp = np.median(Sa[off]), np.median(Sp[off])
    Sa, Sp = Sa / fa, Sp / fp
    dnu = nu[1] - nu[0]
    # the real (imag) part of unit complex noise carries half the power: excess Hz-eq = sum(S-1) dnu * (floor)
    flo = 0.5 * (fa + fp)

    def ex(S, lo, hi, fl):
        k = (nu >= lo) & (nu < hi)
        return np.sum(S[k] - 1) * dnu * fl

    summ = dict(slowAM=ex(Sa, 0.003, 0.06, fa), slowPM=ex(Sp, 0.003, 0.06, fp),
                sbAM=ex(Sa, 0.12, 0.30, fa), sbPM=ex(Sp, 0.12, 0.30, fp),
                slowAMr=np.mean(Sa[(nu >= 0.003) & (nu < 0.06)]), slowPMr=np.mean(Sp[(nu >= 0.003) & (nu < 0.06)]),
                sbAMr=np.mean(Sa[(nu >= 0.17) & (nu < 0.26)]), sbPMr=np.mean(Sp[(nu >= 0.17) & (nu < 0.26)]))
    return nu, Sa, Sp, summ
