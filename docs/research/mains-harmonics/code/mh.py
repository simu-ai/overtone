"""Shared helpers for the mains-harmonics follow-up (scratch)."""
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
from overtone.dsp import fade_gaps
from overtone.models.mains.tracker import (MainsTrack, coupling_basis, coupling_function, fit_couplings,
                                           harmonic_bands, TWO_PI)
from overtone.models.mains.witness import F_NOM

D = Path(__file__).resolve().parent
FS = 4096.0
T0 = 1126256896.0
DUR = 3840.0
N = int(DUR * FS)
GPS = 1126259462.4
TM = GPS - T0
PROT = (GPS - 4.0, GPS + 1.0)
COL = {"H1": "#d6604d", "L1": "#4393c3"}
EXCL = 30.0  # +-30 s merger exclusion for noise statistics


def load_raw(ifo):
    return np.load(D / f"raw_{ifo}.npy", mmap_mode="r")


def tmpl(name, ifo):
    return np.load(D / f"tmpl_{name}_{ifo}.npy", mmap_mode="r")


def other(ifo):
    """What the mains component sees in backfitting: raw - calibration - signal."""
    return np.asarray(load_raw(ifo)) - tmpl("calibration", ifo) - tmpl("signal", ifo)


def track(ifo) -> MainsTrack:
    return pickle.load(open(D / f"mains_{ifo}.pkl", "rb"))


def ok_mask():
    t = T0 + np.arange(N) / FS
    return ~((t >= PROT[0]) & (t < PROT[1]))


def prepare(x, fade=0.5):
    """As MainsComponent._prepare: zero protected, fade 0.5 s; returns (x, use_fullrate)."""
    y, w = fade_gaps(np.asarray(x, float), ok_mask(), FS, fade)
    return y, w == 1.0


def band_use(t, bw, use_full, taper=2.0):
    trim = taper + 1 / bw
    use = (t >= trim) & (t <= t[-1] - trim)
    exc = ~use_full
    c = np.concatenate([[0], np.cumsum(exc)])
    lo = np.clip(np.round((t - 0.5 / bw) * FS).astype(int), 0, N)
    hi = np.clip(np.round((t + 0.5 / bw) * FS).astype(int), 0, N)
    return use & ((c[hi] - c[lo]) == 0)


class Bands:
    """Basebands of a set of harmonics of x (prepared), with the tracked phase evaluated on the grid."""

    def __init__(self, x, use_full, trk, harmonics, bw=2.0, offsets=(-4.5, -3.5, -2.5, 2.5, 3.5, 4.5), fnom=F_NOM, shift=0.0):
        self.t, self.Z, noise = harmonic_bands(x, FS, harmonics, bw, 2.0, f_nom=fnom, offsets=offsets)
        self.harmonics, self.bw = tuple(harmonics), bw
        self.use = band_use(self.t, bw, use_full)
        # robust noise variance: median over samples and offset bands of |z|^2, / ln 2 (exponential median)
        self.R = np.array([np.median(np.abs(nb[:, self.use]) ** 2) / np.log(2) for nb in noise])
        self.noise = noise
        self.phi = trk.phase_at(self.t) if shift == 0 else trk.phase_at((self.t + shift) % DUR)
        self.span = (self.t[0], self.t[-1])


def fit_one(z, phi, n, t, span, use, ks, order=0):
    """LS couplings of one harmonic. Returns coeffs, fitted baseband (a(t) e^{i n phi}), basis."""
    B = coupling_basis(t, span, order, ks)
    y = z * np.exp(-1j * n * phi)
    c, *_ = np.linalg.lstsq(B[use], y[use], rcond=None)
    return c, (B @ c) * np.exp(1j * n * phi), B


def dchi2(z, fit, R, use):
    """Fitted power in noise units: sum |fit|^2 / (R/2) over used samples (E = 2K under noise)."""
    return np.sum(np.abs(fit[use]) ** 2) / (R / 2)


def full_template(trk, n, coeffs, span, ks, times=None, order=0, chunk=1 << 21):
    """Full-rate template of harmonic n with the tracked phase and couplings on (span, ks)."""
    times = np.arange(N) / FS if times is None else times
    out = np.empty(len(times))
    a_fn = coupling_function(coeffs, span, order, ks)
    for s in range(0, len(times), chunk):
        tt = times[s:s + chunk]
        ph = trk.phase_at(tt) + TWO_PI * F_NOM * tt
        out[s:s + chunk] = np.real(a_fn(tt) * np.exp(1j * n * ph))
    return out


# ------------------------------------------------------------------ spectra
def excl_segments(n_seg, step):
    lo, hi = (TM - EXCL) * FS, (TM + EXCL) * FS
    return [s for s in range(0, N - n_seg + 1, step) if not (s + n_seg > lo and s < hi)]


def welch(x, seglen=16.0, avg="mean"):
    n = int(seglen * FS); step = n // 2
    w = np.hanning(n); norm = FS * (w ** 2).sum()
    acc, P = None, []
    for s in excl_segments(n, step):
        seg = np.asarray(x[s:s + n])
        p = np.abs(np.fft.rfft((seg - seg.mean()) * w)) ** 2 / norm * 2
        if avg == "mean":
            acc = p if acc is None else acc + p
            P.append(None)
        else:
            P.append(p)
    f = np.fft.rfftfreq(n, 1 / FS)
    if avg == "mean":
        return f, acc / len(P)
    from scipy.signal._spectral_py import _median_bias
    P = np.array(P)
    return f, np.median(P, 0) / _median_bias(len(P))


def line_excess(f, p, f0, half=0.15):
    on = np.abs(f - f0) < half
    off = (np.abs(f - f0) > 1) & (np.abs(f - f0) < 3)
    return p[on].sum() / (np.median(p[off]) * on.sum())


def band_ratio(f, p, f0, half=1.0):
    """Power within f0 +- half over the floor (median of 1.5..4 Hz offsets) -> 1 = clean."""
    on = np.abs(f - f0) < half
    off = (np.abs(f - f0) > 1.5) & (np.abs(f - f0) < 4)
    return p[on].sum() / (np.median(p[off]) * on.sum())
