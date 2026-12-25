"""Time-frequency cells of a full-band whitened residual, and the two stack grids.

A cell = the mean over a time bin of |a_b(t)|^2 / norm_b, where a_b is the analytic signal of the whitened series
band-passed to band b (frequency-domain window with cos^2 roll-offs, so the filter is short in time), and norm_b is
its mean over the clean off-source samples: pure noise gives 1 in every cell. Gated samples (window w < 0.5) make
a cell NaN; otherwise the cell is divided by the mean w^2 over its bin (the tapers only)."""
import numpy as np
import scipy.fft as sfft

# stack 1: Hz, s from the merger (per detector: the template's envelope peak)
F1 = np.geomspace(20, 1024, 13)
T1 = np.array([-2, -1.5, -1, -0.75, -0.5, -0.35, -0.25, -0.175, -0.125, -0.09, -0.06, -0.04, -0.025, -0.015,
               -0.005, 0.005, 0.015, 0.025, 0.04, 0.06, 0.09, 0.125, 0.175, 0.25, 0.35, 0.5, 0.75, 1.0])
# stack 2: f / f220 of the final BH, t / M_total (detector frame)
F2 = np.array([0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.92, 1.08, 1.25, 1.5, 1.9, 2.5])
T2 = np.array([-2000, -1200, -800, -500, -300, -200, -140, -100, -70, -50, -35, -25, -15, -5, 5, 15, 25, 35, 50,
               70, 100, 140, 200, 300, 500, 1000], dtype=float)
F_OK = (16.0, 1900.0)            # a band must lie inside this (Hz) to be used


def band_filter(n, fs, fa, fb):
    """Frequency window on the rfft grid of length n: 1 on [fa, fb], cos^2 roll-off of width max(2 Hz, 0.1 (fb - fa))
    on each side."""
    f = sfft.rfftfreq(n, 1 / fs)
    r = max(2.0, 0.1 * (fb - fa))
    H = np.zeros(len(f))
    H[(f >= fa) & (f <= fb)] = 1
    lo = (f > fa - r) & (f < fa)
    H[lo] = np.sin(0.5 * np.pi * (f[lo] - fa + r) / r) ** 2
    hi = (f > fb) & (f < fb + r)
    H[hi] = np.cos(0.5 * np.pi * (f[hi] - fb) / r) ** 2
    return H


def analytic(X, n, fs, fa, fb):
    """Analytic band-passed signal from the rfft X (length-n series)."""
    H = band_filter(n, fs, fa, fb)
    Z = np.zeros(n, dtype=np.complex128)
    Z[:len(X)] = 2 * X * H
    Z[0] = 0
    return sfft.ifft(Z, workers=1)


def bin_index(t_ref, edges_s, fs, t0, n):
    """Sample index pairs [i0, i1) of time bins edges_s (s, relative to t_ref; t_ref an array -> rows)."""
    t_ref = np.atleast_1d(t_ref)
    idx = np.round((t_ref[:, None] + edges_s[None, :] - t0) * fs).astype(np.int64)
    return np.clip(idx, 0, n)


def cells_from_cumsum(C, Cw, i):
    """Cell means from cumsums C (power) and Cw (w^2 and gate flag): i (rows, n_edges)."""
    num = C[i[:, 1:]] - C[i[:, :-1]]
    cnt = (i[:, 1:] - i[:, :-1]).astype(np.float64)
    w2 = Cw[0][i[:, 1:]] - Cw[0][i[:, :-1]]
    bad = Cw[1][i[:, 1:]] - Cw[1][i[:, :-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = num / w2
    v[(bad > 0) | (cnt == 0) | ~np.isfinite(v)] = np.nan
    return v


def ringdown(t, f, tau, t_start=0.0):
    """Unit-norm (in sample sums) damped sinusoid starting at t_start (cos^2 0.5 ms turn-on), zero before."""
    x = np.zeros(len(t))
    m = t >= t_start
    tt = t[m] - t_start
    x[m] = np.exp(-tt / tau) * np.cos(2 * np.pi * f * tt) * np.sin(0.5 * np.pi * np.clip(tt / 5e-4, 0, 1)) ** 2
    return x / np.sqrt(np.sum(x * x))


def sine_gaussian(t, f, Q, t_c=0.0):
    s = Q / (np.sqrt(2) * np.pi * f)
    x = np.exp(-((t - t_c) / s) ** 2 / 2) * np.cos(2 * np.pi * f * (t - t_c))
    return x / np.sqrt(np.sum(x * x))
