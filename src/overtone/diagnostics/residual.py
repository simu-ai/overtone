"""Residual diagnostics: is what is left over pure Gaussian noise, and is there shared structure?

Every statistic takes ``mask`` (boolean, True = sample may be used; default all). Whitening tapers
``EDGE`` seconds at each end of the series, so the first and last ``EDGE`` seconds are never counted
by the statistics below.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft, welch
from scipy.signal.windows import tukey
from scipy.stats import kurtosis

from ..dsp import bandlimit
from .lines import line_spectrum

#: seconds trimmed at both ends of the series (cos taper of the whitening transform)
EDGE = 1.0
#: two-sided Gaussian probability of |z| > 5
P_5SIGMA = 5.7e-7


def _full_mask(n, mask):
    return np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)


def _usable(n, fs, mask):
    """``mask`` with the taper-affected edge samples removed."""
    m = _full_mask(n, mask).copy()
    k = int(EDGE * fs)
    m[:k] = False
    m[n - k:] = False
    return m


def whiten(x, fs, mask=None, fftlength=4.0):
    """Whiten ``x``: median-Welch ASD over the masked samples, divided out in the Fourier domain.

    The result has unit variance for Gaussian noise (away from the ``EDGE``-second tapers at each end).
    The DC bin is zeroed.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    nper = int(fftlength * fs)
    xm = x[_full_mask(n, mask)]
    if len(xm) < 2 * nper:
        raise ValueError(f"need at least {2 * fftlength:g} s of unmasked data to estimate the PSD")
    f, psd = welch(xm, fs=fs, nperseg=nper, noverlap=nper // 2, average="median")
    s = np.interp(np.fft.rfftfreq(n, 1 / fs), f, psd)
    alpha = min(1.0, 2 * EDGE * fs / n)
    spec = np.fft.rfft(x * tukey(n, alpha)) / np.sqrt(s * fs / 2)   # white noise: S = 2σ²/fs
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def whiteness(x, fs, band=(20, 2000), fftlength=16.0, mask=None):
    """Line content: PSD over its running-median continuum, within ``band``.

    ``max_ratio`` is the largest ratio; ``n_excess`` the number of frequency bins with ratio > 20.
    With a mask, the masked-out samples are cut out and the rest concatenated.
    """
    x = np.asarray(x, dtype=float)
    spec = line_spectrum(x[_full_mask(len(x), mask)], fs, fftlength=fftlength)
    r = spec["ratio"].to_numpy()[(spec["f"] >= band[0]) & (spec["f"] <= band[1])]
    return {"max_ratio": float(r.max()), "n_excess": int(np.sum(r > 20.0))}


def gaussianity(x, fs, mask=None):
    """Excess kurtosis and 5-sigma tail count of the whitened samples."""
    z = whiten(x, fs, mask)[_usable(len(x), fs, mask)]
    return {"excess_kurtosis": float(kurtosis(z)), "tail_5sigma": int(np.sum(np.abs(z) > 5)),
            "expected_tail": len(z) * P_5SIGMA}


def _tile_ratio(z, fs, seg, ref_mask, sel_mask):
    """STFT tile energy of whitened ``z`` over its per-frequency median.

    The median is taken over tiles lying entirely inside ``ref_mask``; the returned ratios are those
    of tiles lying entirely inside ``sel_mask`` (DC and Nyquist rows dropped: they are real-valued, chi-square with 1 dof, heavy tailed). Tiles are 50 % overlapped Hann.
    """
    nper = int(seg * fs)
    _, _, S = stft(z, fs, window="hann", nperseg=nper, noverlap=nper // 2, boundary=None, padded=False)
    e = np.abs(S[1:-1]) ** 2                                     # (n_freq, n_tiles)
    hop = nper - nper // 2
    starts = np.arange(e.shape[1]) * hop

    def inside(m):
        c = np.concatenate([[0], np.cumsum(~m)])
        return c[starts + nper] - c[starts] == 0

    ref = inside(ref_mask)
    if ref.sum() < 10:
        raise ValueError("too few unmasked tiles to estimate the per-frequency median")
    med = np.median(e[:, ref], axis=1, keepdims=True)
    return (e / med)[:, inside(sel_mask)]


def tf_excess(x, fs, mask=None, seg=0.5, threshold=25.0):
    """Count whitened STFT tiles whose energy exceeds ``threshold`` times the per-frequency median."""
    use = _usable(len(x), fs, mask)
    r = _tile_ratio(whiten(x, fs, mask), fs, seg, use, use)
    return {"n_tiles_over": int(np.sum(r > threshold)), "max": float(r.max())}


def _window_stat(h, l, i0, i1, lags):
    """Max over ``lags`` of |normalised cross-correlation| of h[i0:i1] with l shifted by the lag."""
    a = h[i0:i1]
    big = lags.max()
    seg = l[i0 - big: i1 + big]
    win = np.lib.stride_tricks.sliding_window_view(seg, i1 - i0)      # win[j] = l[i0-big+j : ...]
    sel = win[big + lags]
    num = sel @ a
    den = np.sqrt(np.sum(a ** 2) * np.sum(sel ** 2, axis=1))
    return float(np.max(np.abs(num / den)))


def coherence(x_h, x_l, fs, t_center, half_window=0.5, max_lag=0.010, band=(30, 500),
              n_background=200, seed=0):
    """Cross-detector coherence of two residuals at ``t_center`` (seconds from the series start).

    Statistic: max over lags within ±``max_lag`` of the |normalised cross-correlation| of the whitened,
    band-passed residuals over ``t_center`` ± ``half_window``. Background: the same statistic at
    ``n_background`` random windows (seeded) that do not overlap the test window.
    ``p_value = (1 + #{background >= stat}) / (1 + n_background)``.
    """
    h = bandlimit(whiten(x_h, fs), fs, *band)
    l = bandlimit(whiten(x_l, fs), fs, *band)
    n = len(h)
    hw = int(round(half_window * fs))
    big = int(round(max_lag * fs))
    lags = np.arange(-big, big + 1)
    margin = int(EDGE * fs) + hw + big
    c0 = int(round(t_center * fs))
    if c0 < margin or c0 > n - margin:
        raise ValueError("t_center too close to the series edge")
    stat = _window_stat(h, l, c0 - hw, c0 + hw, lags)
    centers = np.arange(margin, n - margin)
    centers = centers[np.abs(centers - c0) >= 2 * hw]
    if len(centers) < n_background:
        raise ValueError("series too short for the requested number of background windows")
    picks = np.random.default_rng(seed).choice(centers, size=n_background, replace=False)
    bg = np.array([_window_stat(h, l, c - hw, c + hw, lags) for c in picks])
    return {"stat": stat, "p_value": float((1 + np.sum(bg >= stat)) / (1 + n_background))}
