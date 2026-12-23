"""Shared DSP helpers: complex baseband, zero-phase band-pass, and line-excess diagnostic."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.signal.windows import tukey


def baseband(x, fs, f0, bandwidth):
    """Complex baseband of the band f0 ± bandwidth/2 (smooth cos² mask), same length as x."""
    n = len(x)
    X = np.fft.fft((x - x.mean()) * tukey(n, 0.1))
    d = np.fft.fftfreq(n, 1 / fs) - f0
    mask = np.where(np.abs(d) < bandwidth / 2, np.cos(np.pi * d / bandwidth) ** 2, 0.0)
    return np.fft.ifft(2 * X * mask) * np.exp(-2j * np.pi * f0 * np.arange(n) / fs)


def bandlimit(x, fs, lo, hi):
    """Real band-pass lo–hi Hz (smooth FFT mask, zero phase)."""
    fc = (lo + hi) / 2
    return np.real(baseband(x, fs, fc, hi - lo) * np.exp(2j * np.pi * fc * np.arange(len(x)) / fs))


def line_excess(x, fs, f0, half=0.15, fftlength=16.0):
    """In-band power within f0 ± half, divided by what the local noise floor (1–3 Hz away) would give.
    1 means "no line left"."""
    f, p = welch(x - x.mean(), fs=fs, nperseg=int(fftlength * fs))
    on = np.abs(f - f0) < half
    off = (np.abs(f - f0) > 1) & (np.abs(f - f0) < 3)
    return p[on].sum() / (np.median(p[off]) * on.sum())
