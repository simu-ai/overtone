"""Decimated complex baseband of a narrow band (from a full-length rfft) and its inverse (template synthesis).

A band is centred on an rfft bin fc = j0 / T; its envelope is sampled at fsd Hz (M = fsd T samples; fsd T must
be an integer). The extraction filter is a root-raised-cosine (roll-off BETA): |H|^2 is a raised cosine whose
aliases at the rate fsd add up to exactly 1, so white noise stays exactly WHITE after decimation (variance fsd
per sample for one-sided PSD 1/2, i.e. 2S = 1) - the Kalman's white-noise R is then the right model - while the
time kernel decays fast (~ 1/t^2), so a gap only contaminates a few / fsd seconds of envelope.
H = 1 for |f - fc| < (1 - BETA) fsd / 2 (the usable "flat" part); bins out to (1 + BETA) fsd / 2 fold in.
A real sinusoid A cos(2 pi f t + theta) in the flat part gives the envelope A exp(i theta) exp(2 pi i (f - fc) t).
"""
from __future__ import annotations

import numpy as np

BETA = 0.3
FLAT = 1 - BETA     # flat fraction of the band (modes must lie in |f - fc| < FLAT fsd / 2)


def _k_range(M):
    K = int(np.ceil((1 + BETA) * M / 2))
    return np.arange(-K, K + 1)


def rrc(k, M):
    """Root-raised-cosine gain at baseband bin offsets k (band of M bins)."""
    a = np.abs(k) / (M / 2)                     # 1 at the band edge fsd/2
    x = np.clip((a - (1 - BETA)) / (2 * BETA), 0, 1)
    return np.sqrt(0.5 * (1 + np.cos(np.pi * x)))


def centre_bin(f: float, T: float) -> int:
    return int(round(f * T))


def extract(X: np.ndarray, N: int, fs: float, j0: int, fsd: float, clip: float | None = 20.0) -> np.ndarray:
    """Envelope (M,) of the band centred on rfft bin j0, from X = rfft(x) of length N // 2 + 1.

    clip: in the roll-off zones (|f - fc| > FLAT fsd / 2, the bins that fold into the band), bins with power above
    clip x the zone's median are zeroed, so that a loud line just outside the band (a neighbouring violin mode)
    does not alias into it. The noise stays white except at those few bins."""
    T = N / fs
    M = int(round(fsd * T))
    if abs(M - fsd * T) > 1e-6:
        raise ValueError("fsd * T must be an integer")
    k = _k_range(M)
    js = j0 + k
    ok = (js >= 0) & (js < len(X))
    sub = np.zeros(M, complex)
    Xb = X[js[ok]]
    v = Xb * rrc(k[ok], M)
    if clip is not None:
        zone = np.abs(k[ok]) > FLAT * M / 2
        p = np.abs(Xb[zone]) ** 2
        if p.size:
            vz = v[zone]
            vz[p > clip * np.median(p)] = 0
            v[zone] = vz
    np.add.at(sub, k[ok] % M, v)
    return np.fft.ifft(sub) * (M * 2 / N)


def synth_add(Z: np.ndarray, s: np.ndarray, N: int, fs: float, j0: int, fsd: float) -> None:
    """Add the one-sided spectrum of the real template Re[s(t) exp(2 pi i fc t)] (s sampled at fsd, interpolated
    with the same root-raised-cosine) into Z (length N // 2 + 1) in place; irfft(Z, N) is then the template."""
    M = len(s)
    k = _k_range(M)
    js = j0 + k
    ok = (js >= 0) & (js < len(Z))
    S = np.fft.fft(s) * (N / (2 * M))
    np.add.at(Z, js[ok], S[k[ok] % M] * rrc(k[ok], M))


def noise_power(M: int, fsd: float, T: float) -> float:
    """Variance per envelope sample of white noise with 2S = 1: exactly fsd (the folded |H|^2 is 1)."""
    return float(fsd)
