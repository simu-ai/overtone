"""Decimated complex baseband (1 Hz flat band, 1 Hz sampling) from a cached full-length FFT."""
import numpy as np
import pickle
from common import *

_FFT = {}


def fft_of(ifo, what):
    key = (ifo, what)
    if key not in _FFT:
        if what == "res":
            x = load(ifo, "res")
        elif what == "raw":
            x = load(ifo, "raw")
        else:
            x = load(ifo, what)              # a template, e.g. "mains"
        _FFT[key] = np.fft.rfft(x)
    return _FFT[key]


def baseband1(ifo, what, f0, fsd=1.0, B=1.0):
    """y[k] at t_k = k/fsd, the complex envelope of the band f0 +- B/2: a sinusoid A cos(2 pi f0 t + th) -> A e^{i th}."""
    X = fft_of(ifo, what)
    N = 2 * (len(X) - 1)
    df = FS / N
    M = int(round(N / FS * fsd))
    j0 = int(round(f0 / df))
    h = int(round(B / 2 / df))
    sub = np.zeros(M, complex)
    js = np.arange(j0 - h, j0 + h)                  # flat band
    sub[(js - j0) % M] = X[js]
    y = np.fft.ifft(sub) * M * 2 / N
    t = np.arange(M) / fsd
    # remove the residual carrier offset (f0 is not exactly on a bin)
    y *= np.exp(2j * np.pi * (j0 * df - f0) * t)
    return t, y


def noise_norm(ifo, f0, what="res"):
    """sqrt(2 S(f0)) from the smooth time-independent PSD of the residual (64 s cells)."""
    z = np.load(SCR + "cache/psd_smooth.npz")
    S = np.interp(f0, z["f"], z[ifo])
    return np.sqrt(2 * S)


def kalman_ll(y, q, R=1.0, a0=None, P0=1e6, miss=None):
    """Complex local-level filter + RTS smoother. Returns loglik (over observed), smoothed a, and its variance."""
    n = len(y)
    a = np.zeros(n, complex); P = np.zeros(n)
    ap = np.zeros(n, complex); Pp = np.zeros(n)
    ll = 0.0
    am, Pm = (y[0] if a0 is None else a0), P0
    for k in range(n):
        Pk = Pm + q if k else Pm
        ap[k], Pp[k] = am, Pk
        if miss is None or not miss[k]:
            F = Pk + R
            v = y[k] - am
            ll -= np.log(np.pi * F) + abs(v) ** 2 / F
            K = Pk / F
            am = am + K * v; Pk = (1 - K) * Pk
        a[k], P[k] = am, Pk
        Pm = Pk
    s = a.copy(); Ps = P.copy()
    for k in range(n - 2, -1, -1):
        C = P[k] / Pp[k + 1]
        s[k] = a[k] + C * (s[k + 1] - ap[k + 1])
        Ps[k] = P[k] + C ** 2 * (Ps[k + 1] - Pp[k + 1])
    return ll, s, Ps
