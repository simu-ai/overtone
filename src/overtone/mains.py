"""Power-mains (60 Hz) wobble: reading witness channels, extracting the phase, and its statistics.

Conventions: for a harmonic n of the mains, the band around n*F_NOM is turned into a complex
baseband signal z_n(t) = A_n(t) exp(i phi_n(t)) (analytic signal, shifted by n*F_NOM). The grid's
instantaneous frequency is F_NOM + (d phi_1/dt) / 2π.
"""
from __future__ import annotations

import h5py
import numpy as np
from scipy.signal import welch
from scipy.signal.windows import tukey

F_NOM = 60.0


def read_aux(path, channel):
    """(data, fs, attrs) of one channel in a GWOSC aux HDF5 file. ``channel`` without the IFO prefix,
    e.g. "PEM-CS_MAG_EBAY_SUSRACK_X_DQ". Returns None if absent or flagged invalid."""
    with h5py.File(path, "r") as f:
        group = channel.split("-", 1)[0]
        key = f"{group}/{channel}"
        if key not in f or not f[key].attrs.get("valid", 1) or "data" not in f[key]:
            return None
        g = f[key]
        return g["data"][:], float(g.attrs["fs"]), dict(g.attrs)


def list_channels(path, contains=""):
    out = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: out.append(n.split("/")[1])
                     if isinstance(o, h5py.Group) and n.count("/") == 1 and contains in n
                     and o.attrs.get("valid", 1) and "data" in o else None)
    return sorted(out)


def baseband(x, fs, f0, bandwidth):
    """Complex baseband of the band f0 ± bandwidth/2 (smooth cos² mask), same length as x."""
    n = len(x)
    X = np.fft.fft((x - x.mean()) * tukey(n, 0.1))
    d = np.fft.fftfreq(n, 1 / fs) - f0
    mask = np.where(np.abs(d) < bandwidth / 2, np.cos(np.pi * d / bandwidth) ** 2, 0.0)
    return np.fft.ifft(2 * X * mask) * np.exp(-2j * np.pi * f0 * np.arange(n) / fs)


def line_snr(x, fs, f0, half=0.25, fftlength=8.0):
    """Peak PSD within f0 ± half over the median PSD within f0 ± 3 Hz."""
    f, p = welch(x - x.mean(), fs=fs, nperseg=int(fftlength * fs))
    sl = np.abs(f - f0) < 3
    return p[sl & (np.abs(f - f0) < half)].max() / np.median(p[sl])


def phase_track(x, fs, harmonic=1, bandwidth=4.0, step=1 / 16, trim=4.0):
    """Unwrapped phase phi_n(t) of harmonic n, and the implied grid frequency f(t) = F_NOM + dphi/dt/(2π n).

    Returns dict with t (s, from file start), phase (rad), freq (Hz, grid frequency), amp, sampled every
    ``step`` s with ``trim`` s cut at both ends (taper edge effects). bandwidth/2 sets the fastest
    frequency excursion that is followed (4 Hz → wobble faster than ~2 Hz is filtered out).
    """
    z = baseband(x, fs, harmonic * F_NOM, bandwidth)
    k = np.arange(int(trim * fs), len(x) - int(trim * fs), int(round(step * fs)))
    t = k / fs
    ph = np.unwrap(np.angle(z[k]))
    freq = F_NOM + np.gradient(ph, t) / (2 * np.pi * harmonic)
    return {"t": t, "phase": ph, "freq": freq, "amp": np.abs(z[k])}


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


def fit_phasor_template(x, fs, phasor, band=(None, None), edge=4.0):
    """Least-squares fit of x ≈ Re(c · phasor) (2 real parameters: coupling amplitude and phase).

    ``phasor`` is a complex time series at the full rate of x, e.g. exp(i n phi(t)) e^{2πi n F_NOM t}.
    x is band-limited to ``band`` first (needed for raw control signals with huge low-frequency
    content). Returns (template, c) with the template on the full time grid (edges included).
    """
    xb = bandlimit(x, fs, *band) if band[0] is not None else x - x.mean()
    k = slice(int(edge * fs), len(x) - int(edge * fs))
    A = np.c_[np.real(phasor), -np.imag(phasor)]
    sol, *_ = np.linalg.lstsq(A[k], xb[k], rcond=None)
    return A @ sol, sol[0] + 1j * sol[1], xb


def ou_psd(f, sigma, tau, floor):
    """One-sided PSD of an Ornstein–Uhlenbeck process (variance sigma², correlation time tau) + white floor."""
    return 4 * sigma ** 2 * tau / (1 + (2 * np.pi * f * tau) ** 2) + floor


def matern32_structure(dt, sigma, ell):
    """Structure function <[f(t+dt) − f(t)]²> of a Matérn-3/2 process (stationary rms sigma, length ell).

    Matérn-3/2 = a "smooth OU process": the frequency deviation has momentum (D ∝ dt² for dt ≪ ell,
    smooth ramps) and is pulled back to zero (D → 2σ² for dt ≫ ell). In state-space form it is the
    linear system  d/dt [δf, δf'] = [[0, 1], [−λ², −2λ]] [δf, δf'] + [0, white noise],  λ = √3/ell,
    i.e. directly usable as the dynamics of a Kalman phase tracker.
    """
    r = np.sqrt(3) * np.abs(dt) / ell
    return 2 * sigma ** 2 * (1 - (1 + r) * np.exp(-r))
