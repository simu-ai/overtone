"""Finding, testing and subtracting deterministic narrow-band components (spectral lines).

Model of one component (a "sinusoid with slowly varying complex amplitude"):

    s(t) = Re[ c(u) * exp(2πi f (t - t_ref)) ],   c(u) = Σ_k c_k P_k(u),   u ∈ [-1, 1] over the fit span

with P_k Legendre polynomials. Order K=0 is a pure sinusoid (2 real parameters + frequency);
each extra order adds 2 real parameters and lets amplitude/phase drift slowly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.polynomial import legendre
from scipy.ndimage import median_filter
from scipy.signal import welch
from scipy.signal.windows import tukey

#: expected coefficient of variation of |envelope| for narrow-band Gaussian noise (Rayleigh distribution)
RAYLEIGH_CV = np.sqrt(4 / np.pi - 1)  # ≈ 0.523


# ----------------------------------------------------------------------------------------- spectrum
def line_spectrum(x, fs, fftlength=32.0, continuum_width=4.0):
    """Median-averaged PSD, a running-median continuum, and their ratio ("how much a bin sticks out")."""
    f, psd = welch(x, fs=fs, nperseg=int(fftlength * fs), noverlap=int(fftlength * fs) // 2,
                   average="median")
    df = f[1] - f[0]
    cont = median_filter(psd, size=int(continuum_width / df) | 1)
    return pd.DataFrame({"f": f, "psd": psd, "continuum": cont, "ratio": psd / cont})


def find_lines(spec: pd.DataFrame, fmin=15.0, fmax=2000.0, min_ratio=20.0, half_width=8,
               exclude=()) -> pd.DataFrame:
    """Local maxima of the ratio spectrum above ``min_ratio``, ranked by whitened excess power.

    whitened_excess = Σ (ratio - 1) df over ±1/2 Hz : the line's contribution to the variance of the
    *whitened* data, i.e. its importance for GW analysis (not its strain amplitude).
    """
    f, r, p, c = (spec[k].to_numpy() for k in ("f", "ratio", "psd", "continuum"))
    df = f[1] - f[0]
    n_half = int(0.5 / df)
    rows = []
    for i in np.where((f >= fmin) & (f <= fmax) & (r > min_ratio))[0]:
        if r[i] < r[max(0, i - half_width): i + half_width + 1].max():
            continue
        if any(lo <= f[i] <= hi for lo, hi in exclude):
            continue
        s = slice(max(0, i - n_half), i + n_half + 1)
        rows.append({"f": f[i], "ratio": r[i],
                     "whitened_excess": np.clip(r[s] - 1, 0, None).sum() * df,
                     "rms_strain": np.sqrt(np.clip(p[s] - c[s], 0, None).sum() * df)})
    out = pd.DataFrame(rows, columns=["f", "ratio", "whitened_excess", "rms_strain"])
    return out.sort_values("whitened_excess", ascending=False, ignore_index=True)


# ----------------------------------------------------------------------------------------- envelope
def envelope(x, fs, f0, bandwidth=0.05, step=1.0, trim=0.1):
    """Complex baseband envelope of the band f0 ± bandwidth/2.

    The band is cut out in the frequency domain with a smooth (cos²) mask, keeping positive
    frequencies only (analytic signal), and shifted to 0 Hz. For a sinusoid Re[c e^{2πi f0 t}] the
    result is the constant c, so |z| is the amplitude and arg z the phase. Returns (t, z) sampled every
    ``step`` seconds with a fraction ``trim`` cut off each end (edge effects of the taper/FFT).
    """
    n = len(x)
    X = np.fft.fft(x * tukey(n, 0.05))
    d = np.fft.fftfreq(n, 1 / fs) - f0
    mask = np.where(np.abs(d) < bandwidth / 2, np.cos(np.pi * d / bandwidth) ** 2, 0.0)
    analytic = np.fft.ifft(2 * X * mask)          # mask is zero at negative frequencies
    t = np.arange(n) / fs
    k = np.arange(int(trim * n), int((1 - trim) * n), int(step * fs))
    return t[k], analytic[k] * np.exp(-2j * np.pi * f0 * t[k])


def determinism(x, fs, f0, bandwidth=0.05):
    """How sinusoid-like is the band f0 ± bandwidth/2?

    cv          : std/mean of |envelope|   (0 for a sinusoid, ≈0.52 for Gaussian noise)
    phase_scatter: rms of the unwrapped envelope phase about a straight line [rad]
    f           : refined frequency: f0 + slope of that line / 2π [Hz]
    amplitude   : mean sinusoid amplitude |z|
    """
    f = f0
    for _ in range(3):   # re-centre the band on the measured frequency (the mask is not flat)
        t, z = envelope(x, fs, f, bandwidth)
        a = np.abs(z)
        ph = np.unwrap(np.angle(z))
        p = np.polyfit(t, ph, 1)
        f += p[0] / (2 * np.pi)
    return {"f0": f0, "f": f, "cv": a.std() / a.mean(), "phase_scatter": np.std(ph - np.polyval(p, t)),
            "amplitude": a.mean()}


# ----------------------------------------------------------------------------------------- the model
@dataclass
class Sinusoid:
    """One deterministic component: s(t) = Re[Σ_k c_k P_k(u) e^{2πi f (t - t0)}]."""
    f: float
    coeffs: np.ndarray          # complex, length K+1
    t0: float                   # start of fit span [s, same clock as the data's t]
    duration: float             # length of fit span [s]
    label: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def order(self):
        return len(self.coeffs) - 1

    @property
    def n_params(self):         # real parameters, incl. frequency
        return 2 * len(self.coeffs) + 1

    def __call__(self, t):
        u = 2 * (np.asarray(t) - self.t0) / self.duration - 1
        c = legendre.legval(u, self.coeffs)
        return np.real(c * np.exp(2j * np.pi * self.f * (t - self.t0)))


def fit_sinusoid(x, fs, f, order=0, chunk=2 ** 18, label=""):
    """Least-squares fit of the Sinusoid model at fixed frequency ``f`` (time domain, chunked)."""
    n = len(x)
    duration = n / fs
    ncol = 2 * (order + 1)
    G = np.zeros((ncol, ncol))
    h = np.zeros(ncol)
    for s in range(0, n, chunk):
        t = np.arange(s, min(n, s + chunk)) / fs
        A = _design(t, f, order, duration)
        G += A.T @ A
        h += A.T @ x[s: s + len(t)]
    sol = np.linalg.solve(G, h)
    # Re[c e^{iωt}] = Re(c) cos ωt - Im(c) sin ωt
    coeffs = sol[0::2] - 1j * sol[1::2]
    return Sinusoid(f=f, coeffs=coeffs, t0=0.0, duration=duration, label=label)


def _design(t, f, order, duration):
    u = 2 * t / duration - 1
    P = legendre.legvander(u, order)                 # (len(t), order+1)
    w = 2 * np.pi * f * t
    A = np.empty((len(t), 2 * (order + 1)))
    A[:, 0::2] = P * np.cos(w)[:, None]
    A[:, 1::2] = P * np.sin(w)[:, None]
    return A


def evaluate(component: Sinusoid, n, fs, chunk=2 ** 20):
    out = np.empty(n)
    for s in range(0, n, chunk):
        t = np.arange(s, min(n, s + chunk)) / fs
        out[s: s + len(t)] = component(t)
    return out


def choose_order(x, fs, f, max_order=3, min_gain=0.2, bandwidth=0.05):
    """Smallest Legendre order K for which K+1 no longer reduces the envelope-fit residual by > min_gain.

    Works on the decimated envelope (cheap); once the residual is down to the in-band noise, extra
    orders stop helping and the gain drops.
    """
    t, z = envelope(x, fs, f, bandwidth)
    u = 2 * (t - t[0]) / (t[-1] - t[0]) - 1
    prev = None
    for k in range(max_order + 1):
        V = legendre.legvander(u, k)
        c, *_ = np.linalg.lstsq(V, z, rcond=None)
        res = np.mean(np.abs(z - V @ c) ** 2)
        if prev is not None and res > (1 - min_gain) * prev:
            return k - 1
        prev = res
    return max_order


# ----------------------------------------------------------------------------------------- peeling
def peel(x, fs, max_components=100, min_ratio=20.0, max_cv=0.1, max_phase_scatter=0.1,
         fmin=15.0, fmax=2000.0, bandwidth=0.05, max_order=3, verbose=True):
    """Iteratively remove deterministic lines from ``x``.

    Each iteration: rank lines in the *current residual*, take the strongest one not yet rejected,
    test it with :func:`determinism`; if it passes, fit a :class:`Sinusoid` (order by
    :func:`choose_order`), subtract it, and continue. Lines that fail are recorded and excluded.

    Returns (residual, components, log) where log is a DataFrame with one row per tested line.
    """
    residual = np.array(x, dtype=float, copy=True)
    components, log, exclude = [], [], []
    while len(components) < max_components:
        spec = line_spectrum(residual, fs)
        cands = find_lines(spec, fmin=fmin, fmax=fmax, min_ratio=min_ratio, exclude=exclude)
        if cands.empty:
            break
        top = cands.iloc[0]
        d = determinism(residual, fs, top.f, bandwidth)
        row = {"f": d["f"], "ratio_before": top.ratio, "whitened_excess": top.whitened_excess,
               "cv": d["cv"], "phase_scatter": d["phase_scatter"], "amplitude": d["amplitude"]}
        if d["cv"] > max_cv or d["phase_scatter"] > max_phase_scatter:
            row["accepted"] = False
            exclude.append((top.f - 0.1, top.f + 0.1))
        else:
            k = choose_order(residual, fs, d["f"], max_order=max_order, bandwidth=bandwidth)
            comp = fit_sinusoid(residual, fs, d["f"], k, label=f"{d['f']:.4f} Hz")
            residual -= evaluate(comp, len(residual), fs)
            components.append(comp)
            # stop re-finding the same line if a little is left over at the bin
            exclude.append((d["f"] - 2 / (len(x) / fs), d["f"] + 2 / (len(x) / fs)))
            row.update(accepted=True, order=k)
        log.append(row)
        if verbose:
            tag = f"K={row['order']}" if row["accepted"] else "rejected"
            print(f"{len(log):3d}  f={row['f']:10.4f} Hz  ratio={row['ratio_before']:10.1f}  "
                  f"cv={row['cv']:.3f}  phase={row['phase_scatter']:.3f}  {tag}")
    return residual, components, pd.DataFrame(log)
