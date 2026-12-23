"""Part 1c: per-harmonic phase offset delta_n(t) on top of the shared grid phase (research prototype).

Model for tracked harmonic n: z_n(t) e^{-i n phi(t)} = a_n(t) e^{i delta_n(t)} + v, with a_n(t) the 64 s spline
coupling (raw strain) and delta_n an Ornstein-Uhlenbeck phase (rms s, correlation time tau), by a scalar EKF + RTS
smoother at the tracker's 2 Hz rate. (s, tau) by maximum likelihood on a grid; a_n refitted given delta_n.
Excluded samples (protected window, held-out gaps) are only predicted: delta_n is interpolated by the smoother."""
import numpy as np
from scipy.interpolate import CubicSpline

from overtone.models.mains.tracker import F_NOM, coupling_function, fit_couplings, harmonic_bands

TWO_PI = 2 * np.pi


def ekf_delta(y, a, R, s, tau, dt, use):
    """Scalar EKF/RTS for delta (rad). y, a complex (K,), R = E|v|^2. Returns loglik, smoothed delta, its var."""
    K = len(y)
    rho = np.exp(-dt / tau)
    q = s ** 2 * (1 - rho ** 2)
    dp, Pp, df, Pf = (np.empty(K) for _ in range(4))
    d, P = 0.0, s ** 2
    ll = 0.0
    r2 = R / 2.0                                       # variance of each real component
    for k in range(K):
        if k:
            d, P = rho * d, rho ** 2 * P + q
        dp[k], Pp[k] = d, P
        if use[k]:
            m = a[k] * np.exp(1j * d)
            h = 1j * m                                 # dm/d delta
            e = y[k] - m
            g = np.abs(h) ** 2 / r2
            b = np.real(np.conj(h) * e) / r2
            den = 1 + P * g
            ll += -0.5 * (np.abs(e) ** 2 / r2 - P * b * b / den + np.log(den) + 2 * np.log(TWO_PI * r2))
            d = d + P * b / den
            P = P / den
        df[k], Pf[k] = d, P
    ds, Ps = df.copy(), Pf.copy()
    for k in range(K - 2, -1, -1):
        G = Pf[k] * rho / Pp[k + 1]
        ds[k] = df[k] + G * (ds[k + 1] - dp[k + 1])
        Ps[k] = Pf[k] + G * G * (Ps[k + 1] - Pp[k + 1])
    return ll, ds, Ps


def fit_delta(state, xx, fs, harmonics=None, grid_s=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32),
              grid_tau=(2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0), iterations=2, fixed=None):
    """Per tracked harmonic: ML (s, tau) on a grid, delta_n(t), refitted couplings. ``xx``: the faded raw strain
    (as the mains fit uses), ``state.params['use']`` marks usable samples. Returns dict n -> (s, tau, delta,
    delta_var, coeffs, dLL vs delta = 0)."""
    harmonics = state.harmonics if harmonics is None else harmonics
    bw, taper, use = state.params["bandwidth"], state.params["taper"], state.params["use"]
    t, Z, noise = harmonic_bands(xx, fs, harmonics, bw, taper, offsets=(-3.0, 3.0))
    basis = state.basis(t)
    out = {}
    for j, n in enumerate(harmonics):
        R = np.median([np.mean(np.abs(nb[use]) ** 2) for nb in noise[j]])
        y = Z[j] * np.exp(-1j * n * state.phi)
        c = fit_couplings(Z[j:j + 1], state.phi, (n,), basis, use)[0]
        ll0 = None
        best = None
        grid = [fixed[n]] if fixed else [(s, tau) for s in grid_s for tau in grid_tau]
        for it in range(iterations):
            a = basis @ c
            if ll0 is None:
                ll0 = ekf_delta(y, a, R, 1e-6, 1e3, 1 / bw, use)[0]
            res = [(ekf_delta(y, a, R, s, tau, 1 / bw, use)[0], s, tau) for s, tau in grid]
            ll, s, tau = max(res)
            if ll <= ll0:                              # no evidence for a phase offset: delta = 0
                s, tau = 1e-6, 1e3
                ll = ll0
            _, d, Pd = ekf_delta(y, a, R, s, tau, 1 / bw, use)
            # couplings given delta (the spline also carries the slow common part of the phase offset)
            c, *_ = np.linalg.lstsq(basis[use], (y * np.exp(-1j * d))[use], rcond=None)
            best = (s, tau, d, Pd, c, ll - ll0)
        out[n] = best
    return t, out


def tracked_template(state, dfit, t_full, t_dec, chunk=1 << 20):
    """Full-rate template of the tracked harmonics with the per-harmonic phase offsets."""
    p, span = state.params, (state.t[0], state.t[-1])
    out = np.zeros(len(t_full))
    for s0 in range(0, len(t_full), chunk):
        t = t_full[s0:s0 + chunk]
        ph = state.phase_at(t) + TWO_PI * F_NOM * t
        for n, (s, tau, d, Pd, c, dll) in dfit.items():
            a = coupling_function(c, span, p["coupling_order"], p["knot_spacing"])(t)
            dd = CubicSpline(t_dec, d)(np.clip(t, t_dec[0], t_dec[-1]))
            out[s0:s0 + chunk] += np.real(a * np.exp(1j * (n * ph + dd)))
    return out
