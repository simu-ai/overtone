"""Carrier-envelope stage of the mains model: stochastic amplitude and phase modulation of one tracked harmonic.

In the model's own frame (tracked phase phi, raw-strain coupling a_n(t)) the harmonic's band is

    u(t) = z_n e^{-i n phi} conj(a_n)/|a_n| = |a_n| (1 + m(t)) e^{i d(t)} + v  ~  |a_n| (1 + m + i d) + v,

so Re u - |a_n| = |a_n| m + v_re carries the amplitude modulation m(t) and Im u = |a_n| d + v_im the phase error d(t)
(the part of the harmonic's phase that the shared grid phase does not follow). Each channel is a real linear-Gaussian
state-space model: a slow Ornstein-Uhlenbeck term (rms ``ss``, time ``ts``) plus a damped oscillator (rms ``so``,
frequency ``f0``, quality ``Q``), observed through |a_n| in noise of variance ``kappa`` R/2 (R from the bands 3 Hz
away). The Kalman filter + RTS smoother gives m and d at the tracker's sample times; samples the tracker does not use
(protected window and its fade, the tapered ends) are only predicted, so the protected samples cannot enter.

Research: docs/research/2026-12-24-uniform-r2b.md (L1 60 Hz: the 60 +- 0.21 Hz sidebands and the slow phase error).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import LinAlgError, expm, solve_continuous_lyapunov, solve_discrete_lyapunov
from scipy.optimize import minimize

from .tracker import F_NOM, coupling_function, harmonic_bands

TWO_PI = 2 * np.pi
NOISE_OFFSETS = (-3.0, 3.0)      # Hz, bands that measure the noise next to the harmonic


MODEL_FLOOR = 0.1      # G = 0 where the envelope model's own spectrum is below this fraction of the noise
NEGLIGIBLE = 1e-4      # a block whose rms is below this fraction (and below 1e-5 absolute) is dropped


def _ss(p: dict, dt: float, stationary: bool = True):
    """Discrete transition, process covariance, observation vector and stationary covariance (None unless
    ``stationary``) of OU + damped oscillator. Blocks with negligible rms are left out (a near-zero block makes the
    predicted covariance singular in the RTS step); with no block left, d = 0."""
    blocks = []
    big = max(p.get("ss", 0.0), p.get("so", 0.0))
    keep = lambda v: v > 0 and (v > NEGLIGIBLE * big or v > 1e-5)
    if keep(p.get("ss", 0.0)):
        blocks.append((np.array([[-1 / p["ts"]]]), np.array([2 * p["ss"] ** 2 / p["ts"]])))
    if keep(p.get("so", 0.0)):
        w0 = TWO_PI * p["f0"]
        g = w0 / p["Q"]
        blocks.append((np.array([[0.0, 1.0], [-w0 ** 2, -g]]), np.array([0.0, 2 * g * w0 ** 2 * p["so"] ** 2])))
    d = sum(len(q) for _, q in blocks)
    if d == 0:
        z = np.zeros((0, 0))
        return z, z, np.zeros(0), (z if stationary else None)
    F, qc, h = np.zeros((d, d)), np.zeros(d), np.zeros(d)
    i = 0
    for Fb, qb in blocks:
        k = len(qb)
        F[i:i + k, i:i + k], qc[i:i + k], h[i] = Fb, qb, 1.0
        i += k
    M = np.zeros((2 * d, 2 * d))
    M[:d, :d], M[:d, d:], M[d:, d:] = -F, np.diag(qc), F.T
    E = expm(M * dt)
    A = E[d:, d:].T
    Q = A @ E[:d, d:]
    Q = (Q + Q.T) / 2
    if not stationary:
        return A, Q, h, None
    try:
        P0 = solve_discrete_lyapunov(A, Q)
    except LinAlgError:                              # A ~ I (a time scale >> dt): the same covariance, continuous form
        P0 = solve_continuous_lyapunov(F, -np.diag(qc))
    if not np.all(np.isfinite(P0)):
        raise FloatingPointError(f"envelope: no stationary covariance for {p}")
    return A, Q, h, (P0 + P0.T) / 2


def _kalman(r, H, A, Q, h, P0, Rv, use, smooth=True):
    """Scalar observations r_k = H_k h.x_k + e_k, e ~ N(0, Rv). Returns (loglik, smoothed h.x_k or None)."""
    K, d = len(r), len(h)
    if d == 0:                                       # nothing to estimate: white noise only
        u = np.asarray(use, bool)
        ll = -0.5 * float(np.sum(np.log(TWO_PI * Rv) + r[u] ** 2 / Rv))
        return ll, (np.zeros(K) if smooth else None)
    xp, Pp = np.zeros((K, d)), np.zeros((K, d, d))
    xf, Pf = np.zeros((K, d)), np.zeros((K, d, d))
    x, P, ll = np.zeros(d), P0.copy(), 0.0
    for k in range(K):
        if k:
            x = A @ x
            P = A @ P @ A.T + Q
        xp[k], Pp[k] = x, P
        if use[k]:
            hk = H[k] * h
            Ph = P @ hk
            S = hk @ Ph + Rv
            e = r[k] - hk @ x
            ll -= 0.5 * (np.log(TWO_PI * S) + e * e / S)
            g = Ph / S
            x = x + g * e
            P = P - np.outer(g, Ph)
        xf[k], Pf[k] = x, P
    if not smooth:
        return ll, None
    xs = xf.copy()
    for k in range(K - 2, -1, -1):
        # smoother gain Pf A' Pp^-1, by a solve (Pp symmetric); pseudo-inverse if Pp is singular
        try:
            G = np.linalg.solve(Pp[k + 1], A @ Pf[k]).T
        except np.linalg.LinAlgError:
            G = Pf[k] @ A.T @ np.linalg.pinv(Pp[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
    return ll, xs @ h


def model_spectrum(p: dict, dt: float, nu: np.ndarray) -> np.ndarray:
    """Discrete-time spectral density of the channel's modulation h.x at frequencies ``nu`` (Hz, either sign;
    symmetric), per sample: a white noise of variance R per sample has density R (the units of the Welch estimate
    with fs = 1 in :func:`_flatten`)."""
    A, Q, h, _ = _ss(p, dt, stationary=False)
    d = len(h)
    if d == 0:
        return np.zeros(len(nu))
    w = TWO_PI * np.asarray(nu) * dt
    M = np.eye(d)[None] - A[None] * np.exp(-1j * w)[:, None, None]
    v = np.linalg.solve(np.transpose(M, (0, 2, 1)).conj(), np.broadcast_to(h, (len(w), d))[..., None])[..., 0]
    return np.real(np.einsum("ki,ij,kj->k", v.conj(), Q, v))


def _flatten(c, noise, use, fill, model=None, nperseg=512):
    """Noise-preserving estimate of the modulation in the complex channel c = AM + i PM: the 'square-root Wiener'
    filter G(nu) = 1 - sqrt(N / S_c(nu)) (two-sided: the lower and upper sidebands differ when AM and PM are
    correlated), with S_c the channel's own hour-averaged Welch spectrum and N = ``noise`` its white floor, applied to
    the channel with the unused samples replaced by ``fill`` (the smoother's mean: no protected sample enters).
    Subtracting the smoother mean (G = W = 1 - N/S_c) would leave (1 - W) N, a hole wherever the line is strong;
    subtracting G c leaves N: the residual spectrum stays flat at the noise floor. The data's spectrum is used, not
    the parametric model's, because the OU + oscillator model is only a rough fit of the shape (on GW150914 it is
    30-50 % high at 0.05-0.1 Hz, which would over-subtract by the same amount).
    ``model``: callable nu (cycles per sample) -> the fitted envelope model's own spectral density of the modulation
    (same units as ``noise``). G is capped by the model's Wiener gain W = S_m / (S_m + N), and is 0 where S_m <
    MODEL_FLOOR N: an excess the model does not describe (another line, a broad bump in the floor near the harmonic)
    is not flattened. The filter is applied
    with zero-padding to 2K (no circular wrap of the hour's ends). Returns (G c, (nu, G)) with nu in cycles per
    sample, sorted."""
    from scipy.signal import welch
    K = len(c)
    cf = np.where(use, c, fill)
    nu, S = welch(cf, fs=1.0, nperseg=min(nperseg, K), detrend=False, return_onesided=False)
    o = np.argsort(nu)
    nu, S = nu[o], np.convolve(S[o], np.ones(5) / 5, mode="same")

    def gain(f):
        Sf = np.interp(f, nu, S)
        G = np.clip(1 - np.sqrt(noise / np.maximum(Sf, noise)), 0.0, 1.0)
        if model is not None:
            Sm = model(f)
            G = np.where(Sm < MODEL_FLOOR * noise, 0.0, np.minimum(G, Sm / (Sm + noise)))
        return G

    f2 = np.fft.fftfreq(2 * K)
    out = np.fft.ifft(gain(f2) * np.fft.fft(cf, 2 * K))[:K]
    grid = np.linspace(-0.5, 0.5, 257)
    return out, (grid, gain(grid))


def carrier_frame(track, x, fs, n, coeffs):
    """(t, AM channel, PM channel, |a| in noise units) of harmonic n on the tracker's grid; x: the strain the
    couplings ``coeffs`` (raw-strain couplings of harmonic n) were fitted on."""
    p = track.params
    t, Z, noise = harmonic_bands(x, fs, (n,), p["bandwidth"], p["taper"], offsets=NOISE_OFFSETS)
    use = p["use"]
    a = coupling_function(coeffs, (track.t[0], track.t[-1]), p["coupling_order"], p["knot_spacing"])(t)
    u = Z[0] * np.exp(-1j * n * track.phi) * np.conj(a) / np.maximum(np.abs(a), 1e-300)
    R = np.median([np.mean(np.abs(nb[use]) ** 2) for nb in noise[0]])
    sc = np.sqrt(R / 2)
    return t, (u.real - np.abs(a)) / sc, u.imag / sc, np.abs(a) / sc


KEYS = ("ss", "ts", "so", "f0", "Q", "kappa")
START = {"ss": 0.02, "ts": 30.0, "so": 0.05, "f0": 0.215, "Q": 3.0, "kappa": 1.0}
GAP_EVERY, GAP_LEN = 64.0, 8.0         # s: held-out gaps of the presence gate


def _valid(p):
    return p["f0"] < 0.45 and p["Q"] > 0.3 and 1.0 <= p["ts"] <= 5000 and 0.5 < p["kappa"] < 3


def ml_whittle(r, H, use, dt, p0=None, maxiter=600, restarts=6) -> tuple[dict, float]:
    """Maximum-likelihood hyperparameters of one channel by the Whittle (periodogram) likelihood: the channel is
    approximated as stationary, S(nu) = <H^2> S_model(nu) + kappa (|a_n| varies by ~15 % over an hour; the exact
    Kalman likelihood gives the same values within their scatter but is ~100x slower). Unused samples are zeroed
    (a few % of the hour). Returns (params, lnL gain over white noise with its own ML level)."""
    K = len(r)
    x = np.where(use, r, 0.0)
    I = np.abs(np.fft.fft(x)) ** 2 / max(1, use.sum())
    k = slice(1, K // 2)                                   # positive frequencies (real channel)
    H2 = np.mean(H[use] ** 2)

    nu = np.fft.fftfreq(K, dt)[k]

    def spec(p):
        return H2 * model_spectrum(p, dt, nu) + p["kappa"]

    def nll(v):
        p = dict(zip(KEYS, np.exp(v)))
        if not _valid(p):
            return 1e30
        S = spec(p)
        return float(np.sum(np.log(S) + I[k] / S))

    p0 = {**START, **(p0 or {})}
    v = np.log([p0[q] for q in KEYS])
    best = np.inf
    for _ in range(restarts):                # restart at the optimum until it stops improving (NM can stall)
        res = minimize(nll, v, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.01})
        v = res.x
        if best - res.fun < 0.01:
            break
        best = res.fun
    white = np.mean(I[k])
    nll0 = float(np.sum(np.log(white) + I[k] / white))
    return {q: float(v) for q, v in zip(KEYS, np.exp(res.x))}, nll0 - float(res.fun)


def _gaps(t, use):
    g = ((t % GAP_EVERY) < GAP_LEN) & (t > GAP_EVERY) & (t < t[-1] - GAP_EVERY)
    return g & use


def held_out_gain(r, H, use, dt, p, t):
    """Held-out prediction test of one channel: 8 s gaps every 64 s are left out of the smoother. Returns, per gap,
    the drop in mean square (r^2 - (r - prediction)^2, noise units) and the mean in-gap excess power over the noise
    (mean r^2 - kappa)."""
    gap = _gaps(t, use)
    A, Q, h, P0 = _ss(p, dt)
    _, s = _kalman(r, H, A, Q, h, P0, p["kappa"], use & ~gap)
    pred = H * s
    ids = np.cumsum(np.diff(np.r_[0, gap.astype(int)]) == 1)[gap] - 1
    cnt = np.bincount(ids)
    before = np.bincount(ids, r[gap] ** 2) / cnt
    after = np.bincount(ids, (r[gap] - pred[gap]) ** 2) / cnt
    return before - after, float(np.mean(before) - p["kappa"])


def select_hyperparameters(t, rA, rP, H, use, start=None, min_dlnl=50.0, min_gain=0.05, z=2.0) -> dict:
    """Presence gate + maximum likelihood for one harmonic. Each channel (AM, PM) gets Whittle-ML hyperparameters;
    a channel is a candidate if its lnL gain over white noise exceeds ``min_dlnl``. The candidates together (one
    carrier, so the test pools them) must predict at least ``min_gain`` of the excess power in held-out 8 s gaps,
    at ``z`` standard errors (from the scatter over gaps); then each candidate with a positive held-out gain of its
    own is kept. Reads only usable samples. Returns {"am": params or None, "pm": ..., "gate": {channel: (Delta lnL,
    held-out gain, standard error)}} (gain and error NaN for a channel that is not a candidate)."""
    dt = t[1] - t[0]
    out, gate, tests = {"am": None, "pm": None}, {}, {}
    for key, r in (("am", rA), ("pm", rP)):
        p, dll = ml_whittle(r, H, use, dt, (start or {}).get(key))
        gate[key] = (float(dll), np.nan, np.nan)
        if dll > min_dlnl:
            d, ex = held_out_gain(r, H, use, dt, p, t)
            tests[key] = (p, d, ex)
            g = np.mean(d) / ex if ex > 0 else 0.0
            gate[key] = (float(dll), float(g), float(np.std(d) / np.sqrt(len(d)) / ex) if ex > 0 else np.nan)
    if tests:
        d = sum(v[1] for v in tests.values())
        ex = sum(v[2] for v in tests.values())
        if ex > 0 and np.mean(d) > max(min_gain * ex, z * np.std(d) / np.sqrt(len(d))):
            for key, (p, dk, _) in tests.items():
                if np.mean(dk) > 0:
                    out[key] = p
    out["gate"] = gate
    return out


def fit_envelope(track, x, fs, n, coeffs, params="auto", flatten: bool = True, gate=None, start=None) -> dict:
    """Envelope of harmonic n on the tracker's grid: m(t) (fractional amplitude modulation) and d(t) (phase, rad).

    ``params``: "auto" (presence gate + maximum likelihood, see :func:`select_hyperparameters`; ``gate``: keyword
    overrides of the gate; ``start``: optimiser start, default START; the model never passes a previous fit, so a
    refit from scratch equals the driver's result), or fixed
    hyperparameters {"am": {...}, "pm": {...}} (either may be absent). ``flatten``: subtract the noise-preserving
    (square-root Wiener) estimate instead of the smoother mean, so the residual keeps a flat spectrum.
    Returns {"t", "m", "d", "params", "gate", "transfer"}; m = d = 0 if no channel is modelled. "transfer" is
    (nu [Hz offset from the harmonic], G): the fraction of the channel's amplitude at each offset that the template
    takes (None without flattening or without a modelled channel)."""
    t, rA, rP, H = carrier_frame(track, x, fs, n, coeffs)
    use = track.params["use"]
    dt = t[1] - t[0]
    info = None
    if params == "auto":
        sel = select_hyperparameters(t, rA, rP, H, use, start, **(gate or {}))
        info = sel.pop("gate")
        params = {k: v for k, v in sel.items() if v}
    sig = {"am": np.zeros(len(t)), "pm": np.zeros(len(t))}
    noise = 0.0
    for key, r in (("am", rA), ("pm", rP)):
        p = params.get(key)
        if not p:
            continue                                  # channel not modelled: no data, no noise in the filter
        A, Q, h, P0 = _ss(p, dt)
        _, s = _kalman(r, H, A, Q, h, P0, p.get("kappa", 1.0), use)
        sig[key] = H * s
        noise += p.get("kappa", 1.0)
    c = sig["am"] + 1j * sig["pm"]
    transfer = None
    if flatten and noise > 0:
        H2 = np.mean(H[use] ** 2)

        def model(f):                    # f in cycles per sample; the AM + i PM channel's modulation spectrum
            return H2 * sum(model_spectrum(params[k], dt, np.asarray(f) / dt) for k in ("am", "pm") if params.get(k))

        c, (g_nu, g) = _flatten(rA * bool(params.get("am")) + 1j * rP * bool(params.get("pm")), noise, use, c,
                                model=model)
        transfer = (g_nu / dt, g)
    return {"t": t, "m": c.real / H, "d": c.imag / H, "params": params, "gate": info, "transfer": transfer}


def envelope_template(track, n, coeffs, env: dict, times, chunk=1 << 20):
    """What the envelope adds to harmonic n's template: Re[a_n e^{i n (phi + 2 pi F_NOM t)} ((1 + m) e^{i d} - 1)]."""
    p, span = track.params, (track.t[0], track.t[-1])
    cm, cd = CubicSpline(env["t"], env["m"]), CubicSpline(env["t"], env["d"])
    out = np.zeros(len(times))
    for s0 in range(0, len(times), chunk):
        t = times[s0:s0 + chunk]
        tc = np.clip(t, env["t"][0], env["t"][-1])
        a = coupling_function(coeffs, span, p["coupling_order"], p["knot_spacing"])(t)
        ph = n * (track.phase_at(t) + TWO_PI * F_NOM * t)
        out[s0:s0 + chunk] = np.real(a * np.exp(1j * ph) * ((1 + cm(tc)) * np.exp(1j * cd(tc)) - 1))
    return out


