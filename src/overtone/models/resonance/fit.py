"""Hyperparameter ML and smoothing for one band ("cluster") of narrow lines.

Kinds of model for a cluster of m modes (all share the band's white noise R):
  "L"  : each mode a Lorentzian (complex AR(1)): centre nu_j, FWHM gamma_j, stationary power sigma2_j;
  "C"  : each mode a coherent carrier (fixed complex amplitude, broad prior) PLUS a Lorentzian "pedestal" at the
         same centre (= the carrier times a stochastic complex AM/PM factor of bandwidth gamma_j);
  "F"  : fixed sinusoids only (rho = 1, q = 0) - a least-squares fit with nu_j by ML;
  a trailing "g" ("Lg", "Cg", "Fg"): the band is observed through h(t) = 1 + c g(t), g the detector gain
         wobble of the response component, complex c shared by the cluster (fitted by ML, or fixed).
Units: the envelope y is normalised so that line powers are in Hz-equivalents of the floor (|A|^2 / 2S);
the white-noise variance per sample is then R ~ fsd (root-raised-cosine extraction, see band.py).

The template envelope (`template_envelope`) is the smoothed carrier plus a square-root-Wiener estimate of the
Lorentzian part, so that the residual's spectrum in the band is the white level R (no Wiener notch).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.signal import find_peaks
from scipy.signal.windows import blackmanharris

from .kalman import kalman

FD = 1e-4          # central-difference step in scaled parameter units
GAMMA_MAX = 0.05   # Hz: a "line" broader than this is part of the noise floor, not a resonance
CARRIER_PRIOR = 10.0   # carrier prior variance, in units of the band's mean |y|^2 (broad but proper)


def state_model(kind, nu, gam, pw, fsd, Pc):
    """Batched (B, m) mode parameters -> phi, q, P0 of the Kalman state (B, m or 2m)."""
    base = kind.rstrip("g")
    w = np.exp(2j * np.pi * nu / fsd)
    if base == "F":
        return w, np.zeros(nu.shape), np.broadcast_to(Pc, nu.shape).astype(float)
    rho = np.exp(-np.pi * gam / fsd)
    phiL, qL, P0L = rho * w, pw * (1 - rho ** 2), pw
    if base == "L":
        return phiL, qL, P0L
    return (np.concatenate([w, phiL], -1), np.concatenate([np.zeros(nu.shape), qL], -1),
            np.concatenate([np.broadcast_to(Pc, nu.shape), P0L], -1))


@dataclass
class ClusterFit:
    kind: str
    fsd: float
    nu: np.ndarray                 # mode centres relative to the band centre, Hz
    gamma: np.ndarray              # FWHM of the Lorentzian part, Hz (0 for "F")
    power: np.ndarray              # stationary power of the Lorentzian part, Hz-eq (0 for "F")
    R: float
    c: complex = 0j
    Pc: float = 0.0                # carrier prior variance ("C", "F")
    ll: float = np.nan
    n_iter: int = 0
    success: bool = True
    extra: dict = field(default_factory=dict)

    def state(self):
        phi, q, P0 = state_model(self.kind, self.nu[None], self.gamma[None], self.power[None], self.fsd, self.Pc)
        return phi[0], q[0], P0[0]

    def h(self, g):
        return None if (g is None or not self.kind.endswith("g")) else 1 + self.c * g


def find_modes(y, fsd, good, T, max_modes=8, seg=1024.0, prominence=0.5, thr=10.0, rel=1e-6, min_sep=0.006):
    """Mode centres (Hz from the band centre) from a Welch periodogram (Blackman-Harris, `seg` s, 50 % overlap:
    sidelobes < -92 dB, so a 1e8 x floor violin mode has no spurious side peaks) over
    segments free of flagged samples. A peak needs a log10 prominence >= `prominence`, a height > thr x the
    median floor and > rel x the band maximum, and must lie in the flat part of the band. Peaks closer than
    `min_sep` merge (the stronger wins). Returns centres, (nu, P, floor)."""
    run = _longest_run(good)
    L = int(min(seg * fsd, max(64, (run[1] - run[0]) // 2)))    # >= 2 segments in the longest clean stretch
    w = blackmanharris(L)
    nfft = 4 * L
    acc, cnt = np.zeros(nfft), 0
    for i0 in range(0, len(y) - L + 1, L // 2):
        if good[i0:i0 + L].all():
            acc += np.abs(np.fft.fft(y[i0:i0 + L] * w, nfft)) ** 2
            cnt += 1
    P = np.fft.fftshift(acc / max(cnt, 1) / np.sum(w ** 2))
    nu = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fsd))
    floor = np.median(P)
    lp = np.log10(P)
    inside = np.abs(nu) < 0.35 * fsd
    dist = max(1, int(min_sep / (nu[1] - nu[0])))
    pk, _ = find_peaks(lp, prominence=prominence, distance=dist)
    keep = [p for p in pk if inside[p] and P[p] > thr * floor and P[p] > rel * P[inside].max()]
    keep = sorted(keep, key=lambda p: -P[p])[:max_modes]
    out = []
    for p in sorted(keep):
        a, b, c = np.log(P[p - 1:p + 2])
        d = a - 2 * b + c
        off = 0.5 * (a - c) / d if d < 0 else 0.0
        out.append(nu[p] + off * (nu[1] - nu[0]))
    out = refine_nu(y, ~good, fsd, np.array(out))
    return out, (nu, P, floor, np.array([P[p] for p in sorted(keep)]))


def refine_nu(y, miss, fsd, nu0, half=0.003, step_T=0.05):
    """Refine centres on the full-length DTFT of the unflagged samples (resolution 1/T, grid step_T / T within
    +-half Hz, then parabolic): a carrier's likelihood oscillates in nu with period ~1/T, so the optimiser needs a
    start within ~0.3/T of the peak."""
    if len(nu0) == 0:
        return nu0
    t = np.flatnonzero(~miss) / fsd
    z = y[~miss]
    T = len(y) / fsd
    out = []
    for v in nu0:
        grid = v + np.arange(-half, half + 1e-12, step_T / T)
        p = np.abs(np.exp(-2j * np.pi * np.outer(grid, t)) @ z)
        i = int(np.argmax(p))
        f = grid[i]
        if 0 < i < len(grid) - 1:
            a, b, c = p[i - 1:i + 2]
            d = a - 2 * b + c
            if d < 0:
                f += 0.5 * (a - c) / d * (grid[1] - grid[0])
        out.append(f)
    return np.array(out)


def _longest_run(good):
    best, start, bl = (0, 0), None, 0
    for i, g in enumerate(np.append(good, False)):
        if g and start is None:
            start = i
        elif not g and start is not None:
            if i - start > bl:
                bl, best = i - start, (start, i)
            start = None
    return best


class _Problem:
    """Parameter packing for one cluster: [nu (units 1/T)] [log10 gamma, log10 power]? [log10 R] [Re c, Im c]?"""

    def __init__(self, kind, fsd, T, m, Pc, fixed_c=None):
        self.kind, self.fsd, self.T, self.m, self.Pc = kind, fsd, T, m, Pc
        self.lor = kind.rstrip("g") in ("L", "C")
        self.has_c = kind.endswith("g") and fixed_c is None
        self.fixed_c = fixed_c

    def pack(self, nu, lgam, lpow, lR, c):
        th = [nu * self.T]
        if self.lor:
            th += [lgam, lpow]
        th += [[lR]]
        if self.has_c:
            th += [[c.real, c.imag]]
        return np.concatenate(th)

    def unpack(self, th):
        th = np.atleast_2d(th)
        m = self.m
        nu = th[:, :m] / self.T
        i = m
        if self.lor:
            gam = 10 ** th[:, i:i + m]; pw = 10 ** th[:, i + m:i + 2 * m]; i += 2 * m
        else:
            gam = np.zeros_like(nu); pw = np.zeros_like(nu)
        R = 10 ** th[:, i]; i += 1
        if self.has_c:
            c = th[:, i] + 1j * th[:, i + 1]
        else:
            c = np.full(len(th), 0j if self.fixed_c is None else self.fixed_c)
        return nu, gam, pw, R, c


def _h(c, g, kind):
    if g is None or not kind.endswith("g"):
        return None
    return 1 + c[:, None] * g[None, :]


def fit_cluster(y, miss, fsd, T, nu0, kind="L", g=None, gamma0=None, power0=None, fixed_c=None,
                nu_halfwidth=None, maxiter=300, R_expected=None):
    """ML hyperparameters of one cluster. y normalised (Hz-eq units), miss (n,) bool, nu0 initial centres (Hz).
    g: gain wobble on the envelope grid (kinds ending in 'g'); fixed_c: use this c instead of fitting it.
    R is bounded to [0.5, 2] x R_expected (the white floor, e.g. `local_R`; default: from first differences)."""
    nu0 = np.atleast_1d(np.asarray(nu0, float))
    m = len(nu0)
    obs = ~miss
    Pc = CARRIER_PRIOR * float(np.mean(np.abs(y[obs]) ** 2))
    pr = _Problem(kind, fsd, T, m, Pc, fixed_c)
    R0 = R_expected if R_expected is not None else _robust_R(y, obs)
    if gamma0 is None:
        gamma0 = np.full(m, 2.0 / T)
    if power0 is None:
        power0 = np.full(m, max(np.mean(np.abs(y[obs]) ** 2) - R0, 1.0) / m)
        if kind.startswith("C"):
            power0 = power0 * 0.01
    th0 = pr.pack(nu0, np.log10(np.clip(gamma0, 0.06 / T, GAMMA_MAX)), np.log10(np.maximum(power0, 1e-2)),
                  np.log10(R0), 0j)
    if nu_halfwidth is None:        # a carrier's centre is known to < 1/T after `refine_nu`; a broad line's is not
        nu_halfwidth = 1.5 / T if kind[0] in "CF" else max(20.0 / T, 0.005)
    hw = nu_halfwidth * T
    lo, hi = list(nu0 * T - hw), list(nu0 * T + hw)
    if pr.lor:
        lo += [np.log10(0.05 / T)] * m + [-3.0] * m
        hi += [np.log10(min(GAMMA_MAX, 0.3 * fsd))] * m + [12.0] * m
    lo += [np.log10(0.5 * R0)]; hi += [np.log10(2.0 * R0)]
    if pr.has_c:
        lo += [-200.0, -200.0]; hi += [200.0, 200.0]
    bounds = list(zip(lo, hi))
    th0 = np.clip(th0, lo, hi)
    p = len(th0)
    E = np.vstack([np.zeros(p), FD * np.eye(p), -FD * np.eye(p)])

    def fg(th):
        nu, gam, pw, R, c = pr.unpack(th[None, :] + E)
        phi, q, P0 = state_model(kind, nu, gam, pw, fsd, Pc)
        ll = kalman(y, miss, phi, q, R, h=_h(c, g, kind), P0=P0)
        return -ll[0], -(ll[1:p + 1] - ll[p + 1:]) / (2 * FD)

    opts = dict(maxiter=maxiter, ftol=1e-13, gtol=1e-6, maxcor=20)
    res = minimize(fg, th0, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
    nit = res.nit
    for _ in range(2):                  # ABNORMAL line search (finite-difference gradient): restart
        if res.success or nit >= maxiter:
            break
        res = minimize(fg, res.x, jac=True, method="L-BFGS-B", bounds=bounds, options={**opts, "maxiter": maxiter - nit})
        nit += res.nit
    nu, gam, pw, R, c = pr.unpack(res.x)
    return ClusterFit(kind, fsd, nu[0], gam[0], pw[0], float(R[0]), complex(c[0]), Pc, float(-res.fun), int(nit),
                      bool(res.success), dict(message=str(res.message)))


def smooth(fit: ClusterFit, y, miss, g=None):
    """Smoothed template envelope h * sum_j a_j, its variance, the log-likelihood, and the per-mode states."""
    phi, q, P0 = fit.state()
    h = fit.h(g)
    ll, s, V = kalman(y, miss, phi[None], q[None], np.array([fit.R]), h=h, P0=P0[None], smooth=True)
    ssum = s[0].sum(-1)
    if h is not None:
        return h * ssum, V[0] * np.abs(h) ** 2, ll[0], s[0]
    return ssum, V[0], ll[0], s[0]


def pedestal_spectrum(fit: ClusterFit, theta):
    """Spectrum (per-sample variance units, white noise = R) of the band's Lorentzian part at normalised angular
    frequencies theta (rad / sample): sum_j q_j / |1 - phi_j exp(-i theta)|^2 over the Lorentzian states."""
    base = fit.kind.rstrip("g")
    if base == "F":
        return np.zeros(len(theta))
    rho = np.exp(-np.pi * fit.gamma / fit.fsd)
    phi = rho * np.exp(2j * np.pi * fit.nu / fit.fsd)
    q = fit.power * (1 - rho ** 2)
    z = np.exp(-1j * np.asarray(theta))[:, None]
    return np.sum(q[None, :] / np.abs(1 - phi[None, :] * z) ** 2, axis=1)


CHECK_HZ = 1 / 32   # Hz (0: no check); resolution at which the template's line spectrum is checked against the data


def _runs(mask):
    """(start, stop) index pairs of the runs of True in a boolean array."""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def ar_coefficients(u, good, p):
    """Complex AR(p) coefficients a (u_k = sum_j a_j u_{k-j} + e_k) by least squares over every window of p + 1
    samples that are all ``good``; None if there are fewer than 4 p such windows."""
    win = np.convolve(np.asarray(good, int), np.ones(p + 1, int), "valid") == p + 1   # [i - p, i] all good
    rows = np.flatnonzero(win) + p
    if len(rows) < 4 * p:
        return None
    A = np.stack([u[rows - j] for j in range(1, p + 1)], 1)
    return np.linalg.lstsq(A, u[rows], rcond=None)[0]


def lsar_fill(u, miss, p):
    """Fill each interior run of missing samples of the complex series u by least-squares AR interpolation:
    the AR(p) is fitted on the observed samples only, and the missing samples minimise the summed squared
    prediction error over the run and p samples either side (Janssen et al. 1986). Runs touching an end and
    series too short for the AR fit are left as they are. Only observed samples (and earlier fills) enter."""
    u = np.array(u, complex)
    a = ar_coefficients(u, ~np.asarray(miss, bool), p)
    if a is None:
        return u
    c = np.r_[1.0, -a][::-1]                        # e_k = c . u[k - p : k + 1]
    n = len(u)
    for s, e in _runs(miss):
        if s == 0 or e == n:
            continue
        lo, hi = max(0, s - p), min(n, e + p)
        m = hi - lo
        E = np.zeros((m - p, m), complex)
        for r in range(m - p):
            E[r, r:r + p + 1] = c
        unk = np.arange(s - lo, e - lo)
        kn = np.r_[np.arange(0, s - lo), np.arange(e - lo, m)]
        u[s:e] = np.linalg.lstsq(E[:, unk], -E[:, kn] @ u[lo:hi][kn], rcond=None)[0]
    return u


def template_envelope(fit: ClusterFit, y, miss, g=None, allowed=None, R_floor=None, fill=None):
    """The envelope to subtract, its posterior variance, the log-likelihood, and the transfer (nu [Hz from the
    band centre], G) of the stochastic part.

    The smoother mean of a stochastic (Lorentzian) line would leave a Wiener notch: in the line core the residual
    spectrum would be R^2 / (S + R) < R. Instead (as in the mains envelope), the carrier part (kinds C, F: the
    smoothed fixed amplitudes) is subtracted as is, and the rest of the band, u = y - carrier, is filtered with the
    square-root Wiener gain G = 1 - sqrt(R / (S_L + R)) (S_L the fitted Lorentzian spectrum), so that the residual
    spectrum |1 - G|^2 (S_L + R) is exactly R: flat at the floor. Missing samples (protected, guard, ends) are
    filled first, so no missing sample's data enters. Zero-padded to 2n (no wrap-around of the ends).

    ``fill``: None, the smoother's prediction (v1.0); or p, an integer AR order: interior gaps of u are filled by
    least-squares AR(p) interpolation (`lsar_fill`, AR fitted on the observed u), the ends by the smoother. The
    Lorentzian prediction relaxes to zero within ~1 / (pi gamma) of the gap's edges, which on real data loses lines
    the fitted model describes badly but which are steady across the gap (a pedestal at the width bound standing in
    for a slow drift of the line: GW151226 H1 508.4-508.8 Hz, residual 15 x the floor over a held-out gap with the
    smoother, 1.2 x with the AR fill; MODEL.md).

    ``allowed`` = (nu_lo, nu_hi): G is zero outside the band's own interval, so that bands which partition the
    frequency axis never take the same data (a neighbour's line inside this band's flat part is the neighbour's;
    without this, Jacobi sweeps over abutting bands oscillate in sign).

    Two safeguards against over-subtraction where the Lorentzian is a poor shape (a loud, non-stationary mode whose
    hour spectrum has narrower-than-Lorentzian skirts: the fit then puts a pedestal at the width bound and pushes R
    to its lower bound, and the template would take 70-99 % of the floor around the line):
    - the white level in G is max(R, R_floor); the caller passes R_floor (the smaller of the band's median-based
      white level ``local_R`` and the floor next to the band) when R sits at its lower bound, so the residual in the line core is not pushed below the floor;
    - the model's total spectrum S_L + R is scaled down where it exceeds the data's: both are smoothed over
      CHECK_HZ = 1/32 Hz (k bins of the 2n-point FFT, ~k/2 independent), and where the ratio data / model is
      below tol = 1 - 3 / sqrt(k / 2) (0.73 for an hour; 3 sigma of the ratio's noise for a correct model) the
      model is replaced by the data's smoothed spectrum. This only ever reduces G, and leaves it unchanged wherever
      the Lorentzian is consistent with the data."""
    s, V, ll, states = smooth(fit, y, miss, g=g)
    base = fit.kind.rstrip("g")
    if base == "F":
        return s, V, ll, None
    m = len(fit.nu)
    h = fit.h(g)
    carrier = states[:, :m].sum(-1) if base == "C" else np.zeros(len(y), complex)
    if h is not None:
        carrier = carrier * h
    u = np.where(miss, s, y) - carrier
    if fill is not None:
        u = lsar_fill(u, miss, int(fill))
    n = len(y)
    N2 = 2 * n
    theta = 2 * np.pi * np.fft.fftfreq(N2)
    U = np.fft.fft(u, N2)
    R = fit.R if R_floor is None else max(fit.R, R_floor)
    total = pedestal_spectrum(fit, theta) + fit.R
    if CHECK_HZ:
        k = max(1, int(round(CHECK_HZ * N2 / fit.fsd)))
        rho = uniform_filter1d(np.abs(U) ** 2 / n, k, mode="wrap") / uniform_filter1d(total, k, mode="wrap")
        tol = 1 - 3 / np.sqrt(k / 2)          # 3 sigma of the smoothed ratio (k / 2 independent bins at 2x padding)
        total = total * np.where(rho >= tol, 1.0, rho)
    S = np.maximum(total - R, 0.0)
    G = 1 - np.sqrt(R / (S + R))
    if allowed is not None:
        nu = theta * fit.fsd / (2 * np.pi)
        G[(nu < allowed[0]) | (nu > allowed[1])] = 0.0
    env = carrier + np.fft.ifft(G * U)[:n]
    order = np.argsort(theta)
    return env, V, ll, (theta[order] * fit.fsd / (2 * np.pi), G[order])


def local_R(y, miss, fsd, allowed=None):
    """White-noise variance per envelope sample: median / ln 2 of the Hann periodogram of the longest unflagged
    stretch over the flat part of the band (robust to lines occupying a minority of bins; no gap leakage).

    ``allowed`` = (nu_lo, nu_hi) restricts it to the band's own interval: in a forest of abutting bands the rest of
    the flat part is the neighbours', whose templates have been subtracted (their over-subtraction would otherwise
    feed back into this band's white level)."""
    a, b = _longest_run(~miss)
    yy = y[a:b]
    w = np.hanning(len(yy))
    P = np.abs(np.fft.fft(yy * w)) ** 2 / np.sum(w ** 2)
    nu = np.fft.fftfreq(len(yy), 1 / fsd)
    k = np.abs(nu) < 0.35 * fsd
    if allowed is not None:
        k &= (nu >= allowed[0]) & (nu <= allowed[1])
    return float(np.median(P[k]) / np.log(2))


def _robust_R(y, obs):
    """White-noise variance per sample from the first difference's median (lines are slow, noise is white)."""
    d = np.diff(y)[obs[1:] & obs[:-1]]
    return float(np.median(np.abs(d) ** 2) / np.log(2) / 2)


def build_cluster(y, miss, fsd, T, kind="L", g=None, max_modes=8, dll=15.0, verbose=False, R_expected=None,
                  allowed=None):
    """Greedy model building: start from the strongest Welch peak, add the next candidate peak (not inside an
    accepted mode's width) when the ML log-likelihood gains more than `dll` (3 new parameters; BIC ~ 12)."""
    cand, (nu, P, floor, height) = find_modes(y, fsd, ~miss, T, max_modes=max_modes)
    if allowed is not None and len(cand):          # modes outside the band's own interval belong to a neighbour
        k = (cand >= allowed[0]) & (cand <= allowed[1])
        cand, height = cand[k], height[k]
    if R_expected is None:
        R_expected = local_R(y, miss, fsd)
    if len(cand) == 0:
        return None
    order = np.argsort(-height)
    cand, height = cand[order], height[order]
    dnu = nu[1] - nu[0]
    pw0 = lambda h: max(h * 4 * dnu, 0.1)
    # every unmistakable line (> 1e4 x the floor: speckle cannot reach that) goes in at once, so that a loud
    # neighbour is never absorbed into the first mode's pedestal; the rest are added greedily
    n0 = max(1, int(np.sum(height > 1e4 * floor)))
    p0 = np.array([pw0(h) for h in height[:n0]]) * (0.01 if kind.startswith('C') else 1)
    fit = fit_cluster(y, miss, fsd, T, cand[:n0], kind, g=g, R_expected=R_expected, power0=p0)
    tried = [(float(c), True, np.inf) for c in cand[:n0]]
    for c, h in zip(cand[n0:], height[n0:]):
        if np.any(np.abs(c - fit.nu) < np.maximum(2 * fit.gamma, 0.004)):
            tried.append((float(c), False, 0.0)); continue
        g0 = np.append(np.maximum(fit.gamma, 0.1 / T), 2.0 / T)
        p0 = np.append(np.maximum(fit.power, 1e-2), pw0(h) * (0.01 if kind.startswith('C') else 1))
        trial = fit_cluster(y, miss, fsd, T, np.append(fit.nu, c), kind, g=g, gamma0=g0, power0=p0,
                            R_expected=R_expected)
        gain = trial.ll - fit.ll
        if verbose:
            print(f"  candidate {c:+.4f}: dLL {gain:.1f}", flush=True)
        if gain > dll:
            fit = trial
        tried.append((float(c), bool(gain > dll), float(gain)))
    fit.extra["candidates"] = tried
    return fit
