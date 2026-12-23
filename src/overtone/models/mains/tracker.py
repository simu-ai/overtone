"""Kalman phase tracker for the mains lines (60, 120, 180 Hz, ...), with no witness channel.

Model
-----
All mains harmonics share one grid phase φ(t) (notebook 4, commit 54e547a: 120/180 Hz are phase-locked to 60 Hz).
Harmonic n appears in the data as

    x(t) ⊃ Re[ a_n(t) · exp(i n φ(t)) · exp(2πi n F_NOM t) ],

with a complex coupling a_n(t) (constant, or a low-order Legendre polynomial in time).

The grid-frequency deviation δf = (dφ/dt)/2π follows the Matérn-3/2 process measured in notebook 4 (commit 54e547a)
(stationary rms σ, length scale ℓ). Optionally there is an extra white frequency jitter, entered as a
phase diffusion rate in rad²/s. The state is s = [φ (rad), δf (Hz), δf' (Hz/s)], with linear dynamics

    dφ/dt = 2π δf (+ jitter),   d/dt [δf, δf'] = [[0, 1], [−λ², −2λ]] [δf, δf'] + [0, w],   λ = √3/ℓ.

Measurements
------------
The band n·F_NOM ± B/2 of x is turned into a complex baseband series z_n, sampled at rate B. This uses
exactly the B·T Fourier bins of the band, so for locally white noise the samples are independent.
Each sample is observed through the non-linear map s ↦ a_n exp(i n φ). That gives an extended Kalman
filter (EKF) with an RTS smoother, alternated with least-squares refits of the couplings a_n.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import legendre
from scipy.interpolate import BSpline, CubicHermiteSpline
from scipy import fft as sp_fft
from scipy.linalg import expm

from .witness import F_NOM

TWO_PI = 2 * np.pi


# ------------------------------------------------------------------ measurements
def harmonic_bands(x, fs, harmonics=(1, 2, 3), bandwidth=2.0, taper=2.0, f_nom=F_NOM, offsets=None):
    """Complex basebands of the bands n·f_nom ± bandwidth/2, each sampled at rate ``bandwidth``.

    Only the FFT bins inside each band are kept, then inverse-transformed at the low rate (rectangular
    band, no full-rate inverse FFT). x is tapered over ``taper`` seconds at both ends.

    ``offsets`` (Hz, optional) gives extra bands at n·f_nom + offset, used to measure the noise next to
    each line.

    Returns (t, Z, noise): t = sample times (s from the start of x), Z = array (len(harmonics), len(t)).
    noise is None without offsets, otherwise an array (len(harmonics), len(offsets), len(t)).
    """
    x = np.asarray(x, float)
    N = len(x)
    T = N / fs
    w = np.ones(N)
    m = int(taper * fs)
    if m > 0:
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
        w[:m], w[-m:] = ramp, ramp[::-1]
    X = sp_fft.rfft((x - x.mean()) * w)
    M = int(round(bandwidth * T))           # bins per band = samples per output series
    t = np.arange(M) * T / M

    def band(fc):
        k0 = int(round(fc * T))
        d = np.arange(-(M // 2), M - M // 2)
        small = np.zeros(M, complex)
        small[d % M] = X[k0 + d]
        # (2/N): analytic signal; the (fc − k0/T) factor removes the rounding of the centre bin
        return 2 / N * M * np.fft.ifft(small) * np.exp(-TWO_PI * 1j * (fc - k0 / T) * t)

    Z = np.array([band(n * f_nom) for n in harmonics])
    noise = None
    if offsets is not None:
        noise = np.array([[band(n * f_nom + o) for o in offsets] for n in harmonics])
    return t, Z, noise


# ------------------------------------------------------------------ dynamics
def state_space(sigma, ell, dt, phase_diffusion=0.0, slow=None):
    """Discrete transition A and process covariance Q (Van Loan) for the state [φ, δf, δf'].

    slow = (sigma_s, tau_s) adds a fourth state: a slow Ornstein–Uhlenbeck wander of the frequency
    (rms sigma_s, correlation time tau_s), on top of the Matérn-3/2 wobble. Then
    δf = s[1] + s[3] and dφ/dt = 2π (s[1] + s[3]).
    """
    lam = np.sqrt(3) / ell
    d = 3 if slow is None else 4
    F = np.zeros((d, d))
    F[0, 1], F[1, 2], F[2, 1], F[2, 2] = TWO_PI, 1, -lam ** 2, -2 * lam
    qc = [phase_diffusion, 0.0, 4 * lam ** 3 * sigma ** 2]
    if slow is not None:
        sig_s, tau_s = slow
        F[0, 3], F[3, 3] = TWO_PI, -1 / tau_s
        qc.append(2 * sig_s ** 2 / tau_s)
    Mv = np.zeros((2 * d, 2 * d))
    Mv[:d, :d], Mv[:d, d:], Mv[d:, d:] = -F, np.diag(qc), F.T
    E = expm(Mv * dt)
    A = E[d:, d:].T
    Q = A @ E[:d, d:]
    return A, (Q + Q.T) / 2


def stationary_cov(sigma, ell, phase_var=10.0, slow=None):
    """Initial state covariance: stationary for the frequency states, wide for the phase."""
    lam = np.sqrt(3) / ell
    diag = [phase_var, sigma ** 2, (lam * sigma) ** 2] + ([] if slow is None else [slow[0] ** 2])
    return np.diag(diag)


# ------------------------------------------------------------------ couplings a_n(t)
def coupling_basis(t, span, order=0, knot_spacing=None):
    """Basis for the couplings a_n(t) over the time span (t0, t1).

    Legendre polynomials up to ``order``, or, if ``knot_spacing`` (s) is given, cubic B-splines with
    knots that far apart (for long stretches, where the coupling drifts on minute scales).
    """
    t0, t1 = span
    if knot_spacing is None:
        u = 2 * (np.asarray(t) - t0) / (t1 - t0) - 1
        return np.stack([legendre.legval(u, np.eye(order + 1)[j]) for j in range(order + 1)], axis=1)
    return BSpline.design_matrix(np.clip(t, t0, t1), _knots(span, knot_spacing), 3).toarray()


def _knots(span, knot_spacing):
    t0, t1 = span
    nk = max(1, int(round((t1 - t0) / knot_spacing)))
    return np.r_[[t0] * 3, np.linspace(t0, t1, nk + 1), [t1] * 3]


def coupling_function(coeffs, span, order=0, knot_spacing=None):
    """a(t) for one harmonic's coefficients, as a function evaluable at any times (cheap at full rate)."""
    t0, t1 = span
    if knot_spacing is None:
        return lambda t: legendre.legval(2 * (np.asarray(t) - t0) / (t1 - t0) - 1, coeffs)
    knots = _knots(span, knot_spacing)
    re, im = BSpline(knots, coeffs.real, 3), BSpline(knots, coeffs.imag, 3)
    return lambda t: re(np.clip(t, t0, t1)) + 1j * im(np.clip(t, t0, t1))


def fit_couplings(Z, phi, harmonics, basis, use=None):
    """Least squares for a_n(t) = basis @ c_n given φ: z_n e^{-i n φ} ≈ basis @ c_n."""
    use = slice(None) if use is None else use
    C = []
    for z, n in zip(Z, harmonics):
        y = (z * np.exp(-1j * n * phi))[use]
        c, *_ = np.linalg.lstsq(basis[use], y, rcond=None)
        C.append(c)
    return np.array(C)


# ------------------------------------------------------------------ the filter
def ekf_rts(Z, a, harmonics, R, A, Q, s0, P0, valid=None, smooth=True):
    """EKF over the samples of Z (harmonics × time), followed by an RTS smoother.

    a: couplings, array (harmonics × time). R: complex noise variance E|noise|² per harmonic.
    valid: boolean mask of samples to use (others are only predicted, e.g. the tapered ends).
    Every measurement depends on φ only, so the update is a rank-one (Sherman–Morrison) update.
    Returns dict: s (states, time × 3), P (time × 3 × 3), loglik, nis (normalised innovation², time).
    """
    H, K = Z.shape
    D = len(s0)
    n = np.asarray(harmonics, float)[:, None]
    rinv = 2.0 / np.asarray(R, float)          # 1 / variance of each real and imaginary part
    sp, Pp = np.empty((K, D)), np.empty((K, D, D))
    sf, Pf = np.empty((K, D)), np.empty((K, D, D))
    nis, loglik = np.empty(K), 0.0
    logdetR = np.sum(2 * np.log(1 / rinv))
    s, P = np.array(s0, float), np.array(P0, float)
    valid = np.ones(K, bool) if valid is None else valid
    nis[:] = np.nan
    for k in range(K):
        if k > 0:
            s = A @ s
            P = A @ P @ A.T + Q
        sp[k], Pp[k] = s, P
        if not valid[k]:
            sf[k], Pf[k] = s, P
            continue
        m = a[:, k] * np.exp(1j * n[:, 0] * s[0])           # predicted measurement per harmonic
        e = Z[:, k] - m
        dh = 1j * n[:, 0] * m                               # d m / d φ
        g = np.sum(rinv * np.abs(dh) ** 2)                  # hᵀ R⁻¹ h
        b = np.sum(rinv * np.real(np.conj(dh) * e))         # hᵀ R⁻¹ e
        q = np.sum(rinv * np.abs(e) ** 2)                   # eᵀ R⁻¹ e
        p00 = P[0, 0]
        den = 1 + p00 * g
        nis[k] = q - p00 * b ** 2 / den
        loglik += -0.5 * (nis[k] + logdetR + np.log(den) + 2 * H * np.log(TWO_PI))
        pc = P[:, 0].copy()
        s = s + pc * b / den
        P = P - np.outer(pc, pc) * g / den
        sf[k], Pf[k] = s, P
    if not smooth:
        return {"s": sf, "P": Pf, "loglik": loglik, "nis": nis}
    ss, Ps = sf.copy(), Pf.copy()
    for k in range(K - 2, -1, -1):
        G = Pf[k] @ A.T @ np.linalg.inv(Pp[k + 1])
        ss[k] = sf[k] + G @ (ss[k + 1] - sp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return {"s": ss, "P": Ps, "loglik": loglik, "nis": nis, "s_filt": sf}


# ------------------------------------------------------------------ result + driver
@dataclass
class MainsTrack:
    t: np.ndarray                 # sample times (s from data start)
    phi: np.ndarray               # grid phase φ (rad), relative to F_NOM
    dfreq: np.ndarray             # grid frequency − F_NOM (Hz)
    dfreq_rate: np.ndarray        # d(δf)/dt (Hz/s)
    phi_std: np.ndarray           # posterior std of φ (rad)
    dfreq_std: np.ndarray         # posterior std of δf (Hz)
    harmonics: tuple
    coeffs: np.ndarray            # Legendre coefficients of a_n(t), (harmonics × order+1)
    R: np.ndarray                 # noise variance E|z|² per harmonic (from the side bands)
    Z: np.ndarray                 # the measurements
    loglik: float
    nis: np.ndarray
    params: dict = field(default_factory=dict)

    def basis(self, t):
        p = self.params
        return coupling_basis(t, (self.t[0], self.t[-1]), p["coupling_order"], p["knot_spacing"])

    @property
    def couplings(self):
        return self.coeffs @ self.basis(self.t).T

    def line_snr(self):
        """Per harmonic: mean |a_n|² / noise variance per sample (the SNR of one sample)."""
        return np.mean(np.abs(self.couplings) ** 2, axis=1) / self.R

    def phase_at(self, t_new):
        """φ at arbitrary times: cubic Hermite interpolation, using dφ/dt = 2π δf."""
        return CubicHermiteSpline(self.t, self.phi, TWO_PI * self.dfreq)(t_new)

    def template(self, t_new, harmonics=None, coeffs=None):
        """Full-rate line template Σ_n Re[a_n(t) e^{i n φ(t)} e^{2πi n F_NOM t}] at times t_new.

        harmonics/coeffs override the fitted ones, e.g. to predict a harmonic that was not tracked.
        """
        harmonics = self.harmonics if harmonics is None else harmonics
        coeffs = self.coeffs if coeffs is None else coeffs
        p, span = self.params, (self.t[0], self.t[-1])
        ph = self.phase_at(t_new) + TWO_PI * F_NOM * t_new
        out = np.zeros(len(t_new))
        for n, c in zip(harmonics, coeffs):
            a = coupling_function(c, span, p["coupling_order"], p["knot_spacing"])(t_new)
            out += np.real(a * np.exp(1j * n * ph))
        return out


def _start(phi, t, use, span=10.0):
    """Initial state at t[0] from a phase guess: the straight line through the guess over the first
    ``span`` s of used samples (the samples before them are tapered and unreliable)."""
    k = np.flatnonzero(use & (t <= t[use][0] + span))
    slope, icpt = np.polyfit(t[k], phi[k], 1)
    return [icpt + slope * t[0], slope / TWO_PI, 0.0, 0.0]


def track_mains(x, fs, harmonics=(1, 2, 3), sigma=13e-3, ell=21.0, phase_diffusion=0.0, slow=None,
                bandwidth=2.0, coupling_order=0, knot_spacing=None, iterations=4, taper=2.0, trim=None, noise_offsets=(-1.5, 1.5), exclude=None):
    """Track the mains phase in x (any channel containing the lines) and return a MainsTrack.

    σ (Hz) and ℓ (s): Matérn-3/2 prior of the grid frequency (notebook 4, commit 54e547a: σ ≈ 13 mHz, ℓ ≈ 21 s).
    slow = (σ_s, τ_s): optional extra slow OU wander of the frequency (for stretches of an hour).
    bandwidth: width of each harmonic band and output sample rate (Hz). coupling_order: Legendre order
    of the couplings a_n(t) (0 = constant, enough for a minute), or ``knot_spacing`` (s) for cubic-spline
    couplings on long stretches.
    The first and last ``trim`` s (default: the taper + one sample) are ignored when fitting the couplings.

    Iteration: (1) initial φ, from two guesses (unwrapped phase of the cleanest harmonic; best constant
    frequency), (2) least-squares couplings, (3) EKF + RTS smoother for φ, back to (2). Of the two
    guesses the one with the higher final likelihood is kept.

    exclude: optional boolean mask at the full rate of x, True = do not use. A decimated sample is dropped
    from ``use`` (no EKF update, no coupling fit) if any full-rate sample in its 1/bandwidth window
    (centred on the sample) is excluded.
    """
    harmonics = tuple(harmonics)
    bw = bandwidth
    offs = [o * bw for o in noise_offsets]
    t, Z, noise = harmonic_bands(x, fs, harmonics, bw, taper, offsets=offs)
    trim = taper + 1 / bw if trim is None else trim
    use = (t >= trim) & (t <= t[-1] - trim)
    if exclude is not None:
        exclude = np.asarray(exclude, bool)
        if exclude.shape != np.shape(x):
            raise ValueError("exclude must have the same shape as x")
        c = np.concatenate([[0], np.cumsum(exclude)])
        lo = np.clip(np.round((t - 0.5 / bw) * fs).astype(int), 0, len(x))
        hi = np.clip(np.round((t + 0.5 / bw) * fs).astype(int), 0, len(x))
        use &= (c[hi] - c[lo]) == 0
    R = np.array([np.median([np.mean(np.abs(nz[use]) ** 2) for nz in nb]) for nb in noise])

    basis = coupling_basis(t, (t[0], t[-1]), coupling_order, knot_spacing)
    A, Q = state_space(sigma, ell, 1 / bw, phase_diffusion, slow)
    P0 = stationary_cov(sigma, ell, phase_var=0.3, slow=slow)

    def refine(phi):
        for _ in range(iterations):
            C = fit_couplings(Z, phi, harmonics, basis, use)
            out = ekf_rts(Z, C @ basis.T, harmonics, R, A, Q, _start(phi, t, use)[:len(P0)], P0, use)
            phi = out["s"][:, 0]
        C = fit_couplings(Z, phi, harmonics, basis, use)
        # final pass with the final couplings, for a consistent likelihood / NIS
        return C, ekf_rts(Z, C @ basis.T, harmonics, R, A, Q, _start(phi, t, use)[:len(P0)], P0, use)

    # (1) two starting guesses for φ; keep the one that ends with the higher likelihood
    #  a) unwrapped phase of the harmonic with the highest power over its noise (good at high SNR)
    best = int(np.argmax(np.mean(np.abs(Z[:, use]) ** 2, axis=1) / R))
    starts = [np.unwrap(np.angle(Z[best])) / harmonics[best]]
    #  b) the constant frequency offset that maximises the coherent power of all harmonics (low SNR)
    grid = np.linspace(-4 * sigma, 4 * sigma, 161)
    E = np.exp(-TWO_PI * 1j * np.outer(grid, t[use]))
    power = sum(np.abs((E ** n) @ z[use]) ** 2 / r for z, n, r in zip(Z, harmonics, R))
    starts.append(TWO_PI * grid[np.argmax(power)] * t)
    C, out = max((refine(p0) for p0 in starts), key=lambda r: r[1]["loglik"])
    s, P = out["s"], out["P"]
    if slow is None:
        dfreq, dfreq_var = s[:, 1], P[:, 1, 1]
    else:
        dfreq, dfreq_var = s[:, 1] + s[:, 3], P[:, 1, 1] + P[:, 3, 3] + 2 * P[:, 1, 3]
    return MainsTrack(t=t, phi=s[:, 0], dfreq=dfreq, dfreq_rate=s[:, 2], phi_std=np.sqrt(P[:, 0, 0]),
                      dfreq_std=np.sqrt(dfreq_var),
                      harmonics=harmonics, coeffs=C, R=R, Z=Z, loglik=out["loglik"], nis=out["nis"],
                      params={"sigma": sigma, "ell": ell, "phase_diffusion": phase_diffusion, "slow": slow,
                              "bandwidth": bw, "taper": taper, "coupling_order": coupling_order,
                              "knot_spacing": knot_spacing, "use": use})


def refit_coupling(track, x, fs, n):
    """Couplings for a harmonic n that was NOT used for tracking, given the tracked φ (held-out test)."""
    t, Z, _ = harmonic_bands(x, fs, (n,), track.params["bandwidth"], track.params["taper"])
    return fit_couplings(Z, track.phi, (n,), track.basis(t), track.params["use"])
