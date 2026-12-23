"""Batched complex Kalman filter and RTS smoother for a sum of damped driven oscillators.

State: m complex amplitudes a_j (the baseband envelopes of m narrow lines in one band), each a complex AR(1)
    a_{j,k} = phi_j a_{j,k-1} + w_{j,k},   w ~ CN(0, q_j),   phi_j = rho_j exp(i omega_j),
which is the exact baseband form of a harmonic oscillator driven by white noise (a Lorentzian line of FWHM
-ln(rho)/(pi dt) Hz centred omega/(2 pi dt) Hz from the band centre). rho = 1, q = 0 is a fixed sinusoid.
Observation: y_k = h_k sum_j a_{j,k} + e_k, e ~ CN(0, R); h_k = 1 + c g(t_k) is an optional known multiplier
(the detector-gain wobble). Samples with miss[k] = True get no update (protected or held-out samples).

Everything is vectorised over a leading batch axis B (independent problems sharing the time grid and missing
pattern), so a central-difference gradient over p hyperparameters costs a single pass with B = 2p + 1.
"""
from __future__ import annotations

import numpy as np

DIFFUSE = 1e9   # initial variance cap for non-stationary states (rho = 1)


def kalman(y, miss, phi, q, R, h=None, P0=None, smooth=False):
    """Filter (and optionally smooth) a batch of problems.

    y: (B, n) or (n,) complex; miss: (n,) bool; phi, q: (B, m); R: (B,); h: None, (n,) or (B, n) (complex ok);
    P0: (B, m) initial variances (default: stationary q / (1 - |phi|^2), capped at DIFFUSE).
    Returns ll (B,) [exact Gaussian log-likelihood of the observed samples], and if smooth also
    s (B, n, m) smoothed states and V (B, n) = Var(sum_j a_j | all observed data) (smoothed).
    """
    phi = np.atleast_2d(np.asarray(phi, complex))
    q = np.atleast_2d(np.asarray(q, float))
    B, m = phi.shape
    y = np.broadcast_to(np.asarray(y, complex), (B, np.shape(y)[-1]))
    n = y.shape[1]
    R = np.broadcast_to(np.asarray(R, float), (B,))
    if h is None:
        hb = None
    else:
        hb = np.broadcast_to(np.asarray(h, complex), (B, n))
    if P0 is None:
        P0 = np.minimum(q / np.maximum(1 - np.abs(phi) ** 2, 1e-300), DIFFUSE)
        P0 = np.where((np.abs(phi) >= 1) & (q == 0), DIFFUSE, P0)
    a = np.zeros((B, m), complex)
    P = np.zeros((B, m, m), complex)
    idx = np.arange(m)
    P[:, idx, idx] = P0
    Qd = np.zeros((B, m, m))
    Qd[:, idx, idx] = q
    Phi2 = phi[:, :, None] * np.conj(phi)[:, None, :]
    ll = np.zeros(B)
    if smooth:
        ap = np.empty((n, B, m), complex); Pp = np.empty((n, B, m, m), complex)
        af = np.empty((n, B, m), complex); Pf = np.empty((n, B, m, m), complex)
    lp = np.log(np.pi)
    for k in range(n):
        if k:
            a = phi * a
            P = Phi2 * P + Qd
        if smooth:
            ap[k] = a; Pp[k] = P
        if not miss[k]:
            Ps = P.sum(-1)                                  # P 1
            if hb is None:
                PH = Ps
                F = Ps.sum(-1).real + R
                v = y[:, k] - a.sum(-1)
            else:
                hk = hb[:, k]
                PH = Ps * np.conj(hk)[:, None]
                F = (Ps.sum(-1) * np.abs(hk) ** 2).real + R
                v = y[:, k] - hk * a.sum(-1)
            K = PH / F[:, None]
            a = a + K * v[:, None]
            P = P - K[:, :, None] * np.conj(PH)[:, None, :]
            P = 0.5 * (P + np.conj(np.swapaxes(P, 1, 2)))
            ll -= lp + np.log(F) + (v.real ** 2 + v.imag ** 2) / F
        if smooth:
            af[k] = a; Pf[k] = P
    if not smooth:
        return ll
    s = np.empty((n, B, m), complex); Vs = np.empty((n, B, m, m), complex)
    s[-1] = af[-1]; Vs[-1] = Pf[-1]
    for k in range(n - 2, -1, -1):
        # C = P_k Phi^H Pp_{k+1}^{-1} = (Pp_{k+1}^{-1} Phi P_k)^H
        PhiP = phi[:, :, None] * Pf[k]
        C = np.conj(np.swapaxes(np.linalg.solve(Pp[k + 1], PhiP), 1, 2))
        s[k] = af[k] + np.einsum("bij,bj->bi", C, s[k + 1] - ap[k + 1])
        Vs[k] = Pf[k] + C @ (Vs[k + 1] - Pp[k + 1]) @ np.conj(np.swapaxes(C, 1, 2))
    V = Vs.sum((-1, -2)).real                               # Var(sum_j a_j)
    return ll, np.moveaxis(s, 0, 1), V.T


def dense_loglik(y, miss, phi, q, R, h=None):
    """Brute-force Gaussian log-likelihood (n x n covariance) for validating `kalman` on short series."""
    y = np.asarray(y, complex); n = len(y)
    k = np.arange(n)
    obs = ~np.asarray(miss, bool)
    hk = np.ones(n, complex) if h is None else np.asarray(h, complex)
    C = np.zeros((n, n), complex)
    for p, qq in zip(np.atleast_1d(phi), np.atleast_1d(q)):
        var = qq / (1 - abs(p) ** 2)
        d = k[:, None] - k[None, :]
        # Cov(a_i, a_j) = var phi^(i-j) for i >= j, conj for i < j
        Cj = np.where(d >= 0, var * p ** np.abs(d), var * np.conj(p) ** np.abs(d))
        C += Cj
    C = hk[:, None] * C * np.conj(hk)[None, :] + R * np.eye(n)
    C = C[np.ix_(obs, obs)]; yo = y[obs]
    sign, logdet = np.linalg.slogdet(C)
    return float(-(obs.sum() * np.log(np.pi) + logdet + np.real(np.conj(yo) @ np.linalg.solve(C, yo))))
