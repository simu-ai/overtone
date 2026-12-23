"""Phase-tracked comb: one waveform whose timing and complex gain are modulated.

    m(t) = Re[ G(t) * sum_k a_k exp(i w_k (t - tau(t))) ],   w_k = 2 pi (k*spacing + offset)
    tau(t) = tau_p(phi(t)) + tau_s(t),   G(t) = g_p(phi(t)),   phi(t) = frac(f_mod * t)

tau_p, g_p: periodic tables (nb knots, linear interpolation) over the modulation cycle (the 37.70 s cycle of the
L1 1.9464 Hz comb). tau_s: slow delay, linear B-spline with knot spacing ds and a random-walk prior (variance q per
second); across gaps it is in-painted by the prior (straight line between the neighbouring knots). Any part can be
switched off (nb=0: no periodic modulation; q=0: no slow track).

Fit (block coordinate descent on the used samples only):
  a | G, tau      : per-tooth demodulation (teeth orthogonal over the fit span)
  g_p | a, tau    : linear least squares
  tau | a, G      : Gauss-Newton step on tau_p and tau_s jointly (sparse normal equations, priors), step halving
initialised by a modulation fold (grid search of delay and gain per phase bin).
Works on whitened data (so that the common delay weights the teeth by their SNR).
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from dataclasses import dataclass, field

NULL_OFFSETS = (-23, -19, -17, -13, -11, -7, 7, 11, 13, 17, 19, 23)


@dataclass
class PTCState:
    w: np.ndarray                    # tooth angular frequencies
    a: np.ndarray                    # complex tooth amplitudes (shrunk)
    f_mod: float = 0.0
    tau_p: np.ndarray = field(default_factory=lambda: np.zeros(0))
    g_p: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    ds: float = 4.0
    tau_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    snr2: np.ndarray = field(default_factory=lambda: np.zeros(0))
    info: dict = field(default_factory=dict)


def _hat_periodic(phi, nb):
    p = phi * nb
    j0 = np.floor(p).astype(np.int64)
    r = p - j0
    j0 %= nb
    return j0, (j0 + 1) % nb, 1 - r, r


def _hat_linear(t, ds, nk):
    p = t / ds
    j0 = np.clip(np.floor(p).astype(np.int64), 0, nk - 2)
    r = p - j0
    return j0, j0 + 1, 1 - r, r


def _interp(st: PTCState, t):
    """tau(t) and G(t)."""
    tau = np.zeros(len(t))
    G = np.ones(len(t), complex)
    if len(st.tau_p):
        j0, j1, w0, w1 = _hat_periodic(np.mod(st.f_mod * t, 1.0), len(st.tau_p))
        tau += st.tau_p[j0] * w0 + st.tau_p[j1] * w1
        G = st.g_p[j0] * w0 + st.g_p[j1] * w1
    if len(st.tau_s):
        j0, j1, w0, w1 = _hat_linear(t, st.ds, len(st.tau_s))
        tau += st.tau_s[j0] * w0 + st.tau_s[j1] * w1
    return tau, G


def _h(w, a, t, tau, deriv=False, chunk=1 << 18):
    """h = sum_k a_k exp(i w_k (t - tau)); optionally dh/dtau."""
    h = np.zeros(len(t), complex)
    dh = np.zeros(len(t), complex) if deriv else None
    for s in range(0, len(t), chunk):
        sl = slice(s, s + chunk)
        E = np.exp(1j * np.outer(t[sl] - tau[sl], w))
        h[sl] = E @ a
        if deriv:
            dh[sl] = E @ (-1j * w * a)
    return h, dh


def template(st: PTCState, t):
    tau, G = _interp(st, t)
    h, _ = _h(st.w, st.a, t, tau)
    return np.real(G * h)


def _demod(y, use, t, w, tau, G, chunk=1 << 18):
    """Least-squares tooth amplitudes given tau, G (teeth treated as orthogonal)."""
    num = np.zeros(len(w), complex)
    yy = np.where(use, y, 0.0) * np.conj(G)
    for s in range(0, len(t), chunk):
        sl = slice(s, s + chunk)
        num += np.exp(-1j * np.outer(w, t[sl] - tau[sl])) @ yy[sl]
    den = np.sum(np.abs(G[use]) ** 2)
    return 2 * num / den


def _modfold_init(y, use, t, w, a, f_mod, nb, tau_s_t):
    """Per phase bin (centred on knot j): grid-search delay, then complex gain."""
    jb = np.rint(np.mod(f_mod * t, 1.0) * nb).astype(np.int64) % nb
    taus = np.arange(-35, 35.001, 0.05) * 1e-3
    C = np.zeros((nb, len(w)), complex)
    nu = np.bincount(jb, weights=use.astype(float), minlength=nb)
    z = np.where(use, y, 0.0)
    for k, wk in enumerate(w):
        x = z * np.exp(-1j * wk * (t - tau_s_t))
        C[:, k] = np.bincount(jb, weights=x.real, minlength=nb) + 1j * np.bincount(jb, weights=x.imag, minlength=nb)
    C = 2 * C / np.maximum(nu, 1)[:, None]
    E = np.exp(1j * np.outer(taus, w))
    S = (np.conj(a)[None, :] * C) @ E.T
    tau = taus[np.argmax(np.abs(S), 1)]
    M = a[None, :] * np.exp(-1j * np.outer(tau, w))
    g = np.sum(np.conj(M) * C, 1) / np.maximum(np.sum(np.abs(M) ** 2, 1), 1e-30)
    return tau, g


def _rw_precision(nk, ds, q, level_sd=0.05):
    """Random-walk prior precision for nk knots spaced ds (variance q*ds per step) + weak level prior."""
    D = sp.diags([-np.ones(nk - 1), np.ones(nk - 1)], [0, 1], shape=(nk - 1, nk))
    R = (D.T @ D) / (q * ds) + sp.eye(nk) / level_sd ** 2 / nk
    return R.tocsc()


def fit(y, use, t, w, *, f_mod=0.0, nb=0, q=0.0, ds=4.0, iters=8, sigma2=None, shrink=True, verbose=False,
        tau_p_sd=0.03, init=None, fit_gain=True):
    """Fit the phase-tracked comb to whitened data y on samples `use`. Returns PTCState."""
    w = np.asarray(w, float)
    T = t[-1] - t[0] + (t[1] - t[0])
    st = PTCState(w=w, a=np.zeros(len(w), complex), f_mod=f_mod, ds=ds)
    if q > 0:
        st.tau_s = np.zeros(int(np.ceil(T / ds)) + 1)
    tau, G = _interp(st, t)
    st.a = _demod(y, use, t, w, tau, G)
    if nb > 0:
        st.tau_p, st.g_p = _modfold_init(y, use, t, w, st.a, f_mod, nb, tau)
        st.tau_p -= st.tau_p.mean()
        if not fit_gain:
            st.g_p = np.ones(nb, complex)
        if init is not None:
            st.tau_p, st.g_p = init
    if sigma2 is None:
        sigma2 = float(np.var(y[use]))
    u = np.nonzero(use)[0]
    tu, yu = t[u], y[u]

    def cost(s):
        tau_, G_ = _interp(s, tu)
        h_, _ = _h(s.w, s.a, tu, tau_)
        r = yu - np.real(G_ * h_)
        c = np.sum(r ** 2) / sigma2
        if len(s.tau_s):
            c += s.tau_s @ (Rs @ s.tau_s)
        if len(s.tau_p):
            c += np.sum(s.tau_p ** 2) / tau_p_sd ** 2
        return c

    Rs = _rw_precision(len(st.tau_s), ds, q) if q > 0 else None
    hist = []
    for it in range(iters):
        tau, G = _interp(st, t)
        st.a = _demod(y, use, t, w, tau, G)
        if nb > 0 and fit_gain:
            # g_p | a, tau  (linear)
            tau_u, _ = _interp(st, tu)
            h, _ = _h(w, st.a, tu, tau_u)
            j0, j1, w0, w1 = _hat_periodic(np.mod(f_mod * tu, 1.0), nb)
            rows = np.r_[np.arange(len(u)), np.arange(len(u))]
            Xr = sp.csr_matrix((np.r_[w0 * h.real, w1 * h.real], (rows, np.r_[j0, j1])), shape=(len(u), nb))
            Xi = sp.csr_matrix((np.r_[-w0 * h.imag, -w1 * h.imag], (rows, np.r_[j0, j1])), shape=(len(u), nb))
            X = sp.hstack([Xr, Xi]).tocsc()
            A = (X.T @ X) + 1e-6 * sp.eye(2 * nb)
            p = spl.spsolve(A.tocsc(), X.T @ yu)
            st.g_p = p[:nb] + 1j * p[nb:]
        # tau | a, G  (one Gauss-Newton step, step halving)
        if nb > 0 or q > 0:
            tau_u, G_u = _interp(st, tu)
            h, dh = _h(w, st.a, tu, tau_u, deriv=True)
            r = yu - np.real(G_u * h)
            J = np.real(G_u * dh)
            blocks, prior, theta = [], [], []
            rows = np.r_[np.arange(len(u)), np.arange(len(u))]
            if nb > 0:
                j0, j1, w0, w1 = _hat_periodic(np.mod(f_mod * tu, 1.0), nb)
                blocks.append(sp.csr_matrix((np.r_[w0 * J, w1 * J], (rows, np.r_[j0, j1])), shape=(len(u), nb)))
                # periodic delays: weak ridge, plus their mean pinned to 0 (the constant delay is a_k's phase)
                one = np.ones((nb, 1))
                prior.append(sp.csr_matrix(np.eye(nb) / tau_p_sd ** 2 + 1e4 / sigma2 * (one @ one.T)))
                theta.append(st.tau_p)
            if q > 0:
                nk = len(st.tau_s)
                j0, j1, w0, w1 = _hat_linear(tu, ds, nk)
                blocks.append(sp.csr_matrix((np.r_[w0 * J, w1 * J], (rows, np.r_[j0, j1])), shape=(len(u), nk)))
                prior.append(Rs)
                theta.append(st.tau_s)
            X = sp.hstack(blocks).tocsc()
            P = sp.block_diag(prior).tocsc()
            th = np.concatenate(theta)
            H = (X.T @ X) / sigma2 + P
            grad = X.T @ r / sigma2 - P @ th
            d = spl.spsolve(H.tocsc(), grad)
            c0 = cost(st)
            for step in (1.0, 0.5, 0.25, 0.125, 0.0):
                th2 = th + step * d
                s2 = PTCState(w=w, a=st.a, f_mod=f_mod, ds=ds, g_p=st.g_p,
                              tau_p=th2[:nb] if nb > 0 else st.tau_p,
                              tau_s=th2[nb:] if q > 0 else st.tau_s)
                if step == 0.0 or cost(s2) < c0:
                    break
            st.tau_p, st.tau_s = s2.tau_p, s2.tau_s
            hist.append((it, c0, step))
            if verbose:
                print(f"   iter {it}: cost {c0:.1f}, step {step}", flush=True)
            st.info["H"] = H
            st.info["Xlast"] = None
    # final amplitudes and shrinkage (noise from rigidly shifted copies, same demodulation)
    tau, G = _interp(st, t)
    st.a = _demod(y, use, t, w, tau, G)
    null = np.array([np.abs(_demod(y, use, t, w + 2 * np.pi * o / T, tau, G)) ** 2 for o in NULL_OFFSETS])
    noise = np.maximum(np.median(null, 0) / np.log(2), np.sort(null, 0)[:-1].mean(0))
    snr2 = np.abs(st.a) ** 2 / noise
    st.snr2 = snr2
    if shrink:
        st.a = np.where(snr2 > 1, st.a * (1 - 1 / np.maximum(snr2, 1e-12)), 0)
    st.info.update(hist=hist, sigma2=sigma2, cost=cost(st), noise=noise)
    return st


def log_evidence_tau_s(st: PTCState, y, use, t, q, sigma2):
    """Laplace log evidence of the slow-delay random-walk prior (other parts fixed), for choosing q by ML."""
    u = np.nonzero(use)[0]
    tu, yu = t[u], y[u]
    tau_u, G_u = _interp(st, tu)
    h, dh = _h(st.w, st.a, tu, tau_u, deriv=True)
    r = yu - np.real(G_u * h)
    J = np.real(G_u * dh)
    nk = len(st.tau_s)
    j0, j1, w0, w1 = _hat_linear(tu, st.ds, nk)
    rows = np.r_[np.arange(len(u)), np.arange(len(u))]
    X = sp.csr_matrix((np.r_[w0 * J, w1 * J], (rows, np.r_[j0, j1])), shape=(len(u), nk))
    R = _rw_precision(nk, st.ds, q).toarray()
    H = (X.T @ X).toarray() / sigma2 + R
    th = st.tau_s
    quad = np.sum(r ** 2) / sigma2 + th @ R @ th
    return -0.5 * quad - 0.5 * np.linalg.slogdet(H)[1] + 0.5 * np.linalg.slogdet(R)[1]
