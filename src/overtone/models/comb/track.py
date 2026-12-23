"""Phase tracking for a comb whose timing wanders (research: docs/research/2026-12-24-comb-phase.md).

The comb is one waveform g with a time-varying delay tau(t) and complex gain G(t):

    m(t) = Re[ G(t) g((t - tau(t)) / P) exp(2 pi i offset (t - tau(t))) ],   g(theta) = sum_k a_k exp(2 pi i k theta)
    tau(t) = tau_p(phi(t)) + tau_s(t),   G(t) = g_p(phi(t)),   phi(t) = frac(f_mod t)

- tau_p, g_p: periodic tables over a modulation cycle of period 1/f_mod (``n_phase`` knots, linear interpolation;
  this is what the sidebands at +-m f_mod were);
- tau_s: a slow delay, linear spline with knots every ``knot`` s and a random-walk prior of rate ``q`` (s^2/s).
  Where there are no data (the protected window) it is in-painted by the prior: a straight line between the
  neighbouring knots. The periodic part is predicted from the cycle.

The data are first whitened in the comb's band (``whiten``: 16 s Welch PSD of the used samples, 4 Hz running
median; an LTI filter applied to the prepared data, whose protected samples are already zero), band-limited and
decimated, so that the common delay weights the teeth by their SNR. The fit then works on the used samples
(block-coordinate descent): a | (tau, G) per-tooth demodulation; g_p | (a, tau) linear least squares;
(tau_p, tau_s) | (a, G) one Gauss-Newton step (sparse normal equations, the priors above) with step halving;
initialised by a fold over the modulation cycle (grid search of delay, then gain, per phase bin). Only used samples
enter, so the fit is independent of the protected samples. (A faster variant on per-tooth sums over one comb period
was tried: 3x larger template error on simulated data, so the sample-domain fit is kept.)
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

DEFAULTS = dict(
    mod_spacing=None,   # Hz, the modulation frequency f_mod (None: the comb's sideband_spacing)
    n_phase=32,         # knots of the periodic delay/gain tables over one modulation cycle (0: no periodic part)
    q=1e-7,             # s^2/s, random-walk rate of the slow delay (0: no slow delay)
    knot=4.0,           # s, knot spacing of the slow delay
    gain=True,          # fit the periodic complex gain g_p (else G = 1)
    iters=8,            # block-coordinate iterations
    tau_sd=0.03,        # s, prior sd of the periodic delays (weak)
    halfwidth=0.5,      # Hz, footprint half-width around each tooth of a tracked comb
)


def settings(track, sideband_spacing=None):
    if track is None or track is False:
        return None
    s = dict(DEFAULTS, **({} if track is True else dict(track)))
    if s["mod_spacing"] is None:
        s["mod_spacing"] = sideband_spacing
    if s["n_phase"] and not s["mod_spacing"]:
        raise ValueError("comb track_phase: a periodic part (n_phase > 0) needs mod_spacing or sideband_spacing")
    return s


def _hat_periodic(phi, nb):
    p = phi * nb
    j0 = np.floor(p).astype(np.int64)
    r = p - j0
    j0 %= nb
    return j0, (j0 + 1) % nb, 1 - r, r


def _hat_linear(t, ds, nk):
    j0 = np.clip(np.floor(t / ds).astype(np.int64), 0, nk - 2)
    r = t / ds - j0
    return j0, j0 + 1, 1 - r, r


def evaluate(track: dict, t: np.ndarray):
    """tau(t) [s] and G(t) of a fitted track."""
    tau = np.zeros(len(t))
    G = np.ones(len(t), complex)
    tp, gp = np.asarray(track["tau_p"]), np.asarray(track["g_p"])
    if len(tp):
        j0, j1, w0, w1 = _hat_periodic(np.mod(track["f_mod"] * t, 1.0), len(tp))
        tau += tp[j0] * w0 + tp[j1] * w1
        G = gp[j0] * w0 + gp[j1] * w1
    ts = np.asarray(track["tau_s"])
    if len(ts):
        j0, j1, w0, w1 = _hat_linear(t, track["knot"], len(ts))
        tau += ts[j0] * w0 + ts[j1] * w1
    return tau, G


def whiten(z, use, fs, flo, fhi, f_teeth, seg=16.0, smooth=4.0, pad=3.0):
    """Whiten z in [flo - pad, fhi + pad] Hz (zero outside) and decimate it (by a power of two, Nyquist above the
    band). Returns the whitened data, its usable samples, its rate and the filter gain at the teeth (a tooth
    amplitude a becomes a * W(f))."""
    from scipy.ndimage import median_filter
    n = int(seg * fs)
    win = np.hanning(n)
    P = []
    for s0 in range(0, len(z) - n + 1, n // 2):
        if use[s0:s0 + n].all():
            P.append(np.abs(np.fft.rfft(z[s0:s0 + n] * win)) ** 2)
    if len(P) < 4:
        raise ValueError("comb track_phase: too few clean 16 s stretches to estimate the noise spectrum")
    f = np.fft.rfftfreq(n, 1 / fs)
    psd = median_filter(np.median(P, 0), size=int(smooth * seg) | 1, mode="nearest")
    fz = np.fft.rfftfreq(len(z), 1 / fs)
    band = (fz >= flo - pad) & (fz <= fhi + pad)
    W = np.zeros(len(fz))
    W[band] = 1.0 / np.sqrt(np.interp(fz[band], f, psd))
    W /= np.median(W[band])
    # raised-cosine band edges (pad Hz wide): a brick wall would ring for seconds and carry the transients at the
    # faded gap edges into the usable samples
    edge = np.clip(np.minimum(fz - (flo - pad), (fhi + pad) - fz) / pad, 0, 1)
    W *= np.sin(np.pi / 2 * edge) ** 2
    Z = np.fft.rfft(z) * W
    q = 1
    while len(z) % (2 * q) == 0 and fs / (4 * q) >= fhi + pad + 1.0:
        q *= 2
    m = len(z) // q
    zw = np.fft.irfft(Z[:m // 2 + 1], m) / q
    uq = use if q == 1 else use.reshape(m, q).all(1)
    sc = 1.0 / np.std(zw[uq])                  # unit variance per (decimated) sample
    return zw * sc, uq, fs / q, sc * np.interp(f_teeth, fz, W)


def _rw_precision(nk, ds, q, level_sd=0.05):
    D = sp.diags([-np.ones(nk - 1), np.ones(nk - 1)], [0, 1], shape=(nk - 1, nk))
    return ((D.T @ D) / (q * ds) + sp.eye(nk) / level_sd ** 2 / nk).tocsc()


def _h(w, a, t, tau, deriv=False, chunk=1 << 18):
    """sum_k a_k exp(i w_k (t - tau)) and optionally its derivative in tau."""
    h = np.zeros(len(t), complex)
    dh = np.zeros(len(t), complex) if deriv else None
    for s in range(0, len(t), chunk):
        sl = slice(s, s + chunk)
        E = np.exp(1j * np.outer(t[sl] - tau[sl], w))
        h[sl] = E @ a
        if deriv:
            dh[sl] = E @ (-1j * w * a)
    return h, dh


def _demod(y, t, w, tau, G, chunk=1 << 18):
    """Least-squares tooth amplitudes on the samples given (teeth orthogonal over the span)."""
    num = np.zeros(len(w), complex)
    yy = y * np.conj(G)
    for s in range(0, len(t), chunk):
        sl = slice(s, s + chunk)
        num += np.exp(-1j * np.outer(w, t[sl] - tau[sl])) @ yy[sl]
    return 2 * num / np.sum(np.abs(G) ** 2)


def fit(y, use, fs, w, duration, s):
    """Fit the track to whitened data y (rate fs) on its usable samples. Returns (tooth amplitudes in y's units,
    track dict)."""
    f_mod, nb, q, ds = s["mod_spacing"] or 0.0, int(s["n_phase"]), float(s["q"]), float(s["knot"])
    u = np.nonzero(use)[0]
    tu, yu = u / fs, y[u]
    sigma2 = float(np.var(yu))
    nk = int(np.ceil(duration / ds)) + 1 if q > 0 else 0
    tr = dict(f_mod=f_mod, tau_p=np.zeros(nb), g_p=np.ones(nb, complex), knot=ds, tau_s=np.zeros(nk))
    Rs = _rw_precision(nk, ds, q) if nk else None
    rows = np.r_[np.arange(len(u)), np.arange(len(u))]

    def cost(tr_, a):
        tau, G = evaluate(tr_, tu)
        h, _ = _h(w, a, tu, tau)
        c = np.sum((yu - np.real(G * h)) ** 2) / sigma2
        if nk:
            c += tr_["tau_s"] @ (Rs @ tr_["tau_s"])
        if nb:
            c += np.sum(tr_["tau_p"] ** 2) / s["tau_sd"] ** 2
        return c

    def delay_system(tr_, a):
        """Linearised delay problem: Jacobian X (used samples x delay knots), prior precision P, knots, residual."""
        tau, G = evaluate(tr_, tu)
        h, dh = _h(w, a, tu, tau, deriv=True)
        r = yu - np.real(G * h)
        J = np.real(G * dh)
        blocks, prior, th = [], [], []
        if nb:
            j0, j1, w0, w1 = _hat_periodic(np.mod(f_mod * tu, 1.0), nb)
            blocks.append(sp.csr_matrix((np.r_[w0 * J, w1 * J], (rows, np.r_[j0, j1])), shape=(len(u), nb)))
            # weak ridge; the mean periodic delay is pinned to 0 (a constant delay is the teeth's phase)
            prior.append(sp.csr_matrix(np.eye(nb) / s["tau_sd"] ** 2 + 1e4 / sigma2 * np.ones((nb, nb))))
            th.append(tr_["tau_p"])
        if nk:
            j0, j1, w0, w1 = _hat_linear(tu, ds, nk)
            blocks.append(sp.csr_matrix((np.r_[w0 * J, w1 * J], (rows, np.r_[j0, j1])), shape=(len(u), nk)))
            prior.append(Rs)
            th.append(tr_["tau_s"])
        return sp.hstack(blocks).tocsc(), sp.block_diag(prior).tocsc(), np.concatenate(th), r

    a = _demod(yu, tu, w, np.zeros(len(tu)), np.ones(len(tu)))
    c_fixed = cost(tr, a)
    if nb:
        # initial periodic delay and gain: fold over the modulation cycle, grid-search the delay per phase bin
        jb = np.rint(np.mod(f_mod * tu, 1.0) * nb).astype(np.int64) % nb
        nu = np.bincount(jb, minlength=nb).astype(float)
        C = np.zeros((nb, len(w)), complex)
        for k, wk in enumerate(w):
            x = yu * np.exp(-1j * wk * tu)
            C[:, k] = np.bincount(jb, weights=x.real, minlength=nb) + 1j * np.bincount(jb, weights=x.imag, minlength=nb)
        C = 2 * C / np.maximum(nu, 1)[:, None]
        grid = np.arange(-0.035, 0.035 + 1e-9, 5e-5)
        tp = grid[np.argmax(np.abs((np.conj(a)[None, :] * C) @ np.exp(1j * np.outer(w, grid))), 1)]
        M = a[None, :] * np.exp(-1j * np.outer(tp, w))
        tr["tau_p"] = tp - tp.mean()
        if s["gain"]:
            tr["g_p"] = np.sum(np.conj(M) * C, 1) / np.maximum(np.sum(np.abs(M) ** 2, 1), 1e-300)
    hist = []
    for it in range(int(s["iters"]) if (nb or nk) else 0):
        tau, G = evaluate(tr, tu)
        a = _demod(yu, tu, w, tau, G)
        if nb and s["gain"]:
            h, _ = _h(w, a, tu, tau)
            j0, j1, w0, w1 = _hat_periodic(np.mod(f_mod * tu, 1.0), nb)
            cols = np.r_[j0, j1]
            Xr = sp.csr_matrix((np.r_[w0 * h.real, w1 * h.real], (rows, cols)), shape=(len(u), nb))
            Xi = sp.csr_matrix((np.r_[-w0 * h.imag, -w1 * h.imag], (rows, cols)), shape=(len(u), nb))
            X = sp.hstack([Xr, Xi]).tocsc()
            p = spl.spsolve((X.T @ X + 1e-9 * sp.eye(2 * nb)).tocsc(), X.T @ yu)
            tr["g_p"] = p[:nb] + 1j * p[nb:]
        # Gauss-Newton step on (tau_p, tau_s)
        X, P, th, r = delay_system(tr, a)
        d = spl.spsolve(((X.T @ X) / sigma2 + P).tocsc(), X.T @ r / sigma2 - P @ th)
        c0 = cost(tr, a)
        for step in (1.0, 0.5, 0.25, 0.125, 0.0):
            th2 = th + step * d
            tr2 = dict(tr, tau_p=th2[:nb], tau_s=th2[nb:])
            if step == 0.0 or cost(tr2, a) < c0:
                break
        tr = tr2
        hist.append((round(float(c0), 1), step))
    tau, G = evaluate(tr, tu)
    if nb:
        # gauge: mean |G|^2 = 1 over the used samples, so that the amplitudes' noise is the fixed fold's
        sc = np.sqrt(np.mean(np.abs(G) ** 2))
        tr["g_p"] = tr["g_p"] / sc
        G = G / sc
    a = _demod(yu, tu, w, tau, G)
    # leakage guard in the tracked frame: each tooth must be a local peak of the demodulated spectrum (half a bin of
    # the hour, pi/T rad/s, on either side), as the fixed fold requires of fixed teeth. A wandering tooth decoheres
    # on the fixed fold and can fail the fixed-frame test although it is a clean peak once its delay is followed
    a_lo = _demod(yu, tu, w - np.pi / duration, tau, G)
    a_hi = _demod(yu, tu, w + np.pi / duration, tau, G)
    peak = np.abs(a) ** 2 >= np.maximum(np.abs(a_lo) ** 2, np.abs(a_hi) ** 2)
    # effective number of track parameters: the delays' trace of the (prior-regularised) hat matrix, plus the
    # periodic complex gains (less one complex gauge, the gain/amplitude scale). Under no wander the drop in cost
    # from fixed to tracked is about this many (chi^2 with dof degrees of freedom)
    dof = 0.0
    if nb or nk:
        X, P, _, _ = delay_system(tr, a)
        F = ((X.T @ X) / sigma2).toarray()
        dof = float(np.trace(np.linalg.solve(F + P.toarray(), F)))
    if nb and s["gain"]:
        dof += 2 * nb - 2
    tr.update(cost_fixed=float(c_fixed), cost_tracked=float(cost(tr, a)), sigma2=sigma2, hist=hist,
              peak=peak, dof=dof, penalty=dof + 3 * np.sqrt(2 * max(dof, 1.0)))
    return a, tr
