"""Parts 1b/1c: a linear model of a mains harmonic's complex envelope in the model's own frame.

With the tracked phase phi(t) and the 64 s spline coupling a_n(t), the band z_n around n*60 Hz (2 Hz wide,
2 Hz rate; the tracker's own measurement) is rotated into the carrier frame,

    u(t) = z_n e^{-i n phi} conj(a_n)/|a_n| = |a_n| (1 + m(t)) e^{i d(t)} + v  ~  |a_n| (1 + m + i d) + v,

so the in-phase part r_AM = Re u - |a| = |a| m + v_re carries the amplitude modulation m(t) and the quadrature
part r_PM = Im u = |a| d + v_im the phase error d(t). Each is a real linear-Gaussian state-space model:

    m (or d) = slow Ornstein-Uhlenbeck (sigma_s, tau_s) + damped oscillator (SHO: sigma_o, f0, Q)
             [+ witness regression  sum_k c_k w(t - k s) for the AM part, optional]

observed through H_k = |a_k| with noise variance kappa * R / 2 (R = E|v|^2 from the bands 3 Hz away; kappa by ML,
because unmodelled in-band power biases R). Hyperparameters by maximum likelihood (Nelder-Mead), Kalman filter +
RTS smoother; leave-one-out (LOO) predictions for an honest out-of-sample score; excluded samples (protected
window and its fade, held-out gaps) are only predicted."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from overtone.models.mains.tracker import harmonic_bands, fit_couplings

TWO_PI = 2 * np.pi


def carrier_frame(state, xx, fs, n):
    """u (complex, carrier frame), A = |a_n|, use mask, R (complex noise variance), t: on the tracker grid."""
    bw, taper, use = state.params["bandwidth"], state.params["taper"], state.params["use"]
    t, Z, noise = harmonic_bands(xx, fs, (n,), bw, taper, offsets=(-3.0, 3.0))
    basis = state.basis(t)
    c = fit_couplings(Z, state.phi, (n,), basis, use)[0]
    a = basis @ c
    y = Z[0] * np.exp(-1j * n * state.phi)
    u = y * np.conj(a) / np.abs(a)
    R = np.median([np.mean(np.abs(nb[use]) ** 2) for nb in noise[0]])
    return t, u, np.abs(a), a, use, R


def ss(p, dt):
    """Discrete (A, Q) for state [ou, x, x'] with p = dict(ss=, ts=, so=, f0=, Q=). Missing parts -> dropped."""
    blocks = []
    if p.get("ss", 0) > 0:
        blocks.append((np.array([[-1 / p["ts"]]]), np.array([2 * p["ss"] ** 2 / p["ts"]])))
    if p.get("so", 0) > 0:
        w0 = TWO_PI * p["f0"]
        g = w0 / p["Q"]
        blocks.append((np.array([[0.0, 1.0], [-w0 ** 2, -g]]), np.array([0.0, 2 * g * w0 ** 2 * p["so"] ** 2])))
    d = sum(len(b[1]) for b in blocks)
    F = np.zeros((d, d)); qc = np.zeros(d); h = np.zeros(d); P0 = np.zeros((d, d))
    i = 0
    for Fb, qb in blocks:
        k = len(qb)
        F[i:i + k, i:i + k] = Fb; qc[i:i + k] = qb; h[i] = 1.0
        i += k
    M = np.zeros((2 * d, 2 * d))
    M[:d, :d], M[:d, d:], M[d:, d:] = -F, np.diag(qc), F.T
    E = expm(M * dt)
    A = E[d:, d:].T
    Q = A @ E[:d, d:]
    Q = (Q + Q.T) / 2
    # stationary covariance by iteration of the Lyapunov equation (small d)
    from scipy.linalg import solve_discrete_lyapunov
    P0 = solve_discrete_lyapunov(A, Q)
    return A, Q, h, P0


def kalman(r, H, A, Q, h, P0, Rv, use, loo=False, smooth=True):
    """Scalar-observation Kalman filter + RTS smoother. r_k = H_k h.x_k + e, e ~ N(0, Rv). Returns loglik,
    the smoothed prediction H_k h.x_k|all, and (if loo) the leave-one-out prediction H_k h.x_k|all-but-k."""
    K, d = len(r), len(h)
    xp = np.zeros((K, d)); Pp = np.zeros((K, d, d)); xf = np.zeros((K, d)); Pf = np.zeros((K, d, d))
    x = np.zeros(d); P = P0.copy(); ll = 0.0
    for k in range(K):
        if k:
            x = A @ x; P = A @ P @ A.T + Q
        xp[k], Pp[k] = x, P
        if use[k]:
            hk = H[k] * h
            Ph = P @ hk
            S = hk @ Ph + Rv
            e = r[k] - hk @ x
            ll -= 0.5 * (np.log(TWO_PI * S) + e * e / S)
            Kg = Ph / S
            x = x + Kg * e; P = P - np.outer(Kg, Ph)
        xf[k], Pf[k] = x, P
    if not smooth:
        return ll, None, None
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(K - 2, -1, -1):
        G = Pf[k] @ A.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    pred = H * (xs @ h)
    if not loo:
        return ll, pred, None
    # LOO: remove sample k's own information from the smoothed posterior (scalar obs): in observation space,
    # m_s = H h.x_s, v_s = H^2 h'P_s h; the posterior without y_k: v_- = 1/(1/v_s - 1/Rv), m_- = v_-(m_s/v_s - y_k/Rv)
    v_s = H ** 2 * np.einsum("i,kij,j->k", h, Ps, h)
    m_s = pred
    lo = pred.copy()
    k = use & (v_s > 0)
    inv = 1 / v_s[k] - 1 / Rv
    lo[k] = (m_s[k] / v_s[k] - r[k] / Rv) / inv
    return ll, pred, lo


PNAMES = ("ss", "ts", "so", "f0", "Q", "kappa")


def fit_channel(r, H, R, use, dt, p0=None, parts=("ou", "sho"), maxiter=300):
    """ML hyperparameters for one channel (AM or PM). Returns (params, loglik, loglik of noise-only with ML kappa)."""
    p0 = p0 or dict(ss=0.01, ts=60.0, so=0.05, f0=0.215, Q=3.0, kappa=1.0)
    keys = [k for k in PNAMES if (k in ("ss", "ts") and "ou" in parts) or (k in ("so", "f0", "Q") and "sho" in parts)
            or k == "kappa"]

    def unpack(v):
        p = dict(ss=0, so=0, ts=60.0, f0=0.215, Q=3.0, kappa=1.0)
        p.update({k: float(np.exp(x)) for k, x in zip(keys, v)})
        return p

    def nll(v):
        p = unpack(v)
        if p.get("f0", 0.2) > 0.9 or p.get("Q", 3) < 0.3 or p.get("ts", 60) < 1.0 or p.get("ts", 60) > 5000:
            return 1e30
        A, Q, h, P0 = ss(p, dt)
        return -kalman(r, H, A, Q, h, P0, p["kappa"] * R / 2, use, smooth=False)[0]

    v0 = np.log([p0[k] for k in keys])
    res = minimize(nll, v0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.05})
    p = unpack(res.x)
    # null: noise only, ML kappa
    ku = np.mean(r[use] ** 2) / (R / 2)
    ll0 = -0.5 * np.sum(np.log(TWO_PI * ku * R / 2) + r[use] ** 2 / (ku * R / 2))
    return p, -res.fun, ll0


def run_channel(r, H, R, use, dt, p, loo=True):
    A, Q, h, P0 = ss(p, dt)
    return kalman(r, H, A, Q, h, P0, p["kappa"] * R / 2, use, loo=loo)


def witness_design(w, H, lags):
    """Columns H_k * w(t_k - lag) for each lag (in samples)."""
    cols = []
    for L in lags:
        s = np.roll(w, L)
        if L > 0:
            s[:L] = 0
        elif L < 0:
            s[L:] = 0
        cols.append(H * s)
    return np.array(cols).T


def witness_oof(r, X, use, folds):
    """Out-of-fold witness prediction (OLS fitted on the other folds, usable samples only)."""
    pred = np.zeros(len(r))
    for f in np.unique(folds):
        tr = use & (folds != f)
        c, *_ = np.linalg.lstsq(X[tr], r[tr], rcond=None)
        pred[folds == f] = X[folds == f] @ c
    c, *_ = np.linalg.lstsq(X[use], r[use], rcond=None)
    return pred, c
