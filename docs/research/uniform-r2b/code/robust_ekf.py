"""Part 2d: the mains EKF with (i) a time-varying measurement-noise variance R_n(t) = R_n exp(g(t, n 60 Hz)) from
the time-varying PSD, and (ii) a Student-t measurement likelihood (nu degrees of freedom).

Student-t: the innovation e_k (2H real dimensions) is modelled as multivariate t with scale S_k = R_k (nu-2)/nu + h P h'
(R_k = noise variance) and nu dof. The update is the scale-mixture (one-step VB) update: the weight lambda = (nu + d)/(nu + delta),
delta = e' S^-1 e, multiplies R^-1. The log-likelihood is the exact t log-density of the innovation,
log Gamma((nu+d)/2) - log Gamma(nu/2) - d/2 log(nu pi) - 1/2 log|S| - (nu+d)/2 log(1 + delta/nu),
which tends to the Gaussian one as nu -> inf (checked in validate())."""
import numpy as np
from scipy.special import gammaln

import overtone.models.mains.tracker as trk

TWO_PI = 2 * np.pi
CFG = {"scale": None, "nu": None}          # scale: (H, K) array multiplying R; nu: Student-t dof or None


def ekf_rts_robust(Z, a, harmonics, R, A, Q, s0, P0, valid=None, smooth=True):
    H, K = Z.shape
    D = len(s0)
    n = np.asarray(harmonics, float)
    sc = CFG["scale"] if CFG["scale"] is not None else np.ones((H, K))
    nu = CFG["nu"]
    d = 2 * H
    sp, Pp = np.empty((K, D)), np.empty((K, D, D))
    sf, Pf = np.empty((K, D)), np.empty((K, D, D))
    nis, loglik = np.full(K, np.nan), 0.0
    s, P = np.array(s0, float), np.array(P0, float)
    valid = np.ones(K, bool) if valid is None else valid
    Rarr = np.asarray(R, float)
    cst = 0.0 if nu is None else gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi)
    for k in range(K):
        if k > 0:
            s = A @ s
            P = A @ P @ A.T + Q
        sp[k], Pp[k] = s, P
        if not valid[k]:
            sf[k], Pf[k] = s, P
            continue
        # R is the noise VARIANCE (as estimated from the side bands); the t scale is R (nu - 2)/nu
        rinv = 2.0 / (Rarr * sc[:, k] * (1.0 if nu is None else (nu - 2) / nu))
        logdetR = np.sum(2 * np.log(1 / rinv))
        m = a[:, k] * np.exp(1j * n * s[0])
        e = Z[:, k] - m
        dh = 1j * n * m
        g = np.sum(rinv * np.abs(dh) ** 2)
        b = np.sum(rinv * np.real(np.conj(dh) * e))
        q = np.sum(rinv * np.abs(e) ** 2)
        p00 = P[0, 0]
        den = 1 + p00 * g
        delta = q - p00 * b ** 2 / den
        nis[k] = delta
        if nu is None:
            loglik += -0.5 * (delta + logdetR + np.log(den) + d * np.log(TWO_PI))
            lam = 1.0
        else:
            loglik += cst - 0.5 * (logdetR + np.log(den)) - (nu + d) / 2 * np.log1p(delta / nu)
            lam = (nu + d) / (nu + delta)
        g, b = lam * g, lam * b
        den = 1 + p00 * g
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


def install():
    trk.ekf_rts = ekf_rts_robust


def simulate(K=7680, dt=0.5, sigma=0.0113, ell=32.0, amps=(12.0, 3.0, 20.0), nu=None, seed=0):
    """Tracker measurements Z (3 harmonics, noise variance R = 1 per complex sample) with a Matern-3/2 grid phase;
    nu: complex Student-t noise (Gaussian scale mixture, inverse-gamma per sample) or Gaussian if None."""
    rng = np.random.default_rng(seed)
    A, Q = trk.state_space(sigma, ell, dt)
    s = np.zeros(3); phi = np.empty(K)
    L = np.linalg.cholesky(Q + 1e-30 * np.eye(3))
    for k in range(K):
        s = A @ s + L @ rng.standard_normal(3)
        phi[k] = s[0]
    v = (rng.standard_normal((3, K)) + 1j * rng.standard_normal((3, K))) / np.sqrt(2)
    if nu is not None:
        w = rng.gamma(nu / 2, 2 / nu, size=(1, K))            # common scale per sample (all harmonics)
        v = v / np.sqrt(w) * np.sqrt((nu - 2) / nu)           # unit variance
    Z = np.array([a * np.exp(1j * h * phi) for a, h in zip(amps, (1, 2, 3))]) + v
    return Z, phi


def track_Z(Z, dt, sigma, ell, nu):
    """Run the tracker's EKF on given Z with constant true couplings (isolates the likelihood/update)."""
    K = Z.shape[1]
    A, Q = trk.state_space(sigma, ell, dt)
    P0 = trk.stationary_cov(sigma, ell, phase_var=0.3)
    a = np.array([np.full(K, np.mean(z * np.exp(-1j * 0)) * 0 + amp) for z, amp in zip(Z, (12.0, 3.0, 20.0))])
    CFG["nu"] = nu
    out = ekf_rts_robust(Z, a, (1, 2, 3), np.ones(3), A, Q, np.zeros(3), P0)
    CFG["nu"] = None
    return out


def validate():
    """Simulations: (a) Gaussian noise: the t-likelihood's ML nu should go to the top of the grid and the phase
    error should not change; (b) Student-t noise (nu = 6): ML nu near 6, smaller phase error with the t update."""
    rows = []
    for true_nu in (None, 6.0):
        for seed in range(3):
            Z, phi = simulate(nu=true_nu, seed=seed, amps=(1.2, 0.3, 2.0))
            # weak lines so that the measurement noise matters
            Zs = Z
            res = {}
            for nu in (3.0, 6.0, 12.0, 30.0, 100.0, None):
                A, Q = trk.state_space(0.0113, 32.0, 0.5)
                P0 = trk.stationary_cov(0.0113, 32.0, phase_var=0.3)
                a = np.array([np.full(Z.shape[1], amp, complex) for amp in (1.2, 0.3, 2.0)])
                CFG["nu"] = nu
                out = ekf_rts_robust(Zs, a, (1, 2, 3), np.ones(3), A, Q, [phi[0], 0, 0], P0)
                CFG["nu"] = None
                err = np.std(out["s"][:, 0] - phi)
                res[nu] = (out["loglik"], err)
            best = max(res, key=lambda k: res[k][0])
            rows.append((true_nu, seed, best, res[None][1], res[best][1], res[best][0] - res[None][0]))
            print(f"true nu {true_nu}, seed {seed}: ML nu {best}, phase rms error Gaussian {res[None][1]:.4f} rad, "
                  f"at ML nu {res[best][1]:.4f} rad, dlnL {res[best][0] - res[None][0]:.1f}; "
                  f"lnL(nu=100) - lnL(Gauss) {res[100.0][0] - res[None][0]:.2f}", flush=True)
    return rows


if __name__ == "__main__":
    validate()
