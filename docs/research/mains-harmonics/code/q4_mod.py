"""L1 60 Hz modulation: m(t) = (y1 - a)/a in-phase (AM) and quadrature (PM) parts, each a damped-oscillator
(SHO) process observed in white noise. ML fit, RTS smoother, artificial-gap prediction test."""
import numpy as np, pickle, time
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.signal import welch as sw
from mh import *

def sho(f0, gam, sig, dt):
    w0 = 2 * np.pi * f0
    F = np.array([[0, 1], [-w0 ** 2, -2 * gam]])
    qc = 4 * gam * w0 ** 2 * sig ** 2          # stationary var of m = sig^2
    M = np.zeros((4, 4)); M[:2, :2] = -F; M[:2, 2:] = np.diag([0, qc]); M[2:, 2:] = F.T
    E = expm(M * dt); A = E[2:, 2:].T; Q = A @ E[:2, 2:]
    P0 = np.diag([sig ** 2, (w0 * sig) ** 2])
    return A, (Q + Q.T) / 2, P0

def kalman(y, s2, valid, A, Q, P0, smooth=True):
    K = len(y); s = np.zeros(2); P = P0.copy(); ll = 0.0
    sf = np.zeros((K, 2)); Pf = np.zeros((K, 2, 2)); sp = np.zeros((K, 2)); Pp = np.zeros((K, 2, 2))
    for k in range(K):
        if k:
            s = A @ s; P = A @ P @ A.T + Q
        sp[k], Pp[k] = s, P
        if valid[k]:
            S = P[0, 0] + s2[k]; e = y[k] - s[0]; g = P[:, 0] / S
            ll += -0.5 * (e * e / S + np.log(2 * np.pi * S))
            s = s + g * e; P = P - np.outer(g, P[0, :])
        sf[k], Pf[k] = s, P
    if not smooth:
        return ll
    ss, Ps = sf.copy(), Pf.copy()
    for k in range(K - 2, -1, -1):
        G = Pf[k] @ A.T @ np.linalg.inv(Pp[k + 1])
        ss[k] = sf[k] + G @ (ss[k + 1] - sp[k + 1]); Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return ll, ss[:, 0], Ps[:, 0, 0]

res = {}
for ifo in ["L1", "H1"]:
    trk = track(ifo); x, uf = prepare(other(ifo))
    b = Bands(x, uf, trk, (1,), bw=2.0)
    c, fit, B = fit_one(b.Z[0], b.phi, 1, b.t, b.span, b.use, 64.0)
    a = B @ c; y1 = b.Z[0] * np.exp(-1j * b.phi); m = (y1 - a) / a
    s2 = b.R[0] / (2 * np.abs(a) ** 2)
    u = b.use.copy()
    # artificial gaps: 40 x 7 s, >= 60 s from the true window and from each other
    rng = np.random.default_rng(3)
    cands = np.arange(100, DUR - 100, 80.0) + rng.uniform(-20, 20, len(np.arange(100, DUR - 100, 80.0)))
    cands = cands[np.abs(cands - TM) > 120][:40]
    gap = np.zeros(len(b.t), bool)
    for g0 in cands:
        gap |= (b.t >= g0 - 3.5) & (b.t < g0 + 3.5)
    gap &= u
    out = {}
    for part, yy in (("I", m.real), ("Q", m.imag)):
        def nll(p):
            f0, gam, sig, kap = np.exp(p)
            A, Q, P0 = sho(f0, gam, sig, 0.5)
            return -kalman(yy, kap * s2, u, A, Q, P0, smooth=False)
        t0 = time.time()
        r = minimize(nll, np.log([0.21, 0.1, 0.03, 1.5]), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 0.05, "maxiter": 300})
        f0, gam, sig, kap = np.exp(r.x); A, Q, P0 = sho(f0, gam, sig, 0.5)
        r0 = minimize(lambda q: -kalman(yy, np.exp(q[0]) * s2, u, *sho(0.21, 10.0, 1e-6, 0.5), smooth=False), [np.log(1.5)], method="Nelder-Mead")
        ll0 = -r0.fun   # white noise only (free level), no modulation
        _, mh_all, pv_all = kalman(yy, kap * s2, u, A, Q, P0)
        _, mh_gap, pv_gap = kalman(yy, kap * s2, u & ~gap, A, Q, P0)
        # in-gap test (in units of the noise variance of m): residual energy without and with prediction
        e_none = np.sum(yy[gap] ** 2); e_pred = np.sum((yy[gap] - mh_gap[gap]) ** 2); e_noise = np.sum(kap * s2[gap])
        frac = (e_none - e_pred) / max(e_none - e_noise, 1e-30)
        prot = (b.t > TM - 6) & (b.t < TM + 3)
        post_prior = np.median(pv_all[prot & ~u]) / sig ** 2 if np.any(prot & ~u) else np.nan
        print(f"{ifo} {part}: f0 {f0:.4f} Hz  gamma {gam:.4f} 1/s (FWHM {gam/np.pi*1e3:.1f} mHz, Q {np.pi*f0/gam:.1f})  rms {sig:.4f} noise scale {kap:.2f} (white-only {np.exp(r0.x[0]):.2f})  "
              f"dlogL vs none {-r.fun-ll0:.1f}  ({time.time()-t0:.0f}s)\n      artificial 7 s gaps: excess over noise explained {100*frac:.1f}%  "
              f"(E_none/E_noise {e_none/e_noise:.3f}, E_pred/E_noise {e_pred/e_noise:.3f}); protected window posterior/prior var {post_prior:.2f}", flush=True)
        out[part] = dict(kap=kap, f0=f0, gam=gam, sig=sig, dll=-r.fun - ll0, mhat=mh_all, pv=pv_all, frac=frac,
                         e=(e_none, e_pred, e_noise), post_prior=post_prior)
    res[ifo] = dict(t=b.t, a=a, m=m, s2=s2, use=u, gap=gap, span=b.span, **out)
pickle.dump(res, open("q4_mod.pkl", "wb"))
