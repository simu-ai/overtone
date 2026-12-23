"""Would a heavy-tailed (Student-t) likelihood change hyper-parameter fits? Random-walk amplitude q chosen by ML
under Gaussian vs Student-t observation noise (EM scale-mixture weights), and the held-out gap score of each."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from linebb import baseband1, noise_norm, kalman_ll
import pickle
st = pickle.load(open(SCR + "cache/states.pkl", "rb"))


def kal_w(y, q, Rk, miss):
    """local level with per-sample noise variance Rk (array)"""
    n = len(y); a = np.zeros(n, complex); P = np.zeros(n); ap = np.zeros(n, complex); Pp = np.zeros(n)
    am, Pm = y[np.flatnonzero(~miss)[0]], 1e6; ll = 0.0
    for k in range(n):
        Pk = Pm + q if k else Pm
        ap[k], Pp[k] = am, Pk
        if not miss[k]:
            F = Pk + Rk[k]; v = y[k] - am
            ll -= np.log(np.pi * F) + abs(v) ** 2 / F
            K = Pk / F; am = am + K * v; Pk = (1 - K) * Pk
        a[k], P[k] = am, Pk; Pm = Pk
    s = a.copy(); Ps = P.copy()
    for k in range(n - 2, -1, -1):
        C = P[k] / Pp[k + 1]
        s[k] = a[k] + C * (s[k + 1] - ap[k + 1]); Ps[k] = P[k] + C ** 2 * (Ps[k + 1] - Pp[k + 1])
    return ll, s, Ps


def t_fit(y, q, R, miss, nu=4.0, it=6):
    w = np.ones(len(y))
    for _ in range(it):
        ll, s, Ps = kal_w(y, q, R * w, miss)
        e2 = (np.abs(y - s) ** 2 + Ps) / R
        w = (nu + e2) / (nu + 2)                  # posterior mean of the inverse-gamma scale (2 real dims)
    # marginal t log-lik of the innovations is approximated by the weighted Gaussian log-lik + scale prior term
    lp = np.sum((-(nu / 2 + 1) * np.log(w) - nu / (2 * w))[~miss])
    return ll + lp, w


QS = np.logspace(-6, -0.5, 12)
from scipy.signal import welch
from scipy.ndimage import uniform_filter1d
for ifo, f0, n in (("L1", 60.0, 1), ("L1", 27.89, 0), ("H1", 40.94, 0), ("H1", 28.22, 0), ("L1", 35.3, 0)):
    t, y = baseband1(ifo, "res", f0); nn = noise_norm(ifo, f0); y = y / nn
    if n:
        y = y * np.exp(-1j * st["mains"][ifo].phase_at(t))
    good = (np.abs(t - TC) > 30) & (t > 64) & (t < t[-1] - 64); miss = ~good
    gap = np.zeros(len(y), bool)
    for s0 in np.arange(70, len(y) - 80, 64):
        gap[s0:s0 + 8] = True
    gap &= good
    nu, S = welch(y[good], fs=1.0, nperseg=256, return_onesided=False, detrend=False)
    R = np.median(S[np.abs(nu) > 0.35])
    # time-varying noise level from the neighbouring bands (f0 +- 0.75 Hz, 0.5 Hz wide), 32 s running mean
    _, lo = baseband1(ifo, "res", f0 - 0.75, B=0.5); _, hi = baseband1(ifo, "res", f0 + 0.75, B=0.5)
    Rk = uniform_filter1d((np.abs(lo) ** 2 + np.abs(hi) ** 2) / nn ** 2, 32)
    Rk *= R / np.median(Rk[good])
    out = []
    for name, Rv in (("const R", np.full(len(y), R)), ("R(t) from side bands", Rk)):
        ll = [kal_w(y, q, Rv, miss)[0] for q in QS]
        q = QS[int(np.argmax(ll))]
        _, s_, _ = kal_w(y, q, Rv, miss | gap)
        b = np.mean(np.abs(y[gap]) ** 2) - np.mean(Rv[gap]); a = np.mean(np.abs(y[gap] - s_[gap]) ** 2) - np.mean(Rv[gap])
        out.append((name, q, b, a, max(ll)))
    print(ifo, f0, f"R(t) rms {100*np.std(Rk[good])/np.mean(Rk[good]):.0f}% |",
          " | ".join(f"{nm}: q_ML {q:.1e}, held-out excess {b:.3f} -> {a:.3f}" for nm, q, b, a, _ in out),
          f"| dlnL(R(t) - const) {out[1][4]-out[0][4]:.0f}", flush=True)
