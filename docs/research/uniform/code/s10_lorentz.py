"""Stochastic narrow lines: complex AR(1) (= Lorentzian line, the baseband form of an AR(2)-driven oscillator)
Kalman with ML (rho, omega, q) vs the random-walk amplitude; held-out 8 s gaps every 64 s; Lorentzian FWHM."""
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from linebb import baseband1, noise_norm


def ar1(y, phi, q, R, miss):
    n = len(y); a = np.zeros(n, complex); P = np.zeros(n); ap = np.zeros(n, complex); Pp = np.zeros(n)
    am = 0j; Pm = q / max(1 - abs(phi) ** 2, 1e-9); ll = 0.0
    for k in range(n):
        if k:
            am = phi * am; Pm = abs(phi) ** 2 * Pm + q
        ap[k], Pp[k] = am, Pm
        if not miss[k]:
            F = Pm + R; v = y[k] - am
            ll -= np.log(np.pi * F) + abs(v) ** 2 / F
            K = Pm / F; am = am + K * v; Pm = (1 - K) * Pm
        a[k], P[k] = am, Pm
    s = a.copy()
    for k in range(n - 2, -1, -1):
        C = P[k] * np.conj(phi) / Pp[k + 1]
        s[k] = a[k] + C * (s[k + 1] - ap[k + 1])
    return ll, s


CASES = [("H1", 40.94), ("H1", 41.01), ("H1", 28.22), ("H1", 59.508), ("H1", 179.23), ("L1", 27.89), ("L1", 59.79),
         ("L1", 60.215), ("L1", 15.03)]
for ifo, f0 in CASES:
    t, y = baseband1(ifo, "res", f0)
    y = y / noise_norm(ifo, f0)
    good = (np.abs(t - TC) > 30) & (t > 8) & (t < t[-1] - 8)
    miss = ~good
    R = np.median(np.abs(y[good]) ** 2) / np.log(2)    # crude: includes line; refine below with free R
    def nll(p):
        rho = 1 / (1 + np.exp(-p[0])); om = p[1]; q = np.exp(p[2]); Rr = np.exp(p[3])
        return -ar1(y, rho * np.exp(1j * om), q, Rr, miss)[0]
    best = None
    for r0 in (0.9, 0.99, 0.999):
        for om0 in (-0.05, 0.0, 0.05):
            p0 = [np.log(r0 / (1 - r0)), om0, np.log(0.05), 0.0]
            res = minimize(nll, p0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-4, fatol=1e-3))
            if best is None or res.fun < best.fun:
                best = res
    rho = 1 / (1 + np.exp(-best.x[0])); om = best.x[1]; q = np.exp(best.x[2]); Rr = np.exp(best.x[3])
    ll0 = -nll([best.x[0], om, -30, best.x[3]])
    fwhm = -np.log(rho) / np.pi                          # Hz, for 1 Hz sampling
    gap = np.zeros(len(y), bool)
    for s0 in np.arange(20, len(y) - 30, 64):
        gap[s0:s0 + 8] = True
    gap &= good
    _, sm = ar1(y, rho * np.exp(1j * om), q, Rr, miss | gap)
    before = np.mean(np.abs(y[gap]) ** 2) - Rr; after = np.mean(np.abs(y[gap] - sm[gap]) ** 2) - Rr
    line_var = q / (1 - rho ** 2)
    print(f"{ifo} {f0}: Lorentzian FWHM {1000*fwhm:.1f} mHz (tau {1/(np.pi*fwhm):.0f} s), centre offset {1000*om/(2*np.pi):+.1f} mHz,"
          f" line power {line_var:.2f} Hz-eq, dLL vs no line {-best.fun-ll0:.0f}; held-out gaps: excess {before:.3f} -> {after:.3f}"
          f" ({100*(1-after/before) if before>0 else 0:.0f} % removed)", flush=True)
