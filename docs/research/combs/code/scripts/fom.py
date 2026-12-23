"""Figures of merit (rewritten after the scratch wipe): sigma^2 of a 36+36 Msun IMRPhenomD template
(optimal SNR^2 at 1 Mpc, 15-2000 Hz) and the BNS (1.4+1.4) inspiral range (SNR 8, fmin 10 Hz, Newtonian, no cosmology)."""
import numpy as np
from functools import lru_cache

@lru_cache(None)
def _h2(df, n):
    from pycbc.waveform import get_fd_waveform
    hp, _ = get_fd_waveform(approximant="IMRPhenomD", mass1=36, mass2=36, delta_f=df, f_lower=15.0, distance=1.0)
    h = np.zeros(n); a = np.abs(hp.numpy()) ** 2; m = min(n, len(a)); h[:m] = a[:m]; return h

def sigma2(f, P, flo=15.0, fhi=2000.0):
    df = f[1] - f[0]; h = _h2(df, len(f)); s = (f >= flo) & (f <= fhi) & (P > 0)
    return 4 * df * np.sum(h[s] / P[s])

def bns_range(f, P, fmin=10.0, m1=1.4, m2=1.4):
    """Sky-averaged BNS inspiral range [Mpc] (SNR 8, Newtonian f^-7/6 amplitude up to ISCO, no cosmology):
    horizon / 2.2648."""
    G, c, Ms, Mpc = 6.674e-11, 2.998e8, 1.989e30, 3.0857e22
    M = (m1 + m2) * Ms; mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * Ms
    fisco = c ** 3 / (6 ** 1.5 * np.pi * G * M)
    s = (f >= fmin) & (f <= fisco) & (P > 0); df = f[1] - f[0]
    A = np.sqrt(5 / 24) * np.pi ** (-2 / 3) * (G * mc / c ** 3) ** (5 / 6) * c   # |h(f)| = A f^-7/6 / D
    snr2_1m = 4 * df * np.sum(A ** 2 * f[s] ** (-7 / 3) / P[s])
    return np.sqrt(snr2_1m) / 8 / 2.2648 / Mpc
