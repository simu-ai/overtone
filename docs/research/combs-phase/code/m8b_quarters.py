"""Stability of the 37.7 s modulation: per quarter, chi2 of the per-bin tooth amplitudes against (a) no modulation,
(b) the all-hour modulation profile (tau_j, g_j fixed from the full hour, the quarter's own tooth amplitudes), (c) the
quarter's own profile. Profile from the other three quarters as well (leave-one-out, honest)."""
import numpy as np
from m3_modscan import *
NB = 32
jb = (np.mod(TD * SB, 1.0) * NB).astype(int)
def binned(sel):
    nu = np.bincount(jb, weights=sel & ud, minlength=NB)
    def bsum(X):
        Xs = X * (sel & ud)
        return np.array([np.bincount(jb, weights=np.real(x), minlength=NB) + 1j * np.bincount(jb, weights=np.imag(x), minlength=NB) for x in Xs]).T
    C = 2 * bsum(ZD) / nu[:, None]
    s_k = np.median(np.concatenate([np.abs(bsum(n)) ** 2 / nu[:, None] for n in NZ]), 0) / np.log(2)
    return C, 4 * s_k[None, :] / nu[:, None], nu
def chi_with(C, v, nu, tau, g):
    M0 = np.exp(-1j * np.outer(tau, wk)) * g[:, None]          # modulation per bin
    # best tooth amplitudes for this profile: a_k = sum_j conj(M0) C / v / sum |M0|^2 / v
    a = np.sum(np.conj(M0) * C / v, 0) / np.sum(np.abs(M0) ** 2 / v, 0)
    return np.sum(np.abs(C - M0 * a[None, :]) ** 2 / v)
for qi in range(4):
    sq = (TD >= qi * 960) & (TD < (qi + 1) * 960)
    tau_o, g_o, *_ = modfold(SB, NB, ~sq)
    tau_s, g_s, *_ = modfold(SB, NB, sq)
    C, v, nu = binned(sq)
    flat = chi_with(C, v, nu, np.zeros(NB), np.ones(NB))
    print(f"quarter {qi}: chi2 no modulation {flat:.0f}; profile from the other 3 quarters {chi_with(C, v, nu, tau_o, g_o):.0f}; "
          f"own profile {chi_with(C, v, nu, tau_s, g_s):.0f}  (noise expectation ~{NB*len(wk) - len(wk)}, own profile uses {3*NB} more dof)")
