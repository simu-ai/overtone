"""Refine the modulation frequency (chi2 explained by the 37.7 s modulation fold), check its stability over the hour
(quarters), and the resolution needed (bins)."""
import numpy as np, pickle
from pc import *
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
K = np.arange(8, 31); fk = K * D0; wk = 2 * np.pi * fk
z = np.where(ud, yd, 0.0)
Dm = np.exp(-1j * np.outer(wk, TD))          # (teeth, ND) complex128: 23 x 983k = 360 MB
ZD = z[None, :] * Dm
a = 2 * ZD.sum(1) / ud.sum()
NZ = [z[None, :] * np.exp(-1j * np.outer(wk + 2 * np.pi * d, TD)) for d in (-D0 / 2, D0 / 2)]
taus = np.arange(-35, 35.001, 0.05) * 1e-3
E = np.exp(1j * np.outer(taus, wk))

def modfold(fm, nbin, sel=None, t0=0.0):
    sel = ud if sel is None else sel & ud
    jb = (np.mod((TD - t0) * fm, 1.0) * nbin).astype(int)
    nu = np.bincount(jb, weights=sel, minlength=nbin)
    def bsum(X):
        Xs = X * sel
        return np.array([np.bincount(jb, weights=np.real(x), minlength=nbin) + 1j * np.bincount(jb, weights=np.imag(x), minlength=nbin) for x in Xs]).T
    C = bsum(ZD)
    s_k = np.median(np.concatenate([np.abs(bsum(n)) ** 2 / nu[:, None] for n in NZ]), 0) / np.log(2)
    C = 2 * C / nu[:, None]; v = 4 * s_k[None, :] / nu[:, None]
    aa = np.sum(C * nu[:, None], 0) / nu.sum()
    S = (np.conj(aa)[None, :] * C / v) @ E.T                    # (bins, taus)
    i = np.argmax(np.abs(S), 1); tau = taus[i]
    M = aa[None, :] * np.exp(-1j * np.outer(tau, wk))
    g = np.sum(np.conj(M) * C / v, 1) / np.sum(np.abs(M) ** 2 / v, 1)
    chi0 = np.sum(np.abs(C - aa) ** 2 / v); chi = np.sum(np.abs(C - g[:, None] * M) ** 2 / v)
    return tau, g, chi0, chi, v

if __name__ == "__main__":
    for fm in np.arange(26.40, 26.651, 0.01) * 1e-3:
        tau, g, c0, c1, _ = modfold(fm, 32)
        print(f"fm {fm*1e3:.3f} mHz (P {1/fm:.3f} s): chi2 {c0:.0f} -> {c1:.0f}, drop {c0-c1:.0f}")
