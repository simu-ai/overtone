"""Fold the 1.9464 Hz comb at the 37.70 s modulation period: per phase bin j of the 37.7 s cycle, per-tooth complex
amplitudes c_kj from all samples in that bin, then a common delay tau_j and complex gain g_j per bin. Tells whether the
sidebands are a timing (delay) modulation, and its shape (sinusoid? sawtooth?)."""
import numpy as np, pickle
from pc import *
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
K = np.arange(8, 31); fk = K * D0; wk = 2 * np.pi * fk
z = np.where(ud, yd, 0.0)
a = np.array([2 * np.sum(z * np.exp(-1j * w * TD)) / ud.sum() for w in wk])
NBIN = 32
ph = np.mod(TD * SB, 1.0); jb = (ph * NBIN).astype(int)
nu = np.bincount(jb, weights=ud, minlength=NBIN)
C = np.array([np.bincount(jb, weights=np.real(z * np.exp(-1j * w * TD)), minlength=NBIN)
              + 1j * np.bincount(jb, weights=np.imag(z * np.exp(-1j * w * TD)), minlength=NBIN) for w in wk]).T
Cn = [np.array([np.bincount(jb, weights=np.real(z * np.exp(-1j * (w + 2*np.pi*d) * TD)), minlength=NBIN)
                + 1j * np.bincount(jb, weights=np.imag(z * np.exp(-1j * (w + 2*np.pi*d) * TD)), minlength=NBIN) for w in wk]).T
      for d in (-D0 / 2, D0 / 2)]
s_k = np.median(np.concatenate([np.abs(c) ** 2 / nu[:, None] for c in Cn]), 0) / np.log(2)
C = 2 * C / nu[:, None]; v = 4 * s_k[None, :] / nu[:, None]
taus = np.arange(-30, 30.001, 0.02) * 1e-3
E = np.exp(1j * np.outer(taus, wk))
res = []
for j in range(NBIN):
    S = (np.conj(a) * C[j] / v[j])[None, :] * E
    Sr = S.sum(1)
    i = np.argmax(np.abs(Sr)); tau = taus[i]
    M = a * np.exp(-1j * wk * tau)
    g = np.sum(np.conj(M) * C[j] / v[j]) / np.sum(np.abs(M) ** 2 / v[j])
    chi_fix = np.sum(np.abs(C[j] - a) ** 2 / v[j]); chi = np.sum(np.abs(C[j] - g * M) ** 2 / v[j])
    # per-tooth phase residual vs pure delay: linear fit phase_k = phi + w_k tau' (weights SNR)
    sig = np.sqrt(1 / np.sum(2 * wk ** 2 * np.abs(a) ** 2 / v[j]))
    res.append((tau, g, chi_fix, chi, sig))
    print(f"bin {j:2d} (phase {(j+.5)/NBIN:.3f}): tau {1e3*tau:6.2f} +- {1e3*sig:.2f} ms, |g| {abs(g):.2f}, arg g {np.angle(g):+.2f}; chi2 fixed {chi_fix:6.1f} -> {chi:6.1f} (teeth {len(wk)})")
tau = np.array([r[0] for r in res]); g = np.array([r[1] for r in res])
print("total chi2 fixed", sum(r[2] for r in res), "-> delay+complex gain", sum(r[3] for r in res), "expect ~", NBIN * len(wk), "(+", 3 * NBIN, "dof used)")
F = np.fft.rfft(tau) / NBIN * 2
print("tau Fourier amplitudes [ms], harmonics 1..6:", np.round(1e3 * np.abs(F[1:7]), 2), " phases:", np.round(np.angle(F[1:7]), 2))
print("|g| Fourier amplitudes, harmonics 0..4:", np.round(np.abs(np.fft.rfft(np.abs(g)) / NBIN * 2)[:5], 3))
pickle.dump(dict(tau=tau, g=g, C=C, v=v, a=a, K=K, sig=np.array([r[4] for r in res])), open(SCR / "modfold.pkl", "wb"))
