"""Step 2: per-block delay tau_b of the 1.9464 Hz comb (common time shift of all teeth), several block lengths.
Per block b and tooth k: c_kb = 2/n_b sum y exp(-i w_k t) over used samples. Model c_kb = g_b a_k exp(-i w_k tau_b)
with a_k the full-hour amplitude; (i) g_b real, (ii) g_b complex (common phase phi_b as well)."""
import numpy as np, pickle
from pc import *
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
K = np.arange(8, 31); fk = K * D0; wk = 2 * np.pi * fk
z = np.where(ud, yd, 0.0)
a = np.array([2 * np.sum(z * np.exp(-1j * w * TD)) / ud.sum() for w in wk])
taus = np.arange(-40, 40.001, 0.05) * 1e-3
out = {}
for B in (2, 4, 8, 16, 32, 64, 240):
    nb = int(B * FD); NBk = ND // nb; L = NBk * nb
    nu = ud[:L].reshape(NBk, nb).sum(1)
    C = np.array([(z[:L] * np.exp(-1j * w * TD[:L])).reshape(NBk, nb).sum(1) for w in wk]).T   # (blocks, teeth)
    # noise per tooth per block: same at offsets +-0.35, +-0.6 Hz (between teeth), scaled by used samples
    nz = []
    for d in (-D0 / 2, D0 / 2):   # half-way between teeth (furthest from any tooth's leakage)
        Cn = np.array([(z[:L] * np.exp(-1j * (w + 2 * np.pi * d) * TD[:L])).reshape(NBk, nb).sum(1) for w in wk]).T
        nz.append(np.abs(Cn) ** 2 / np.maximum(nu, 1)[:, None])
    s_k = np.median(np.concatenate(nz, 0), 0) / np.log(2)         # E|sum|^2 / n_used, per tooth
    ok = nu > 0.8 * nb
    C = 2 * C / np.maximum(nu, 1)[:, None]                         # amplitudes
    v = 4 * s_k[None, :] / np.maximum(nu, 1)[:, None]               # E|noise|^2 per amplitude
    E = np.exp(1j * np.outer(taus, wk))                             # (ntau, teeth)
    R = (np.conj(a)[None, None, :] * C[:, None, :] * E[None, :, :] / v[:, None, :])
    S = R.sum(2)                                                    # (blocks, ntau)
    den = np.sum(np.abs(a) ** 2 / v, 1)                             # (blocks,)
    # (i) real gain: chi2 drop = Re(S)^2/den ; (ii) complex gain: |S|^2/den
    j1 = np.argmax(np.real(S), 1); j2 = np.argmax(np.abs(S), 1)
    tau1 = taus[j1]; tau2 = taus[j2]
    g1 = np.real(S[np.arange(NBk), j1]) / den
    phi2 = np.angle(S[np.arange(NBk), j2])
    fisher = np.sum(2 * wk ** 2 * np.abs(a) ** 2 / v, 1)
    st = np.sqrt(1 / fisher)
    # chi2 of block deviations from the fixed model (g=1, tau=0) and after (i)/(ii)
    chi0 = np.sum(np.abs(C - a) ** 2 / v, 1)
    chi_g = np.sum(np.abs(C - np.real(S[:, len(taus)//2:len(taus)//2+1].ravel() / den)[:, None] * a) ** 2 / v, 1)
    chi1 = np.sum(np.abs(C - g1[:, None] * a * np.exp(-1j * wk * tau1[:, None])) ** 2 / v, 1)
    g2 = S[np.arange(NBk), j2] / den
    # proper (ii): g complex multiplies a exp(-i w tau): best g = conj? solve directly
    M = a[None, :] * np.exp(-1j * wk * tau2[:, None])
    gc = np.sum(np.conj(M) * C / v, 1) / np.sum(np.abs(M) ** 2 / v, 1)
    chi2c = np.sum(np.abs(C - gc[:, None] * M) ** 2 / v, 1)
    o = ok
    print(f"B={B:4d} s: {o.sum()} blocks; chi2 fixed {chi0[o].sum():.0f} (expect {2*len(wk)*o.sum()}), real gain {chi_g[o].sum():.0f}, "
          f"delay+gain {chi1[o].sum():.0f}, delay+complex gain {chi2c[o].sum():.0f};  median sigma_tau {1e3*np.median(st[o]):.2f} ms; "
          f"rms tau {1e3*np.std(tau1[o]):.2f} ms (frac |tau|>20 ms {np.mean(np.abs(tau1[o])>0.02):.3f}); median |g| {np.median(np.abs(gc[o])):.2f}, rms arg g {np.std(np.angle(gc[o])):.2f}")
    out[B] = dict(t=(np.arange(NBk) + 0.5) * B, tau=tau1, tau_c=tau2, g=g1, gc=gc, sig=st, ok=ok, C=C, v=v, a=a, nu=nu)
pickle.dump(dict(out=out, K=K, a=a), open(SCR / "blocks.pkl", "wb"))
# 37.7 s periodicity in tau (4 s blocks): LS sinusoid at the sideband frequency and harmonics; periodogram peak
for B in (2, 4, 8):
    r = out[B]; o = r["ok"] & (r["sig"] < 3e-3); t = r["t"][o]; y = r["tau"][o]; w = 1 / r["sig"][o] ** 2
    fgrid = np.linspace(0.002, 0.45 / B, 3000)
    def amp(f):
        X = np.c_[np.ones_like(t), np.cos(2*np.pi*f*t), np.sin(2*np.pi*f*t)]
        p = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y)); return np.hypot(p[1], p[2]), p
    P = np.array([amp(f)[0] for f in fgrid])
    A1, p1 = amp(SB); A2, p2 = amp(2 * SB)
    i = np.argmax(P)
    print(f"tau periodogram (B={B}): peak {1e3*P[i]:.2f} ms at {1e3*fgrid[i]:.2f} mHz; at 26.525 mHz {1e3*A1:.2f} ms, at 53.05 mHz {1e3*A2:.2f} ms; "
          f"median over grid {1e3*np.median(P):.2f} ms; 99th pct {1e3*np.percentile(P,99):.2f} ms")
