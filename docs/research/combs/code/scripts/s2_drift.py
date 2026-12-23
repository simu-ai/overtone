"""Exact spacing/offset from block phases of strong clean teeth; amplitude/phase stability (chi2 vs noise)."""
import numpy as np, pickle, sys
from s1_teeth import *
from scipy.stats import chi2 as C2
NB = int(sys.argv[2]) if len(sys.argv) > 2 and __name__=='__main__' else 16
def blocks(y, u, P, d, nb, fmax):
    edges = np.linspace(0, N, nb + 1).astype(int); out = []; nu = []
    for b in range(nb):
        ub = np.zeros(N, bool); ub[edges[b]:edges[b + 1]] = True; ub &= u
        a, _, _ = comb_amps(y, ub, P, d, fmax); out.append(a); nu.append(ub.sum())
    return (edges[:-1] + edges[1:]) / 2 / FS, np.array(out), np.array(nu)

def main():
    name = sys.argv[1]
    ifo, D, d, fmin, fam = COMBS[name]
    y, u = get_prep(ifo)
    s = pickle.load(open(SCR / f"teeth_{name}.pkl", "rb"))
    strong = s["clean"] & (s["Z"] > 30)
    ks = s["k"][strong]; fmax = s["f"][strong].max() + 0.5 * D
    print(name, "strong teeth:", len(ks), np.round(s["f"][strong], 3)[:40])
    for it in range(2):
        tb, A, nu = blocks(y, u, 1 / D, d, NB, fmax)
        afull, _, _ = comb_amps(y, u, 1 / D, d, fmax)
        a = A[:, ks]; a0 = afull[ks]
        noise_b = s["noise"][strong] * (u.sum() / nu)[:, None]        # per-block noise variance of |a|^2
        ph = np.angle(a / a0); w = np.abs(a0) ** 2 / noise_b               # weight ~ SNR^2 per block
        tc = tb - tb.mean()
        # model phase = 2 pi (k dD + dd) tc ; LS in phase (valid for small phase noise)
        X = np.c_[2 * np.pi * ks[None, :] * tc[:, None], 2 * np.pi * np.ones_like(ph) * tc[:, None]].reshape(-1, 2) if False else None
        rows = []; rhs = []; ww = []
        for b in range(NB):
            for j, k in enumerate(ks):
                rows.append([2 * np.pi * k * tc[b], 2 * np.pi * tc[b]]); rhs.append(ph[b, j]); ww.append(w[b, j])
        R = np.array(rows); r = np.array(rhs); W = np.array(ww) * 2   # var(phase) ~ 1/(2 SNR^2)
        if d == 0.0 or name.startswith("H1"):
            Rm = R[:, :1]
        else:
            Rm = R
        Cov = np.linalg.inv(Rm.T @ (Rm * W[:, None])); p = Cov @ (Rm.T @ (W * r))
        chi = np.sum(W * (r - Rm @ p) ** 2); dof = len(r) - len(p)
        dD = p[0]; dd = p[1] if len(p) > 1 else 0.0
        print(f" iter {it}: dDelta = {dD:.3e} +- {np.sqrt(Cov[0,0]):.1e} Hz" + (f", ddelta = {dd:.3e} +- {np.sqrt(Cov[1,1]):.1e}" if len(p) > 1 else "")
              + f"; phase chi2/dof = {chi/dof:.2f} (dof {dof})")
        D = D + dD; d = d + dd
    print(f" final Delta = {D:.9f} Hz (period {1/D:.9f} s), delta = {d:.6f} Hz")
    # amplitude/phase stability: complex residual a_b - a_full, chi2 with 2(NB-1) dof per tooth
    tb, A, nu = blocks(y, u, 1 / D, d, NB, fmax); afull, _, _ = comb_amps(y, u, 1 / D, d, fmax)
    a = A[:, ks]; a0 = afull[ks]; noise_b = s["noise"][strong] * (u.sum() / nu)[:, None]
    chi_t = (np.abs(a - a0) ** 2 / noise_b).sum(0)
    p_t = C2.sf(2 * chi_t, 2 * (NB - 1))
    print(" per-tooth stability chi2/dof:", [(round(s['f'][strong][j], 2), round(chi_t[j] / (NB - 1), 2)) for j in range(len(ks))][:30])
    print(" teeth with p<0.01/n:", int((p_t < 0.01 / len(ks)).sum()), "of", len(ks), "; median chi2/dof", np.median(chi_t / (NB - 1)).round(2))
    rel = np.abs(a) / np.abs(a0)
    print(" amplitude rms variation (weighted, strongest 5):", [(round(s['f'][strong][j], 2), round(np.std(rel[:, j]), 3)) for j in np.argsort(-np.abs(a0) ** 2 / s['noise'][strong])[:5]])
    pickle.dump(dict(D=D, d=d, tb=tb, A=a, a0=a0, ks=ks, f=s["f"][strong], noise_b=noise_b, chi_t=chi_t), open(SCR / f"drift_{name}_{NB}.pkl", "wb"))
if __name__ == '__main__':
    main()
