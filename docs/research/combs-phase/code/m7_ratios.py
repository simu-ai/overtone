"""Residual teeth after each model (full-data fits): (1) hour-resolution SNR^2 of the residual at the main teeth and
at the sidebands m = -3..+3 (exact DFT, noise from rigidly shifted copies), (2) the comb report's 64 s Welch line
ratios (s8d), (3) sigma(36+36) and BNS range vs the prototype v0.2. Usage: m7_ratios.py SPEC [SPEC ...]"""
import numpy as np, pickle, sys
from scipy.ndimage import median_filter
from pc import *
from fom import sigma2, bns_range
from s8_proto import welch64
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
x = partial_residual()
res = np.load(SCR0 / "res_L1.npy")
others = res - x
pp = pickle.load(open(SCR0 / "proto_psd_L1.pkl", "rb"))
f64, P0, Pproto = pp["f"], pp["P0"], pp["P1"]
Cc = median_filter(P0, size=257, mode="nearest")
K = np.arange(8, 31)
offs = np.array([-23, -19, -17, -13, -11, -7, 7, 11, 13, 17, 19, 23])
def hour_snr2(r):
    z = np.where(ud, r, 0.0); out = {}
    for m in range(-3, 4):
        f = K * D0 + m * SB
        A = lambda ff: np.abs(2 * (np.exp(-1j * 2 * np.pi * np.outer(ff, TD)) @ z) / ud.sum()) ** 2
        a = A(f); null = np.array([A(f + o / T) for o in offs])
        out[m] = a / np.maximum(np.median(null, 0) / np.log(2), np.sort(null, 0)[:-1].mean(0))
    return out
thr = 11 * ((len(K) / 0.01) ** (1 / 11) - 1)      # F(2,22) Bonferroni 1 % over the teeth, as the component
def ratios(P):
    o = {}
    for m in (0, 1, 2, -1, -2):
        fk = K * D0 + m * SB; i = np.rint(fk * 64).astype(int)
        r = np.max([P[i + d] for d in (-1, 0, 1)], 0) / Cc[i]
        o[m] = r
    return o
def fom(P):
    return np.sqrt(sigma2(f64, P)), bns_range(f64, P)
cache = SCR / "ratios_cache.pkl"
C = pickle.load(open(cache, "rb")) if cache.exists() else {}
if "none" not in C:
    _, Pn = welch64(x + others * 0)     # 1.9464 comb not removed, other combs removed
    C["none"] = dict(snr=hour_snr2(yd), rat=ratios(Pn), P=Pn)
specs = sys.argv[1:]
for spec in specs:
    if spec in C: continue
    md = np.load(SCR / f"tmpl_{spec}.npy")
    strain = np.load(SCR / "proto19_tmpl_L1.npy") if spec == "proto_v02" else dewhiten_up(md)
    _, P1 = welch64(res - others - strain)
    C[spec] = dict(snr=hour_snr2(yd - md), rat=ratios(P1), P=P1, fom=fom(np.where(True, P1, 0)))
pickle.dump(C, open(cache, "wb"))
s_ref, b_ref = fom(Pproto)
print(f"reference: prototype v0.2 (all L1 combs, from the comb study): sigma rel 1, BNS {b_ref:.3f} Mpc; no L1 comb: BNS {bns_range(f64, P0):.3f}")
print(f"hour-resolution residual teeth over the Bonferroni threshold (snr2 > {thr:.1f}) and stacked sum(snr2-1), main and sidebands m:")
for spec in ["none"] + specs:
    c = C[spec]
    line = " ".join(f"m{m:+d}: {int((c['snr'][m] > thr).sum()):2d}/{np.sum(c['snr'][m]-1):6.0f}" for m in range(-3, 4))
    rr = " ".join(f"{m:+d}:{int((c['rat'][m] > 2).sum())}" for m in (0, 1, 2, -1, -2))
    extra = ""
    if "fom" in c:
        s1, b1 = c["fom"]; extra = f"; sigma vs v0.2 {100*(s1/s_ref-1):+.3f} %, BNS {b1:.3f} Mpc ({100*(b1/b_ref-1):+.3f} %)"
    print(f"{spec:22s} {line}\n{'':22s} 64 s ratio>2 teeth: {rr}; max main ratio {c['rat'][0].max():.1f}{extra}")
