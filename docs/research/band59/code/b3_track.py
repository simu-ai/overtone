"""Hump power and centroid per 240 s block for the L1 humps (from 16 s spectrogram), and their correlations."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.ndimage import median_filter
from scipy.stats import spearmanr
z = np.load(SCR + "spec.npz")
ifo = sys.argv[1] if len(sys.argv) > 1 else "L1"
f = z["f16"]; t = z["t16"]; P = z[f"{ifo}_16"].astype(float)
g = good(t, 8)
S = np.median(P[g], 0) / np.log(2)
HUMPS = {"L1": [(54, 55.6), (57.6, 59.3), (64.3, 66.5), (68, 70.3), (82, 84.2), (86.5, 87.5), (114.8, 119.2), (100.5, 102.5), (137, 140)],
         "H1": [(47, 49), (56.5, 61.5), (64, 65.5), (69.5, 71), (74.5, 75.2), (77.5, 79.3), (80.5, 81.5), (90, 95), (119.3, 120.8)]}[ifo]
# floor: robust quadratic in log-log on hump-free bins, 45-130
m = (f > 45) & (f < 130)
lab = np.zeros(len(f), bool)
for lo, hi in HUMPS: lab |= (f > lo - .3) & (f < hi + .3)
w = m & ~lab & (S > 0)
fl = median_filter(S, 41)
p = np.polyfit(np.log(f[w]), np.log(fl[w]), 3)
F = np.exp(np.polyval(p, np.log(f)))
nb = 15  # 240 s blocks
B = []; C = []
tb = []
for i in range(0, len(t) - nb + 1, nb):
    blk = slice(i, i + nb)
    if not g[blk].all(): continue
    Pb = P[blk].mean(0)
    row = []; crow = []
    for lo, hi in HUMPS:
        mm = (f >= lo) & (f < hi)
        ex = Pb[mm] / F[mm] - 1
        row.append(ex.mean()); crow.append((f[mm] * np.clip(ex, 0, None)).sum() / np.clip(ex, 0, None).sum())
    B.append(row); C.append(crow); tb.append(t[blk].mean())
B = np.array(B); C = np.array(C); tb = np.array(tb)
print(ifo, "hour excess (rel. floor) / CV per 240 s / chi2 CV expected:")
for k, (lo, hi) in enumerate(HUMPS):
    nbins = ((f >= lo) & (f < hi)).sum()
    exp_cv = (1 + B[:, k].mean()) / np.sqrt(nb * nbins / 2) / max(B[:, k].mean(), 1e-9)  # Hann: ~half independent bins
    print(f"  {lo:6.1f}-{hi:6.1f}: ex {B[:,k].mean():.2f}  CV {B[:,k].std()/B[:,k].mean():.2f} (chi2 {exp_cv:.2f})  centroid {C[:,k].mean():.2f} sd {C[:,k].std():.3f}  trend/hr {np.polyfit(tb/3600, C[:,k],1)[0]:+.3f} Hz  rho(t,P) {spearmanr(tb,B[:,k])[0]:+.2f}")
r = spearmanr(B)[0]
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print("Spearman of hump powers (240 s blocks, n=%d):" % len(tb)); print(r)
rc = spearmanr(C)[0]; print("Spearman of centroids:"); print(rc)
np.savez(SCR + f"humps_{ifo}.npz", B=B, C=C, tb=tb, F=F, f=f, S=S, humps=np.array(HUMPS))
