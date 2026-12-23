"""Ranked single-detector residual structures (64 s): line ratio vs 4 Hz running median, with the other
detector's ratio and the H1-L1 coherence at that bin; plus band non-stationarity (block-PSD spread)."""
import numpy as np
from scipy.ndimage import median_filter
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
Z = np.load(f"{S}/z64.npz"); f = Z["f"]; C = np.load(f"{S}/coh_z64.npz"); fc = C["f"]
R = {}
for i in ("H1", "L1"):
    P = Z[f"S_{i}"]; R[i] = P / median_filter(P, 257, mode="nearest")
sel = (f >= 15) & (f <= 2000)
rows = []
for i, o in (("H1", "L1"), ("L1", "H1")):
    r = np.where(sel, R[i], 0); pk = np.where((r > 3) & (r == median_filter(r, 5)))[0]
    pk = pk[np.argsort(r[pk])[::-1]][:15]
    print(f"--- {i}: {((r > 3) & (r == median_filter(r, 5))).sum()} bins with ratio>3 (15-2000 Hz); top 15:")
    for k in pk:
        j = np.argmin(abs(fc - f[k]))
        print(f"  {f[k]:9.4f} Hz  ratio {r[k]:8.1f}  other {R[o][k]:5.2f}  coh {C['c0'][j]:.3f} (null {C['cs'][:, j].mean():.3f})")
# non-stationarity: per-band std of log block power, 4 s blocks of 64 s -> use z4 block PSD proxy
Z4 = np.load(f"{S}/z4.npz"); f4 = Z4["f"]; ok = Z4["ok"]
for b in ((15, 30), (30, 60), (60, 120), (120, 300), (300, 1000), (1000, 2000)):
    m = (f4 >= b[0]) & (f4 < b[1]); out = f"{b}:"
    for i in ("H1", "L1"):
        p = (abs(Z4[f"Z_{i}"][ok][:, m]) ** 2).mean(1)       # whitened power per 4 s segment (1 = stationary)
        g = np.sqrt(1 / m.sum())                              # expected sd for Gaussian
        out += f" {i} sd/expected {p.std() / g:5.1f} max {p.max():6.2f}"
    print(out)
