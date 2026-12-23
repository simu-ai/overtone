"""Coherence at targeted frequencies (GPS 16 Hz comb harmonics, mains harmonics, top bins), raw vs residual, 64 s."""
import numpy as np
from scipy.ndimage import median_filter
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"
R = {t: np.load(f"{S}/coh_{t}.npz") for t in ("raw64", "z64")}
Z = {t: np.load(f"{S}/{t}.npz") for t in ("raw64", "z64")}
f = R["z64"]["f"]
def lr(tag, ifo, fr):
    ff = Z[tag]["f"]; P = Z[tag][f"S_{ifo}"]; i = np.argmin(abs(ff - fr))
    return P[i] / np.median(P[i - 128:i + 128])
def row(fr):
    i = np.argmin(abs(f - fr)); out = f"{f[i]:9.4f}"
    for t in ("raw64", "z64"):
        c0 = R[t]["c0"][i]; cs = R[t]["cs"][:, i]
        out += f" | {t}: coh {c0:.3f} slide {cs.mean():.3f} lineH {lr(t,'H1',fr):7.1f} lineL {lr(t,'L1',fr):7.1f}"
    return out
print("GPS comb n*16 Hz"); [print(row(16 * n)) for n in range(2, 128)]
print("mains n*60"); [print(row(60 * n)) for n in range(1, 10)]
print("other"); [print(row(x)) for x in (1490.6875, 1083.7, 331.9, 34.7, 35.3, 37.3, 36.7, 1.9464*20)]
