"""Fine PSD (100 s Hann, 50 % overlap -> 0.01 Hz) around 60 Hz and the other mains harmonics; raw vs residual."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
out = {}
for ifo in ("H1", "L1"):
    for what in ("raw", "res"):
        x = load(ifo, what)
        f, t, P = stft(x, 100.0, step=50.0)
        g = good(t, 50)
        sel = (f > 20) & (f < 400)
        out[f"{ifo}_{what}_mean"] = P[g][:, sel].mean(0)
        out[f"{ifo}_{what}_med"] = np.median(P[g][:, sel], 0) / np.log(2)
        out["f"] = f[sel]
np.savez(SCR + "fine_psd.npz", **out)
f = out["f"]
def lvl(a, lo, hi): m = (f >= lo) & (f < hi); return a[m].mean()
for ifo in ("H1", "L1"):
    for what in ("raw", "res"):
        a = out[f"{ifo}_{what}_med"]
        ref = 0.5 * (lvl(a, 57, 58.5) + lvl(a, 61.5, 63))
        print(ifo, what, "ref %.3g" % ref, " ".join("%.1f-%.1f:%.2f" % (lo, lo + .5, lvl(a, lo, lo + .5) / ref) for lo in np.arange(55, 65, .5)))
