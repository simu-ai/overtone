"""Figure 6: the residual's dynamic spectrum, 15-100 Hz, normalised by the smooth time-independent PSD
(16 s x 1/16 Hz cells averaged over 4 columns -> 64 s), i.e. the loop's target picture (uniform grey when done)."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

OUT = "/Users/thijs/Projects/overtone/docs/research/uniform/"
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for ax, ifo in zip(axes, ("H1", "L1")):
    f, t, P = cells(load(ifo, "res"), 4.0)
    good = good_cols(t, 4.0)
    S = smooth_psd(P, f, good)
    Z = P / S
    Z[~good] = np.nan
    k = (f >= 15) & (f <= 100)
    nb = len(t) // 16
    Zb = np.nanmean(Z[: nb * 16, k].reshape(nb, 16, -1), axis=1)
    tb = t[: nb * 16].reshape(nb, 16).mean(1)
    im = ax.pcolormesh(tb / 60, f[k], 10 * np.log10(Zb.T), cmap="Greys", vmin=-1.5, vmax=4.5, shading="nearest",
                       rasterized=True)
    ax.set_ylabel(f"{ifo}  frequency [Hz]")
    for y, lab in ((60, "60"), (40.94, "40.9"), (28.2, "28.2")):
        pass
    ax.grid(False)
axes[1].set_xlabel("time [min]")
fig.subplots_adjust(left=0.07, right=0.88, top=0.93, bottom=0.08, hspace=0.08)
fig.colorbar(im, ax=axes, label="power / smooth time-independent PSD [dB]  (uniform: 0 +- 1 dB)", pad=0.01)
fig.suptitle("Residual dynamic spectrum 15-100 Hz (4 s x 0.25 Hz cells, 16-column means = 64 s): lines, the L1 60 +- 0.21 Hz sidebands, the upward drift "
             "after ~45 min", fontsize=9)
fig.savefig(OUT + "fig6_dynspec.png", dpi=100)
