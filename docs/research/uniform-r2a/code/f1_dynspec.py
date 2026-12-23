"""Figure 1: residual dynamic spectra before / after the resonance template (16 s x 1/16 Hz cells, 4-column means
= 64 s), normalised by the smooth time-independent PSD of the cleaned residual (both panels: the same floor)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r2common import *

PANELS = (("H1", 26.5, 47.5), ("H1", 991.0, 999.5), ("L1", 498.8, 517.5))
fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
for j, (ifo, lo, hi) in enumerate(PANELS):
    res = load(ifo, "res")
    tpl = np.load(SCR + f"cache/final_{ifo}.npz")["best"]
    f, t, P0 = cells(res, 16.0)
    _, _, P1 = cells(res - tpl, 16.0)
    good = good_cols(t, 16.0)
    S = smooth_psd(P1, f, good)          # the floor of the cleaned residual (the violin forest inflates the other)
    k = (f >= lo) & (f <= hi)
    for i, P in enumerate((P0, P1)):
        Z = P / S
        Z[~good] = np.nan
        nb = len(t) // 4
        Zb = np.nanmean(Z[: nb * 4, k].reshape(nb, 4, -1), axis=1)
        tb = t[: nb * 4].reshape(nb, 4).mean(1)
        ax = axes[i, j]
        vmax = 12 if lo < 100 else 30
        im = ax.pcolormesh(tb / 60, f[k], 10 * np.log10(np.clip(Zb.T, 1e-3, None)), cmap="Greys", vmin=-3,
                           vmax=vmax, shading="nearest", rasterized=True)
        ax.set_title(f"{ifo} {'before' if i == 0 else 'after resonance'}", fontsize=9)
        if j == 0:
            ax.set_ylabel("frequency [Hz]")
        if i == 1:
            ax.set_xlabel("time [min]")
        fig.colorbar(im, ax=ax, pad=0.01, label="dB re smooth PSD" if j == 2 else None)
fig.suptitle("Residual dynamic spectra (64 s x 1/16 Hz), before and after the resonance template "
             "(colour scale clipped; grey 0 dB = floor)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "fig1_dynspec.png", dpi=90)
