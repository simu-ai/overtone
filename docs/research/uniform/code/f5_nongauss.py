"""Figure 5: what is left once lines are masked. (a) tails of line-masked, row- and column-normalised 4 s cells vs
Exp(1) and the ML Lomax (complex Student-t); (b) band power per 64 s vs time with the Gaussian null band."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
sys.path.insert(0, __file__.rsplit("/", 1)[0])

OUT = "/Users/thijs/Projects/overtone/docs/research/uniform/"
from s8_lomax import fit_lomax
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
xs = np.linspace(0, 20, 200)
for ifo in ("H1", "L1"):
    f, t, Z = normalised(load(ifo, "res"), 4.0)
    m = Z.mean(0); line = m > 1.3; line = line | np.roll(line, 1) | np.roll(line, -1)
    for band, ls in (((15, 60), "-"), ((60, 300), "--"), ((1100, 1400), ":")):
        k = (f >= band[0]) & (f < band[1]) & ~line
        z = Z[:, k]
        z = z / (np.median(z, 0) / np.log(2))[None, :]
        z = z / (np.median(z, 1) / np.log(2))[:, None]
        zs = np.sort(z.ravel())
        sf = 1 - np.arange(len(zs)) / len(zs)
        sel = np.unique(len(zs) - np.geomspace(1, len(zs), 500).astype(int))
        a, dll = fit_lomax(z.ravel())
        axes[0].semilogy(zs[sel], sf[sel], color=COL[ifo], ls=ls, lw=1.1,
                         label=f"{ifo} {band[0]}-{band[1]} Hz: Lomax alpha={a:.0f}, dlnL={dll:.0f}")
        if band == (15, 60):
            nb = len(t) // 16
            B = Z[:, k][: nb * 16].reshape(nb, 16, -1).mean(axes=None) if False else Z[:, k][: nb * 16].reshape(nb, 16, -1).mean(axis=(1, 2))
            tb = t[: nb * 16].reshape(nb, 16).mean(1)
            axes[1].plot(tb / 60, B, color=COL[ifo], lw=1.1, marker="o", ms=2.5, label=f"{ifo} 15-60 Hz")
            sd = np.sqrt(2.0 / (16 * k.sum()))
            axes[1].axhspan(1 - 3 * sd, 1 + 3 * sd, color=COL[ifo], alpha=0.12)
        if band == (60, 300) and ifo == "L1":
            nb = len(t) // 16
            B = Z[:, k][: nb * 16].reshape(nb, 16, -1).mean(axis=(1, 2)); tb = t[: nb * 16].reshape(nb, 16).mean(1)
            axes[1].plot(tb / 60, B, color=COL[ifo], lw=1.0, ls="--", marker="s", ms=2.5, label="L1 60-300 Hz")
axes[0].semilogy(xs, np.exp(-xs), "k", lw=0.8, label="Exp(1) (Gaussian)")
axes[0].set_xlim(0, 20); axes[0].set_ylim(1e-7, 1)
axes[0].set_xlabel("cell power / (row median x column median) [ln2-scaled]"); axes[0].set_ylabel("survival fraction")
axes[0].set_title("(a) line-masked 4 s cells, time- and frequency-normalised", fontsize=9, loc="left")
axes[0].legend(fontsize=7, frameon=False); axes[0].grid(alpha=0.25)
axes[1].set_xlabel("time [min]"); axes[1].set_ylabel("line-masked band power / time-independent PSD")
axes[1].set_title("(b) band power per 64 s (shaded: Gaussian +-3 sd incl. Hann bin correlation)", fontsize=9, loc="left")
axes[1].legend(fontsize=7, frameon=False); axes[1].grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT + "fig5_nongauss.png", dpi=100)
