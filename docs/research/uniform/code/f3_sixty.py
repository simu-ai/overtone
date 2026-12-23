"""Figure 3: the band(s) below 60 Hz. Profiles, AM/PM spectra relative to the mains model, bilinear witness test."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

OUT = "/Users/thijs/Projects/overtone/docs/research/uniform/"
s6 = np.load(SCR + "cache/s6.npy", allow_pickle=True).item()
s7 = np.load(SCR + "cache/s7.npy", allow_pickle=True).item()
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, ifo in zip(axes[0], ("H1", "L1")):
    for what, c, a in (("raw", "0.55", 0.8), ("res", COL[ifo], 1.0)):
        f, t, Z = normalised(load(ifo, what), 64.0)
        k = (f >= 58.8) & (f <= 61.2)
        ax.semilogy(f[k], Z[:, k].mean(0), color=c, alpha=a, lw=1.0, drawstyle="steps-mid",
                    label="raw" if what == "raw" else "residual (mains v1.2)")
        if what == "res":
            ax.semilogy(f[k], np.median(Z[:, k], 0) / np.log(2), color=c, lw=0.8, ls=":", label="residual, median-based")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_ylim(0.5, 3e4); ax.set_xlim(58.8, 61.2)
    ax.set_title(f"{ifo}: hour-mean power / smooth PSD (64 s cells)", fontsize=9, loc="left")
    ax.set_xlabel("frequency [Hz]"); ax.grid(alpha=0.25); ax.legend(fontsize=7, frameon=False)
ax = axes[1, 0]
d = s6["L1"]
ax.plot(d["nu"], d["Sa"], color=COL["L1"], lw=1.1, label="in-phase (AM) part of residual")
ax.plot(d["nu"], d["Sp"], color=COL["L1"], lw=1.1, ls="--", label="quadrature (PM) part")
dh = s6["H1"]
ax.plot(dh["nu"], dh["Sa"], color=COL["H1"], lw=0.8, alpha=0.7, label="H1 AM")
ax.plot(dh["nu"], dh["Sp"], color=COL["H1"], lw=0.8, alpha=0.7, ls="--", label="H1 PM")
ax.axhline(1, color="k", lw=0.6)
ax.set_yscale("log"); ax.set_xlim(0, 0.5); ax.set_ylim(0.3, 60)
ax.set_xlabel("modulation frequency [Hz]"); ax.set_ylabel("PSD / noise floor")
ax.set_title("60 Hz residual in the mains model's frame: AM vs PM spectra", fontsize=9, loc="left")
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.25)
ax = axes[1, 1]
nu, S0, S1 = s7[("L1", "lin")]
o = np.argsort(nu)
ax.plot(nu[o], S0[o], color="0.5", lw=1.0, label="L1 residual envelope (held-out)")
ax.plot(nu[o], S1[o], color=COL["L1"], lw=1.1, label="minus witness prediction: |a| x FIR(strain 0.04-0.45 Hz)")
ax.axhline(1, color="k", lw=0.6)
ax.set_yscale("log"); ax.set_xlim(-0.5, 0.5); ax.set_ylim(0.3, 60)
ax.set_xlabel("offset from 60 Hz (tracked frame) [Hz]"); ax.set_ylabel("PSD / noise floor")
ax.set_title("bilinear witness: 18 % of the +-0.21 Hz sideband excess predicted out of fold", fontsize=9, loc="left")
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT + "fig3_sixty.png", dpi=100)
