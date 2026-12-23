"""Figure 4: line residues. (a) envelope spectra of the biggest unmodelled stochastic lines; (b) held-out removal by
a random-walk amplitude vs a Lorentzian (complex AR(1)) Kalman; (c) where the mains residues live in time."""
import sys, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

OUT = "/Users/thijs/Projects/overtone/docs/research/uniform/"
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
for (ifo, f0, ls) in (("H1", 40.94, "-"), ("H1", 28.22, "--"), ("L1", 27.89, "-"), ("L1", 60, "--")):
    z = np.load(SCR + f"cache/bb_{ifo}_{f0}.npz")
    o = np.argsort(z["nu"])
    ax.semilogy(z["nu"][o], z["S"][o], color=COL[ifo], ls=ls, lw=1.0,
                label=f"{ifo} {f0} Hz" + (" (mains-frame residual)" if f0 == 60 else ""))
ax.axhline(1, color="k", lw=0.6)
ax.set_xlim(-0.5, 0.5); ax.set_xlabel("offset [Hz]"); ax.set_ylabel("residual envelope PSD / floor")
ax.set_title("(a) residual line shapes (1/256 Hz res.)", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False)
ax.grid(alpha=0.25)

ax = axes[1]
s4 = pd.read_csv(SCR + "cache/s4_lines.csv")
txt = open(SCR + "cache/s10.txt").read()
ar = {}
for m in re.finditer(r"(H1|L1) ([\d.]+): Lorentzian FWHM ([\d.]+) mHz.*?excess ([-\d.]+) -> ([-\d.]+)", txt):
    ar[(m.group(1), float(m.group(2)))] = (float(m.group(4)), float(m.group(5)), float(m.group(3)))
cases = [("H1", 40.94), ("H1", 28.22), ("L1", 27.89), ("H1", 59.508), ("H1", 179.23), ("L1", 59.79), ("L1", 60.215)]
labels, rw, lz = [], [], []
for ifo, f0 in cases:
    r = s4[(s4.ifo == ifo) & np.isclose(s4.f0, f0)].iloc[0]
    rw.append(100 * (1 - r.gap_after / r.gap_before))
    b, a, w = ar[(ifo, f0)]
    lz.append(100 * (1 - a / b))
    labels.append(f"{ifo}\n{f0}\n({b:.2f})")
x = np.arange(len(cases))
cols = [COL[c[0]] for c in cases]
ax.bar(x - 0.2, rw, 0.4, color="white", edgecolor=cols, hatch="///", label="random-walk amplitude (q by ML)")
ax.bar(x + 0.2, lz, 0.4, color=cols, label="Lorentzian / complex AR(1) (rho, omega, q, R by ML)")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, labels, fontsize=7); ax.set_ylabel("held-out excess removed [%]  (excess in Hz-eq)")
ax.set_title("(b) honest gain in 8 s gaps (every 64 s)", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False)
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
for (ifo, f0, ls) in (("H1", 60, "-"), ("L1", 60, "-"), ("L1", 180, "--")):
    z = np.load(SCR + f"cache/bb_{ifo}_{f0}.npz")
    blk = z["blk"]; tb = (np.arange(len(blk)) + 0.5) * 16
    ax.plot(tb / 60, blk, color=COL[ifo], ls=ls, lw=0.8, label=f"{ifo} {f0} Hz")
ax.axvspan(0, 64 / 60, color="0.85"); ax.axvspan((3840 - 64) / 60, 64, color="0.85")
ax.set_xlabel("time [min]"); ax.set_ylabel("residual excess at line, 16 s blocks [Hz-eq]")
ax.set_title("(c) mains residues: segment edges (grey) and episodes", fontsize=9, loc="left")
ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.25); ax.set_xlim(0, 64); ax.set_ylim(-1, 12)
ax.text(1.5, 10.5, "edge blocks reach 18-110", fontsize=7)
fig.tight_layout()
fig.savefig(OUT + "fig4_lines.png", dpi=100)
