"""Figure: Q-scans (normalised tile energy) of the whitened full-band series at the merger, from qscan.py's npz."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/lvk-signal"
ev = sys.argv[1]
d = np.load(f"{OUT}/{ev}_qscan.npz")
r = json.load(open(f"{OUT}/{ev}_qscan.json"))
t = d["t"]
f = d["f"]
titles = {"clean": "known noise removed", "ours": "residual, our template", "lvk": "residual, LVK max-L"}
fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, sharey=True, constrained_layout=True)
for a, ifo in enumerate(("H1", "L1")):
    for b, key in enumerate(("clean", "ours", "lvk")):
        x = ax[a, b]
        m = x.pcolormesh(t, f, d[f"{ifo}_{key}"].T, vmin=0, vmax=25, cmap="viridis", shading="auto")
        x.set_yscale("log")
        x.axvspan(-0.5, 0.2, color="w", alpha=0.0, ec="w", ls="--")
        x.axvline(-0.5, color="w", lw=0.6, ls="--"), x.axvline(0.2, color="w", lw=0.6, ls="--")
        s = r[ifo][key]
        x.set_title(f"{ifo} {titles[key]}\nmax {s['E_max']:.1f} (p {s['p']:.2f}); <300 Hz {s['E_low']:.1f} "
                    f"(p {s['p_low']:.2f})", fontsize=9)
        if b == 0:
            x.set_ylabel("frequency [Hz]")
        if a == 1:
            x.set_xlabel("time from merger [s]")
fig.colorbar(m, ax=ax, label="normalised tile energy", shrink=0.8)
fig.suptitle(f"{ev}: Q-transform (Q 4-64) of the whitened full-band series; window [-0.5, 0.2] s dashed", fontsize=10)
fig.savefig(sys.argv[2], dpi=110)
