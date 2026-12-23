"""Figure 2: held-out prediction per band (10 s gaps every 64 s, central 8 s scored): line excess before vs the
fraction left by each model kind; and the per-kind totals by class."""
import pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r2common import *

ev = pickle.load(open(SCR + "cache/eval.pkl", "rb"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
for ifo in ("H1", "L1"):
    d = ev[ifo]["table"]
    d = d[d.before > 0.05]
    best = np.array([r[f"after_{r.best}"] for _, r in d.iterrows()])
    frac = np.clip(best / d.before.values, 1e-5, None)
    for v, mk in ((False, "o"), (True, "s")):
        k = d.violin.values == v
        a1.scatter(d.before.values[k], frac[k], s=18, marker=mk, facecolor="none" if v else COL[ifo],
                   edgecolor=COL[ifo], label=f"{ifo} {'violin / BS violin' if v else 'other lines'}")
a1.axhline(1, color="0.6", lw=0.8)
a1.set_xscale("log"); a1.set_yscale("log")
a1.set_xlabel("held-out line excess before [Hz-eq]")
a1.set_ylabel("fraction left (best kind; < 1e-5 clipped)")
a1.set_title("held-out removal per band", fontsize=9)
a1.legend(fontsize=7, frameon=False)
kinds = ("L", "C", "Cg", "Fg", "F")
w = 0.18
for j, (ifo, cls) in enumerate([(i, c) for i in ("H1", "L1") for c in (False, True)]):
    d = ev[ifo]["table"]
    d = d[d.violin == cls]
    tot = [max(d[f"after_{k}"].clip(lower=0).sum(), 1e-3) for k in kinds]
    a2.bar(np.arange(len(kinds)) + (j - 1.5) * w, tot, w, color=COL[ifo], alpha=1.0 if not cls else 0.45,
           label=f"{ifo} {'violin' if cls else 'other'} (before {d.before.sum():.3g})")
a2.set_xticks(range(len(kinds))); a2.set_xticklabels(["L\nLorentzian", "C\ncarrier+ped.", "Cg\nC x (1+cg)",
                                                       "Fg\nfixed x (1+cg)", "F\nfixed"], fontsize=8)
a2.set_yscale("log"); a2.set_ylabel("held-out excess left, summed [Hz-eq]")
a2.set_title("all bands, by model kind", fontsize=9)
a2.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT + "fig2_heldout.png", dpi=90)
