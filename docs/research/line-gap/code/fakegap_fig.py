"""Figure + table of the held-out fake-gap test (fakegap.py outputs diag_<tag>.pkl, scratch) -> docs/research/line-gap/fakegap.{png,json}.

uv run python docs/research/line-gap/code/fakegap_fig.py"""
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCR = Path("/private/tmp/claude-501/s/888114121113/scratchpad/line-gap")
OUT = Path(__file__).resolve().parents[1]
RUNS = [("190517H1", "GW190517 H1"), ("151226H1", "GW151226 H1"), ("190720L1", "GW190720 L1"),
        ("150914H1", "GW150914 H1"), ("150914L1", "GW150914 L1"), ("151226L1", "GW151226 L1"),
        ("190517L1", "GW190517 L1")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

table = {}
avail = [(t, lab) for t, lab in RUNS if (SCR / f"diag_{t}.pkl").exists()]
fig, axes = plt.subplots(1, len(avail), figsize=(1.95 * len(avail), 2.5), sharey=True)
for ax, (tag, lab) in zip(np.atleast_1d(axes), avail):
    r = pickle.load(open(SCR / f"diag_{tag}.pkl", "rb"))
    a, b = r["protect"]
    row = {"offset_s": r["offset"], "gap_s": b - a}
    for key, d in r.items():
        if not isinstance(d, dict) or "fake_fakeloc" not in d:
            continue
        m = lambda p: float(np.nanmean(p[40:80]))
        row[key] = {"n_bands": len(d["bands"]), "fake_gap": m(d["fake_fakeloc"]), "no_gap": m(d["orig_fakeloc"]),
                    "real_gap_v10": m(d["orig_real"])}
    table[lab] = row
    x = r["resonance_v10"]["x"]
    ax.semilogy(x, r["resonance_v10"]["orig_fakeloc"], color="0.6", lw=0.8, label="no gap there (truth level)")
    ax.semilogy(x, r["resonance_v10"]["fake_fakeloc"], color="#d0702a", lw=1, label="v1.0, fake gap")
    ax.semilogy(x, r["resonance_v11"]["fake_fakeloc"], color="#2a6fb0", lw=1.2, label="v1.1, fake gap")
    ax.axvspan(-(b - a) / 2, (b - a) / 2, color="0.9", zorder=0)
    ax.set_title(lab, fontsize=8)
    ax.set_xlabel("t − fake-gap centre [s]")
    ax.set_xlim(-40, 40)
np.atleast_1d(axes)[0].set_ylabel("resonance-band residual power\n/ off-gap level (band mean)")
np.atleast_1d(axes)[0].legend(fontsize=6, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fakegap.png", dpi=100)
(OUT / "fakegap.json").write_text(json.dumps(table, indent=1))
for lab, row in table.items():
    print(lab, {k: (round(v["fake_gap"], 3), round(v["no_gap"], 3)) for k, v in row.items() if isinstance(v, dict)})
