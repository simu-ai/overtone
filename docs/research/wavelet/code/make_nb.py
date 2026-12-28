"""Build Notebooks/wavelet.ipynb (then execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/wavelet.ipynb)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/wavelet.ipynb"
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Wavelet-packet coefficients directly after vs before the merger (raw path, 113 events)

Report: `docs/research/2026-12-28-wavelet.md`; pre-registration `docs/research/wavelet/prereg.json` (committed before
any on-source number). Input: the raw-path full-band whitened residual, gated by the transient mask; t = 0 at each
detector's template envelope peak. Transform: sym8 wavelet packets, levels 3–8 (node widths 256 … 8 Hz), 504
frequency-ordered nodes. Each coefficient is standardised by its node's rms over the detector-event's own pre-merger
reference stretch [p0 − 64, p0 − 4) s. Windows: [0, T), [50 ms, T) and the mirror [p0 − T, p0), T = 0.25 … 4 s.
Families (one-sided, excess only): Vn (per node variance ratio), V, K (kurtosis difference at fixed power), T3/T4/T5
(tail fractions), AD (signed binned Anderson–Darling), C (H1 × L1 coincident variance ratio), per (level, octave)
band. Null: 10 000 stacks of fake merger times (300 per event). Code: `docs/research/wavelet/code/`.
""")
code(r"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
W = Path("..") / "docs/research/wavelet"
sys.path.insert(0, str(W / "code"))
import lib
""")
md("## 1. Off-source normalisation check: are the node coefficients ~N(0, 1)?")
code(r"""
DS = json.loads((W / "describe.json").read_text())
rows = [{"level": k, **{kk: (np.round(v, 3) if not isinstance(v, list) else np.round(v, 2).tolist()) for kk, v in d.items()}}
        for k, d in DS.items() if k.startswith("L")]
display(pd.DataFrame(rows).set_index("level").T)
display(pd.DataFrame(DS["most_kurtotic_nodes"]).round(2))
display(Image(W / "normalisation.png"))
""")
md("## 2. One event, by eye: coefficient-magnitude distributions before and after (GW150914, H1)")
code(r"""
sys.path.insert(0, str(W / "code"))
import prep
prm = prep.PRM["GW150914"]
det, _ = prep.load_det("GW150914", "H1")
pk = prm["peak"]["H1"]; p0r = prm["protect"][0] - pk
i0, L = det.stretch(pk, p0r)
c = lib.wpt(det.x[i0:i0 + L])
t_rel0 = det.t0 + i0 / lib.FS - pk
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
for a, j in zip(ax, (3, 5, 8)):
    C = c[j]; tc = t_rel0 + (np.arange(C.shape[1])[None, :] * 2 ** j + lib.DELTA[j][:, None]) / lib.FS
    ref = (tc >= p0r - 64) & (tc < p0r - 4); post = (tc >= 0) & (tc < 1)
    s = np.sqrt((C ** 2 * ref).sum(1) / ref.sum(1))[:, None]
    u = np.abs(C / s)
    b = np.linspace(0, 6, 31)
    a.hist(u[ref], b, density=True, histtype="step", label=f"reference ({ref.sum()})")
    a.hist(u[post], b, density=True, histtype="step", label=f"post [0, 1 s) ({post.sum()})")
    a.set_yscale("log"); a.set_title(f"level {j}: all {2**j} nodes pooled"); a.set_xlabel("|u'|")
ax[0].legend(frameon=False, fontsize=7)
""")
md("## 3. Stacked tests: max z, p, global p (fixed null, 2026-12-28)")
code(r"""
RS = json.loads((W / "results.json").read_text())
display(pd.DataFrame(RS["tests"]).T[["max_z", "p", "window", "cell", "on", "null_mean", "null_sd", "null_max_z_median", "min_z", "n_cells"]])
print("global p (8 post tests):", round(RS["global_p_post"], 3), " (all 16):", round(RS["global_p_all"], 3))
print("V on/null, band mean per window:", {k: round(v, 3) for k, v in RS["V_on_over_null_bandmean"].items()})
RO = json.loads((W / "results_noout.json").read_text())
print("without the amplitude outliers", list(RO["outliers"]), ":", {k: round(v["p"], 3) for k, v in RO["tests"].items()},
      "global post", round(RO["global_p_post"], 3))
RD = json.loads((W / "results_drop.json").read_text())
print("without GW200220_124850 (H1 glitch next to the merger; descriptive):", {k: round(v["p"], 3) for k, v in RD["tests"].items()},
      "global post", round(RD["global_p_post"], 3))
display(Image(W / "zmaps.png"))
""")
md("## 4. Sensitivity (injections into the real residual, 20 fake-time sets + on-source; fixed null)")
code(r"""
SE = json.loads((W / "sensitivity.json").read_text())
rows = [{"injection": t, "family": f, **v} for t, d in SE["summary"].items() for f, v in d.items()]
display(pd.DataFrame(rows).pivot(index="family", columns="injection", values=["a50", "a90", "on_source"]))
display(Image(W / "sensitivity.png"))
""")
md(r"""
## 5. Fixed null (2026-12-28): fake merger times get the merger's ungated zone

The transient mask keeps the merger zone [−1, +0.5] s ungated; the first null gated glitches at the fake times
everywhere, so the fakes were cleaner than the on-source. Now each fake time t_ref is gated with the zone at
[t_ref − 1, t_ref + 0.5] (`overtone.combine.zone_window`, `prep.RefDet`); on-source is bit-identical. Sections 3 and 4
above already show the fixed-null results. Below: the zone statistics, where GW200220_124850 now sits, and the two
secondary (not pre-registered) outlier-robust variants: trimmed (each detector-event cell's largest u' dropped) and
rank-based (per-event rank normal scores, `rank.py`).
""")
code(r"""
FZ = json.loads((W / "fakezone.json").read_text())
print(json.dumps(FZ["zones"], indent=1))
print(json.dumps(FZ["K_cell"], indent=1))
""")
code(r"""
tab = {}
for tag, fn in (("fixed", "results.json"), ("fixed, trimmed", "results_trim.json"), ("fixed, rank", "results_rank.json")):
    R = json.loads((W / fn).read_text())
    tab[tag] = {**{k: round(v["p"], 3) for k, v in R["tests"].items() if k.endswith("_post")},
                "global post": round(R["global_p_post"], 3), "global all": round(R["global_p_all"], 3)}
tab["first null (before)"] = {"Vn_post": 0.153, "V_post": 0.758, "K_post": 0.0099, "T3_post": 0.732, "T4_post": 0.225,
                              "T5_post": 0.172, "AD_post": 0.896, "C_post": 0.807, "global post": 0.063, "global all": 0.12}
display(pd.DataFrame(tab))
display(Image(W / "zmaps_rank.png"))
SR = json.loads((W / "sensitivity_rank.json").read_text())
rows = [{"injection": t, "family": f, **v} for t, d in SR["summary"].items() for f, v in d.items()]
display(pd.DataFrame(rows).pivot(index="family", columns="injection", values=["a50", "a90", "on_source"]))
""")
nbf.write(nb, NB)
print("wrote", NB)
