"""Build Notebooks/prepost.ipynb (reads docs/research/prepost/results.{json,npz}; a few s). Execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/prepost.ipynb"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[4]
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Post- vs pre-merger residual statistics (39 events)

Report: `docs/research/2026-12-26-prepost.md`. Code in `docs/research/prepost/code/`: `prep.py` (binned moments of
the masked full-band whitened residual, full band + 8 log bands 20–2000 Hz, 1/8 s bins; ~3 min, 6 workers;
scratch) → `stat.py` (pre/post windows at the merger and at off-source fake mergers, stacks, 20 000 null stacks,
groups, sensitivity; ~10 s) → `figs.py`. `injcheck.py` checks the binned injection against a time-domain one.

Windows: pre = [p0 − T, p0), post = [p1, p1 + T) with (p0, p1) the run's protected window. Families: power log
ratio `L`, coincident H1×L1 product `LxL`, excess kurtosis difference `K`, transient-mask flag rate difference `G`,
and (symmetric check) the level of pre+post relative to the whole span `S`.
""")
code(r"""
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display
from pathlib import Path
D = Path("..") / "docs/research/prepost"
R = json.loads((D / "results.json").read_text())
A = np.load(D / "results.npz")
print("scales", R["scales"], "\nbands", R["bands"])
print("detector-events usable per scale (null / on-source):", R["n_det_per_scale"], R["n_det_onsource_per_scale"])
print("median fakes per event per scale (0.5 s grid):", R["n_fakes_median_per_scale"])
""")
md("## 1. Global p per statistic and group (max |z| over the family's cells; `p_excess`: one-sided max z)")
code(r"""
rows = []
for g, v in R["groups"].items():
    for k, x in v.items():
        if k == "n_det":
            continue
        c = x["cell"]
        rows.append({"group": g, "n_det": v["n_det"], "family": k, "max|z|": x["zmax_abs"], "p_global": x["p_global"],
                     "p_excess": x["p_global_excess"], "T (s)": R["scales"][c[0]],
                     "band": R["bands"][c[1]] if len(c) > 1 else ""})
pd.DataFrame(rows).round(3)
""")
code(r"""display(Image(D / "zmaps.png"))""")
md("## 2. Stacked post/pre power ratio (%) at the merger, and its null")
code(r"""
print(pd.DataFrame(100 * A["all_L_on"], index=R["scales"], columns=R["bands"]).round(2))
print("null sd (%)")
print(pd.DataFrame(100 * A["all_L_sd"], index=R["scales"], columns=R["bands"]).round(2))
display(Image(D / "ratio_vs_scale.png"))
""")
md("## 3. Per detector-event: percentile of the on-source full-band ratio among its own fakes (KS vs uniform)")
code(r"""pd.DataFrame(R["det_percentile_ks"]).T.round(3)""")
md("## 4. Sensitivity (x in % of local band power, injected over [p1, p1 + T_inj) in every detector-event)")
code(r"""
s = pd.DataFrame(R["sensitivity"]["rows"])
for k in ("x_global_p01", "x_cell_z3", "x50", "x90"):
    s[k] = 100 * s[k]
print("global threshold max|z| (p = 0.01):", round(R["sensitivity"]["z_global_thr_p01"], 2))
display(s.pivot(index="T_inj", columns="kind", values="x50").round(2))
display(s.pivot(index="T_inj", columns="kind", values="x90").round(2))
display(Image(D / "sensitivity.png"))
""")
nbf.write(nb, ROOT / "Notebooks" / "prepost.ipynb")
