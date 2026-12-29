"""Build Notebooks/deficit.ipynb (then execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/deficit.ipynb)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/deficit.ipynb"
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Wavelet study: the on-source deficits (post-hoc, 2026-12-29)

Report: `docs/research/2026-12-29-deficit.md`; code `docs/research/deficit/code/`. Follow-up on `Notebooks/wavelet.ipynb`:
the z maps' strong colours are deficits (on-source narrower / quieter than the fake-time null). **Everything here is
post-hoc**: the pre-registered wavelet tests were one-sided (excess).

1. Two-sided calibration of the deficit side: the on-source min z and the count of z < -3 cells against the same
   10 000 null stacks (pre-registered mean/sd statistic and the rank-based variant), and a selection-matched null.
2. Explanation A (the LVK max-L template absorbs noise) vs B (real events sit in cleaner data than random times).
""")
code(r"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display
D = Path("..") / "docs/research/deficit"
C = json.loads((D / "calib.json").read_text())
E = json.loads((D / "explain.json").read_text())
print("reproduction vs the committed results.npz:", {f: round(v["z_max_abs_diff"], 6) for f, v in C["repro"].items()})
""")
md("## 1. Calibrated deficit side")
code(r"""
for tag in ("prereg", "rank", "prereg_matched", "rank_matched"):
    t = pd.DataFrame(C[tag]["tests"]).T[["min_z", "p_min", "where_min", "n_lt3", "p_n_lt3", "max_z", "p_max", "n_gt3", "p_n_gt3"]]
    print(tag); display(t)
    display(pd.DataFrame(C[tag]["global"]).T)
print(C["matched_null"])
display(Image(D / "calib.png"))
""")
md("## 2. Explanations")
code(r"""
display(pd.DataFrame(E["A_stacked_V_vs_expected"]).T.round(4))
display(pd.DataFrame(E["A_score_vs_template"]).T.round(3))
for k in [k for k in E if k.endswith("per_de")]:
    print(k, json.dumps(E[k], indent=1))
display(pd.DataFrame(E["B_broadband_scores"]).T.round(3))
display(pd.DataFrame(E["B_by_snr"]).T.round(3))
if "B_distance" in E:
    display(pd.DataFrame(E["B_distance"]).T)
display(Image(D / "explain.png"))
""")
nbf.write(nb, NB)
print("wrote", NB)
