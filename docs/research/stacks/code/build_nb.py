"""Build Notebooks/stacks.ipynb (reads docs/research/stacks/results_*.json/npz and params.json; ~5 s). Execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/stacks.ipynb"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[4]
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Stacked residuals across the 39 catalogue events

Report: `docs/research/2026-12-25-stacks.md`. Pipeline (research code in `docs/research/stacks/code/`):
`params.py` (PE medians) → `prep.py` (time-frequency cells of the masked full-band whitened residual at the merger and
at 1500 off-source fake merger times per event; ~15 min, 4 workers; scratch) → `stack.py [noviolin|full]` (stacks,
5000 null stacks, groups, injections) → `figs.py`. This notebook only reads the stored results.

Cell = mean over a time bin of |analytic band-passed whitened residual|², normalised by its off-source mean (pure
noise → 1). Stack 1: Hz × s from the merger (template envelope peak per detector). Stack 2: f/f_220 × t/M_total.
`noviolin` (main): cells overlapping 495–520 Hz dropped (line model artefact, see §1); `full`: every cell.
""")
code(r"""
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display
from pathlib import Path
D = Path("..") / "docs/research/stacks"
P = json.loads((D / "params.json").read_text())
R = {v: json.loads((D / f"results_{v}.json").read_text()) for v in ("noviolin", "full")}
pd.DataFrame(P).T[["run", "total_mass", "final_mass", "final_spin", "chi_eff", "f220", "tau220"]].astype(
    {"total_mass": float, "final_mass": float, "final_spin": float, "chi_eff": float, "f220": float, "tau220": float}).round(3)
""")
md("## 1. GW190517 H1: the 504.8 Hz violin line (step 0)\nRaw strain's line envelope is steady; the line model departs from it over −16…+12 s, so the residual rises ~20×. Model artefact: H1 of this event is left out.")
code(r"""
print(json.dumps(json.loads((D / "violin190517.json").read_text()), indent=1))
display(Image(D / "violin190517.png"))
""")
md("## 2. The stacks and their global p")
code(r"""
rows = []
for v in ("noviolin", "full"):
    for k, s in R[v]["stacks"].items():
        rows.append({"variant": v, "stack": k, "max z": s["zmax"], "global p": s["p_global"],
                     "min z": s.get("zmin"), "p deficit": s.get("p_global_deficit")})
pd.DataFrame(rows).round(3)
""")
code(r"""display(Image(D / "stacks.png")); display(Image(D / "nulls.png"))""")
md("## 3. Fit deficit and sanity injections")
code(r"""
print(pd.DataFrame({g: R["noviolin"][f"tplweighted{g}"] for g in "12"}).round(3))
rows = [{"injection": k, **r} for k, v in R["noviolin"]["injections"].items() for r in v]
display(pd.DataFrame(rows).pivot(index="rho", columns="injection", values="p_global").round(4))
display(Image(D / "sensitivity.png"))
""")
nbf.write(nb, ROOT / "Notebooks/stacks.ipynb")
