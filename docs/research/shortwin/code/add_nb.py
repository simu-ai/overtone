"""Notebooks/prepost.ipynb section 6: close to the merger (sub-second, mass-scaled; shortwin). Idempotent. Execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/prepost.ipynb"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/prepost.ipynb"
TAG = "## 6. Close to the merger"

nb = nbf.read(NB, as_version=4)
for k, c in enumerate(nb.cells):
    if c.cell_type == "markdown" and c.source.startswith(TAG):
        nb.cells = nb.cells[:k]
        break
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
## 6. Close to the merger: sub-second post-merger windows, mass-scaled (raw path, 112 events)

Report: `docs/research/2026-12-27-shortwin.md`; pre-registration `docs/research/shortwin/prereg.json` (committed
before any on-source number). Input: the raw-path whitened residual (full band, gated by the transient mask), t = 0
at each detector's template envelope peak. Tests (one-sided, excess only), each against 10 000 null stacks of fake
merger times (600 per event, same mask and processing):
T1 post-merger excess-power maps (t/M × f/f220, and ms × Hz, up to 2 s), T2 the matched filter with each event's own
ringdown (f220, τ220) at delays up to 2 s (in M and in s) and a 5-echo periodic comb, T3 the pre-merger mirror of T1.
Global p = calibrated min-p over the 8 tests. Code `docs/research/shortwin/code/` (prep, stack, inject, sensitivity).
""")
code(r"""
W = Path("..") / "docs/research/shortwin"
RS = json.loads((W / "results.json").read_text())
DS = json.loads((W / "describe.json").read_text())
rows = [{"test": t, "max z": v["max_z"], "p": v["p"], "null max-z 99 %": v["null_max_z_q99"], "best cell": DS["cells"][t]["max"],
         "on/null there": DS["cells"][t]["max_ratio"], "min z": v["min_z"], "min cell": DS["cells"][t]["min"]}
        for t, v in RS["tests"].items()]
display(pd.DataFrame(rows).round(3))
print("GLOBAL p, 8 tests:", round(RS["global_8"]["p"], 3), " post-merger 6:", round(RS["global_post6"]["p"], 3))
RO = json.loads((W / "results_noout.json").read_text())
print("without the 6 amplitude outliers:", {t: round(v["p"], 3) for t, v in RO["tests"].items()}, "global", round(RO["global_8"]["p"], 3))
display(Image(W / "maps.png"))
display(Image(W / "echo.png"))
""")
md("### 6b. The near-merger deficit (template fit to noise) and the sensitivity")
code(r"""
print("echo filter, stacked on / null mean vs delay:", {k: round(v["ratio"], 3) for k, v in DS["echo_S_depletion"].items()})
print("same in M:", {k: round(v, 3) for k, v in DS["echo_M_depletion"].items()})
SE = json.loads((W / "sensitivity.json").read_text())
print("median rho_rd / network SNR:", round(SE["rho_rd_over_network_snr_median"], 2), " median rho_rd per detector:", round(SE["rho_rd_det_median"], 2))
rows = []
for ty, d in SE["by_type"].items():
    for t, v in d.items():
        rows.append({"injection": ty, "test": t, "eps50": v["eps50"], "eps90": v["eps90"], "on-source eps": v["on_source_eps"]})
display(pd.DataFrame(rows).pivot(index="test", columns="injection", values=["eps50", "eps90", "on-source eps"]))
display(Image(W / "sensitivity.png"))
""")
nbf.write(nb, NB)
