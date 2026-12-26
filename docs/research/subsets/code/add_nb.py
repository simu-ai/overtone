"""Notebooks/prepost.ipynb section 5: pre-registered subsets and trends on the raw path (all events, T = 1-60 s), with
the pipeline cross-check on the 39 earlier events. Idempotent. Execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/prepost.ipynb"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/prepost.ipynb"
TAG = "## 5. Subsets and trends"

nb = nbf.read(NB, as_version=4)
for k, c in enumerate(nb.cells):
    if c.cell_type == "markdown" and c.source.startswith(TAG):
        nb.cells = nb.cells[:k]
        break
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
## 5. Subsets and trends of comparable events (raw path, all events, T = 1–60 s)

Report: `docs/research/2026-12-27-subsets.md`; pre-registration `docs/research/subsets/prereg.json` (committed
before any subset statistic). Input: the raw-data path (`overtone.rawpath`: raw strain minus the LVK max-L
template, whitened, transient-masked), binned by `subsets/code/prep_raw.py`; statistics `subsets/code/subsets.py`
(the prepost DetEvent windows at T = 1, 2, 4, 8, 16, 32, 60 s; 10 000 fake-merger null stacks on a 1 s grid over the
hour). Tests: (i) 26 subsets (all; terciles of M_src, M_c,src, q, χ_eff, a_f, f220, SNR; runs O1+O2, O3a, O3b, O4a) ×
families L, K, LxL, max |z| over 63 cells each; (ii) trends, max |Spearman ρ| over cells of the per-event L or K
against the 7 parameters. Global p = calibrated min-p over all tests. Cross-check: the same on the pipeline
residuals of the 39 earlier events (tercile boundaries of the full set).
""")
code(r"""
S = Path("..") / "docs/research/subsets"
out = {}
for w in ("raw", "pipeline"):
    Rw = json.loads((S / f"results_{w}.json").read_text())
    out[w] = Rw
    g = Rw["global"]
    print(f"{w}: {len(Rw['events'])} events, {g['n_tests']} tests, min p {g['min_p']:.3f}, GLOBAL p = {g['p_global']:.3f}"
          f"  (null min-p quantiles 1/5/50 %: {np.round(g['min_p_null_q'], 4).tolist()})")
print("tercile boundaries:", {k: np.round(v, 2).tolist() for k, v in out["raw"]["bounds"].items()})
""")
code(r"""
rows = []
for w, Rw in out.items():
    for k, v in Rw["tests"].items():
        kind, name, fam = k.split("|")
        rows.append({"path": w, "kind": kind, "subset/param": name, "family": fam, "n_events": v.get("n_events"),
                     "stat": v["stat"], "p": v["p"], "T": v["cell"][0], "band": v["cell"][1],
                     "z or rho": v.get("z_cell", v.get("rho_cell"))})
T5 = pd.DataFrame(rows)
display(T5[T5.path == "raw"].sort_values("p").head(10).round(3))
display(T5[T5.path == "pipeline"].sort_values("p").head(6).round(3))
display(Image(S / "pvalues_raw.png"))
display(Image(S / "best_raw.png"))
""")
md("### 5b. Raw path vs pipeline on the 39 earlier events, and the post-hoc quietness check")
code(r"""
V = json.loads((S / "validate.json").read_text())
print("corr of per-detector-event L (rows T, cols bands)")
print(pd.DataFrame(V["corr_on_L"], index=V["scales"], columns=V["bands"]).round(2))
print("null sd of the 78-detector stack, raw / pipeline")
print(pd.DataFrame(V["sd_stack_ratio"], index=V["scales"], columns=V["bands"]).round(2))
Q = json.loads((S / "quiet_raw.json").read_text())
print("on-source percentile among fakes, mean over detector-events (0.5 expected; se", Q["rows"]["absL"]["se_uniform"][0], ")")
print(pd.DataFrame({k: np.array(v["mean_percentile"])[:, 0] for k, v in Q["rows"].items()}, index=Q["scales"]).round(3))
""")
md("### 5c. Sensitivity of a typical subset (x in % of the local band power over [p1, p1 + T_inj))")
code(r"""
s = pd.DataFrame(out["raw"]["sensitivity"]["rows"])
for k in ("x50_local", "x90_local", "x50_global", "x90_global"):
    s[k] = 100 * s[k]
bands = out["raw"]["bands"]
s["kind"] = [k if k == "broadband" else bands[int(k[4:])] for k in s.kind]
for sub in ("total_mass_source:mid", "all"):
    print(sub, "x50 at local p < 0.01")
    display(s[s.subset == sub].pivot(index="T_inj", columns="kind", values="x50_local").round(2))
display(Image(S / "sensitivity_raw.png"))
""")
nbf.write(nb, NB)
