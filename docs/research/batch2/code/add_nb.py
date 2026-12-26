"""Catalogue notebook section 8: the raw-data path over every event (batch2, O1-O4a). Idempotent. Execute with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/catalogue.ipynb"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/catalogue.ipynb"
TAG = "## 8. Raw-data path"

nb = nbf.read(NB, as_version=4)
for k, c in enumerate(nb.cells):
    if c.cell_type == "markdown" and c.source.startswith(TAG):
        nb.cells = nb.cells[:k]
        break
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
## 8. Raw-data path: every eligible event, O1–O4a (batch2)

Report: `docs/research/2026-12-27-batch2.md`. `overtone.rawpath`: the LVK max-L template (external_signal v1.2,
GWTC-4.0 for O4a) subtracted from the **raw** strain (no noise model), whitened whole by its own median-Welch PSD,
transient mask. Outputs `data/raw/<EVENT>-raw{.npz,_mask.json,_summary.json}`. Sections 1–7 are the pipeline runs
of the first 39 events; this table holds all events of both batches. `sample SNR`: the max-L sample's own network
matched-filter SNR in the PE file. `SNR/pipe`: raw-path template SNR over the pipeline run's (39 events).
Selection and skips: `docs/research/batch2/selection.json` (batch 2) and `docs/research/batch/selection.json`.
""")
code(r"""
from IPython.display import Image, display
RAWD = DATA_DIR / "raw"
P = json.loads((DATA_DIR.parent / "docs/research/subsets/params.json").read_text())
rows = []
for p in sorted(RAWD.glob("*-raw_summary.json"), key=lambda p: json.loads(p.read_text())["gps"]):
    s = json.loads(p.read_text())
    e = s["event"]
    pipe = DATA_DIR / "runs" / f"{e}-lvk_summary.json"
    sp = json.loads(pipe.read_text())["network_snr"] if pipe.exists() else np.nan
    q = P.get(e, {})
    rows.append({"event": e, "run": q.get("run"), "M_src": q.get("total_mass_source"), "q": q.get("mass_ratio"),
                 "chi_eff": q.get("chi_eff"), "a_f": q.get("final_spin"), "f220": q.get("f220"),
                 "SNR pub": s["published"]["snr"], "SNR raw": s["network_snr"],
                 "sample SNR": s["sample_network_mf_snr"], "A": s["amplitude"], "SNR/pipe": s["network_snr"] / sp,
                 "label": s["provenance"]["label"].split(":")[-1], "span s": s["duration"], "cropped": s["cropped"],
                 "gates H1": s["n_gates_H1"], "gates L1": s["n_gates_L1"]})
T8 = pd.DataFrame(rows).set_index("event")
print(len(T8), "events;", T8.run.value_counts().to_dict())
pd.set_option("display.max_rows", 200)
T8.round(3)
""")
code(r"""
x = T8["SNR raw"] / T8["SNR pub"]
y = T8["SNR raw"] / T8["sample SNR"]
for g, d in T8.assign(x=x, y=y).groupby("run"):
    print(f"{g}: n={len(d)}  SNR raw/pub median {d.x.median():.3f}  raw/sample {d.y.median():.3f}  "
          f"A median {d.A.median():.3f} (range {d.A.min():.2f}-{d.A.max():.2f})")
print("outliers (A outside 0.8-1.25 or raw/sample outside 0.85-1.15):")
print(T8[(T8.A < 0.8) | (T8.A > 1.25) | (y < 0.85) | (y > 1.15)][["run", "SNR pub", "SNR raw", "sample SNR", "A"]].round(3))
display(Image(DATA_DIR.parent / "docs/research/batch2/reproduction.png"))
display(Image(DATA_DIR.parent / "docs/research/batch2/validation.png"))
""")
nbf.write(nb, NB)
