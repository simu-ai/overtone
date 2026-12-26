"""Catalogue notebook: figures to docs/research/batch/v1 (the batch report keeps its v1.0 figures) and a section 7,
before/after the resonance v1.1 re-run (data/runs/v0/ against data/runs/). Idempotent. Execute afterwards with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/catalogue.ipynb"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/catalogue.ipynb"
TAG = "## 7. Before/after the line-gap fix"

nb = nbf.read(NB, as_version=4)
for k, c in enumerate(nb.cells):
    if c.cell_type == "markdown" and c.source.startswith(TAG):
        nb.cells = nb.cells[:k]
        break
c1 = nb.cells[1]
c1.source = c1.source.replace('FIG = DATA_DIR.parent / "docs/research/batch"\n',
                              'FIG = DATA_DIR.parent / "docs/research/batch/v1"   # v1.0 figures: docs/research/batch\n')
if "line-gap" not in nb.cells[0].source:
    nb.cells[0].source += ("\n\n**Re-run 2026-12-25 (resonance v1.1, `docs/research/2026-12-25-line-gap.md`).** Every run here, "
                           "the five original events included, was redone with the line model that continues the lines "
                           "across the protected window (`--posterior 0 --compact`). The v1.0 files are in `data/runs/v0/`; "
                           "§7 compares the two. Text cells that quote numbers were written for v1.0 unless §7 says "
                           "otherwise.")

md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
## 7. Before/after the line-gap fix (resonance v1.0 → v1.1)

Report: `docs/research/2026-12-25-line-gap.md`. v1.0 summaries, masks and nulls are in `data/runs/v0/`. The
resonance template used to lose steady lines across the protected window plus its guard (~23–32 s); v1.1 continues
them by AR interpolation. Columns: leftover p (naive, network), the injection-calibrated `lin` p (masked), the
largest residual line ratio per detector, network SNR of the LVK template, passes / converged.
""")
code(r"""
V0 = DATA_DIR / "runs" / "v0"
S0 = {p.name.split("-lvk")[0]: json.loads(p.read_text()) for p in sorted(V0.glob("*-lvk_summary.json"))}
def null_p(path, v="lin"):
    if not path.exists():
        return np.nan
    with np.load(path) as z:
        return float(z[f"p_{v}"])
rows = []
for e in sorted(S, key=lambda e: S[e]["gps"]):
    if e not in S0:
        continue
    a, b = S0[e], S[e]
    rows.append({"event": e,
                 "p v1.0": a["leftover_p"], "p v1.1": b["leftover_p"],
                 "p lin v1.0": null_p(V0 / f"{e}-lvk_null.npz"), "p lin v1.1": null_p(DATA_DIR / "runs" / f"{e}-lvk_null.npz"),
                 "top H1 v1.0": a["top_line_H1"]["ratio"], "top H1 v1.1": b["top_line_H1"]["ratio"],
                 "top L1 v1.0": a["top_line_L1"]["ratio"], "top L1 v1.1": b["top_line_L1"]["ratio"],
                 "SNR v1.0": a["network_snr"], "SNR v1.1": b["network_snr"],
                 "passes v1.0": f'{a["passes"]}{"" if a["converged"] else "*"}',
                 "passes v1.1": f'{b["passes"]}{"" if b["converged"] else "*"}'})
B = pd.DataFrame(rows).set_index("event")
with pd.option_context("display.float_format", "{:.3g}".format, "display.max_columns", 30, "display.width", 250):
    display(B)
for c in ("p v1.0", "p v1.1", "p lin v1.0", "p lin v1.1"):
    p = B[c].dropna().values
    print(f"{c:11s}: n {len(p)}, KS vs uniform p = {kstest(p, 'uniform').pvalue:.3f}, fraction > 0.9: {np.mean(p > 0.9):.2f}")
print("converged:", int(sum(S0[e]["converged"] for e in B.index)), "->", int(sum(S[e]["converged"] for e in B.index)),
      "of", len(B))
""")
nbf.write(nb, NB)
print("ok")
