"""Append the combine-prep section (transient mask, injection-calibrated leftover p) to Notebooks/catalogue.ipynb.
Idempotent: drops an existing section 6 first. Execute afterwards with
uv run jupyter nbconvert --to notebook --execute --inplace Notebooks/catalogue.ipynb"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[4] / "Notebooks/catalogue.ipynb"
TAG = "## 6. Combine prep"

nb = nbf.read(NB, as_version=4)
for k, c in enumerate(nb.cells):
    if c.cell_type == "markdown" and c.source.startswith(TAG):
        nb.cells = nb.cells[:k]
        break

md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
## 6. Combine prep: transient mask and the injection-calibrated leftover p

Report: `docs/research/2026-12-25-combine-prep.md`. Reads `data/runs/<EVENT>-lvk_mask.json`
(`overtone.combine.transient_mask` on the full-band whitened residual; `docs/research/combine/code/masks.py`) and
`<EVENT>-lvk_null.npz` (`overtone.combine.injection_null`, 96–100 off-source injections of the event's own template per
event, the mask applied on- and off-source; `nulls.py`).

Mask columns: % of the span zeroed, number of gates, loudest flag (peak |x|/σ and its time from the merger), % of the
protected window zeroed. Null columns: p of the on-source leftover ρ² against the off-source windows (naive, without
and with the mask) and against the injection nulls: `amp` = the pipeline's own signal stage (common amplitude refit),
`lin` / `lin_01` = the LVK max-L fit emulated linearly (the template moves by the injection noise's projection on the
posterior cloud's principal directions with variance > 0.5 / > 0.1, time direction excluded).
""")
code(r"""
from overtone.pipeline import combine_leftover
from scipy.stats import chi2

MK, NL = {}, {}
for e in S:
    pm, pn = DATA_DIR / "runs" / f"{e}-lvk_mask.json", DATA_DIR / "runs" / f"{e}-lvk_null.npz"
    if pm.exists():
        MK[e] = json.loads(pm.read_text())
    if pn.exists():
        with np.load(pn) as z:
            NL[e] = {k: z[k] for k in z.files}
rows = []
for e in sorted(MK, key=lambda e: S[e]["gps"]):
    m, r = MK[e], {"event": e, "run": run_of(S[e]["gps"])}
    for i in ("H1", "L1"):
        fl = m[i]["flags"]
        top = max(fl, key=lambda f: f["peak_z"]) if fl else None
        r[f"zeroed {i} [%]"] = 100 * m[i]["fraction_zeroed"]
        r[f"gates {i}"] = m[i]["n_gates"]
        r[f"loudest {i}"] = f"{top['peak_z']:.0f} @ {top['start']:.0f} s" if top else ""
        r[f"prot {i} [%]"] = 100 * m[i]["fraction_zeroed_protected"]
    r["p naive"] = S[e]["leftover_p"]
    if e in NL:
        z = NL[e]
        r["p naive masked"] = float(z["p_naive"])
        for v in ("amp", "lin", "lin_01"):
            r[f"p {v}"] = float(z[f"p_{v}"])
        r["ρ² on / naive median"] = float(z["rho2_on"]) / np.median(z["null_naive"])
        r["lin_01 median / naive"] = np.median(z["rho2_lin_01"][z["keep"]]) / np.median(z["null_naive"])
    rows.append(r)
C = pd.DataFrame(rows).set_index("event")
with pd.option_context("display.float_format", "{:.3g}".format, "display.max_columns", 30):
    display(C)
""")
code(r"""
fisher = lambda p: chi2.sf(-2 * np.sum(np.log(p)), 2 * len(p))
for col in ("p naive", "p naive masked", "p amp", "p lin", "p lin_01"):
    p = C[col].dropna().values
    print(f"{col:15s} n={len(p)}  KS p = {kstest(p, 'uniform').pvalue:.2g}  min {p.min():.3f}  median {np.median(p):.2f}  "
          f"Fisher (small p) {fisher(p):.2f}")
for v in ("amp", "lin", "lin_01"):
    c = combine_leftover({e: {"rho2_mean": float(z["rho2_on"]), "null_rho2": z[f"rho2_{v}"][z["keep"]]} for e, z in NL.items()})
    print(f"combine_leftover vs the {v} injection null: stacked z {c['stacked_z_mean']:.2f}, stacked p "
          f"{c['stacked_p']:.3f}, Fisher p {c['fisher_p']:.3f} ({c['n_events']} events)")
print(f"mask: median {np.median(C[['zeroed H1 [%]', 'zeroed L1 [%]']].values):.2f} % zeroed, max "
      f"{C[['zeroed H1 [%]', 'zeroed L1 [%]']].values.max():.1f} %")
""")
code(r"""
fig, ax = plt.subplots(figsize=(5.5, 4))
for col, c, ls in (("p naive", "0.6", "--"), ("p naive masked", "k", "-"), ("p amp", "#8c510a", "-"),
                   ("p lin", "#01665e", "-"), ("p lin_01", "#5ab4ac", "-")):
    p = np.sort(C[col].dropna().values)
    ax.step(np.r_[0, p, 1], np.r_[0, np.arange(1, len(p) + 1) / len(p), 1], where="post", color=c, ls=ls,
            label=f"{col} (KS p = {kstest(p, 'uniform').pvalue:.1g})")
band = 1.36 / np.sqrt(len(C))
ax.plot([0, 1], [0, 1], color="0.5", lw=1)
ax.fill_between([0, 1], [-band, 1 - band], [band, 1 + band], color="0.9")
ax.set(xlabel="leftover p", ylabel="fraction of events", xlim=(0, 1), ylim=(0, 1))
ax.legend(fontsize=7)
plt.show()
""")
md(r"""
**Reading.**
- **Mask.** All nine loud transients of section 4b are found and gated. GW191204_171526 H1 loses 30 % of its
  protected window. The merger zone (−1 … +0.5 s) is never zeroed.
- **Null.** The pipeline's own signal stage (`amp`, the amplitude refit) leaves the null unchanged, so p stays near 1.
  The linear emulation of the LVK max-L fit lowers the null median.
  - `lin` lowers it by 15 %. p is still conservative (KS p 0.004).
  - `lin_01` lowers it by 25 %, which is ~15 directions per event. p is then consistent with uniform (KS p 0.67).
    The stacked p is 0.74 and Fisher 0.86.
- **No sign of leftover signal** under any null. The choice between the variants is the main systematic; details are
  in the report.
""")
nbf.write(nb, NB)
print(f"{NB}: {len(nb.cells)} cells")
