"""Build Notebooks/catalogue.ipynb (cross-event table of the -lvk runs; summaries only)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# The catalogue: smart filters + the LVK template on every run event

Every `<EVENT>-lvk` run in `data/runs/` (generic configuration, signal = the LVK max-likelihood posterior sample with
one common amplitude refit; `scripts/run_event.py <EVENT> --tag=-lvk`). The five events of
`docs/research/2026-12-24-lvk-signal.md` plus the batch of `docs/research/2026-12-25-batch.md` (`--posterior 0
--compact`). This notebook only reads the `*-lvk_summary.json` files, so it runs in seconds.

Columns: span = analysed seconds (cropped: NaN gaps in the GWOSC file); fit = refinement time (all passes); SNR LVK =
⟨h,d⟩/|h| of the scaled template at its own time and phase, network; ours = our aligned-spin search on the same cleaned
data (template comparison); published = GWOSC network matched-filter SNR; A = common amplitude; match = overlap of our
template with the LVK one; leftover = the matched-filter check of the residual at the merger against off-source
(max-L template; network p and per-detector |z|); top line = largest residual line ratio (16 s spectra, 20–2000 Hz);
flatness = mean whitened PSD of the full-band residual off-source (1 = white), worst band 15–2048 Hz.
""")
code(r"""
import json
import warnings
warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kstest

from overtone.data import DATA_DIR

H1C, L1C = "#d6604d", "#4393c3"
FIG = DATA_DIR.parent / "docs/research/batch"
FIG.mkdir(parents=True, exist_ok=True)
S = {p.name.split("-lvk")[0]: json.loads(p.read_text()) for p in sorted((DATA_DIR / "runs").glob("*-lvk_summary.json"))}
RUNS = ((1126051217, "O1"), (1164556817, "O2"), (1238166018, "O3a"), (1256655618, "O3b"))
run_of = lambda gps: [n for g, n in RUNS if gps >= g][-1]
print(len(S), "events")
""")
md("## 1. The cross-event table")
code(r"""
BANDS = ("15-60", "60-300", "300-1000", "1000-1700", "1700-2048")
rows = []
for e, s in sorted(S.items(), key=lambda kv: kv[1]["gps"]):
    tc, pub, fb = s.get("template_comparison", {}), s.get("published", {}), s["fullband"]
    flat = {i: max((fb[i][f"flat_off_{b}"] for b in BANDS), key=lambda v: abs(v - 1)) for i in ("H1", "L1")}
    rows.append({"event": e, "run": run_of(s["gps"]), "release": s.get("signal_provenance", {}).get("release"),
                 "span [s]": s["duration"], "cropped": s["cropped"], "passes": s["passes"], "converged": s["converged"],
                 "fit [min]": s["fit_seconds"] / 60, "SNR LVK": s["network_snr"], "SNR ours": tc.get("ours_network_snr"),
                 "SNR pub": pub.get("snr"), "A": s.get("signal_amplitude"),
                 "match H1": tc.get("match_H1"), "match L1": tc.get("match_L1"),
                 "removed gap": tc.get("removed_gap"),
                 "ours dt [s]": tc.get("ours_t_peak_H1", np.nan) - s["t_peak_H1"],
                 "ours SNR H1": tc.get("ours_snr_H1"), "ours SNR L1": tc.get("ours_snr_L1"),
                 "leftover p": s["leftover_p"], "|z| H1": s["leftover_z_H1"], "|z| L1": s["leftover_z_L1"],
                 "p H1": s["leftover_p_H1"], "p L1": s["leftover_p_L1"],
                 "top line H1": f"{s['top_line_H1']['f']:.1f} Hz ({s['top_line_H1']['ratio']:.0f})",
                 "top line L1": f"{s['top_line_L1']['f']:.1f} Hz ({s['top_line_L1']['ratio']:.0f})",
                 "top ratio H1": s["top_line_H1"]["ratio"], "top ratio L1": s["top_line_L1"]["ratio"],
                 "flat worst H1": flat["H1"], "flat worst L1": flat["L1"],
                 "kurt H1": fb["H1"]["kurtosis_off"], "kurt L1": fb["L1"]["kurtosis_off"]})
T = pd.DataFrame(rows).set_index("event")
show = T.drop(columns=["top ratio H1", "top ratio L1", "p H1", "p L1", "ours SNR H1", "ours SNR L1"])
with pd.option_context("display.max_rows", 100, "display.width", 250, "display.float_format", "{:.3g}".format):
    display(show)
""")
code(r"""
print(f"{len(T)} events: {T.run.value_counts().to_dict()}; converged {int(T.converged.sum())}/{len(T)}; "
      f"cropped {int(T.cropped.sum())}")
print(f"fit time median {T['fit [min]'].median():.0f} min (range {T['fit [min]'].min():.0f}-{T['fit [min]'].max():.0f})")
print(f"A median {T.A.median():.3f} (range {T.A.min():.3f}-{T.A.max():.3f}); match median H1 {T['match H1'].median():.3f}, "
      f"L1 {T['match L1'].median():.3f}; lowest: {T[['match H1', 'match L1']].min(axis=1).nsmallest(3).round(3).to_dict()}")
for e, s in S.items():
    if s["warnings"]:
        print(f"{e}: " + "; ".join(w[:160] for w in s["warnings"]))
""")
md(r"""
## 2. Is the leftover p uniform?

With a perfect noise model and the true signal subtracted, the leftover p of each event is uniform on [0, 1]. The
max-L template is not the true signal, which pushes p down a little (an h_true − h_maxL term; see the lvk-signal
report). Kolmogorov–Smirnov against the uniform distribution, network and per detector.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
for col, c, lab in (("leftover p", "k", "network"), ("p H1", H1C, "H1"), ("p L1", L1C, "L1")):
    p = np.sort(T[col].values)
    ks = kstest(p, "uniform")
    ax.step(np.r_[0, p, 1], np.r_[0, np.arange(1, len(p) + 1) / len(p), 1], where="post", color=c,
            label=f"{lab}: KS p = {ks.pvalue:.2f}")
n = len(T)
band = 1.36 / np.sqrt(n)
x = np.linspace(0, 1, 2)
ax.plot(x, x, color="0.5", lw=1)
ax.fill_between(x, x - band, x + band, color="0.85", label="95 % KS band")
ax.set(xlabel="leftover p", ylabel="fraction of events", xlim=(0, 1), ylim=(0, 1), title=f"ECDF, {n} events")
ax.legend(loc="upper left", fontsize=8)
ax = axes[1]
ax.hist(T["leftover p"], bins=np.linspace(0, 1, 11), color="0.4", edgecolor="w")
ax.axhline(n / 10, color="0.5", lw=1, ls="--")
ax.set(xlabel="network leftover p", ylabel="events", title="histogram (dashed: uniform)")
fig.tight_layout()
fig.savefig(FIG / "leftover_p.png", dpi=110)
for col in ("leftover p", "p H1", "p L1"):
    print(f"{col}: KS p {kstest(T[col].values, 'uniform').pvalue:.3f}; min {T[col].min():.3f} ({T[col].idxmin()}); "
          f"< 0.05: {int((T[col] < 0.05).sum())} (expected {0.05 * n:.1f})")
""")
code(r"""
ratio = np.array([S[e]["leftover_rho2"] / S[e]["leftover_rho2_null_median"] for e in T.index])
print(f"on-source leftover rho2 / off-source null median: median {np.median(ratio):.2f}; below 1 in "
      f"{int((ratio < 1).sum())}/{len(ratio)} events")
""")
md(r"""
**The p values pile up near 1: the test is conservative at the max-L template, not a sign of anything.** The
on-source leftover ρ² sits below the off-source median in most events. The LVK max-L sample was fitted to this very
noise realisation, so subtracting it also removes the noise's projection on the template manifold, the directions the
leftover family probes. The off-source null has no such fit. A calibrated null needs the same fit-and-subtract
off-source (inject a posterior draw, refit, subtract) or the posterior-marginalised version with its own null.
""")
md("## 3. Convergence and run time")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axes[0]
for conv, mk, lab in ((True, "o", "converged"), (False, "x", "not converged (4 passes)")):
    k = T.converged == conv
    ax.scatter(T["span [s]"][k], T["fit [min]"][k], marker=mk, color="0.25", label=lab)
ax.set(xlabel="analysed span [s]", ylabel="refinement time [min]", title="run time (3 runs in parallel, 4 workers)")
ax.legend(fontsize=8)
ax = axes[1]
ax.hist(T.passes, bins=np.arange(0.5, 5.6, 1), color="0.4", edgecolor="w")
ax.set(xlabel="passes", ylabel="events", title="passes to converge (max 4)")
fig.tight_layout()
fig.savefig(FIG / "convergence.png", dpi=110)
print(T.loc[~T.converged, ["run", "passes", "fit [min]"]])
""")
md("## 4. Signal: LVK template against our search and the catalogue")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axes[0]
ax.scatter(T["SNR pub"], T["SNR LVK"], color="k", s=14, label="LVK template")
off = T["ours dt [s]"].abs() > 0.1
ax.scatter(T["SNR pub"][~off], T["SNR ours"][~off], facecolor="none", edgecolor="0.5", s=20, label="our search")
ax.scatter(T["SNR pub"][off], np.minimum(T["SNR ours"][off], 27), marker="^", color="0.5", s=20,
           label="our search on a transient (> 0.1 s off; clipped at 27)")
lim = [8, max(T["SNR pub"].max(), T["SNR LVK"].max()) + 2]
ax.plot(lim, lim, color="0.6", lw=1)
ax.set(xlabel="published network SNR", ylabel="network SNR on our cleaned data", xlim=lim, ylim=lim)
ax.legend(fontsize=8)
ax = axes[1]
ax.scatter(T["match H1"], T["match L1"], color="0.25", s=14)
for e in T.index[(T[["match H1", "match L1"]].min(axis=1) < 0.9)]:
    ax.annotate(e, (T.loc[e, "match H1"], T.loc[e, "match L1"]), fontsize=7, xytext=(4, -3), textcoords="offset points")
ax.set(xlabel="match H1", ylabel="match L1", title="our template vs LVK's")
ax = axes[2]
ax.scatter(T["SNR LVK"], T.A, color="0.25", s=14)
ax.axhline(1, color="0.6", lw=1)
ax.set(xlabel="network SNR (LVK template)", ylabel="common amplitude A")
fig.tight_layout()
fig.savefig(FIG / "signal.png", dpi=110)
""")
md(r"""
### 4b. Loud transients near the merger

Our search (the comparison only; the pipeline subtracts the LVK template) maximises over ±(its data window) around
the merger. Where its peak lies more than 0.1 s from the LVK merger time it has locked onto a loud non-astrophysical
transient, a glitch, which stays in the residual (no glitch model yet). These events need care when residuals are
stacked: the ±32 s whitened files contain the transient.
""")
code(r"""
G = T.loc[T["ours dt [s]"].abs() > 0.1, ["run", "ours dt [s]", "ours SNR H1", "ours SNR L1", "SNR LVK", "removed gap",
                                         "kurt H1", "kurt L1"]]
G["inside protected"] = [S[e]["protect"][0] <= G.loc[e, "ours dt [s]"] <= S[e]["protect"][1] for e in G.index]
with pd.option_context("display.float_format", "{:.3g}".format):
    display(G)
""")
md("## 5. Residual quality: largest line and full-band flatness")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(T))
ax = axes[0]
ax.semilogy(x, T["top ratio H1"], "o", color=H1C, label="H1")
ax.semilogy(x, T["top ratio L1"], "s", color=L1C, label="L1", ms=4)
ax.set(xlabel="event (GPS order)", ylabel="largest residual line ratio", title="largest line left (20–2000 Hz)")
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(x, T["flat worst H1"], "o", color=H1C, label="H1")
ax.plot(x, T["flat worst L1"], "s", color=L1C, label="L1", ms=4)
ax.axhline(1, color="0.6", lw=1)
ax.set(xlabel="event (GPS order)", ylabel="whitened PSD, worst band", title="full-band flatness off-source (1 = white)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "residual_quality.png", dpi=110)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                  "language": "python"}})
nbf.write(nb, "/Users/thijs/Projects/overtone/Notebooks/catalogue.ipynb")
print("written")
