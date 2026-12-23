import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import welch as sw
from mh import COL, TM, DUR
import importlib.util, sys
_s = importlib.util.spec_from_file_location("overtone.models.mains.model_v12", "patch/b/model.py"); _M = importlib.util.module_from_spec(_s); sys.modules[_s.name] = _M; _s.loader.exec_module(_M)
OUT = "/Users/thijs/Projects/overtone/docs/research/mains-harmonics/"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
SIG = pickle.load(open("s3_sig.pkl", "rb")); ST = pickle.load(open("p_states.pkl", "rb"))
kept = {ifo: {h.n for h in ST[ifo].params["extra"]} | {1, 2, 3} for ifo in ST}
# ---- fig1 significance
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, ifo in zip(axs, ["H1", "L1"]):
    r = SIG[ifo]; n = np.array([x["n"] for x in r])
    tr = np.array([max(x["obs0"], x["obs2"] / 3) for x in r]); fx = np.array([x["fixed0"] for x in r]); nm = np.array([x["null_max0"] for x in r])
    ax.semilogy(n, np.maximum(fx, 0.1), "s", mfc="none", mec="0.45", ms=6, label="fixed phase (60n Hz sinusoid)")
    ax.semilogy(n, np.maximum(tr, 0.1), "o", color=COL[ifo], ms=6, label="tracked phase n·φ(t)")
    ax.step(n, nm, where="mid", color="k", lw=0.8, label="null: max of 60 phase lags + 6 offset bands")
    for k, nn in enumerate(n):
        if nn in kept[ifo] and nn > 3:
            ax.annotate("kept", (nn, tr[k]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(n); ax.set_xlabel("harmonic n (× 60 Hz)"); ax.set_title(ifo, loc="left", fontweight="bold")
    ax.set_ylim(0.1, 2e7)
axs[0].set_ylabel("fitted power, constant coupling [χ² units, 2 dof]"); axs[1].legend(frameon=False, loc="upper right", fontsize=8)
fig.suptitle("Mains harmonics are coherent only with the tracked grid phase (H1 n = 4, 8, 12: 16 Hz comb teeth at fixed phase)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "fig1_significance.png", dpi=110); plt.close(fig)
# ---- fig2 line excess + zooms
SC = pickle.load(open("p_score.pkl", "rb"))
fig, axs = plt.subplots(2, 2, figsize=(11, 6.5))
for ax, ifo in zip(axs[0], ["H1", "L1"]):
    a, b = SC[ifo]["v1.1 (run)"]["le"], SC[ifo]["v1.2 (patch)"]["le"]; n = np.arange(1, 21)
    ax.semilogy(n, [a[k] for k in n], "s", mfc="none", mec="0.45", label="v1.1 (harmonics 1–3)")
    ax.semilogy(n, [b[k] for k in n], "o", color=COL[ifo], label="v1.2 (+ template-only 4–20)")
    ax.axhline(1, color="k", lw=0.6, ls=":"); ax.set_xticks(n); ax.set_xlabel("harmonic n")
    ax.set_ylabel("line excess (±0.15 Hz / floor)"); ax.set_title(ifo, loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=8)
for ax, (ifo, f0, lab) in zip(axs[1], [("L1", 300, "L1 300 Hz (n = 5)"), ("H1", 240, "H1 240 Hz (n = 4): comb tooth stays")]):
    for k, (v, c, lw) in enumerate([("v1.1 (run)", "0.6", 1.0), ("v1.2 (patch)", COL[ifo], 1.0)]):
        f, p = SC[ifo][v]["f64"], SC[ifo][v]["p64"]; s = np.abs(f - f0) < 2
        ax.semilogy(f[s], np.sqrt(p[s]), color=c, lw=lw, label=v)
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("ASD [1/√Hz], 64 s Welch"); ax.set_title(lab, loc="left"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "fig2_line_removal.png", dpi=110); plt.close(fig)
# ---- fig3 knots + absorption
CV = pickle.load(open("s2_cv.pkl", "rb")); AB = pickle.load(open("q3_absorb.pkl", "rb"))
names = ["const", "leg2", "ks1920", "ks960", "ks512", "ks256", "ks128", "ks64", "ks32"]
lbl = ["const", "Leg-2", "1920", "960", "512", "256", "128", "64", "32"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axs[0]
sel = [("L1", 3, "-"), ("L1", 5, "-"), ("L1", 7, "--"), ("L1", 9, ":"), ("H1", 1, "-"), ("H1", 5, "--"), ("H1", 9, ":")]
for ifo, n, ls in sel:
    row = CV[ifo][n]["row"]; g = np.array([row[k]["tracked"] for k in names]); best = g.max()
    ax.plot(range(len(names)), (g - best) / abs(best), ls, marker="o", ms=3, color=COL[ifo], label=f"{ifo} n={n}")
ax.set_ylim(-0.15, 0.01); ax.set_xticks(range(len(names))); ax.set_xticklabels(lbl, fontsize=8)
ax.set_xlabel("coupling basis (knot spacing in s)"); ax.set_ylabel("CV gain relative to best"); ax.legend(frameon=False, fontsize=7, ncol=2)
ax.set_title("5-fold blocked CV: strong lines want short knots, weak ones long", loc="left", fontsize=9)
ax = axs[1]; bn = ["const", "leg2", "ks1920", "ks512", "ks256", "ks64"]
for n, mk in zip((4, 8, 12, 16, 20), "osD^v"):
    ax.semilogy(range(len(bn)), [AB[("H1", n, k)] for k in bn], marker=mk, color=COL["H1"], lw=0.8, label=f"H1 n={n} ({60*n} Hz)")
ax.set_xticks(range(len(bn))); ax.set_xticklabels(["const", "Leg-2", "1920", "512", "256", "64"]); ax.set_xlabel("coupling basis")
ax.set_ylabel("fraction of a fixed 60n Hz tooth absorbed"); ax.legend(frameon=False, fontsize=7)
ax.set_title("Comb-tooth leakage into the mains harmonic (without the nuisance term)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig3_knots_and_comb.png", dpi=110); plt.close(fig)
# ---- fig4 L1 60 Hz modulation
Q = pickle.load(open("q4_mod.pkl", "rb"))["L1"]; C = pickle.load(open("q4c.pkl", "rb"))
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axs[0]
for part, c, nm in (("I", COL["L1"], "in-phase (AM)"), ("Q", "0.45", "quadrature (PM)")):
    y = np.where(Q["use"], Q["m"].real if part == "I" else Q["m"].imag, 0.0)
    f, p = sw(y, 2.0, nperseg=256); ax.semilogy(f, p, color=c, lw=1, label=nm)
    d = Q[part]; w0 = 2 * np.pi * d["f0"]; w = 2 * np.pi * f
    sho = 4 * d["gam"] * w0 ** 2 * d["sig"] ** 2 * 2 / ((w0 ** 2 - w ** 2) ** 2 + 4 * d["gam"] ** 2 * w ** 2)
    ax.semilogy(f, sho + 2 * np.median(d["kap"] * Q["s2"][Q["use"]]) / 2.0 * 1, color=c, lw=0.8, ls="--")
ax.set_xlim(0, 1); ax.set_xlabel("modulation frequency [Hz]"); ax.set_ylabel("PSD of m(t) = (y − a)/a"); ax.legend(frameon=False, fontsize=8)
ax.set_title("L1 60 Hz: AM peak at 0.22 Hz, Q ≈ 3 (dashed: SHO + white fit)", loc="left", fontsize=9)
ax = axs[1]
f0s = [0.219, 0.206, 0.220, 0.219, 0.204, 0.226, 0.220, 0.207]; err = [0.003, 0.002, 0.001, 0.002, 0.001, 0.002, 0.002, 0.002]
ax.errorbar(np.arange(8) * 8 + 4, f0s, yerr=err, fmt="o", color=COL["L1"]); ax.axhline(0.2103, color="k", lw=0.6, ls=":")
ax.set_xlabel("time [min] (480 s blocks)"); ax.set_ylabel("AM peak frequency [Hz]"); ax.set_title("Modulation frequency wanders (std 8 mHz)", loc="left", fontsize=9)
ax = axs[2]
for lab, c in (("current+harm", "0.6"), ("+AM (I) smoother", COL["L1"])):
    f, p = C[lab]; s = np.abs(f - 60) < 1.2; ax.semilogy(f[s], np.sqrt(p[s]), color=c, lw=1, label={"current+harm": "v1.2 residual", "+AM (I) smoother": "+ AM smoother (in-sample)"}[lab])
ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("ASD [1/√Hz], 64 s"); ax.legend(frameon=False, fontsize=8)
ax.set_title("60 ± 0.21 Hz sidebands (in-sample removal;\nonly 32 % predictable in 7 s gaps)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig4_L1_60Hz_modulation.png", dpi=110); plt.close(fig)
# ---- fig5 phase consistency
fig, ax = plt.subplots(figsize=(7.5, 3.4))
rows = [("L1 φ[1] − φ[3]", 0.0514, 0.0206), ("L1 φ[1] − φ[5]", 0.0534, 0.0249), ("L1 φ[5] − φ[3]", 0.0197, 0.0161),
        ("L1 φ[1,2,3] − φ[1–7,9]", 0.0018, 0.0079), ("H1 φ[1,2] − φ[1,2,3]", 0.0047, 0.0152), ("H1 φ[1,2,3] − φ[1,2,3,5,7,9]", 0.0010, 0.0146)]
y = np.arange(len(rows))[::-1]
ax.barh(y + 0.18, [r[1] for r in rows], height=0.34, color=[COL[r[0][:2]] for r in rows], label="measured rms (64 s spline removed)")
ax.barh(y - 0.18, [r[2] for r in rows], height=0.34, color="0.75", label="expected from posteriors √(σA²+σB²)")
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.set_xlabel("phase difference rms [rad]")
ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.set_title("Tracker phase from different harmonic sets (GW150914)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig5_phase_consistency.png", dpi=110); plt.close(fig)
