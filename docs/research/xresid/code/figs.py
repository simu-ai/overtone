"""Three figures: hour coherence spectrum (raw vs residual), time x band map, merger scan."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = "/private/tmp/claude-501/s/888114121113/scratchpad/xresid"; O = "/Users/thijs/Projects/overtone/docs/research/xresid"
B1, B2, G = "#257de0", "#f47230", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
# fig1
fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
for a, tag, title in ((ax[0], "raw64", "raw strain"), (ax[1], "z64", "residual (all components removed)")):
    C = np.load(f"{S}/coh_{tag}.npz"); f = C["f"]
    a.semilogx(f, C["c0"], lw=0.6, color=B1 if tag == "z64" else B2, label="H1–L1 coherence, zero slide")
    a.semilogx(f, np.quantile(C["cs"], 0.999, axis=0), lw=0.5, color=G, alpha=0.6, label="time-slide null, per-bin 99.9 %")
    a.axhline(0.156, color=G, ls="--", lw=0.8, label="Gaussian 1e-3 global threshold")
    a.set_ylim(0, 0.2); a.set_title(f"Hour coherence at 1/64 Hz — {title}", loc="left"); a.set_ylabel("coherence")
    for fr, lab in ((128, "128 Hz (H1 GPS comb)"), (1490.69, "1490.69 Hz")):
        i = np.argmin(abs(f - fr)); a.annotate(lab, (f[i], C["c0"][i]), xytext=(5, 2), textcoords="offset points", fontsize=8)
ax[0].legend(loc="upper left", fontsize=7, frameon=False); ax[1].set_xlabel("frequency [Hz]"); ax[1].set_xlim(15, 2040)
fig.tight_layout(); fig.savefig(f"{O}/fig1_coherence_spectrum.png", dpi=110)
# fig2
d = np.load(f"{S}/tfmap.npz"); M0, Ms = d["z4_M0"], d["z4_Ms"]
z = (M0 - np.nanmean(Ms, axis=(0, 2))[:, None]) / np.nanstd(Ms, axis=(0, 2))[:, None]
fig, a = plt.subplots(figsize=(9, 3))
im = a.imshow(z, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-6, vmax=6, extent=(0, 64 * z.shape[1], -0.5, 7.5))
a.set_yticks(range(8)); a.set_yticklabels(["15–30", "30–60", "60–120", "120–300", "300–600", "600–1k", "1k–1.5k", "1.5k–2k"])
a.set_xlabel("time from segment start [s] (64 s blocks)"); a.set_ylabel("band [Hz]")
a.set_title("Residual H1–L1 max |r(τ)|, |τ| ≤ 10 ms, z vs 30 time slides (slide max-z: 90 % = 5.5)", loc="left")
plt.colorbar(im, ax=a, label="z"); fig.tight_layout(); fig.savefig(f"{O}/fig2_tf_map.png", dpi=110)
# fig3
fig, ax = plt.subplots(1, 5, figsize=(11, 2.8), sharey=True)
for a, b in zip(ax, ((30, 60), (60, 120), (120, 250), (250, 500), (30, 500))):
    for kind, col, lab in (("knr", B2, "known noise removed (signal in)"), ("res", B1, "residual")):
        r = np.load(f"{S}/merger_{kind}_{b[0]}_{b[1]}_0.125.npy")
        a.plot(r[:, 0], -np.log10(r[:, 3]), "-o", ms=3, lw=1.2, color=col, label=lab)
    a.axhline(-np.log10(0.05), color=G, lw=0.6, ls="--"); a.set_title(f"{b[0]}–{b[1]} Hz", fontsize=9); a.set_xlabel("t − t_merger [s]")
ax[0].set_ylabel("−log10 p (0.25 s window)"); ax[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle("Merger scan: residual min p = 0.0033, reached at 19 % of 80 fake merger times", x=0.01, ha="left", fontsize=9)
fig.tight_layout(); fig.savefig(f"{O}/fig3_merger_scan.png", dpi=110)
