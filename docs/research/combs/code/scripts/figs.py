import numpy as np, pickle, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from wcv import *
from models import *
OUT = "/Users/thijs/Projects/overtone/docs/research/combs/"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
which = sys.argv[1:]

if "fig1" in which:   # folded waveforms (whitened, significant teeth, full data) + harmonic content
    fig, ax = plt.subplots(4, 2, figsize=(10, 9.5), gridspec_kw={"width_ratios": [1, 1.4]})
    for row, (name, lab, nper) in enumerate([("H1_16", "H1 16 Hz comb (period 62.5 ms)", 2),
                                             ("L1_1", "L1 0.99997 Hz comb (+0.2507 Hz carrier)", 1),
                                             ("L1_1.9464", "L1 1.94643 Hz comb (period 513.8 ms)", 2),
                                             ("L1_0.1", "L1 0.1 Hz grid (period 10 s)", 1)]):
        ifo = SPECS[name][0]; c = COL[ifo]; yw, u = get_white(ifo); cb = Comb(name, yw, u)
        A = cb.amps(yw, u); Cs = cb.coefs(A, u, "sig")
        p, a, cc = cb.parts[0], A[0], Cs[0]
        P = p["P"]; th = np.linspace(0, nper, 4000)
        k = np.arange(len(cc))
        if p["d"] == 0:
            g = np.real(np.exp(2j * np.pi * np.outer(th, k)) @ cc)
            ax[row, 0].plot(th * P * 1e3 if P < 5 else th * P, g, color=c, lw=0.8)
            ax[row, 0].set_ylabel("whitened (noise sd)")
        else:   # offset comb: show the complex envelope magnitude and real part over one period
            g = np.exp(2j * np.pi * np.outer(th, k)) @ cc
            ax[row, 0].plot(th * P * 1e3, np.abs(g), color=c, lw=1, label="|envelope|")
            ax[row, 0].plot(th * P * 1e3, np.real(g), color=c, lw=0.5, alpha=0.6, label="Re")
            ax[row, 0].legend(frameon=False, fontsize=7); ax[row, 0].set_ylabel("whitened (noise sd)")
        ax[row, 0].set_xlabel("time within period [ms]" if P < 5 else "time within period [s]")
        ax[row, 0].set_title(lab, fontsize=9, loc="left")
        Z = np.abs(a) ** 2 / p["noise"]; ok = p["ok"]
        ax[row, 1].semilogy(p["f"][ok], Z[ok], ".", ms=2 if len(Z) > 500 else 4, color="0.6", label="usable teeth")
        sel = cc != 0
        ax[row, 1].semilogy(p["f"][sel], Z[sel], "o", ms=3, color=c, label=f"significant ({sel.sum()})")
        ax[row, 1].semilogy(p["f"][p["cat"]], Z[p["cat"]], "x", ms=4, color="k", label=f"in line catalogue ({p['cat'].sum()})")
        nt = ok.sum(); ax[row, 1].axhline(-np.log(0.01 / nt), color="k", lw=0.6, ls="--")
        ax[row, 1].set_ylim(0.01, None); ax[row, 1].set_ylabel("tooth power / local noise")
        ax[row, 1].legend(frameon=False, fontsize=7, loc="upper right"); ax[row, 1].set_xlabel("frequency [Hz]")
        if name in ("L1_1", "L1_1.9464"): ax[row, 1].set_xscale("log")
    fig.tight_layout(); fig.savefig(OUT + "fig1_waveforms_teeth.png", dpi=110)

if "fig4" in which:   # 1.9464 sub-teeth
    r = pickle.load(open(SCR / "subteeth.pkl", "rb"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for m, ls in ((1, "-"), (2, "--"), (-1, ":"), (-2, "-.")):
        ax[0].plot(r["grid"] * 1e3, r["stack"][m], ls, color=COL["L1"], lw=1, label=f"sideband m = {m:+d}")
    ax[0].set_xlabel("sideband spacing [mHz]"); ax[0].set_ylabel("stacked sum(Z - 1) over 16 main teeth")
    ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("L1 1.9464 Hz comb: sidebands at m x 26.525 mHz (37.70 s)", fontsize=9, loc="left")
    k = np.arange(31)[r["teeth"]]; f = k * r["D"]
    for m, mk in ((1, "o"), (2, "s"), (-1, "^"), (-2, "v")):
        ax[1].plot(f, np.abs(r["sub"][m][r["teeth"]]) / np.abs(r["main"][r["teeth"]]), mk, color=COL["L1"],
                   mfc="none" if m < 0 else COL["L1"], ms=4, label=f"m = {m:+d}")
    ax[1].set_xlabel("main tooth frequency [Hz]"); ax[1].set_ylabel("|sideband| / |main tooth|")
    ax[1].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(OUT + "fig4_subteeth.png", dpi=110)

if "fig2" in which:   # stability: H1 16 Hz block phases/amplitudes; L1 combs block amplitudes vs control noise level
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for j, name in enumerate(("H1_16", "L1_1", "L1_1.9464")):
        r = pickle.load(open(SCR / f"drift_{name}_16.pkl", "rb"))
        X = r["A"] / r["a0"]; w = np.abs(r["a0"]) ** 2 / r["noise_b"]
        order = np.argsort(-w.mean(0))[:6]; c = COL[name[:2]]
        for i in order:
            ax[j].plot(r["tb"] / 60, np.angle(X[:, i]), ".-", color=c, lw=0.6, ms=3, alpha=0.5 + 0.5 * (i == order[0]))
        ax[j].set_ylim(-1.2, 1.2); ax[j].set_xlabel("time [min]"); ax[j].set_ylabel("tooth phase vs hour fit [rad]")
        ax[j].set_title({"H1_16": "H1 16 Hz: 6 strongest teeth (64-352 Hz)", "L1_1": "L1 0.99997 Hz: 6 strongest teeth",
                         "L1_1.9464": "L1 1.9464 Hz: 6 strongest teeth"}[name], fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(OUT + "fig2_stability.png", dpi=110)

if "fig3" in which:   # CV gains
    labels = {"cat": "catalogue teeth\n(per-tooth sinusoids)", "sig": "significant teeth", "all": "full fold\n(all teeth)",
              "shrink": "full fold,\nshrunk", "all<=60Hz": "fold <= 60 Hz", "shrink<=60Hz": "fold <= 60 Hz,\nshrunk",
              "lattice_shrink": "lattice a,b>=0,\nshrunk", "lattice_sig": "lattice,\nsignificant", "sigshrink": "significant,\nshrunk"}
    names = [n for n in ("H1_16", "H1_8odd", "L1_1", "L1_1.9464", "L1_0.1") if (SCR / f"cv_{n}.pkl").exists()]
    fig, ax = plt.subplots(len(names), 1, figsize=(9, 2.0 * len(names)))
    for a, n in zip(np.atleast_1d(ax), names):
        r = pickle.load(open(SCR / f"cv_{n}.pkl", "rb"))
        ms = [m for m in labels if m in r["cv16"]]
        x = np.arange(len(ms)); c = COL[n[:2]]
        for off, fn, alpha in ((-0.18, "cv16", 1.0), (0.18, "win5", 0.45)):
            d = np.array([r[fn][m][2] for m in ms]); e = np.array([r[fn][m][3] for m in ms])
            a.bar(x + off, d, 0.34, yerr=e, color=c, alpha=alpha, label={"cv16": "16 s blocks (whole hour held out once)", "win5": "240 x 5 s windows (in-window)"}[fn])
        a.axhline(0, color="k", lw=0.6); a.set_xticks(x); a.set_xticklabels([labels[m] for m in ms], fontsize=7)
        a.set_ylabel("held-out gain\nminus 'significant'"); a.set_title(n.replace("_", " "), fontsize=9, loc="left")
        lo, hi = a.get_ylim(); a.set_ylim(max(lo, -1500), hi)
    np.atleast_1d(ax)[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "fig3_cv.png", dpi=110)

if "fig5" in which:   # residual spectra near 256 Hz (H1) and 1273 Hz (L1), hour resolution
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for a, ifo, f0, hw in ((ax[0], "H1", 256.0, 0.06), (ax[1], "L1", 196.1, 0.06)):
        res = load(ifo); tm = np.load(SCR / f"proto_tmpl_{ifo}.npy"); u = np.load(SCR / f"u_{ifo}.npy")
        w = np.where(u, 1.0, 0.0)
        for x, lab, col, lw in ((res, "before", "0.6", 0.8), (res - tm, "after comb model", COL[ifo], 1.0)):
            X = np.fft.rfft(highpass(x) * w); f = np.fft.rfftfreq(N, 1 / FS)
            s = (f > f0 - hw) & (f < f0 + hw)
            a.semilogy(f[s] - f0, np.abs(X[s]) ** 2 * 2 / (FS * w.sum()), color=col, lw=lw, label=lab)
        a.set_xlabel(f"frequency - {f0} Hz [Hz]"); a.set_ylabel("hour periodogram [1/Hz]")
        a.set_title(f"{ifo} around {f0} Hz (1/3840 Hz resolution)", fontsize=9, loc="left"); a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "fig5_spectra.png", dpi=110)
