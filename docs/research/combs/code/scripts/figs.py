import numpy as np, pickle, sys, matplotlib
import overtone.models as om; om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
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

if "fig3" in which:   # CV gains (paired difference to the 'significant teeth' model)
    labels = {"cat": "catalogue\nteeth", "sig": "significant\nteeth", "all": "fold, all\nteeth", "shrink": "fold, all,\nshrunk",
              "sigshrink": "significant,\nshrunk", "shrink<=40Hz": "shrunk\n<= 40 Hz", "shrink<=60Hz": "shrunk\n<= 60 Hz",
              "shrink<=100Hz": "shrunk\n<= 100 Hz", "lattice_shrink": "lattice\na,b>=0, shrunk", "lattice_sig": "lattice,\nsignificant"}
    names = [("H1_16", "H1 16 Hz"), ("H1_8odd", "H1 odd 8 Hz teeth"), ("L1_1", "L1 0.99997 Hz + 0.2507 Hz"),
             ("L1_1.9464", "L1 1.9464 Hz with +-1, +-2 sidebands"), ("L1_1.9464_nosb", "L1 1.9464 Hz without sidebands"),
             ("L1_0.1", "L1 0.1 Hz grid (22.7/25.6 Hz family)")]
    fig, ax = plt.subplots(3, 2, figsize=(11, 8.2)); ax = ax.T.ravel()
    for a, (n, title) in zip(ax, names):
        r = pickle.load(open(SCR / f"cv_{n}.pkl", "rb"))
        ms = [m for m in labels if m in r["cv16"] and not (n == "L1_0.1" and m.startswith("shrink<="))]
        x = np.arange(len(ms)); c = COL[n[:2]]
        for off, fn, alpha in ((-0.18, "cv16", 1.0), (0.18, "win5", 0.45)):
            d = np.array([r[fn][m][2] for m in ms]); e = np.array([r[fn][m][3] for m in ms])
            a.bar(x + off, d, 0.34, yerr=e, color=c, alpha=alpha, error_kw=dict(lw=0.6),
                  label={"cv16": "5 folds of 16 s blocks", "win5": "240 x 5 s windows, 4 folds"}[fn])
        a.axhline(0, color="k", lw=0.6); a.set_xticks(x); a.set_xticklabels([labels[m] for m in ms], fontsize=6.5)
        a.set_ylabel("held-out gain minus\n'significant' [whitened]", fontsize=8); a.set_title(title, fontsize=9, loc="left")
        lo, hi = a.get_ylim(); a.set_ylim(max(lo, -3000 if n != "L1_0.1" else -25000), hi)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "fig3_cv.png", dpi=100)

if "fig5" in which:   # spectra before/after the prototype: 64 s Welch (top) and hour periodogram zooms (bottom)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    for j, (ifo, band, f0, hw) in enumerate((("H1", (200, 330), 256.0, 0.02), ("L1", (17, 52), 23.357, 0.08))):
        r = pickle.load(open(SCR / f"proto_psd_{ifo}.pkl", "rb")); f = r["f"]; s = (f > band[0]) & (f < band[1])
        a = ax[0, j]
        a.semilogy(f[s], np.sqrt(r["P0"][s]), color="0.65", lw=0.7, label="before (mains v1.2 + calibration removed)")
        a.semilogy(f[s], np.sqrt(r["P1"][s]), color=COL[ifo], lw=0.7, label="after comb model")
        a.set_xlabel("frequency [Hz]"); a.set_ylabel("ASD [1/sqrt(Hz)], 64 s Welch")
        a.set_title(f"{ifo} {band[0]}-{band[1]} Hz", fontsize=9, loc="left"); a.legend(frameon=False, fontsize=7)
        res = load(ifo); tm = np.load(SCR / f"proto_tmpl_{ifo}.npy"); u = np.load(SCR / f"u_{ifo}.npy")
        w = np.where(u, 1.0, 0.0); a = ax[1, j]
        for x, lab, col, lw in ((res, "before", "0.65", 0.8), (res - tm, "after comb model", COL[ifo], 1.0)):
            X = np.fft.rfft(highpass(x) * w); ff = np.fft.rfftfreq(N, 1 / FS)
            ss = (ff > f0 - hw) & (ff < f0 + hw)
            a.semilogy((ff[ss] - f0) * 1e3, np.abs(X[ss]) ** 2 * 2 / (FS * w.sum()), color=col, lw=lw, label=lab)
        a.set_xlabel(f"frequency - {f0} Hz [mHz]"); a.set_ylabel("hour periodogram [1/Hz]")
        a.set_title(f"{ifo} around {f0} Hz (1/3840 Hz resolution)", fontsize=9, loc="left"); a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "fig5_spectra.png", dpi=100)

if "fig6" in which:   # presence across O1 hours
    import re
    rows = []
    for ev in ("GW150914", "GW151012", "GW151226"):
        st = pickle.load(open(SCR / f"presence_{ev}_L1.pkl", "rb"))
        rows.append({c.name: c for c in st.combs})
    names = [n for n in rows[0] if not n.startswith("CTL")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(names))
    for j, (ev, r) in enumerate(zip(("GW150914", "GW151012", "GW151226"), rows)):
        v = [r[n].n_sig / max(r[n].n_allowed, 1) for n in names]
        ax[0].bar(x + (j - 1) * 0.27, v, 0.27, color=COL["L1"], alpha=(1.0, 0.6, 0.3)[j], label=ev)
        ctl = [c.n_sig / max(c.n_allowed, 1) for n, c in r.items() if n.startswith("CTL")]
        ax[0].plot([len(names) + (j - 1) * 0.27] * len(ctl), ctl, "k.", ms=3)
    ax[0].set_xticks(list(x) + [len(names)]); ax[0].set_xticklabels([n.replace("1.9464Hz", "1.9464") for n in names] + ["controls"], rotation=30, fontsize=7, ha="right")
    ax[0].set_ylabel("fraction of allowed teeth above threshold"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("L1 combs per O1 hour (prototype presence test, raw strain)", fontsize=9, loc="left")
    for j, ev in enumerate(("GW150914", "GW151012")):
        c = rows[j]["1Hz+0.25"]; f = c.k * c.spacing + c.offset
        ax[1].semilogy(f, np.abs(c.amp) / (1 - 1 / c.snr2), "o", ms=3, color=COL["L1"], alpha=(1.0, 0.45)[j],
                       mfc=COL["L1"] if j == 0 else "none", label=ev)
    ax[1].set_xlabel("tooth frequency [Hz]"); ax[1].set_ylabel("|tooth amplitude| [strain]")
    ax[1].set_title("L1 0.99997 Hz + 0.2507 Hz comb: kept teeth", fontsize=9, loc="left"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "fig6_presence.png", dpi=110)
