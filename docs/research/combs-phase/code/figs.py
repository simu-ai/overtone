"""Figures for docs/research/2026-12-24-comb-phase.md. Usage: figs.py fig1|fig2|fig3|fig4"""
import numpy as np, pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pc import *
import ptc
OUT = "/Users/thijs/Projects/overtone/docs/research/combs-phase/"
C = COL["L1"]; GREY = "#8a8a8a"; DARK = "#2166ac"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
SPEC = "both:32:1e-7:4"

def fig1():
    st = pickle.load(open(SCR / f"state_{SPEC}.pkl", "rb"))
    bl = pickle.load(open(SCR / "blocks.pkl", "rb"))["out"]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.6))
    # (a) slow delay over the hour vs 64 s block delays
    b = bl[64]; o = b["ok"]
    ts = np.arange(len(st.tau_s)) * st.ds
    off = np.average(b["tau"][o] - np.interp(b["t"][o], ts, st.tau_s), weights=1 / b["sig"][o] ** 2)
    ax[0].errorbar(b["t"][o], 1e3 * (b["tau"][o] - off), 1e3 * b["sig"][o], fmt="o", ms=3, color=GREY, lw=0.8,
                   label="per 64 s block (grid search, fixed waveform)")
    ax[0].plot(ts, 1e3 * st.tau_s, color=C, lw=1.4, label="slow delay $\\tau_s(t)$ of the tracked model (q = 1e-7 s$^2$/s)")
    ax[0].axvspan(PROT[0], PROT[1], color="k", alpha=0.15, lw=0)
    ax[0].set(xlabel="time since segment start [s]", ylabel="delay [ms]", xlim=(0, 3840),
              title="(a) slow timing wander of the L1 1.9464 Hz comb over the hour")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    # (b) zoom around the merger: 4 s block delays vs the full tau(t) = tau_p + tau_s
    b = bl[4]; t0, t1 = TM - 120, TM + 80
    s_ = (b["t"] > t0) & (b["t"] < t1) & b["ok"] & (b["sig"] < 2.5e-3)
    tt = np.arange(t0, t1, 0.05); tau, G = ptc._interp(st, tt)
    off = np.median(b["tau"][s_] - np.interp(b["t"][s_], tt, tau))
    ax[1].errorbar(b["t"][s_] - TM, 1e3 * (b["tau"][s_] - off), 1e3 * b["sig"][s_], fmt="o", ms=3, color=GREY, lw=0.8,
                   label="per 4 s block (grid search)")
    ax[1].plot(tt - TM, 1e3 * tau, color=C, lw=1.2, label="tracked model $\\tau(t) = \\tau_p(\\phi(t)) + \\tau_s(t)$")
    ax[1].axvspan(-4, 1, color="k", alpha=0.15, lw=0, label="protected window (model in-painted)")
    ax[1].set(xlabel="time from merger [s]", ylabel="delay [ms]", xlim=(t0 - TM, t1 - TM), ylim=(-25, 15),
              title="(b) around the merger: a fast excursion every 37.70 s, predicted across the protected window")
    ax[1].legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
    fig.tight_layout(); fig.savefig(OUT + "fig1_tau_track.png", dpi=110)

def fig2():
    st = pickle.load(open(SCR / f"state_{SPEC}.pkl", "rb"))
    mf = pickle.load(open(SCR / "modfold.pkl", "rb"))
    Pm = 1 / SB; nb = len(mf["tau"]); tc = (np.arange(nb) + 0.5) / nb * Pm
    ph = np.linspace(0, 1, 400); tau, G = ptc._interp(ptc.PTCState(w=st.w, a=st.a, f_mod=1.0, tau_p=st.tau_p, g_p=st.g_p), ph)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    off = np.mean(mf["tau"])
    ax[0].errorbar(tc, 1e3 * (mf["tau"] - off), 1e3 * mf["sig"], fmt="o", ms=3, color=GREY, lw=0.8, label="fold, per bin (grid search)")
    ax[0].plot(ph * Pm, 1e3 * tau, color=C, lw=1.4, label="fitted periodic delay $\\tau_p$")
    ax[0].set(xlabel="time in the 37.70 s cycle [s]", ylabel="delay [ms]", title="(a) periodic delay")
    gm = np.abs(mf["g"]) / np.sqrt(np.mean(np.abs(mf["g"]) ** 2))
    ax[1].plot(tc, gm, "o", ms=3, color=GREY, label="fold, per bin")
    ax[1].plot(ph * Pm, np.abs(G) / np.sqrt(np.mean(np.abs(G) ** 2)), color=C, lw=1.4, label="fitted $|g_p|$")
    ax[1].set(xlabel="time in the 37.70 s cycle [s]", ylabel="|gain| (rms 1)", ylim=(0, 1.6), title="(b) periodic gain")
    for a in ax: a.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT + "fig2_cycle.png", dpi=110)

def fig3():
    rows = [("fixed", "fixed\nwaveform"), ("proto", "v0.2\n±1, ±2 sb"),
            ("proto3", "v0.2\n+1,+2,−1 sb"),
            ("slow:1e-7:4", "slow\ndelay only"), ("per:32", "periodic\nonly"),
            ("bothng:32:1e-7:4", "periodic\n(no gain)\n+ slow"), ("both:32:1e-7:4", "periodic\n+ slow"),
            ("comp:32:1e-7:4", "component\nv0.3")]
    vals = []
    for k, lab in rows:
        p = SCR / f"inwin64_{k}.pkl"
        if not p.exists(): continue
        r = pickle.load(open(p, "rb")); vals.append((lab, r["acc"][:, 0].sum(), r["acc"][:, 1].sum(), r, k))
    ref = [v for v in vals if v[4] == "proto"][0][3]
    yd = np.load(SCR / "yd.npy")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(vals))
    # paired sd of (gain - gain_proto): 2 sqrt(sum (m - m_proto)^2 * noise), noise var Q*var per sample
    s2 = Q * np.var(yd)
    sd = [2 * np.sqrt(s2 * Q * sum(np.sum((a[0] - b[0]) ** 2) for a, b in zip(v[3]["inter"], ref["inter"]))) for v in vals]
    ax.bar(x, [v[1] for v in vals], color=[C if "both" in v[4] or "comp" in v[4] else "#b9d4ea" for v in vals], width=0.6,
           yerr=sd, ecolor="k", capsize=3, label="predicted (window held out), ± paired sd vs v0.2")
    ax.plot(x, [v[2] for v in vals], "_", ms=22, color="k", mew=1.5, label="full-data fit (in-sample)")
    ax.set_xticks(x, [v[0] for v in vals], fontsize=8)
    ax.set(ylabel="whitened gain in 64 × 4 s windows", title="One-window prediction test (64 held-out 5 s windows, L1)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT + "fig3_prediction.png", dpi=110)

def fig4():
    yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
    z0 = np.where(ud, yd, 0.0)
    mods = [("no 1.9464 Hz model", None, GREY), ("v0.2 (fixed + sidebands)", "proto", "#9ecae1"), ("tracked", SPEC, DARK)]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    spec = {}
    for lab, sp_, col in mods:
        r = z0 - (0 if sp_ is None else np.where(ud, np.load(SCR / f"tmpl_{sp_}.npy"), 0.0))
        spec[lab] = np.abs(np.fft.rfft(r)) ** 2 * 4 / ud.sum() ** 2
    fr = np.fft.rfftfreq(ND, 1 / FD)
    for a_, k in zip(ax, (21, 24)):
        f0 = k * D0; s_ = np.abs(fr - f0) < 0.075
        for lab, sp_, col in mods:
            a_.semilogy(1e3 * (fr[s_] - f0), spec[lab][s_] / (4 * np.var(yd) / ud.sum()), 'o-', ms=2.5, color=col, lw=0.8, label=lab)
        for m in (-2, -1, 1, 2):
            a_.axvline(1e3 * m * SB, color="k", lw=0.5, ls=":")
        a_.set(xlabel=f"frequency − {f0:.3f} Hz [mHz]", title=f"tooth k = {k} (dotted: ±1, ±2 × 26.525 mHz)", ylim=(1e-2, 300))
    ax[0].set_ylabel("|amplitude|$^2$ / noise (hour resolution)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT + "fig4_teeth.png", dpi=110)

for a in sys.argv[1:]:
    globals()[a]()
