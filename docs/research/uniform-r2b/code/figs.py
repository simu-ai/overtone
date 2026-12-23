"""Figures for round 2B (needs the caches written by a1/c1/c2/d1/e1/g1)."""
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
from g1_final import *  # noqa
from a2_edges import edge_profile  # noqa
from d1_tvpsd import spline_basis, huber_fit, u2, EDGES  # noqa
import mains_v13.envelope as E  # noqa
from mains_v13.model import L1_ENVELOPE  # noqa

OUT = HERE.rsplit("/", 1)[0] + "/"
GREY = "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})


def save(fig, name, dpi=110):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=dpi)
    plt.close(fig)


def fig1():
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.2), sharey="row")
    for row, (ifo, f0, n) in enumerate((("H1", 60, 1), ("L1", 180, 3))):
        x = partial(ifo)
        s12 = pickle.load(open(SCR + f"cache/mains_v12_{ifo}.pkl", "rb"))
        s13 = pickle.load(open(SCR + f"cache/mains_v13_{ifo}.pkl", "rb"))
        t13 = np.load(SCR + f"cache/tpl_v13_{ifo}.npy")
        tw, p0, c0 = edge_profile(x - get(ifo, "mains"), ifo, f0, n, s12.phase_at, span=64.0)
        _, p1, c1_ = edge_profile(x - t13, ifo, f0, n, s13.phase_at, span=64.0)
        col = COL[ifo]
        for j, (sl, lab) in enumerate(((slice(0, 32), "first 64 s"), (slice(32, 64), "last 64 s"))):
            ax = axs[row, j]
            tt = tw[sl] - (0 if j == 0 else 3840)
            ax.plot(tt, np.maximum(p0[sl] - c0[sl], 0.01), color=GREY, lw=1.5, ls="--", marker="o", ms=3, label="v1.2")
            ax.plot(tt, np.maximum(p1[sl] - c1_[sl], 0.01), color=col, lw=2, marker="o", ms=3, label="v1.3 (2 s taper)")
            ax.set_yscale("log"); ax.set_ylim(0.01, 200)
            ax.set_title(f"{ifo} {f0} Hz, {lab}", fontsize=9)
            ax.set_xlabel("s from segment start" if j == 0 else "s before segment end")
            if j == 0:
                ax.set_ylabel("line residue per 2 s (Hz-eq)")
            ax.legend(loc="upper center" if j == 0 else "upper left", fontsize=8)
    fig.suptitle("Mains edge residue: dsp.bandlimit's 192 s Tukey taper starves the tracker at the ends", fontsize=10)
    save(fig, "fig1_edges.png")


def fig2():
    x = partial("L1")
    r0, r1 = x - get("L1", "mains"), x - np.load(SCR + "cache/tpl_v13_L1.npy")
    fw, P0 = welch64(r0, "mean"); _, P1 = welch64(r1, "mean")
    ref = ((fw > 57) & (fw < 58.5)) | ((fw > 61.5) & (fw < 63))
    k = (fw > 59.3) & (fw < 60.7)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    ax = axs[0]
    ax.plot(fw[k], P0[k] / P0[ref].mean(), color=GREY, lw=1.2, ls="--", label="v1.2")
    ax.plot(fw[k], P1[k] / P1[ref].mean(), color=COL["L1"], lw=1.5, label="v1.3 (envelope)")
    ax.axhline(1, color="#555555", lw=0.8)
    ax.set_xlabel("Hz"); ax.set_ylabel("mean PSD / reference (57-58.5, 61.5-63 Hz)")
    ax.set_title("L1 residual around 60 Hz, 1/64 Hz", fontsize=9); ax.legend(fontsize=8)
    st = pickle.load(open(SCR + "cache/mains_v13_L1.pkl", "rb"))
    comp = V13(); xx, _ = comp._prepare(segment("L1", x))
    t, rA, rP, H = E.carrier_frame(st, xx, FS, 1, st.coeffs[0])
    env, use = st.params["envelope"][1], st.params["use"]
    g = np.flatnonzero(use); sl = slice(g[0] + 200, g[-1] - 200)
    for ax, nm, r, s, key in ((axs[1], "AM (in-phase)", rA, env["m"], "am"), (axs[2], "PM (quadrature)", rP, env["d"], "pm")):
        nu, S0 = welch(np.where(use, r, 0)[sl], fs=2, nperseg=512)
        _, S1 = welch(np.where(use, r - H * s, 0)[sl], fs=2, nperseg=512)
        p = L1_ENVELOPE[1][key]; A, Q, h, _ = E._ss(p, 0.5)
        K = 512; Sm = E._spectrum(A, Q, h, K); nuK = np.fft.fftfreq(K, 0.5)
        o = (nuK >= 0)
        ax.plot(nu, S0, color=GREY, lw=1.2, ls="--", label="data (v1.2 frame)")
        ax.plot(nuK[o], np.mean(H[use] ** 2) * Sm[o] + p["kappa"], color="#333333", lw=1, label="OU + oscillator, ML")
        ax.plot(nu, S1, color=COL["L1"], lw=1.5, label="after envelope")
        ax.axhline(1, color="#555555", lw=0.8)
        ax.set_yscale("log"); ax.set_xlim(0, 1); ax.set_ylim(0.3, 30)
        ax.set_xlabel("modulation frequency (Hz)"); ax.set_title(f"L1 60 Hz {nm} channel", fontsize=9)
        if key == "am":
            ax.set_ylabel("density / side-band noise")
        ax.legend(fontsize=7)
    save(fig, "fig2_L1_60Hz_envelope.png")


def fig3():
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for ifo in ("L1", "H1"):
        z = np.load(SCR + f"cache/diffphase_{ifo}.npz")
        t, dh, good = z["t"], z["dh"], z["good"]
        m = np.where(good, dh, np.nan)
        ax.plot(t, m + (0.15 if ifo == "L1" else 0), color=COL[ifo], lw=0.6)
        ax.text(3870, (0.15 if ifo == "L1" else 0), f"{ifo}\nrms {np.nanstd(m):.3f} rad", color="#333333", fontsize=8, va="center")
    ax.set_xlim(0, 4100); ax.set_xlabel("s"); ax.set_ylabel("rad (L1 offset +0.15)")
    ax.set_title("Phase of the 60 Hz line minus (phase of 180 Hz)/3, each tracked alone, high-passed at 1/128 Hz", fontsize=9)
    save(fig, "fig3_differential_phase.png")


def fig4():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    z = np.load(SCR + "cache/tvpsd_L1.npz")
    f, t, Z, G, line = z["f"], z["t"], z["Z"], z["G"], z["line"]
    ax = axs[0]
    for (lo, hi), ls in (((15, 30), "-"), ((30, 60), "--"), ((60, 300), ":")):
        k = (f >= lo) & (f < hi) & ~line
        b = Z[:, k].mean(1); nb = len(b) // 16
        bm = b[: nb * 16].reshape(nb, 16).mean(1); tb = (np.arange(nb) + 0.5) * 64
        far = np.abs(tb - TC) > 40
        ax.plot(tb[far], bm[far], color=COL["L1"], lw=0, marker="o", ms=3, alpha=0.6)
        kc = np.argmin(np.abs(f - np.sqrt(lo * hi)))
        ax.plot(t, np.exp(G[:, kc]) * np.median(bm), color="#333333", lw=1.2, ls=ls, label=f"{lo}-{hi} Hz spline")
    ax.set_xlabel("s"); ax.set_ylabel("line-free band power / S0(f)")
    ax.set_title("L1: 64 s band power (dots) and the time-varying PSD level", fontsize=9); ax.legend(fontsize=8)
    ax = axs[1]
    rows = [("H1 15-60", 10.28, 2.83, 13.86, 5.66, 1.55, 2.69), ("H1 60-300", 8.13, 4.50, 8.82, 7.88, 2.16, 4.02),
            ("L1 15-60", 22.16, 4.08, 24.47, 7.32, 1.54, 2.61), ("L1 60-300", 22.68, 10.57, 14.74, 13.46, 2.18, 4.07)]
    y = np.arange(len(rows))
    for i, (nm, b, a, bo, ao, nul, nulo) in enumerate(rows):
        col = COL[nm[:2]]
        ax.plot([b, a], [i + 0.12] * 2, color=col, lw=2); ax.plot(b, i + 0.12, "o", color=GREY, ms=6); ax.plot(a, i + 0.12, "o", color=col, ms=6)
        ax.plot([bo, ao], [i - 0.12] * 2, color=col, lw=2, ls="--"); ax.plot(bo, i - 0.12, "s", color=GREY, ms=5); ax.plot(ao, i - 0.12, "s", color=col, ms=5)
        ax.plot([nul], [i + 0.12], "|", color="#333333", ms=10); ax.plot([nulo], [i - 0.12], "|", color="#333333", ms=10)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("U2 (64 s band-power variance / iid)")
    ax.set_title("grey: constant PSD -> colour: time-varying\ncircles in-sample, squares held-out; | = Gaussian null", fontsize=8)
    save(fig, "fig4_tvpsd.png")


def fig5():
    res = get("L1", "res")
    hits = pickle.load(open(SCR + "cache/e1_transients.pkl", "rb"))
    m = int(0.25 * FS); hop = m // 2
    w = np.hanning(m); norm = 2.0 / (FS * np.sum(w ** 2)); ff = np.fft.rfftfreq(m, 1 / FS)
    fig, axs = plt.subplots(3, 3, figsize=(10, 6.5), sharex=True, sharey=True)
    for ax, h in zip(axs.ravel(), hits):
        tc = h["t"]
        s0 = int((tc - 32) * FS)
        seg = res[s0: s0 + int(64 * FS) + m]
        nw = (len(seg) - m) // hop
        P = np.array([np.abs(np.fft.rfft(seg[j * hop: j * hop + m] * w)) ** 2 * norm for j in range(nw)])
        P = P / (np.median(P, axis=0) / np.log(2))
        tt = tc - 32 + (np.arange(nw) * hop + m / 2) / FS
        k = (tt > tc - 6) & (tt < tc + 6); kf = (ff >= 40) & (ff <= 400)
        ax.pcolormesh(tt[k] - tc, ff[kf], P[k][:, kf].T, cmap="Blues", vmin=0, vmax=6, shading="auto", rasterized=True)
        ax.set_title(f"t = {tc:.0f} s, FWHM {h['dur_s']} s", fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("s from 4 s column centre")
    for ax in axs[:, 0]:
        ax.set_ylabel("Hz")
    fig.suptitle("L1 60-300 Hz loud 4 s columns: 0.25 s x 4 Hz cells / local median (0-6), none seen in H1", fontsize=10)
    save(fig, "fig5_L1_bursts.png", dpi=90)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("fig1", "fig2", "fig3", "fig4", "fig5"):
        globals()[name]()
        print(name, "done", flush=True)
