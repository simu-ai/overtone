"""Figures for the band59 note (static PNGs). H1 #d6604d, L1 #4393c3, one-hue sequential maps."""
import numpy as np, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.ndimage import median_filter, uniform_filter1d
OUT = "/Users/thijs/Projects/overtone/docs/research/band59/"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
z = np.load(SCR + "fine_psd.npz"); f = z["f"]
def floor(a):
    m = ((f >= 52) & (f < 57)) | ((f >= 61.5) & (f < 63.5)); return np.exp(np.polyval(np.polyfit(f[m], np.log(a[m]), 1), f))
# ---------- fig1: shape ----------
fig, ax = plt.subplots(3, 1, figsize=(9, 9.5))
for ifo in ("L1", "H1"):
    a = z[f"{ifo}_res_med"]; r = a / floor(a); m = (f > 54) & (f < 66)
    ax[0].plot(f[m], uniform_filter1d(r, 5)[m], c=COL[ifo], lw=.8, label=f"{ifo} residual")
    if ifo == "L1":
        ax[0].plot(f[m], uniform_filter1d(z["L1_raw_med"] / floor(a), 5)[m], c="0.55", lw=.6, ls=":", label="L1 raw strain")
ax[0].set_ylim(0.5, 3.2); ax[0].set_xlim(54, 66); ax[0].set_ylabel("PSD / log-linear floor\n(0.01 Hz bins, 0.05 Hz avg)")
ax[0].axvspan(58.3, 59.7, color="0.9", zorder=0); ax[0].legend(loc="upper right", frameon=False)
ax[0].set_title("a  L1 hump 57.3–59.3 Hz: identical in raw and residual; no mirror above 60 Hz", loc="left")
nu = np.arange(0.05, 5.5, 0.01)
for ifo in ("L1", "H1"):
    a = z[f"{ifo}_res_med"]; r = uniform_filter1d(a / floor(a), 10)
    ax[1].plot(nu, np.interp(60 - nu, f, r), c=COL[ifo], lw=1, label=f"{ifo}  60 − ν")
    ax[1].plot(nu, np.interp(60 + nu, f, r), c=COL[ifo], lw=1, ls="--", label=f"{ifo}  60 + ν")
ax[1].set_xlim(0.3, 5.5); ax[1].set_ylim(0.5, 3); ax[1].set_xlabel("offset ν from 60 Hz (Hz)"); ax[1].set_ylabel("PSD / floor (0.1 Hz avg)")
ax[1].legend(ncol=2, frameon=False); ax[1].set_title("b  mirror test: below (solid) vs above (dashed) the line", loc="left")
for ifo in ("L1", "H1"):
    a = median_filter(z[f"{ifo}_res_med"], 21); m = (f > 40) & (f < 125)
    lf = np.log(f[m]); la = np.log(a[m]); p = np.polyfit(lf, la, 3)
    for _ in range(6):
        rr = la - np.polyval(p, lf); w = rr < np.quantile(rr, .4); p = np.polyfit(lf[w], la[w], 3)
    ax[2].plot(f[m], a[m] / np.exp(np.polyval(p, lf)), c=COL[ifo], lw=.8, label=ifo)
for x0, lab in ((54.8, "54.8"), (58.6, "58.6"), (65.3, "65.3"), (69.1, "69.1"), (83.1, "83.1"), (87.0, "87.0"), (117.0, "117")):
    ax[2].annotate(lab, (x0, 3.05), ha="center", fontsize=7, color=COL["L1"])
ax[2].set_ylim(0.7, 3.3); ax[2].set_xlim(40, 125); ax[2].set_xlabel("frequency (Hz)"); ax[2].set_ylabel("PSD / lower envelope\n(0.2 Hz median)")
ax[2].legend(frameon=False, loc="upper left"); ax[2].set_title("c  context: one of a family of broad humps in L1 (labels) and H1 (78.5 Hz etc.)", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig1_shape.png", dpi=110); plt.close(fig)
# ---------- fig2: time ----------
s = np.load(SCR + "spec.npz"); f64 = s["f64"]; t64 = s["t64"]; P = s["L1_64"].astype(float)
g = good(t64, 32); S4 = median_filter(np.median(P[g], 0) / np.log(2), 257, mode="nearest")
m = (f64 > 54) & (f64 < 66)
fig = plt.figure(figsize=(9, 8)); gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1], width_ratios=[1.3, 1])
a0 = fig.add_subplot(gs[0, :])
Z = median_filter(P[:, m] / S4[m], (1, 9))
im = a0.pcolormesh(f64[m], t64, Z, vmin=0.5, vmax=2.5, cmap="Blues", shading="auto"); fig.colorbar(im, ax=a0, label="P / 4 Hz running-median ref\n(0.14 Hz median)")
a0.set_ylabel("time (s)"); a0.set_title("a  L1 residual, 64 s cells, gallery-style normalisation (60 Hz core masked by colour limit)", loc="left")
a1 = fig.add_subplot(gs[1, 0])
from b10_model_helpers import quarters
for i, (t0, fq, rq) in enumerate(quarters()):
    a1.plot(fq, uniform_filter1d(rq, 5), c=plt.cm.Blues(0.35 + 0.18 * i), lw=1, label=f"{t0}–{t0+960} s")
a1.set_xlim(56, 60); a1.set_ylim(0.5, 3); a1.set_xlabel("frequency (Hz)"); a1.set_ylabel("PSD / floor (0.1 Hz avg)")
a1.legend(frameon=False, fontsize=7); a1.set_title("b  hump per quarter hour", loc="left")
c = np.load(SCR + "corr.npz"); tt = c["t"]; gg = c["g"]
a2 = fig.add_subplot(gs[1, 1])
y = c["L1_band_core"]; k = 15
yy = np.convolve(y, np.ones(k) / k, "same")
a2.plot(tt[gg], y[gg], ".", ms=2, c=COL["L1"], alpha=.4); a2.plot(tt[k:-k], yy[k:-k], c=COL["L1"], lw=1.5)
a2.set_xlabel("time (s)"); a2.set_ylabel("58.3–59.0 Hz power / hour median"); a2.set_ylim(0, 3.5)
a2.set_title("c  band power per 16 s (line: 240 s avg)", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig2_time.png", dpi=100); plt.close(fig)
# ---------- fig3: tests ----------
b = np.load(SCR + "bicoh.npz"); sh = np.load(SCR + "share_L1.npy")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
r = b["L1"]
ax[0].plot(r[:, 0], r[:, 1], "o-", c=COL["L1"], ms=4, lw=1, label="R₂ carrier-locked pair")
ax[0].plot(r[:, 0], r[:, 2], c="0.6", lw=1, ls="--", label="95 % shift null")
ax[0].plot(r[:, 0], r[:, 3], "s-", c="#08306b", ms=3, lw=.8, label="B low-f strain × carrier (lower)")
ax[0].plot(r[:, 0], r[:, 4], c="0.8", lw=1, ls=":")
ax[0].set_xlabel("ν (Hz)"); ax[0].set_ylabel("normalised coherence"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("a  L1 modulation / up-conversion tests", loc="left")
ax[1].plot(sh[:, 0], sh[:, 1] - 1, c=COL["L1"], lw=1.2, label="lower side 60−ν: excess over floor")
ax[1].plot(sh[:, 0], sh[:, 2] - 1, c=COL["L1"], lw=1, ls="--", label="upper side 60+ν: excess")
ax[1].fill_between(sh[:, 0], 0, np.clip(sh[:, 3], 0, None), color="#08306b", alpha=.6, label="carrier-locked part")
ax[1].set_xlabel("ν (Hz)"); ax[1].set_ylabel("PSD / floor − 1"); ax[1].legend(frameon=False, fontsize=7); ax[1].set_xlim(0.3, 3)
ax[1].set_title("b  only 5.7 % of the excess is modulation", loc="left")
from overtone.core import Decomposition
st = Decomposition.load(SCR + "GW150914_smart_filters.pkl").states["mains"]["L1"]
ax[2].hist(60 + st.dfreq, bins=60, color=COL["L1"], alpha=.8)
ax[2].axvspan(57.3, 59.3, color="0.85", zorder=0); ax[2].text(58.3, ax[2].get_ylim()[1] * .5, "hump", ha="center")
ax[2].set_xlim(57, 60.3); ax[2].set_xlabel("tracked grid frequency (Hz)"); ax[2].set_ylabel("samples")
ax[2].set_title("c  grid frequency: 59.96–60.04 Hz", loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig3_tests.png", dpi=110); plt.close(fig)
# ---------- fig4: held-out reference ----------
gA = good(t64, 32) & (t64 < 1920); gB = good(t64, 32) & (t64 >= 1920)
mm = (f64 > 50) & (f64 < 72)
SA4 = median_filter(np.median(P[gA], 0) / np.log(2), 257, mode="nearest"); SA05 = median_filter(np.median(P[gA], 0) / np.log(2), 33, mode="nearest")
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for a, S, ttl in ((ax[0], SA4, "a  4 Hz running-median reference (current)"), (ax[1], SA05, "b  0.5 Hz running-median reference (held out)")):
    Zb = median_filter(P[gB][:, mm] / S[mm], (1, 9))
    a.pcolormesh(f64[mm], t64[gB], Zb, vmin=.5, vmax=2.5, cmap="Blues", shading="auto"); a.set_title(ttl, loc="left"); a.set_xlabel("frequency (Hz)")
ax[0].set_ylabel("time (s), second half; reference from first half")
fig.tight_layout(); fig.savefig(OUT + "fig4_heldout_reference.png", dpi=100); plt.close(fig)
# ---------- fig5: GW170814 aux ----------
x = np.load(SCR + "aux170814.npz"); fr = x["fr"]; m = (fr > 55) & (fr < 62); ctl = ((fr >= 55) & (fr < 57)) | ((fr >= 61) & (fr < 63))
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, (ch, lab) in enumerate((("PEM-CS_MIC_EBAY_RACKS_DQ", "mic, electronics-bay racks"), ("PEM-CS_ACC_HAM2_PRM_Z_DQ", "acc, HAM2 PRM"), ("PEM-CS_ACC_LVEAFLOOR_BS_Z_DQ", "acc, LVEA floor BS"), ("LSC-DARM_IN1_DQ", "DARM"))):
    v = x[ch] / x[ch][ctl].mean()
    ax.semilogy(fr[m], v[m], c=plt.cm.Blues(0.45 + 0.18 * k) if ch != "LSC-DARM_IN1_DQ" else "0.2", lw=1, label=lab)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("PSD / 55–57 & 61–63 Hz level"); ax.legend(frameon=False, fontsize=8)
ax.set_title("L1, GW170814 epoch (Aug 2017, 640 s): corner-station machinery line at 58.5 Hz; no coherence with DARM", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig5_aux_2017.png", dpi=110); plt.close(fig)
