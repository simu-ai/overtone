"""Figures + a few extra numbers for the lowbump report. uv run python docs/research/lowbump/code/figs.py"""
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/lowbump"
FIG = "/Users/thijs/Projects/overtone/docs/research/lowbump"
EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
R = {e: pickle.load(open(f"{OUT}/{e}.pkl", "rb")) for e in EVENTS}
DE = [(e, i) for e in EVENTS for i in ("H1", "L1")]

# typical off-source level of the statistics (is ~1.1-1.3 just the norm?)
for st in ("15-30", "30-60", "60-100", "runmed_max"):
    med = [np.median([d[st] for d in R[e][i]["residual"]["off"]]) for e, i in DE]
    print(f"off-source median of {st}: " + " ".join(f"{m:.2f}" for m in med))
# mean z over the hour (reference for the +0.36 within +-32 s)
zs = []
for e, i in DE:
    r = R[e][i]; t, b = r["prof_t"], r["prof_band"]; hour = np.abs(t) > 64
    med, sig = np.median(b[hour]), (np.percentile(b[hour], 75) - np.percentile(b[hour], 25)) / 1.349
    zs.append(np.mean((b[hour] - med) / sig))
print("hour mean z per det-event:", " ".join(f"{z:+.2f}" for z in zs), "mean", f"{np.mean(zs):+.2f}")
for e, i in DE:
    print(e, i, "segment length", R[e][i]["bp1s_hour"].size, "tc", R[e][i]["tc"])

# Fig 1: on-source smoothed spectrum vs off-source 10-90 % envelope
fig, axes = plt.subplots(2, 5, figsize=(16, 5.6), sharex=True, sharey=True)
for ax, (e, i) in zip(axes.T.ravel(), DE):
    r = R[e][i]; f = r["f"]; df = f[1] - f[0]; n = int(10 / df) | 1
    sm = lambda p: median_filter(p, size=n, mode="nearest")
    off = np.array([sm(p) for p in r["off_spec"]])
    k = (f >= 10) & (f <= 120)
    ax.fill_between(f[k], np.percentile(off, 10, axis=0)[k], np.percentile(off, 90, axis=0)[k], color="0.8", label="off-source 10-90 %")
    ax.plot(f[k], np.median(off, axis=0)[k], color="0.4", lw=0.8, label="off-source median")
    ax.plot(f[k], sm(r["on_spec"])[k], color="#d6604d" if i == "H1" else "#4393c3", lw=1.4, label="+-32 s window")
    p = (1 + np.sum([d["runmed_max"] >= r["residual"]["on"]["runmed_max"] for d in r["residual"]["off"]])) / (len(r["residual"]["off"]) + 1)
    ax.set_title(f"{e} {i}  (bump rank p={p:.2f})", fontsize=9)
    ax.axhline(1, color="k", lw=0.5)
axes[0, 0].legend(fontsize=7, loc="upper right")
for ax in axes[-1]: ax.set_xlabel("f [Hz]")
for ax in axes[:, 0]: ax.set_ylabel("whitened PSD (10 Hz run. median)")
axes[0, 0].set_ylim(0.7, 1.8)
fig.suptitle("Merger window vs. every other 64 s window of the hour (same 5 s hole), whitened residual", fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_onsource_vs_hour.png", dpi=80)

# Fig 2: stacked null distribution and time profile
import importlib.util, sys
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
rng = np.random.default_rng(1)
for st, c in (("30-60", "C0"), ("60-100", "C1"), ("runmed_max", "C2")):
    on, offs = [], []
    for e, i in DE:
        o = np.array([d[st] for d in R[e][i]["residual"]["off"]]); med, sig = np.median(o), (np.percentile(o, 75) - np.percentile(o, 25)) / 1.349
        on.append((R[e][i]["residual"]["on"][st] - med) / sig); offs.append((o - med) / sig)
    null = np.zeros(20000)
    for k, e in enumerate(EVENTS):
        j = rng.integers(0, len(offs[2 * k]), 20000); null += offs[2 * k][j] + offs[2 * k + 1][j]
    null /= 10
    a1.hist(np.clip(null, -3, 5), bins=np.linspace(-3, 5, 81), histtype="step", color=c, density=True, label=f"null {st}")
    a1.axvline(np.mean(on), color=c, ls="--", label=f"merger {st}: p={(1 + np.sum(null >= np.mean(on))) / 20001:.2f}")
a1.set_xlim(-3, 5); a1.set_xlabel("stacked mean standardised statistic (10 detector-events)"); a1.legend(fontsize=7); a1.set_title("Stacking test")
prof = np.array([R[e][i]["bp1s"] / np.median(R[e][i]["bp1s_hour"]) for e, i in DE])
tt = np.arange(-128, 128) + 0.5
m = np.nanmean(prof, axis=0); m[(tt > -4) & (tt < 1)] = np.nan
# 4 s smoothing
mm = np.convolve(np.nan_to_num(m, nan=np.nan), np.ones(4) / 4, mode="same")
a2.plot(tt, m, color="0.6", lw=0.6, label="1 s (spike at -5.6 s: GW170814 L1 glitch, also in raw)")
a2.plot(tt, mm, color="k", lw=1.2, label="4 s mean")
hour = np.concatenate([np.convolve(R[e][i]["bp1s_hour"] / np.median(R[e][i]["bp1s_hour"]), np.ones(4) / 4, mode="valid") for e, i in DE])
a2.axhspan(*np.nanpercentile(np.nanmean(prof, 0), [5, 95]), color="0.9")
a2.axvspan(-4, 1, color="#fdd", label="protected")
a2.axvspan(-32, 32, color="#ffe", zorder=-2, label="+-32 s window")
a2.set_xlim(-124, 124); a2.set_ylim(0.8, 1.4); a2.set_xlabel("t - t_merger [s]"); a2.set_ylabel("15-100 Hz power / hour median"); a2.legend(fontsize=7)
a2.set_title("Band power vs time, mean of detector-events (residual)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_stack_and_time.png", dpi=80)
