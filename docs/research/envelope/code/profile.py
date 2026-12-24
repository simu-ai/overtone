"""Stacked time profile of band power around the merger: per detector-event 32-s block means of the gated 1-s
whitened band power, converted to percentiles within that detector-event's hour, averaged over the 10 detector-events.
Null band: same average for random circular time shifts per event (H1 and L1 shifted together).

uv run python docs/research/envelope/code/profile.py
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/envelope"
EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
RAW = {e: pickle.load(open(f"{OUT}/{e}_raw.pkl", "rb")) for e in EVENTS}
B = 32
grid = np.arange(-1600, 1600 + 1, B)
rng = np.random.default_rng(5)
fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
for a, (v, lab) in zip(ax.flat, [("b32", "16-64 Hz"), ("b64", "32-128 Hz"), ("b128", "64-256 Hz"),
                                  ("b512", "256-1024 Hz")]):
    for variant, col in (("residual", "C0"), ("strain", "C3")):
        per = {}
        for e in EVENTS:
            for ifo in ("H1", "L1"):
                d = RAW[e][ifo][variant][v]
                t, p, g = d["t1"], d["p1"], d["g1"]
                c = np.floor(t / B).astype(int)
                cs = np.unique(c)
                m = np.array([p[(c == k) & g].mean() if ((c == k) & g).sum() > B / 2 else np.nan for k in cs])
                ok = np.isfinite(m)
                r = np.full(len(m), np.nan)
                r[ok] = (np.argsort(np.argsort(m[ok])) + 0.5) / ok.sum()
                per[(e, ifo)] = (cs * B, r)

        def stack(shift):
            acc = np.zeros(len(grid)); n = np.zeros(len(grid))
            for (e, ifo), (tc, r) in per.items():
                s = shift[e]
                tt = tc + s
                span = tc.max() - tc.min() + B
                tt = (tt - tc.min()) % span + tc.min()
                idx = np.round((tt - grid[0]) / B).astype(int)
                k = (idx >= 0) & (idx < len(grid)) & np.isfinite(r)
                np.add.at(acc, idx[k], r[k]); np.add.at(n, idx[k], 1)
            return np.where(n >= 6, acc / np.maximum(n, 1), np.nan)
        obs = stack({e: 0 for e in EVENTS})
        nulls = np.array([stack({e: rng.integers(0, 3840 // B) * B for e in EVENTS}) for _ in range(300)])
        lo, hi = np.nanpercentile(nulls, [2.5, 97.5], axis=0)
        if variant == "residual":
            a.fill_between(grid, lo, hi, color="0.85", label="null 95% (random shifts)")
        a.plot(grid, obs, color=col, lw=1, label=variant)
        near = np.abs(grid) <= 128
        print(f"{lab:12s} {variant:8s} mean percentile |t|<=128 s: {np.nanmean(obs[near]):.2f} "
              f"(null 95% of that mean: {np.nanpercentile(np.nanmean(nulls[:, near], 1), 97.5):.2f})")
    a.axhline(0.5, color="k", lw=0.5)
    a.axvline(0, color="k", lw=0.5, ls=":")
    a.set(title=f"{lab}: mean percentile of 32-s power (10 det-events)", ylim=(0.15, 0.9))
ax[0, 0].legend(fontsize=7)
for a in ax[1]:
    a.set_xlabel("t - t_merger (s)")
fig.tight_layout()
fig.savefig("docs/research/envelope/power_profile.png", dpi=85)

# circular-shift p-values for the mean percentile in |t|<=W (more shifts), residual only
print("\ncircular-shift null (2000 shifts), residual:")
for v, lab in [("b32", "16-64"), ("b64", "32-128"), ("b128", "64-256"), ("b512", "256-1024")]:
    per = {}
    for e in EVENTS:
        for ifo in ("H1", "L1"):
            d = RAW[e][ifo]["residual"][v]
            t, p, g = d["t1"], d["p1"], d["g1"]
            c = np.floor(t / B).astype(int)
            cs = np.unique(c)
            m = np.array([p[(c == k) & g].mean() if ((c == k) & g).sum() > B / 2 else np.nan for k in cs])
            ok = np.isfinite(m)
            r = np.full(len(m), np.nan)
            r[ok] = (np.argsort(np.argsort(m[ok])) + 0.5) / ok.sum()
            per[(e, ifo)] = (cs * B, r)
    for W in (32, 128, 256):
        def stat(shift):
            vals = []
            for (e, ifo), (tc, r) in per.items():
                span = tc.max() - tc.min() + B
                tt = (tc + shift[e] - tc.min()) % span + tc.min()
                k = (tt >= -W) & (tt < W) & np.isfinite(r)
                vals.append(np.mean(r[k]))
            return np.mean(vals)
        obs = stat({e: 0 for e in EVENTS})
        null = np.array([stat({e: rng.integers(1, 3840 // B) * B for e in EVENTS}) for _ in range(2000)])
        print(f"  {lab:9s} |t|<{W:3d} s: mean percentile {obs:.2f}, p = {(1 + np.sum(null >= obs)) / 2001:.3f}")
