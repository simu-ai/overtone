"""Rank p-values, Fisher and stacked-mean combination, time profile, variants. Reads the scratch pickles of lowbump.py.

uv run python docs/research/lowbump/code/analyse.py
"""
import pickle

import numpy as np
from scipy.stats import chi2

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/lowbump"
EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
STATS = ["15-30", "30-60", "60-100", "runmed_max"]
VARIANTS = ["residual", "clean", "raw", "residual_meanpsd", "residual_fir4s"]
R = {e: pickle.load(open(f"{OUT}/{e}.pkl", "rb")) for e in EVENTS}
DE = [(e, i) for e in EVENTS for i in ("H1", "L1")]


def rank_p(on, off):
    off = np.asarray(off)
    return (1 + np.sum(off >= on)) / (len(off) + 1)


def stacked(var, st, nmc=20000, seed=1):
    """Stacked mean of the statistic over the 10 detector-events; null: one random off-source window per event (the same
    time for H1 and L1), divided by the same standardisation (each detector-event's off-source median and IQR-sigma)."""
    rng = np.random.default_rng(seed)
    on, offs = [], []
    for e, i in DE:
        r = R[e][i][var]
        o = np.array([d[st] for d in r["off"]])
        med, sig = np.median(o), (np.percentile(o, 75) - np.percentile(o, 25)) / 1.349
        on.append((r["on"][st] - med) / sig)
        offs.append((o - med) / sig)
    obs = np.mean(on)
    null = np.zeros(nmc)
    for e in EVENTS:
        nwin = len(offs[DE.index((e, "H1"))])
        j = rng.integers(0, nwin, nmc)
        null += offs[DE.index((e, "H1"))][j] + offs[DE.index((e, "L1"))][j]
    null /= len(DE)
    return obs, (1 + np.sum(null >= obs)) / (nmc + 1)


lines = []
for var in VARIANTS:
    lines.append(f"\n=== {var} ===")
    lines.append("det-event      " + "  ".join(f"{s:>22s}" for s in STATS))
    P = {s: [] for s in STATS}
    for e, i in DE:
        r = R[e][i][var]
        row = []
        for s in STATS:
            o = [d[s] for d in r["off"]]
            p = rank_p(r["on"][s], o)
            P[s].append(p)
            row.append(f"{r['on'][s]:.3f} [{np.percentile(o, 10):.2f}-{np.percentile(o, 90):.2f}] p={p:.2f}")
        lines.append(f"{e} {i}  " + "  ".join(f"{x:>22s}" for x in row) + f"  nwin={len(r['off'])}")
    fis = {s: chi2.sf(-2 * np.sum(np.log(P[s])), 2 * len(P[s])) for s in STATS}
    st = {s: stacked(var, s) for s in STATS}
    lines.append("Fisher p (not indep. of H1/L1 same time; approx): " + "  ".join(f"{s}: {fis[s]:.3f}" for s in STATS))
    lines.append("Stacked z-mean (p):  " + "  ".join(f"{s}: {st[s][0]:+.2f} ({st[s][1]:.3f})" for s in STATS))

# time profile: residual 15-100 Hz band mean per 4 s segment within +-32 s (outside hole), z vs the hour
lines.append("\n=== time profile (residual, 15-100 Hz band mean of 4 s segments; z vs. hour segments' median/IQR) ===")
edge_z, far_z = [], []
for e, i in DE:
    r = R[e][i]
    t, b = r["prof_t"], r["prof_band"]
    h0, h1 = r["hole"]
    hour = np.abs(t) > 64
    med, sig = np.median(b[hour]), (np.percentile(b[hour], 75) - np.percentile(b[hour], 25)) / 1.349
    clear = (t + 2 <= h0) | (t - 2 >= h1)
    near = (np.abs(t) <= 30) & clear
    z = (b - med) / sig
    edge = near & ((np.abs(t - 2 - h1) < 4.1) | (np.abs(t + 2 - h0) < 4.1))
    edge_z += list(z[edge])
    far_z += list(z[near & ~edge])
    seq = " ".join(f"{tt:+.0f}:{zz:+.1f}" for tt, zz in zip(t[near], z[near]))
    lines.append(f"{e} {i} mean z +-32 s={z[near].mean():+.2f}  edge={z[edge].mean():+.2f}  | {seq}")
lines.append(f"all: edge segments mean z={np.mean(edge_z):+.2f} (n={len(edge_z)}), other +-32 s segments mean z={np.mean(far_z):+.2f} (n={len(far_z)})")

# 1 s band-passed power +-128 s vs hour
lines.append("\n=== 1 s band-passed 15-100 Hz power, +-128 s (mean over the 10 detector-events, normalised by hour median) ===")
prof = []
for e, i in DE:
    r = R[e][i]
    prof.append(r["bp1s"] / np.median(r["bp1s_hour"]))
prof = np.array(prof)
tt = np.arange(-128, 128) + 0.5
for lo, hi in ((-128, -64), (-64, -32), (-32, -8), (-8, -4), (1, 5), (5, 32), (32, 64), (64, 128)):
    k = (tt >= lo) & (tt < hi)
    lines.append(f"[{lo:+4d},{hi:+4d}) s: {prof[:, k].mean():.3f}   per det-event: " + " ".join(f"{v:.2f}" for v in prof[:, k].mean(axis=1)))
txt = "\n".join(lines)
print(txt)
open(f"{OUT}/analysis.txt", "w").write(txt)
