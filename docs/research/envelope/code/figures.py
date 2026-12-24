"""Summary numbers + figures across the 10 detector-events (gated statistics).

uv run python docs/research/envelope/code/figures.py
"""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import chi2

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/envelope"
FIG = "docs/research/envelope"
EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
BANDS = ["b16", "b32", "b64", "b128", "b256", "b512", "b1024"]
LABEL = {"b16": "8-32 Hz", "b32": "16-64", "b64": "32-128", "b128": "64-256", "b256": "128-512",
         "b512": "256-1024", "b1024": "512-2048", "white": "full band", "raw": "un-whitened", "b8": "<16"}
CAND = {"37.70 s comb cycle": 1 / 37.70, "0.22 Hz mains walk": 0.22, "1 Hz": 1.0, "16 Hz": 16.0}
MODE = "gated"
R = {(e, i): r for e in EVENTS for i, r in pickle.load(open(f"{OUT}/{e}.pkl", "rb")).items()}
DE = list(R)


def get(r, v, k=None):
    d = r["data"][v][MODE]
    S = [s[v][MODE] for s in r["sur"]]
    return d, S


# ---- block variance ratio vs T, modulation ratio vs fm (log-binned), median over detector-events
T = list(R[DE[0]]["data"]["raw"][MODE]["bvar"])
fedges = np.logspace(np.log10(2e-3), np.log10(50), 25)
fc = np.sqrt(fedges[1:] * fedges[:-1])
BV, MR = {}, {}
for v in BANDS + ["white", "raw"]:
    bv, mr = [], []
    for de in DE:
        d, S = get(R[de], v)
        bv.append([d["bvar"][t] / np.mean([s["bvar"][t] for s in S]) for t in T])
        row = []
        for lo, hi in zip(fedges[:-1], fedges[1:]):
            k = (d["fm"] >= lo) & (d["fm"] < hi)
            row.append(d["mod"][k].mean() / np.mean([s["mod"][k].mean() for s in S]) if k.any() else np.nan)
        mr.append(row)
    BV[v], MR[v] = np.array(bv), np.array(mr)

print("median over 10 detector-events of block-power variance ratio data/surrogate (gated):")
print("band      " + " ".join(f"T={t:>6}" for t in T))
for v in BANDS + ["white", "raw"]:
    print(f"{LABEL[v]:10s}" + " ".join(f"{x:8.2f}" for x in np.median(BV[v], 0))
          + "   range at 128 s: " + f"{BV[v][:, -1].min():.1f}-{BV[v][:, -1].max():.1f}")
print("\nmedian modulation-spectrum ratio at fm ~ 3 mHz, 30 mHz, 0.3 Hz, 3 Hz, 30 Hz:")
for v in BANDS + ["white"]:
    print(f"{LABEL[v]:10s}" + " ".join(f"{np.nanmedian(MR[v][:, np.argmin(abs(fc - f))]):6.2f}"
                                       for f in (3e-3, 3e-2, 0.3, 3, 30)))

# ---- candidate periodic modulations: data / max(surrogates) and data / local median at the candidate bin (+-2 bins)
print("\ncandidate periodic AM: per band, max over 10 det-events of data/local-median (and data/max-sur) at the bin:")
for name, f0 in CAND.items():
    row = []
    for v in ["white"] + BANDS:
        best = (0, 0, None)
        for de in DE:
            d, S = get(R[de], v)
            fl = d["fl"]
            j = np.argmin(abs(fl - f0))
            sl = slice(j - 2, j + 3)
            loc = np.median(d["modl"][max(j - 300, 0):j + 300])
            a = d["modl"][sl].max() / loc
            b = d["modl"][sl].max() / max(s["modl"][sl].max() for s in S)
            if a > best[0]:
                best = (a, b, de)
        row.append(f"{LABEL[v]}: x{best[0]:.0f}/{best[1]:.1f} ({best[2][0][2:]}{best[2][1]})")
    print(f"  {name:20s} " + "; ".join(row))

# ---- on-source vs off-source (1-s block power, +-32 s minus the excised -8..+5 s)
print("\non-source (|t|<=32 s) mean 1-s power rank p vs off-source 64-s windows; Fisher over 10 det-events:")
fig3 = {}
for v in ["white"] + BANDS:
    pm, ps = [], []
    for de in DE:
        d = R[de]["data"][v][MODE]
        t, p, g = d["t1"], d["p1"], d["g1"]
        on = (np.abs(t) <= 32) & g
        offs = []
        for c in np.arange(t[0] + 32, t[-1] - 32, 64):
            m = (np.abs(t - c) <= 32) & g & (np.abs(t) > 96)
            if m.sum() > 48:
                offs.append((p[m].mean(), p[m].std()))
        offs = np.array(offs)
        pm.append((1 + np.sum(offs[:, 0] >= p[on].mean())) / (len(offs) + 1))
        ps.append((1 + np.sum(offs[:, 1] >= p[on].std())) / (len(offs) + 1))
    fm_ = chi2.sf(-2 * np.sum(np.log(pm)), 2 * len(pm))
    fs_ = chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps))
    fig3[v] = (pm, ps)
    print(f"{LABEL[v]:10s} mean: Fisher p={fm_:.3f}  min p={min(pm):.3f} ({DE[int(np.argmin(pm))]}) | "
          f"sd: Fisher p={fs_:.3f} min p={min(ps):.3f}")

# ---- figures
cols = plt.cm.viridis(np.linspace(0, 0.9, len(BANDS)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for v, c in zip(BANDS, cols):
    ax[0].loglog(fc, np.nanmedian(MR[v], 0), color=c, label=LABEL[v])
    ax[1].semilogx(T, np.median(BV[v], 0), "o-", color=c, label=LABEL[v])
ax[0].loglog(fc, np.nanmedian(MR["white"], 0), "k--", label="full band")
ax[1].semilogx(T, np.median(BV["white"], 0), "ks--", label="full band")
for f0 in CAND.values():
    ax[0].axvline(f0, color="0.8", lw=0.8, zorder=0)
ax[0].axhline(1, color="r", lw=0.8)
ax[1].axhline(1, color="r", lw=0.8)
ax[1].set_yscale("log")
ax[0].set(xlabel="modulation frequency (Hz)", ylabel="envelope spectrum: data / Gaussian surrogate",
          title="Modulation spectrum excess (median of 10 det-events)")
ax[1].set(xlabel="block length T (s)", ylabel="var(block-mean power): data / surrogate",
          title="Excess power variance vs time scale")
ax[0].legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(f"{FIG}/modulation_excess.png", dpi=90)

# (time profile around the merger: profile.py)
print("figures written")
