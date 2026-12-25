"""Before/after on the real merger window: narrow-band envelope of the raw strain, and of the residual of the v1.0
(data/runs/v0/) and v1.1 (data/runs/) runs, for a few lines. -> docs/research/line-gap/lines.{png,json}

uv run python docs/research/line-gap/code/lines_fig.py"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
import h5py
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from overtone import pipeline
from overtone.data import DATA_DIR

OUT = Path(__file__).resolve().parents[1]
RAW = Path("/private/tmp/claude-501/s/888114121113/scratchpad/line-gap/raw")
CASES = [  # event, ifo, band (Hz), raw strain file
    ("GW190517_055101", "H1", (504.3, 505.3), RAW / "H-H1_GWOSC_4KHZ_R1-1242105432-4096.hdf5"),
    ("GW151226", "H1", (508.3, 508.9), DATA_DIR / "H-H1_GWOSC_4KHZ_R1-1135134303-4096.hdf5"),
    ("GW190720_000836", "L1", (508.25, 508.75), RAW / "L-L1_GWOSC_4KHZ_R1-1247614487-4096.hdf5"),   
]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def band_env(x, fs, f0, f1):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < f0) | (f > f1)] = 0
    return np.abs(np.fft.ifft(np.r_[X, np.zeros(len(x) - len(X))] * 2))


def worst_band(r0, r1, ifo, gps):
    """The 0.5 Hz band (300-2000 Hz, 0.25 Hz steps) where v1.0's residual power within +-15 s of the merger, relative
    to its +-(60..300) s level, is largest."""
    best = None
    d = r0[ifo]
    fs = d["fs"]
    t = d["t0"] + np.arange(len(d["residual"])) / fs - gps
    sel = np.abs(t) < 320
    x = d["residual"][sel].astype(float)
    tt = t[sel]
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    for lo in np.arange(300, 2000, 0.25):
        Y = np.where((f >= lo) & (f < lo + 0.5), X, 0)
        e = np.abs(np.fft.irfft(Y, len(x))) ** 2
        q = e[np.abs(tt) < 15].mean() / e[(np.abs(tt) > 60) & (np.abs(tt) < 300)].mean()
        if best is None or q > best[0]:
            best = (q, (float(lo), float(lo + 0.5)))
    return best[1]


res = {}
fig, axes = plt.subplots(1, len(CASES), figsize=(3.4 * len(CASES), 2.8), sharey=False)
for ax, (ev, ifo, band, rawf) in zip(axes, CASES):
    r0 = pipeline.load_residual(DATA_DIR / "runs" / "v0" / f"{ev}-lvk_residual_full.npz") \
        if (DATA_DIR / "runs" / "v0" / f"{ev}-lvk_residual_full.npz").exists() else None
    r1 = pipeline.load_residual(DATA_DIR / "runs" / f"{ev}-lvk_residual_full.npz")
    d1 = r1[ifo]
    fs, t0, gps = d1["fs"], d1["t0"], r1["gps"]
    if r0 is None:                     # the five original runs: v1.0 residual from the full run pickle
        from overtone.core import Decomposition
        dec = Decomposition.load(DATA_DIR / "runs" / f"{ev}-lvk_smart_filters.pkl")
        res0 = dec.residual(ifo)
    else:
        res0 = r0[ifo]["residual"].astype(float)
    if band is None:
        band = worst_band({ifo: {"fs": fs, "t0": t0, "residual": res0}}, None, ifo, gps)
    with h5py.File(rawf, "r") as f:
        raw = f["strain/Strain"][()]
        rs = float(f["meta/GPSstart"][()])
    n = len(d1["residual"])
    i0 = int(round((t0 - rs) * fs))
    raw = raw[i0:i0 + n].astype(float)
    t = t0 + np.arange(n) / fs - gps
    sel = np.abs(t) <= 60
    env = {"raw": band_env(raw, fs, *band), "residual v1.0": band_env(res0, fs, *band),
           "residual v1.1": band_env(d1["residual"].astype(float), fs, *band)}
    q = lambda e, a, b: float(np.sqrt(np.mean(e[(t > a) & (t < b)] ** 2)))
    res[f"{ev} {ifo}"] = {"band": band, **{k: {"rms_-60_-20": q(e, -60, -20), "rms_-16_12": q(e, -16, 12),
                                                 "rms_-4_1": q(e, -4, 1), "rms_20_60": q(e, 20, 60)}
                                             for k, e in env.items()}}
    for k, c, lw in (("raw", "k", 0.7), ("residual v1.0", "#d0702a", 0.8), ("residual v1.1", "#2a6fb0", 0.9)):
        ax.semilogy(t[sel][::128], env[k][sel][::128], color=c, lw=lw, label=k)
    ax.axvline(0, color="0.7", lw=0.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"{ev.split('_')[0]} {ifo}, {band[0]:.2f}–{band[1]:.2f} Hz", fontsize=8)
    ax.set_xlabel("t − merger [s]")
axes[0].set_ylabel("band envelope [strain]")
axes[0].legend(fontsize=6, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "lines.png", dpi=100)
(OUT / "lines.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
