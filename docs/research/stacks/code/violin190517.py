"""Step 0: GW190517 H1 504.8 Hz line -- raw strain vs residual vs model (raw - residual) amplitude tracks.

uv run python docs/research/stacks/code/violin190517.py <raw H1 hdf5>"""
import json
import sys
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from overtone import pipeline
from overtone.data import DATA_DIR

OUT = __file__.rsplit("/code/", 1)[0]
name = "GW190517_055101"
r = pipeline.load_residual(DATA_DIR / "runs" / f"{name}-lvk_residual_full.npz")
d = r["H1"]
fs, t0, gps = d["fs"], d["t0"], r["gps"]
with h5py.File(sys.argv[1], "r") as f:
    raw = f["strain/Strain"][()]
    rs = float(f["meta/GPSstart"][()])
i0 = int(round((t0 - rs) * fs))
n = len(d["residual"])
raw = raw[i0:i0 + n].astype(np.float64)
res = d["residual"].astype(np.float64)
clean = d["clean"].astype(np.float64)
tpl = d["template"].astype(np.float64)
model = raw - clean          # known-noise model (all noise components)
print("raw finite", np.isfinite(raw).all(), "check raw-res-model-tpl", np.nanstd(raw - res - model - tpl) / np.nanstd(raw))
t = t0 + np.arange(n) / fs - gps


def band_env(x, f0, f1):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < f0) | (f > f1)] = 0
    a = np.fft.irfft(X, len(x))
    # analytic envelope
    Y = np.fft.fft(a)
    h = np.zeros(len(a)); h[0] = 1; h[1:len(a) // 2] = 2; h[len(a) // 2] = 1
    return np.abs(np.fft.ifft(Y * h))


def spec(x, k, f0=500, f1=510, T=64):
    m = (np.abs(t) <= T / 2) if k == "on" else ((t > 100) & (t < 100 + T))
    seg = x[m] * np.hanning(m.sum())
    F = np.fft.rfftfreq(len(seg), 1 / fs)
    P = np.abs(np.fft.rfft(seg)) ** 2
    s = (F >= f0) & (F <= f1)
    return F[s], P[s]


band = (504.3, 505.3)
env = {k: band_env(v, *band) for k, v in [("raw", raw), ("residual", res), ("model", model)]}
sel = np.abs(t) <= 60
dec = 256
out = {"band": band}
for k, e in env.items():
    q = lambda a, b: float(np.sqrt(np.mean(e[(t > a) & (t < b)] ** 2)))
    out[k] = {"rms_-60_-20": q(-60, -20), "rms_-4_1": q(-4, 1), "rms_-16_12": q(-16, 12), "rms_20_60": q(20, 60)}
print(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for k, c in [("raw", "k"), ("model", "C1"), ("residual", "C3")]:
    ax[0].semilogy(t[sel][::dec], env[k][sel][::dec], c, lw=0.8, label=k)
ax[0].axvspan(-4, 1, color="0.85", label="protected")
ax[0].axvspan(-16, 12, color="C0", alpha=0.08, label="gated (H1)")
ax[0].set_xlabel("t − merger [s]"); ax[0].set_ylabel("504.3–505.3 Hz envelope [strain]")
ax[0].legend(fontsize=7, loc="lower left"); ax[0].set_title("GW190517 H1: violin line, raw vs model vs residual", fontsize=9)
for k, c in [("raw", "k"), ("residual", "C3")]:
    F, P = spec(raw if k == "raw" else res, "on")
    ax[1].semilogy(F, P, c, lw=0.7, label=f"{k}, ±32 s")
F, P = spec(raw, "off"); ax[1].semilogy(F, P, "0.6", lw=0.7, label="raw, +100…+164 s")
F, P = spec(res, "off"); ax[1].semilogy(F, P, "C3", alpha=0.4, lw=0.7, label="residual, +100…+164 s")
ax[1].set_xlim(503, 507); ax[1].set_xlabel("f [Hz]"); ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/violin190517.png", dpi=110)
json.dump(out, open(f"{OUT}/violin190517.json", "w"), indent=1)
