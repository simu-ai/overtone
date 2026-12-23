"""Figure 3: (a) H1 40.94/41.01 Hz and (b) a violin band: envelope spectra before / after with the fitted model
spectrum; (c) the H1 40.9 Hz envelope around the merger: data, smoothed template and its +-1 sigma band inside the
protected window (+ guard), from the component run of s4_inject.py."""
import pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r2common import *
from s1_clusters import guard_miss
from s2_run import work_spectrum, cluster_input, env_gain
from resonance.fit import smooth, _longest_run

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (ifo, fc0, kind_note) in zip(axes[:2], (("H1", 40.93, ""), ("H1", 994.57, ""))):
    st = pickle.load(open(SCR + f"cache/run_{ifo}.pkl", "rb"))
    ev = pickle.load(open(SCR + "cache/eval.pkl", "rb"))[ifo]["table"]
    c = min(st["clusters"], key=lambda c: abs(c["fc"] - fc0))
    row = ev.iloc[int(np.argmin(np.abs(ev.fc - c["fc"])))]
    r = st[("kinds", c["j0"])]
    f = r["prod"][row.best]
    Xw = work_spectrum(ifo, np.load(SCR + f"cache/template_{ifo}_sweep1.npy"))
    y = cluster_input(Xw, st[("Z", 1)].get(c["j0"]), c, ifo)
    t = np.arange(len(y)) / c["fsd"]
    miss = guard_miss(t, c["fsd"])
    g = env_gain(ifo, t)
    s, V, ll, _ = smooth(f, y, miss, g=g)
    a, b = _longest_run(~miss)
    nfft = b - a
    w = np.hanning(nfft)
    nu = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / c["fsd"]))
    for x, lab, col, lw in ((y, "before", "0.55", 0.6), (y - s, "after", COL[ifo], 0.6)):
        P = np.abs(np.fft.fftshift(np.fft.fft(x[a:b] * w))) ** 2 / np.sum(w ** 2) / c["fsd"]
        Pk = np.convolve(P, np.ones(9) / 9, "same")
        ax.semilogy(nu + c["fc"], Pk, color=col, lw=lw, label=lab)
    # model spectral density of the Lorentzian parts (+ white R), Hz-eq per Hz
    mod = np.full_like(nu, f.R / c["fsd"])
    for v, gm, pw in zip(f.nu, f.gamma, f.power):
        if gm > 0:
            mod += pw * (gm / 2) / np.pi / ((nu - v) ** 2 + (gm / 2) ** 2)
    ax.semilogy(nu + c["fc"], mod, color="k", lw=0.8, ls="--", label=f"model ({row.best}: Lorentzian parts + R)")
    span = 0.2 if fc0 < 100 else 0.45
    lo_, hi_ = f.nu.min() + c["fc"] - span / 2, f.nu.max() + c["fc"] + span / 2
    ax.set_xlim(lo_, hi_)
    ax.set_ylim(0.1 * f.R / c["fsd"], None)
    ax.set_xlabel("frequency [Hz]"); ax.set_ylabel("envelope PSD [Hz-eq / Hz] (9-bin mean)")
    ax.set_title(f"{ifo} band {c['fc']:.2f} Hz: {len(f.nu)} modes, kind {row.best}", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
inj = pickle.load(open(SCR + "cache/inject.pkl", "rb"))
b = min(inj["st0"].bands, key=lambda b: abs(b.j0 / T - 40.93))
te = np.arange(len(b.envelope)) / b.fsd
X = spectrum("H1")
from resonance.band import extract
y = extract(X, N, FS, b.j0, b.fsd) / b.scale
k = np.abs(te - TC) < 90
ax = axes[2]
miss = np.abs(te - TC) < 20
ax.plot(te[k & ~miss] - TC, np.real(y[k & ~miss]), ".", ms=2.5, color="0.5", label="data envelope (real part)")
ax.plot(te[k] - TC, np.real(b.envelope[k]), color=COL["H1"], lw=1, label="smoothed template")
sd = np.sqrt(b.variance[k] / 2)
ax.fill_between(te[k] - TC, np.real(b.envelope[k]) - sd, np.real(b.envelope[k]) + sd, color=COL["H1"], alpha=0.25,
                lw=0, label="+-1 sigma (posterior)")
ax.axvspan(PROT[0] - TC, PROT[1] - TC, color="0.85", label="protected window")
ax.set_xlabel("time from merger [s]"); ax.set_ylabel("Re envelope [sqrt(Hz-eq)]")
ax.set_title("H1 40.9 Hz band at the merger: prediction across window + guard", fontsize=9)
ax.legend(fontsize=7, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT + "fig3_examples.png", dpi=90)
