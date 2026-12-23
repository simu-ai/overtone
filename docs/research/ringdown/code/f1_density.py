"""Figure 1: ringdown SNR^2 density per Hz (n=0, n=1) over the PSD with and without the line models, 200-350 Hz."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r1_fraction import QN, SCR
z = np.load(SCR + "psd.npz"); f = z["f"]
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
k = (f > 200) & (f < 350)
for a, ifo in zip(ax, ("H1", "L1")):
    a.semilogy(f[k], np.sqrt(z[f"{ifo}_lines in"][k]), color="0.6", lw=0.7, label="ASD, data − signal (lines in)")
    a.semilogy(f[k], np.sqrt(z[f"{ifo}_lines out"][k]), color="C0", lw=0.7, label="ASD, full residual (line models removed)")
    a.set_ylabel(f"{ifo} ASD [1/√Hz]")
    b = a.twinx()
    for n, (f0, tau) in QN.items():
        H2 = 1 / ((2 * np.pi * (f - f0)) ** 2 + tau ** -2)
        d = H2 / z[f"{ifo}_floor"]; d = d / np.sum(d[(f > 20) & (f < 2000)] * (f[1] - f[0]))
        b.plot(f[k], d[k] * 100, color=["C3", "C1"][n], lw=1.5, label=f"(2,2,{n}) {f0:.0f} Hz, τ {tau*1e3:.1f} ms")
    b.set_ylabel("ringdown SNR² density [%/Hz]"); b.set_ylim(0, None)
    if ifo == "H1":
        h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
ax[1].set_xlabel("frequency [Hz]  (64 s Welch, 1/64 Hz bins)")
fig.suptitle("GW150914 ringdown band: lines are 1/64 Hz wide, the ringdown ~80 Hz (n=0) / ~240 Hz (n=1)", fontsize=10)
fig.tight_layout(); fig.savefig("/Users/thijs/Projects/overtone/docs/research/ringdown/f1_density.png", dpi=110)
