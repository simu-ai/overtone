"""Figure 2: recovered ringdown frequency, 99 injections (SNR 8) per detector: each line-handling variant vs b."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/ringdown/"
fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
for a, ifo in zip(ax, ("H1", "L1")):
    R = np.load(SCR + f"inj_{ifo}_8.npy"); fb = R[:, 6]
    a.plot([150, 400], [150, 400], color="0.7", lw=0.8)
    a.scatter(fb, R[:, 3], s=10, color="C1", label="a: violins left in, own PSD")
    a.scatter(fb, R[:, 0], s=10, color="C2", marker="x", label="c: no line models, own PSD")
    a.scatter(fb, R[:, 9], s=12, color="C3", marker="^", label="a with b's PSD (lines unknown to PSD)")
    a.axhline(248.37, color="k", lw=0.6, ls=":"); a.axvline(248.37, color="k", lw=0.6, ls=":")
    a.set_xlabel("f̂, b: all line models (incl. resonance) [Hz]"); a.set_ylabel("f̂, variant [Hz]"); a.set_title(ifo)
    a.set_xlim(150, 400); a.set_ylim(150, 400)
ax[0].legend(fontsize=7, loc="upper left")
fig.suptitle("(2,2,0) injections, SNR 8, f = 248.4 Hz, τ = 4.06 ms: same noise, different line handling", fontsize=10)
fig.tight_layout(); fig.savefig("/Users/thijs/Projects/overtone/docs/research/ringdown/f2_inject.png", dpi=100)
