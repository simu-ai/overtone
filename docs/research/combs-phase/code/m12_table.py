"""Table of the one-window prediction test (64 windows): predicted gain, full-data gain, paired difference vs the
v0.2 prototype and vs the chosen tracked model with its noise sd 2 sqrt(sigma^2 |m1 - m2|^2)."""
import numpy as np, pickle, glob
from pc import *
yd = np.load(SCR / "yd.npy"); s2 = Q * np.var(yd)
R = {p.split("inwin64_")[1][:-4]: pickle.load(open(p, "rb")) for p in glob.glob(str(SCR / "inwin64_*.pkl"))}
def paired(a, b):
    d = R[a]["acc"][:, 0].sum() - R[b]["acc"][:, 0].sum()
    sd = 2 * np.sqrt(s2 * Q * sum(np.sum((x[0] - y[0]) ** 2) for x, y in zip(R[a]["inter"], R[b]["inter"])))
    wins = np.mean(R[a]["acc"][:, 0] > R[b]["acc"][:, 0])
    return d, sd, wins
order = ["fixed", "proto", "proto3", "slow:1e-7:4", "per:32", "bothng:32:1e-7:4", "both:32:3e-8:4", "both:32:1e-7:4",
         "both:32:3e-7:4", "both:16:1e-7:4", "both:64:1e-7:4", "both:32:1e-7:8", "comp:32:1e-7:4"]
print(f"{'model':18s} {'pred':>7s} {'full':>7s} {'pred/full':>9s} {'vs v0.2 (sd) [frac windows better]':>36s} {'vs both:32:1e-7:4 (sd)':>24s}")
for k in order:
    if k not in R: continue
    a = R[k]["acc"].sum(0)
    d1, s1, w1 = paired(k, "proto"); d2, s2_, w2 = paired(k, "both:32:1e-7:4")
    print(f"{k:18s} {a[0]:7.1f} {a[1]:7.1f} {a[0]/a[1]:9.2f} {d1:+10.1f} ({s1:5.1f}) [{w1:.2f}] {d2:+14.1f} ({s2_:5.1f})")
