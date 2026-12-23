import numpy as np, pickle, sys
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/lines")
from fom import sigma2, bns_range, efficiency
from s1_fom3_lite import smear
from mh import *
out = {}
for ifo in ["H1", "L1"]:
    V = {"v1.1 (run)": other(ifo) - tmpl("mains", ifo), "v1.2 (patch)": other(ifo) - np.load(f"T_v12_{ifo}.npy")}
    r = {}
    for lab, x in V.items():
        f, p = welch(x, 16.0); f64, p64 = welch(x, 64.0)
        r[lab] = dict(le={n: line_excess(f, p, 60 * n) for n in range(1, 21)}, br={n: band_ratio(f, p, 60 * n) for n in range(1, 21)},
                      s=np.sqrt(sigma2(f64, p64)), e=efficiency(f64, p64, smear(f64, p64, 4)), bns=bns_range(f64, p64), f64=f64, p64=p64, f=f, p=p)
    a, b = r["v1.1 (run)"], r["v1.2 (patch)"]
    print(ifo, "sigma %+.4f%%  4s-PSD %+.4f%%  BNS %.3f -> %.3f Mpc" % (100 * (b["s"] / a["s"] - 1), 100 * (b["s"] * b["e"] / (a["s"] * a["e"]) - 1), a["bns"], b["bns"]))
    print(ifo, "line excess v1.1 -> v1.2:", " ".join(f"{n}:{a['le'][n]:.2f}->{b['le'][n]:.2f}" for n in range(1, 21)))
    print(ifo, "band ratio  v1.1 -> v1.2:", " ".join(f"{n}:{a['br'][n]:.2f}->{b['br'][n]:.2f}" for n in range(1, 21)))
    out[ifo] = r
pickle.dump(out, open("p_score.pkl", "wb"))
