"""Summary tables for the report from cache/eval.pkl."""
import pickle, sys
import numpy as np, pandas as pd
from r2common import *

ev = pickle.load(open(SCR + "cache/eval.pkl", "rb"))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
for ifo in sys.argv[1:] or ev:
    d = ev[ifo]["table"].copy()
    d["after_best"] = [r[f"after_{r.best}"] for _, r in d.iterrows()]
    d["after_a"] = [r[f"after_{r.a}"] for _, r in d.iterrows()]
    print(f"== {ifo}: {len(d)} bands, {sum(len(m) for m in d.modes)} modes")
    for v, g in d.groupby("violin"):
        cols = ["before", "after_best", "after_L", "after_C", "after_Cg", "after_Fg", "after_F", "after_a"]
        s = g[cols].clip(lower=0).sum()
        print(f"  {'violin' if v else 'other '}: n={len(g)}  " + "  ".join(f"{c}={s[c]:.4g}" for c in cols))
        print("     best kind counts:", g.best.value_counts().to_dict(), " gate passed:", int((g.a == "Fg").sum()), "/", len(g))
        gp = g[g.a == "Fg"]
        if len(gp):
            cc = np.array([complex(x) for x in gp.gate_c])
            print(f"     gate couplings (passed): |c| median {np.median(np.abs(cc)):.2f}, IQR {np.percentile(np.abs(cc), 25):.2f}-{np.percentile(np.abs(cc), 75):.2f}; arg median {np.degrees(np.median(np.angle(cc))):.0f} deg")
    nv = d[~d.violin].sort_values("before", ascending=False)
    print(nv[["fc", "m", "best", "before", "after_best", "after_L", "after_C", "after_Cg", "after_F", "modes", "gamma_mHz", "power"]].round(3).to_string())
    v = d[d.violin].sort_values("before", ascending=False).head(12)
    print(v[["fc", "fsd", "m", "best", "a", "gate_p", "before", "after_best", "after_C", "after_Cg", "after_Fg", "after_F", "sec"]].round(3).to_string())
    print("  total fit time (kinds stage, s):", round(d.sec.sum()))
    for k in ("before", "best", "ho", "C", "a"):
        e = ev[ifo][k]
        print(f"  {k:7s} bands +{e['exc_bands_pos']:.4g}/{e['exc_bands_neg']:.3g}  " + "  ".join(
            f"{lo}-{hi}: exc {e[f'exc_{lo}_{hi}']:.4g} sig {e[f'sig_{lo}_{hi}']} z10 {e[f'z10_{lo}_{hi}']:.3g}" for lo, hi in ((15, 60), (60, 300), (300, 1000), (1000, 2000)))
              + f"  sigma {e['sigma']:.6g} ({e['sigma_floor']:.6g} floor-clipped)  BNS {e['bns']:.4g} ({e['bns_floor']:.4g})")
        print("        inventory:", e["inv"]["sum"].round(3).to_dict())
