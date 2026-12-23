"""Score: per-harmonic line excess and band ratio, and sigma(36+36) gain, for residual variants."""
import numpy as np, pickle, sys
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/lines")
from fom import sigma2, bns_range
from s1_fom3_lite import smear
from mh import *
out = {}
for ifo in ["H1", "L1"]:
    base = other(ifo) - tmpl("mains", ifo)
    T_new = np.load(f"T_new_{ifo}.npy"); T_nuis = np.load(f"T_nuis_{ifo}.npy"); T123 = np.load(f"T_123cv_{ifo}.npy")
    # check: CV-knot 1-3 refit vs the run's template
    print(ifo, "rms(run mains) %.3e  rms(T123cv - run mains) %.3e" % (np.std(tmpl("mains", ifo)), np.std(T123 - tmpl("mains", ifo))))
    V = {"raw-ish (other)": other(ifo), "current": base, "+ harmonics 4-20": base - T_new,
         "+ harmonics + fixed 60n nuisance": base - T_new - T_nuis, "CV knots 1-3 + harmonics": other(ifo) - T123 - T_new}
    res = {}
    for lab, x in V.items():
        f, p = welch(x, 16.0)
        f64, p64 = welch(x, 64.0)
        le = {n: line_excess(f, p, 60 * n) for n in range(1, 21)}
        br = {n: band_ratio(f, p, 60 * n) for n in range(1, 21)}
        s = np.sqrt(sigma2(f64, p64)); s4 = s * 0  # filled below
        res[lab] = dict(le=le, br=br, f64=f64, p64=p64)
        print(ifo, f"{lab:34s}", " ".join(f"{n}:{le[n]:.2f}/{br[n]:.2f}" for n in range(1, 21)), flush=True)
    from fom import efficiency
    P0 = res["current"]["p64"]; f64 = res["current"]["f64"]; s0 = np.sqrt(sigma2(f64, P0)); e0 = efficiency(f64, P0, smear(f64, P0, 4))
    for lab in res:
        P = res[lab]["p64"]; s = np.sqrt(sigma2(f64, P)); e = efficiency(f64, P, smear(f64, P, 4))
        res[lab]["sigma_pct"] = 100 * (s / s0 - 1); res[lab]["sigma4_pct"] = 100 * (s * e / (s0 * e0) - 1)
        res[lab]["bns"] = bns_range(f64, P)
        print(ifo, f"{lab:34s} sigma {res[lab]['sigma_pct']:+.4f}%  4s-PSD {res[lab]['sigma4_pct']:+.4f}%  BNS {res[lab]['bns']:.3f} Mpc")
    for lab in res: res[lab].pop("p64"); res[lab].pop("f64")
    out[ifo] = res
pickle.dump(out, open("s6_score.pkl", "wb"))
