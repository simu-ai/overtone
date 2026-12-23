"""Control combs (same spacing, offset shifted by a non-special fraction of the spacing) to calibrate the
sub-threshold statistic sum(Z-1) over clean, individually non-significant teeth."""
import numpy as np, pickle, sys
from s1_teeth import *
FR = (0.23, 0.37, 0.61, 0.79)
out = {}
for name in sys.argv[1:]:
    ifo, D, d, fmin, fam = COMBS[name]
    y, u = get_prep(ifo)
    s = pickle.load(open(SCR / f"teeth_{name}.pkl", "rb"))
    real = (s["Z"][s["clean"] & ~s["sig"]] - 1).sum(); nreal = (s["clean"] & ~s["sig"]).sum()
    ctl = []
    for fr in FR:
        c = teeth_stats(y, u, D, d + fr * D, fmin)
        cm = clean_mask(ifo, c["f"], fam); sig = (c["Z"] > s["thr"]) & cm
        sub = cm & ~sig
        ctl.append(((c["Z"][sub] - 1).sum(), sub.sum(), sig.sum()))
    out[name] = (real, nreal, ctl)
    print(name, f"real sum(Z-1)={real:.1f} over {nreal}; controls (sum, n, n_sig):", [(round(a, 1), b, c) for a, b, c in ctl])
pickle.dump(out, open(SCR / f"control_{'_'.join(sys.argv[1:])}.pkl", "wb"))
