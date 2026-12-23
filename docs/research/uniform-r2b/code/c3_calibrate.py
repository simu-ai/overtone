"""Part 1c, step 3: ML retune of the shared tracker's wobble prior (sigma, ell, slow sigma, slow tau) with the
edge-fixed band-limit (MainsComponent.calibrate, Nelder-Mead on the tracker log-likelihood)."""
import json
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa

if __name__ == "__main__":
    out = {}
    for ifo in sys.argv[1:] or ("L1", "H1"):
        comp = mm.MainsComponent()
        seg = segment(ifo, partial(ifo))
        t0 = time.time()
        new = comp.calibrate([seg], maxiter=120)
        out[ifo] = {k: new[k][ifo] for k in ("sigma", "ell", "slow")}
        print(ifo, f"{time.time() - t0:.0f} s", "old", {k: comp.settings[k][ifo] for k in ("sigma", "ell", "slow")},
              "new", out[ifo], flush=True)
        json.dump(out, open(SCR + f"cache/calib_{ifo}.json", "w"))
