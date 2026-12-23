"""Part 1c, step 5: does the ML-retuned wobble prior (c3_calibrate.py, edge-fixed data) change the fit? Slow PM at
the harmonics and the held-out gap score, against the default prior."""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa

if __name__ == "__main__":
    for ifo in sys.argv[1:] or ("L1",):
        cal = json.load(open(SCR + f"cache/calib_{ifo}.json"))[ifo]
        base = mm.MainsComponent.default_settings()
        new = {**base, **{k: {**base[k], ifo: (tuple(cal[k]) if k == "slow" else cal[k])} for k in ("sigma", "ell", "slow")}}
        x = partial(ifo)
        gaps = gap_mask(len(x))
        for tag, s in (("default", None), ("ML", new)):
            comp, seg, state, tpl = fit(ifo, x, s)
            _, _, sg, tg = fit(ifo, x, s, gaps=gaps)
            gs = gap_score(x - tg, ifo, sg, gaps)
            line = []
            for f0, n in ((60, 1), (120, 2), (180, 3)):
                *_, sm = ampm(x - tpl, tpl, ifo, f0, n, state)
                line.append(f"{f0}: slowPM {sm['slowPM']:.3f} slowAM {sm['slowAM']:.3f} gap {gs[f0][0]:.3f}+-{gs[f0][1]:.3f}")
            print(ifo, tag, f"loglik {state.loglik:.1f} |", " | ".join(line), flush=True)
