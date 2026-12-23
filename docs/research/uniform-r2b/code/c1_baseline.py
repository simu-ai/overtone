"""Part 1c, step 1: the slow phase error at L1 60 Hz with the edge-fixed fit. AM/PM spectra in the model frame,
held-out gap score; variant: each harmonic tracked on its own (does a shared grid phase cause the 3-60 mHz PM?)."""
import pickle
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa

if __name__ == "__main__":
    which = sys.argv[1:] or ["base", "solo"]
    for ifo in ("L1", "H1"):
        x = partial(ifo)
        gaps = gap_mask(len(x))
        for v in which:
            if v == "base":
                comp, seg, state, tpl = fit(ifo, x)
                _, _, sg, tg = fit(ifo, x, gaps=gaps)
                pickle.dump(state, open(SCR + f"cache/mains_fix_{ifo}.pkl", "wb"))
                np.save(SCR + f"cache/tpl_fix_{ifo}.npy", tpl)
                np.save(SCR + f"cache/tplgap_fix_{ifo}.npy", tg)
                pickle.dump(sg, open(SCR + f"cache/mainsgap_fix_{ifo}.pkl", "wb"))
                res, resg = x - tpl, x - tg
                for f0, n in ((60, 1), (120, 2), (180, 3)):
                    *_, s = ampm(res, tpl, ifo, f0, n, state)
                    print(ifo, v, f0, {k: round(float(val), 3) for k, val in s.items()}, flush=True)
                print(ifo, v, "gap score (Hz-eq, se, control):",
                      {k: tuple(round(float(u), 3) for u in val) for k, val in gap_score(resg, ifo, sg, gaps).items()},
                      flush=True)
            elif v == "solo":
                for hs in ((1,), (3,)):
                    st = {**mm.MainsComponent.default_settings(), "harmonics": hs}
                    comp, seg, state, tpl = fit(ifo, x, st, extra=False)
                    _, _, sg, tg = fit(ifo, x, st, gaps=gaps, extra=False)
                    pickle.dump(state, open(SCR + f"cache/mains_solo{hs[0]}_{ifo}.pkl", "wb"))
                    f0, n = 60 * hs[0], hs[0]
                    *_, s = ampm(x - tpl, tpl, ifo, f0, n, state)
                    print(ifo, v, hs, f0, {k: round(float(val), 3) for k, val in s.items()}, flush=True)
                    print(ifo, v, hs, "gap score:", {k: tuple(round(float(u), 3) for u in val)
                                                     for k, val in gap_score(x - tg, ifo, sg, gaps, ((f0, n),)).items()},
                          flush=True)
