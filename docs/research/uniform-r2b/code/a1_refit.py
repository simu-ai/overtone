"""Part 1a, step 1: refit the mains component (current src, v1.2) on raw - other templates; check it reproduces
the snapshot template; tabulate the edge residue (16 s blocks) of the snapshot residual at the mains lines."""
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r2b import *  # noqa
from overtone.models.mains.model import MainsComponent

LINES = {"H1": ((60, 1), (120, 2), (180, 3)), "L1": ((60, 1), (120, 2), (180, 3))}

if __name__ == "__main__":
    st = states()
    for ifo in ("H1", "L1"):
        x = partial(ifo)
        seg = segment(ifo, x)
        comp = MainsComponent()
        t0 = time.time()
        state = comp.fit(seg)
        tpl = comp.template(state, seg)
        print(ifo, f"fit+template {time.time() - t0:.0f} s; |tpl - snapshot| / |snapshot| =",
              np.linalg.norm(tpl - get(ifo, "mains")) / np.linalg.norm(get(ifo, "mains")), flush=True)
        pickle.dump(state, open(SCR + f"cache/mains_v12_{ifo}.pkl", "wb"))
        res = x - tpl
        for f0, n in LINES[ifo]:
            tb, b, g = line_blocks(res, ifo, f0, n, state.phase_at)
            pos = np.clip(b[g], 0, None)
            edge = (tb[g] < 64) | (tb[g] > 3840 - 64)
            o = np.argsort(b[g])[::-1][:6]
            _, bc, _ = line_blocks(res, ifo, f0 + 1.5)
            print(f"     control {f0+1.5} Hz: mean {bc[g].mean():.3f}, edge blocks", np.round(bc[g][[0, 1, 2, 3, -4, -3, -2, -1]], 2))
            print(f"  {ifo} {f0} Hz: hour-mean excess {b[g].mean():.4f} Hz-eq; edge-64s share of positive excess "
                  f"{pos[edge].sum() / pos.sum():.2f}; top blocks", [(int(tb[g][i]), round(b[g][i], 1)) for i in o])
