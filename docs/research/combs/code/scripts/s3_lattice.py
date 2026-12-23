"""Map significant 0.1 Hz grid lines to the (a, b) lattice a*22.7 + b*25.6 (smallest |a|+|b|)."""
import numpy as np, pickle
from cl import *
def ab(m):  # 227 a + 256 b = m (m = 10 f)
    inv = pow(227, -1, 256); a0 = (m * inv) % 256; b0 = (m - 227 * a0) // 256
    best = None
    for t in range(-3, 4):
        a, b = a0 + 256 * t, b0 - 227 * t
        if best is None or abs(a) + abs(b) < abs(best[0]) + abs(best[1]): best = (a, b)
    return best
if __name__ == "__main__":
    s = pickle.load(open(SCR / "teeth_L1_0.1.pkl", "rb"))
    m = np.rint(s["f"] * 10).astype(int)
    AB = np.array([ab(int(x)) for x in m]); order = np.abs(AB).sum(1)
    s["ab"] = AB; s["order"] = order
    sig = s["sig"]
    print("significant clean:", sig.sum())
    for o in range(1, 31):
        sel = s["clean"] & (order == o)
        if sel.sum() == 0: continue
        print(f"order {o:2d}: {sel.sum():4d} clean lattice lines, {np.sum(sel & sig):3d} significant, sum(Z-1) non-sig = {np.sum(s['Z'][sel & ~sig] - 1):7.1f} (sd {np.sqrt(np.sum(sel & ~sig)):.1f})",
              "sig:", [(tuple(AB[i]), s['f'][i], int(s['Z'][i])) for i in np.where(sel & sig)[0]][:8])
    hi = sig & (order > 30)
    print("significant with order > 30:", [(round(s['f'][i], 1), tuple(AB[i]), int(s['Z'][i])) for i in np.where(hi)[0]])
    pickle.dump(s, open(SCR / "teeth_L1_0.1.pkl", "wb"))
