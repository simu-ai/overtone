"""Non-lattice significant 0.1 Hz-grid teeth: nearest catalogued line, and half-hour consistency (amplitude in
first vs second half, in noise sd)."""
import numpy as np, pickle
from wcv import *
from s1_teeth import CAT, clean_mask
s = pickle.load(open(SCR / "teeth_L1_0.1.pkl", "rb"))
yw, u = get_white("L1")
ab = s["ab"]; nn = (ab[:, 0] >= 0) & (ab[:, 1] >= 0)
sel = np.where(s["sig"] & ~nn)[0]
h1 = u.copy(); h1[N // 2:] = False; h2 = u.copy(); h2[:N // 2] = False
a1, _, _ = comb_amps(yw, h1, 10.0, 0.0, 2000.0); a2, _, _ = comb_amps(yw, h2, 10.0, 0.0, 2000.0)
af, _, _ = comb_amps(yw, u, 10.0, 0.0, 2000.0)
L = CAT[CAT.ifo == "L1"]
for i in sel:
    f = s["f"][i]; k = s["k"][i]; j = np.argmin(np.abs(L.f.values - f)); r = L.iloc[j]
    sd = np.sqrt(2 / h1.sum())
    print(f"{f:8.1f} ({ab[i,0]},{ab[i,1]}) Z {s['Z'][i]:7.0f} | halves |a| {abs(a1[k])/sd:6.1f} {abs(a2[k])/sd:6.1f} sd, "
          f"|a1-a2| {abs(a1[k]-a2[k])/sd/np.sqrt(2):5.1f} sd | nearest line {r.f:.4f} ({1e3*(r.f-f):+.1f} mHz) {r.family[:30]} / {r['class']}")
for nm, m in (("lattice", s["sig"] & nn), ("non-lattice", s["sig"] & ~nn)):
    k = s["k"][m]; sd = np.sqrt(2 / h1.sum()); d = np.abs(a1[k] - a2[k]) / sd / np.sqrt(2)
    print(nm, "teeth", m.sum(), "median half-to-half change", np.median(d).round(1), "sd; fraction > 5 sd", np.mean(d > 5).round(2))
