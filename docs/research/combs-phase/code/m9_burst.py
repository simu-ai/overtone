"""Signal safety: a hard-edged loud noise burst inside the protected window (-3 ... +0.5 s) must not change the fit."""
import numpy as np, pickle
from pc import *
import ptc
x = partial_residual()
yd, ud = np.load(SCR / "yd.npy"), np.load(SCR / "ud.npy")
x2 = x.copy(); i0, i1 = int((GPS - 3 - T0) * FS), int((GPS + 0.5 - T0) * FS)
x2[i0:i1] += 1e-17 * np.random.default_rng(5).standard_normal(i1 - i0)
yd2, ud2 = prep_white_dec(x2)
print("prepared data identical to the bit:", np.array_equal(yd, yd2), np.array_equal(ud, ud2))
w = 2 * np.pi * np.arange(8, 31) * D0
S2 = float(np.var(yd[ud & (TD > 100) & (TD < 3700)]))
kw = dict(nb=32, f_mod=SB, q=1e-7, ds=4.0, sigma2=S2)
s1 = ptc.fit(yd, ud, TD, w, **kw); s2 = ptc.fit(yd2, ud2, TD, w, **kw)
same = all(np.array_equal(getattr(s1, f), getattr(s2, f)) for f in ("a", "tau_p", "g_p", "tau_s"))
print("states identical to the bit:", same, "; max |template diff|:", np.abs(ptc.template(s1, TD) - ptc.template(s2, TD)).max())
# in-painting across the protected window: tau_s knots inside it are set by the prior (straight line)
j = (TD > PROT[0] - 10) & (TD < PROT[1] + 10)
tau, G = ptc._interp(s1, TD[j])
print("tau(t) around the protected window [ms] (every 1 s):", np.round(1e3 * tau[::256], 2).tolist())
