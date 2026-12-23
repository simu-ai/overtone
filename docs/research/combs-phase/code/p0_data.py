"""Cache the partial residual (L1 res minus the prototype's other combs), the prototype 1.9464 template, and the
whitened decimated data with only the protected window removed."""
import numpy as np, time, pickle
from pc import *
t0 = time.time()
x = partial_residual()
yd, ud = prep_white_dec(x)
np.save(SCR / "yd.npy", yd); np.save(SCR / "ud.npy", ud)
print("prep", time.time() - t0, "used", ud.mean())
q = (ud) & (TD > 100) & (TD < 3700)
print("var of whitened decimated data (expect ~1/Q = %.4f): %.4f, robust %.4f" % (1 / Q, yd[q].var(), (1.4826 * np.median(np.abs(yd[q]))) ** 2))
st = pickle.load(open(SCR / "proto19_state_L1.pkl", "rb"))
for c in st.combs:
    print(c.name, c.offset, "k:", c.k.tolist())
