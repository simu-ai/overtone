"""Is the 37.7 s modulation stable over the hour? Modulation fold (32 bins) per quarter; tau_j, |g_j| per quarter,
chi2 of the quarter's bins against the all-hour profile vs against a flat (unmodulated) profile."""
import numpy as np, pickle
from m3_modscan import *
tau_all, g_all, c0, c1, v = modfold(SB, 32)
print(f"all: chi2 {c0:.0f} -> {c1:.0f}")
res = {"all": (tau_all, g_all)}
for qi in range(4):
    sel = (TD >= qi * 960) & (TD < (qi + 1) * 960)
    tau, g, c0, c1, v = modfold(SB, 32, sel)
    res[qi] = (tau, g)
    d = tau - tau_all
    print(f"quarter {qi}: chi2 fixed {c0:.0f} -> delay+gain {c1:.0f} (32 bins x 23 teeth = 736); "
          f"rms(tau_q - tau_all) {1e3*np.std(d):.2f} ms vs rms(tau_all) {1e3*np.std(tau_all):.2f} ms; "
          f"corr(tau_q, tau_all) {np.corrcoef(tau, tau_all)[0,1]:.2f}; corr(|g_q|,|g_all|) {np.corrcoef(abs(g), abs(g_all))[0,1]:.2f}; "
          f"bin of min tau {np.argmin(tau)} (all: {np.argmin(tau_all)})")
pickle.dump(res, open(SCR / "quarters.pkl", "wb"))
