"""Do the tracked model's periodic delay/gain reproduce the measured sidebands? Per tooth, |sideband m| / |main| of the
data (hour DFT) vs of the tracked template (full-data fit), m = -2..+2; correlation across teeth."""
import numpy as np
from scipy.signal import czt
from pc import *
yd = np.load(SCR / "yd.npy"); ud = np.load(SCR / "ud.npy")
K = np.arange(8, 31)
def amps(x, d):
    z = np.where(ud, x, 0.0)
    A = czt(z, m=31, w=np.exp(-2j * np.pi * D0 / FD), a=np.exp(2j * np.pi * d / FD))
    return 2 * A[K] / ud.sum()
for spec in ("both:32:1e-7:4", "per:32"):
    m_ = np.load(SCR / f"tmpl_{spec}.npy")
    a0d, a0m = amps(yd, 0), amps(m_, 0)
    strong = np.abs(a0d) ** 2 > 30 * np.median(np.abs(amps(yd, 0.4)) ** 2)
    print(f"{spec}: {strong.sum()} strong teeth")
    for m in (-2, -1, 1, 2):
        rd, rm = np.abs(amps(yd, m * SB))[strong] / np.abs(a0d[strong]), np.abs(amps(m_, m * SB))[strong] / np.abs(a0m[strong])
        print(f"  m={m:+d}: median ratio data {np.median(rd):.2f}, template {np.median(rm):.2f}; corr across teeth {np.corrcoef(rd, rm)[0,1]:.2f}; "
              f"corr(ratio_template, k) {np.corrcoef(rm, K[strong])[0,1]:.2f}")
