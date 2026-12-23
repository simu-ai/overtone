import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
def quarters():
    x = load("L1", "res"); out = []
    for t0 in (0, 960, 1920, 2880):
        a, b = int(t0 * FS), int((t0 + 960) * FS)
        f, t, P = stft(x[a:b], 50.0, step=25.0); g = good(t + t0, 25, guard=32)
        s = np.median(P[g], 0) / np.log(2)
        m = ((f >= 52) & (f < 57)) | ((f >= 61.5) & (f < 63.5)); fl = np.exp(np.polyval(np.polyfit(f[m], np.log(s[m]), 1), f))
        k = (f > 55) & (f < 61); out.append((t0, f[k], (s / fl)[k]))
    return out
