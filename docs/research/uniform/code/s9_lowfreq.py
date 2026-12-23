"""Is the heavy-tailed 15-60 Hz (and L1 60-300 Hz) excess driven by slow motion (scattered-light up-conversion)?
Correlate line-masked band power per 16 s with the low-frequency strain (0.04-0.45 Hz rms and its velocity)."""
import sys
import numpy as np
from scipy.signal import decimate, butter, sosfiltfilt
from scipy.stats import spearmanr
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

for ifo in ("H1", "L1"):
    raw = load(ifo, "raw")
    xd = decimate(decimate(decimate(decimate(raw, 8, ftype="fir"), 8, ftype="fir"), 8, ftype="fir"), 8, ftype="fir")
    s = sosfiltfilt(butter(4, [0.04, 0.45], btype="band", fs=1.0, output="sos"), xd)
    v = np.gradient(s)
    f, t, Z = normalised(load(ifo, "res"), 4.0)
    tt = t
    m = Z.mean(0); line = m > 1.3; line = line | np.roll(line, 1) | np.roll(line, -1)
    for band in ((15, 30), (30, 60), (60, 120), (120, 300)):
        k = (f >= band[0]) & (f < band[1]) & ~line
        B = Z[:, k].mean(1)
        # 16 s blocks (4 columns); witness per block
        nb = len(B) // 4
        Bb = B[: nb * 4].reshape(nb, 4).mean(1); tb = tt[: nb * 4].reshape(nb, 4).mean(1)
        ss = np.array([np.sqrt(np.mean(s[int(a - 8): int(a + 8)] ** 2)) for a in tb])
        vv = np.array([np.max(np.abs(v[int(a - 8): int(a + 8)])) for a in tb])
        ok = (tb > 64) & (tb < 3840 - 64)
        r1, p1 = spearmanr(Bb[ok], ss[ok]); r2, p2 = spearmanr(Bb[ok], vv[ok])
        # 16-s band power autocorrelation at lag 1..3 blocks: slow drifts?
        x = Bb[ok] - Bb[ok].mean()
        ac = [np.sum(x[:-L] * x[L:]) / np.sum(x * x) for L in (1, 4, 16)]
        print(f"{ifo} {band}: band-power rms per 16 s {100*np.std(Bb[ok]):.1f}% ; rho(lowfreq strain rms) {r1:.2f} (p {p1:.0e}),"
              f" rho(max |velocity|) {r2:.2f} (p {p2:.0e}); autocorr lag 16/64/256 s {np.round(ac, 2)}")
