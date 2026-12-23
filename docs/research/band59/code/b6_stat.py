"""Stationarity and Gaussianity of the band vs same-width control bands: per-column band-power variance, cell
distribution (Exp(1) after dividing by the per-bin median PSD), 64 s variance; and the fine-resolution line test (d):
1000 s periodograms, max and tail of P/local-median vs control bands."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *
from scipy.stats import kurtosis
from scipy.ndimage import median_filter
z = np.load(SCR + "spec.npz")
BANDS = [("ctl 55.6-56.3", 55.6, 56.3), ("ctl 56.6-57.3", 56.6, 57.3), ("BAND 58.3-59.0", 58.3, 59.0), ("BAND 59.0-59.7", 59.0, 59.7),
         ("ctl 61.3-62.0", 61.3, 62.0), ("ctl 62.3-63.0", 62.3, 63.0), ("L1 hump 68.3-69.0", 68.3, 69.0)]
for ifo in ("L1", "H1"):
    print(f"\n{ifo}")
    for sec in (16, 64, 4):
        f = z[f"f{sec}"]; t = z[f"t{sec}"]; g = good(t, sec / 2); P = z[f"{ifo}_{sec}"].astype(float)[g]
        Z = P / (np.median(P, 0) / np.log(2))
        for name, lo, hi in BANDS:
            m = (f >= lo) & (f < hi); y = Z[:, m].mean(1); cells = Z[:, m].ravel()
            print(f"  {sec:2d}s {name:18s} level {np.median(P[:, m])/np.log(2):6.2f}e-46  band-power sd {y.std():.3f}  "
                  f"P(z>5) {np.mean(cells>5)/np.exp(-5):.2f}x  P(z>10) {np.mean(cells>10)/np.exp(-10):.1f}x  mean z {cells.mean():.3f}")
    # line test with 1000 s Hann periodograms (3 of them, avoiding the merger) -> 0.001 Hz
    x = load(ifo, "res")
    n = int(1000 * FS); segs = [0, int(1000 * FS), int(2600 * FS)]
    w = np.hanning(n); Pm = 0
    for s0 in segs: Pm = Pm + np.abs(np.fft.rfft(x[s0:s0 + n] * w)) ** 2
    ff = np.fft.rfftfreq(n, 1 / FS); sel = (ff > 50) & (ff < 70); Pm = Pm[sel]; ff = ff[sel]
    r = Pm / median_filter(Pm, 201)  # 0.2 Hz local median
    for name, lo, hi in BANDS:
        m = (ff >= lo) & (ff < hi)
        print(f"  1000s x3: {name:18s} max P/localmed {r[m].max():6.1f}   P(r>4) {np.mean(r[m]>4):.4f}   (chi2_6 null: P(>4)= {0.0043:.4f}, max over {m.sum()} ~ {np.log(m.sum())/3+1.5:.1f}-ish)")
