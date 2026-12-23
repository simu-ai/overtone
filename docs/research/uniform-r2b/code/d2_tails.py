"""Part 2d: are the mains tracker's measurement-noise samples heavy-tailed, and is that slow non-stationarity?
Noise bands 2 Hz wide at n*60 +- 3 and +- 4.5 Hz (2 Hz rate), on the faded raw strain: Lomax alpha of |z|^2 / R,
raw and after dividing by the time-varying PSD level g(t, f) (d1_tvpsd)."""
import pickle
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa
from d1_tvpsd import fit_lomax
from overtone.models.mains.tracker import harmonic_bands

if __name__ == "__main__":
    for ifo in ("H1", "L1"):
        st = pickle.load(open(SCR + f"cache/mains_fix_{ifo}.pkl", "rb"))
        x = partial(ifo)
        comp = mm.MainsComponent()
        xx, _ = comp._prepare(segment(ifo, x))
        t, Z, noise = harmonic_bands(xx, FS, (1, 2, 3), 2.0, 2.0, offsets=(-4.5, -3.0, 3.0, 4.5))
        use = st.params["use"] & (t > 64) & (t < t[-1] - 64) & (np.abs(t - TC) > 30)
        tv = np.load(SCR + f"cache/tvpsd_{ifo}.npz")
        for j, n in enumerate((1, 2, 3)):
            for o, off in enumerate((-4.5, -3.0, 3.0, 4.5)):
                f0 = 60 * n + off
                y = np.abs(noise[j, o]) ** 2
                R = np.mean(y[use])
                a0, d0 = fit_lomax(y[use] / R)
                kf = np.argmin(np.abs(tv["f"] - f0))
                g = np.interp(t, tv["t"], tv["G"][:, kf])
                y2 = y / np.exp(g)
                a1, d1 = fit_lomax(y2[use] / np.mean(y2[use]))
                print(f"{ifo} {f0:6.1f} Hz noise band: Lomax alpha {a0:8.1f} (dlnL {d0:6.1f}) -> with TV-PSD {a1:8.1f} (dlnL {d1:6.1f})", flush=True)
        # null
        rng = np.random.default_rng(1)
        e = rng.standard_exponential(use.sum())
        print("null Exp(1):", fit_lomax(e))
