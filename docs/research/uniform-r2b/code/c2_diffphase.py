"""Part 1c, step 2: is the L1 60 Hz slow phase error a differential phase between harmonics? Compare the phase
tracked on 60 Hz alone with (phase tracked on 180 Hz alone)/3: rms of the difference vs the posterior std, its
spectrum, and paired held-out gap scores (shared vs solo)."""
import pickle
import sys

import numpy as np
from scipy.signal import welch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa

if __name__ == "__main__":
    for ifo in ("L1", "H1"):
        s1 = pickle.load(open(SCR + f"cache/mains_solo1_{ifo}.pkl", "rb"))
        s3 = pickle.load(open(SCR + f"cache/mains_solo3_{ifo}.pkl", "rb"))
        sh = pickle.load(open(SCR + f"cache/mains_fix_{ifo}.pkl", "rb"))
        t = s1.t
        good = (t > 64) & (t < t[-1] - 64) & (np.abs(t - TC) > 30)
        # the couplings absorb a constant/slow (64 s spline) phase offset: compare the full model phase, i.e.
        # arg(a_n(t)) + n phi(t), per harmonic
        a1 = s1.couplings[0]; a3 = s3.couplings[0]
        p1 = np.unwrap(np.angle(a1) + s1.phi)
        p3 = np.unwrap(np.angle(a3) + 3 * s3.phi) / 3
        d = p1 - p3
        d = d - np.mean(d[good])
        var_post = s1.phi_std ** 2 + (s3.phi_std ** 2)
        # remove what the 64 s coupling spline of the shared model can absorb: high-pass the difference at 1/128 Hz
        from scipy.signal import butter, sosfiltfilt
        sos = butter(2, 1 / 128, btype="high", fs=2.0, output="sos")
        dh = sosfiltfilt(sos, d)
        nu, S = welch(dh[good], fs=2.0, nperseg=1024)
        k = (nu > 0.003) & (nu < 0.06)
        print(f"{ifo}: 60-vs-180/3 model phase difference: rms {np.std(d[good]):.4f} rad, high-passed (>1/128 Hz) rms "
              f"{np.std(dh[good]):.4f} rad; posterior std sqrt(s1^2+s3^2/9) median "
              f"{np.median(np.sqrt(s1.phi_std**2 + s3.phi_std**2 / 9)[good]):.4f} rad")
        # shared model: phase error of harmonic 1 relative to solo 1
        ps = np.unwrap(np.angle(sh.couplings[0]) + sh.phi)
        e = ps - p1; e -= np.mean(e[good]); eh = sosfiltfilt(sos, e)
        print(f"     shared-model 60 Hz phase minus solo-60 phase: high-passed rms {np.std(eh[good]):.4f} rad")
        np.savez(SCR + f"cache/diffphase_{ifo}.npz", t=t, d=d, dh=dh, nu=nu, S=S, good=good, eh=eh)
