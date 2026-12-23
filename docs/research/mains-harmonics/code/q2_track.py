"""Q2: does adding higher harmonics to the EKF measurement help the phase? GW150914, internal tests."""
import numpy as np, pickle, time
from overtone.dsp import bandlimit
from overtone.models.mains.tracker import track_mains
from overtone.models.mains.model import MainsComponent
from mh import *
S = MainsComponent.default_settings()
SETS = {"H1": {"123": (1, 2, 3), "1235": (1, 2, 3, 5), "123579": (1, 2, 3, 5, 7, 9),
               "12": (1, 2), "12579": (1, 2, 5, 7, 9), "1237916": (1, 2, 3, 7, 9, 16)},
        "L1": {"123": (1, 2, 3), "1235": (1, 2, 3, 5), "12345679": (1, 2, 3, 4, 5, 6, 7, 9),
               "12": (1, 2), "1245679": (1, 2, 4, 5, 6, 7, 9), "1234679": (1, 2, 3, 4, 6, 7, 9),
               "35": (3, 5), "3": (3,), "1": (1,), "5": (5,)}}
out = {}
for ifo in ["H1", "L1"]:
    x, uf = prepare(other(ifo))
    xb = bandlimit(x, FS, 50.0, 60 * 20 + 20)
    tracks = {}
    for lab, har in SETS[ifo].items():
        t0 = time.time()
        tr = track_mains(xb, FS, harmonics=har, sigma=S["sigma"][ifo], ell=S["ell"][ifo], slow=S["slow"][ifo],
                         bandwidth=2.0, knot_spacing=64.0, iterations=4, exclude=~uf)
        u = tr.params["use"]
        nis = np.nanmean(tr.nis[u]) / (2 * len(har))
        tracks[lab] = dict(t=tr.t, phi=tr.phi, phi_std=tr.phi_std, dfreq=tr.dfreq, use=u, snr=tr.line_snr(),
                           harmonics=har, nis=nis, loglik=tr.loglik)
        print(f"{ifo} {lab:10s} {time.time()-t0:5.1f}s  median phi_std {np.median(tr.phi_std[u]):.4f}  NIS/2H {nis:.3f}  info sum n^2 SNR {np.sum(np.array(har)**2*tr.line_snr()):.1f}  SNR {np.round(tr.line_snr(),3)}", flush=True)
    out[ifo] = tracks
pickle.dump(out, open("q2_tracks.pkl", "wb"))
