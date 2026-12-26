"""Optimal SNR of the max-L sample from our waveform generation vs the file's stored H1_optimal_snr (file PSD)."""
import sys, warnings
warnings.filterwarnings("ignore")
import h5py, numpy as np
from overtone.models.external_signal import waveform, pe
path, label = sys.argv[1], sys.argv[2]
with h5py.File(path, "r") as f:
    g = f[label]
    s = g["posterior_samples"][()]
    md = g["meta_data/meta_data"]
    flags = {k: int(v[()][0]) for k, v in md["approximant_flags"].items()}
    fref = float(md["f_ref"][()][0]); fmax = float(md["f_final"][()][0]); flow = float(md["f_low"][()][0])
    psds = {k: g["psds"][k][()] for k in g["psds"]}
k = int(np.argmax(s["log_likelihood"])); p = s[k]
print("flags", flags, "fref", fref, "approx", md and "")
for ifo, P in psds.items():
    df = 1 / 8.0
    for fl in (flags, waveform.LEGACY, {}):
        hp, hc, _ = waveform.polarisations(p, fref, df, 13.33, fmax, fl)
        f = np.arange(len(hp)) * df
        h = waveform.detector_fd(p, ifo, f, hp, hc, float(p["geocent_time"]), calibrate=True)
        Pi = np.interp(f, P[:, 0], P[:, 1])
        m = (f >= flow) & (f <= fmax)
        rho = np.sqrt(4 * df * np.sum(np.abs(h[m]) ** 2 / Pi[m]))
        print(ifo, fl, "ours", round(rho, 3), "file", round(float(p[f"{ifo}_optimal_snr"]), 3))
