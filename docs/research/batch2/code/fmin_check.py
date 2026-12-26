import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from overtone.models.external_signal import pe, waveform
for e in sys.argv[1:]:
    s, m = pe.load(e, pe.release_for(e)); k, p = pe.pick(s)
    df = 1 / 16.0
    out = {}
    for fmin in (13.33, 15.0, 18.0):
        hp, hc, _ = waveform.polarisations(p, m["f_ref"], df, fmin, 1024, m["flags"])
        f = np.arange(len(hp)) * df
        out[fmin] = waveform.detector_fd(p, "H1", f, hp, hc, float(p["geocent_time"]), calibrate=False)
    band = (f >= 20) & (f < 1024)
    w = 1 / (1 + (f / 100.0) ** -4 + (f / 300.0) ** 2)    # rough aLIGO-like weight
    a = out[13.33][band]
    for fmin in (15.0, 18.0):
        b = out[fmin][band]
        ov = np.sum(np.conj(a) * b * w[band]) / np.sqrt(np.sum(abs(a) ** 2 * w[band]) * np.sum(abs(b) ** 2 * w[band]))
        print(e, fmin, "overlap |.|", round(abs(ov), 4), "phase", round(float(np.angle(ov)), 3))
