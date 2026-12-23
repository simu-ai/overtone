"""The GW150914-like chirp cut hard to the protected window (and the same plus a x1000 burst): the resonance fit
and template must be bit-identical to the fit without them (default bands, both detectors)."""
import numpy as np
from scipy.signal import welch

from inject import FS, GPS, TC, chirp, data, segment
from overtone.models.resonance import ResonanceComponent

for ifo in ("H1", "L1"):
    x = data(ifo)
    n = len(x)
    t = np.arange(n) / FS
    win = (t >= TC - 4.0) & (t < TC + 1.0)
    fP, PP = welch(x, fs=FS, nperseg=int(16 * FS), average="median")
    h = chirp(n, 24.0, fP, PP, TC) * win
    burst = np.where(win, 1000.0 * np.std(x), 0.0)
    c = ResonanceComponent({"census": False})
    base = c.fit(segment(x, ifo))
    tb = c.template(base, segment(x, ifo))
    for name, y in (("chirp cut to window", x + h), ("chirp + x1000 burst", x + h + burst)):
        st = c.fit(segment(y, ifo))
        same = all(np.array_equal(a.envelope, b.envelope) and a.fit.ll == b.fit.ll
                   for a, b in zip(base.bands, st.bands) if a.fit is not None)
        print(ifo, name, "states identical:", same, "template identical:",
              np.array_equal(c.template(st, segment(y, ifo)), tb), flush=True)
