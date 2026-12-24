"""Size of the max-L sample's calibration correction: |h (cal - 1)| in SNR units (release PSD) and its fraction."""
import sys
sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/lvktemplate/code")
import numpy as np
import lvk
for ev in lvk.FILES:
    s, meta = lvk.load(ev)
    p = s[np.argmax(s["log_likelihood"])]
    df = 1 / 8.0
    hp, hc, _ = lvk.polarisations(p, meta["f_ref"], df, meta["f_low"], 1024.0)
    f = np.arange(len(hp)) * df
    row = []
    for ifo in ("H1", "L1"):
        h = lvk.detector_fd(p, ifo, f, hp, hc, float(p["geocent_time"]) - 4, False)
        c = lvk.calib(p, ifo, f)
        ps = meta["psds"][ifo]
        S = np.interp(f, ps[:, 0], ps[:, 1], left=np.inf, right=np.inf)
        k = (f >= 20) & (f <= ps[-1, 0])
        n = lambda x: np.sqrt(4 * df * np.sum(np.abs(x[k]) ** 2 / S[k]))
        row.append(f"{ifo} |h(cal-1)| {n(h * (c - 1)):.2f} SNR ({n(h * (c - 1)) / n(h):.3f} of h)")
    print(ev, *row)
