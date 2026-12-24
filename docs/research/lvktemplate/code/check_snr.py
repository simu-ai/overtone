"""Convention check: optimal SNR of the max-L sample with the release PSD vs the stored H1/L1_optimal_snr, for the
legacy (GWTC-2.1-era) and today's default XPHM settings."""
import sys

sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/lvktemplate/code")
import numpy as np

import lvk

for ev in lvk.FILES:
    s, meta = lvk.load(ev)
    p = s[np.argmax(s["log_likelihood"])]
    T, fmax = 8.0, 1024.0
    df = 1 / T
    for name, st in (("legacy", lvk.LEGACY), ("default", None)):
        hp, hc, iota = lvk.polarisations(p, meta["f_ref"], df, meta["f_low"], fmax, st)
        f = np.arange(len(hp)) * df
        row = []
        for ifo in ("H1", "L1"):
            h = lvk.detector_fd(p, ifo, f, hp, hc, float(p["geocent_time"]) - 4, True)
            ps = meta["psds"][ifo]
            S = np.interp(f, ps[:, 0], ps[:, 1], left=np.inf, right=np.inf)
            k = (f >= meta["f_low"]) & (f <= ps[-1, 0]) & np.isfinite(S)
            rho = np.sqrt(4 * df * np.sum(np.abs(h[k]) ** 2 / S[k]))
            row.append(f"{ifo} {rho:.2f} (stored {p[f'{ifo}_optimal_snr']:.2f})")
        print(ev, name, f"iota {iota:.3f} (stored {p['iota']:.3f})", *row, flush=True)
