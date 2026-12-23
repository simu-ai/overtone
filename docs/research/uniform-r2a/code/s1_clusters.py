"""Clusters (bands) for the resonance prototype from round 1's 64 s inventory: unmodelled narrow lines (b) and
violin / beam-splitter violin groups with hour-mean excess >= 0.1 Hz-eq; overlapping bands merged; modes found
per band (Welch peaks). Writes cache/clusters.pkl."""
import pickle
import numpy as np, pandas as pd
from r2common import *
from resonance.band import extract, centre_bin
from resonance.fit import find_modes

MIN_EXC, MARGIN = 0.1, 0.15
inv = pd.read_csv(SCR1 + "cache/inventory_64s.csv")


def guard_miss(t, fsd, extra=None):
    G = 8.0 / fsd + 1.0
    m = (t > PROT[0] - 0.5 - G) & (t < PROT[1] + 0.5 + G)
    m |= (t < 0.5 + G) | (t > T - 0.5 - G)
    return m


def heldout(t, fsd):
    """10 s gaps every 64 s (missing) and their central 8 s (scored)."""
    ph = (t - 20.0) % 64.0
    gap = ph < 10.0
    score = (ph >= 1.0) & (ph < 9.0)
    return gap, score


def violin(f):
    return (295 <= f <= 320) or (480 <= f <= 520) or (980 <= f <= 1045) or (1450 <= f <= 1540) or (1900 <= f <= 2050) \
        or (595 <= f <= 640)


if __name__ == "__main__":
    out = {}
    for ifo in ("H1", "L1"):
        d = inv[(inv.ifo == ifo) & inv.cls.isin(["b", "b-violin"]) & (inv.excess_Hz >= MIN_EXC) & (inv.f_lo > 16)]
        d = d[~d.label.fillna("").str.contains("bump|roll", regex=True)]
        iv = sorted([(r.f_lo - MARGIN, r.f_hi + MARGIN, r.excess_Hz) for r in d.itertuples()])
        merged = []
        for lo, hi, e in iv:
            if merged and lo <= merged[-1][1]:
                merged[-1] = [merged[-1][0], max(hi, merged[-1][1]), merged[-1][2] + e]
            else:
                merged.append([lo, hi, e])
        X = spectrum(ifo)
        cl = []
        for lo, hi, e in merged:
            span = hi - lo
            fsd = 1.0
            while span > 0.7 * fsd:
                fsd *= 2
            j0 = centre_bin((lo + hi) / 2, T)
            y = extract(X, N, FS, j0, fsd) / np.sqrt(2 * S_at(ifo, j0 / T))
            t = np.arange(len(y)) / fsd
            miss = guard_miss(t, fsd)
            nus, _ = find_modes(y, fsd, ~miss, T, max_modes=12)
            cl.append(dict(ifo=ifo, j0=j0, fc=j0 / T, fsd=fsd, lo=lo, hi=hi, excess=e, nu0=nus,
                           violin=violin(j0 / T)))
            print(ifo, f"{j0 / T:9.3f} fsd {fsd:4.0f} span {span:5.2f} excess {e:10.2f} modes", np.round(nus + j0 / T, 3))
        out[ifo] = cl
    pickle.dump(out, open(SCR + "cache/clusters.pkl", "wb"))
    for ifo in out:
        print(ifo, len(out[ifo]), "clusters", sum(len(c["nu0"]) for c in out[ifo]), "modes")
