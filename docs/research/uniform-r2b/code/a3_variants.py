"""Part 1a, step 3: which ingredient makes the mains edge residue? Refit the mains component with one ingredient
changed at a time, and measure the line residue in the first/last 64 s (2 s Hann-weighted projections on the
tracked phase, excess over a +-1.5 Hz control) against the same measure in mid-segment 64 s stretches.

Variants (monkeypatched; src is read-only):
  v12      the current code
  tukey2   the 50-190 Hz band-limit uses a 2 s end taper instead of scipy's tukey(n, 0.1) (a 192 s taper at each
           end: at t = 24 s the strain is scaled by 0.04, so the tracker sees almost no line there)
  mirror   band-limit of the even-reflected (192 s padded) strain, then cropped: no end taper at all
  tukey2+noR  as tukey2, plus the raw-strain coupling refit uses a 0.5 s harmonic_bands taper
"""
import pickle
import sys
import time

import numpy as np
from scipy.signal.windows import tukey

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r2b import *  # noqa
import overtone.models.mains.model as mm
import overtone.dsp as dsp
from a2_edges import edge_profile


def bandlimit_taper(x, fs, lo, hi, taper=2.0):
    n = len(x)
    fc, bw = (lo + hi) / 2, hi - lo
    X = np.fft.fft((x - x.mean()) * tukey(n, 2 * taper * fs / n))
    d = np.fft.fftfreq(n, 1 / fs) - fc
    mask = np.where(np.abs(d) < bw / 2, np.cos(np.pi * d / bw) ** 2, 0.0)
    return np.real(np.fft.ifft(2 * X * mask))


def bandlimit_mirror(x, fs, lo, hi, pad=192.0):
    m = int(pad * fs)
    y = np.r_[x[m:0:-1], x, x[-2:-m - 2:-1]]
    return bandlimit_taper(y, fs, lo, hi, taper=2.0)[m:m + len(x)]


VARIANTS = {"v12": dsp.bandlimit, "tukey2": bandlimit_taper, "mirror": bandlimit_mirror}


def edge_metric(res, ifo, state, harmonics=((60, 1), (120, 2), (180, 3))):
    out = {}
    for f0, n in harmonics:
        tw, p, pc = edge_profile(res, ifo, f0, n, state.phase_at, span=64.0)
        e = (p - pc) * 2.0                               # Hz-eq * s per 2 s window
        head, tail = e[:32].sum(), e[32:].sum()
        out[f0] = (head, tail)
    return out


def mid_metric(res, ifo, state, harmonics=((60, 1), (120, 2), (180, 3)), starts=(300, 900, 1500, 2000, 3000, 3500)):
    """Same measure on mid-segment 64 s stretches: the reference level."""
    from a2_edges import proj_power
    z = np.load(UNI + "cache/psd_smooth.npz")
    out = {}
    for f0, n in harmonics:
        S = np.interp(f0, z["f"], z[ifo])
        v = []
        for s0 in starts:
            idx = (np.arange(s0, s0 + 64, 2.0) * FS).astype(int)
            p = proj_power(res, idx, f0, lambda t: n * state.phase_at(t)) / S
            pc = np.mean([proj_power(res, idx, f0 + d) / S for d in (-1.5, 1.5)], axis=0)
            v.append(np.sum(p - pc) * 2.0)
        out[f0] = (np.mean(v), np.std(v))
    return out


if __name__ == "__main__":
    tags = sys.argv[1:] or list(VARIANTS)
    for tag in tags:
        mm.bandlimit = VARIANTS[tag]
        for ifo in ("H1", "L1"):
            x = partial(ifo)
            seg = segment(ifo, x)
            comp = mm.MainsComponent()
            t0 = time.time()
            state = comp.fit(seg)
            tpl = comp.template(state, seg)
            pickle.dump(state, open(SCR + f"cache/mains_{tag}_{ifo}.pkl", "wb"))
            np.save(SCR + f"cache/tpl_{tag}_{ifo}.npy", tpl)
            res = x - tpl
            em, mid = edge_metric(res, ifo, state), mid_metric(res, ifo, state)
            hb = {}
            for f0, n in ((60, 1), (120, 2), (180, 3)):
                tb, b, g = line_blocks(res, ifo, f0)
                inner = g & (tb > 64) & (tb < 3840 - 64)
                hb[f0] = (b[g].mean(), b[inner].mean())
            print(f"{tag} {ifo} ({time.time() - t0:.0f} s) loglik {state.loglik:.1f}", flush=True)
            for f0 in (60, 120, 180):
                print(f"   {f0} Hz: edge Hz-eq.s first64 {em[f0][0]:8.1f} last64 {em[f0][1]:8.1f} | mid 64 s "
                      f"{mid[f0][0]:6.1f} +- {mid[f0][1]:5.1f} | 16 s-block mean excess all {hb[f0][0]:.4f} "
                      f"inner {hb[f0][1]:.4f}", flush=True)
