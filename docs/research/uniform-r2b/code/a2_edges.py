"""Part 1a, step 2: time structure of the mains residue near the segment ends, at 2 s resolution.

In each 2 s window (rectangular), the residual is projected on the line at the tracked phase n*phi(t) (complex
amplitude by least squares); the same is done at a control frequency (constant, f0 + 1.5 Hz) for the noise
expectation. Output: excess line power in Hz-eq per window, first/last 128 s, plus the full-FFT 1 Hz baseband
measure used in round 1, to see whether round 1's 114 Hz-eq block at t = 0-16 s is a real residue or wrap-around
of the full-length FFT (the measurement is circular)."""
import pickle
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r2b import *  # noqa


def proj_power(res, t_full_idx, f0, phase=None, win=2.0):
    """Per window: |complex amplitude|^2 / 2 of a sinusoid fitted at frequency f0 (+ n*phase(t)), power units."""
    m = int(win * FS)
    out = []
    for i0 in t_full_idx:
        tt = (i0 + np.arange(m)) / FS
        ph = 2 * np.pi * f0 * tt + (0 if phase is None else phase(tt))
        w = np.hanning(m)                      # Hann-weighted LS: no low-frequency leakage
        A = np.c_[np.cos(ph), np.sin(ph)] * w[:, None]
        c, *_ = np.linalg.lstsq(A, res[i0:i0 + m] * w, rcond=None)
        out.append(0.5 * (c[0] ** 2 + c[1] ** 2))
    return np.array(out)


def edge_profile(res, ifo, f0, n, phase_at, span=128.0, win=2.0):
    z = np.load(UNI + "cache/psd_smooth.npz")
    S = np.interp(f0, z["f"], z[ifo])
    N = len(res)
    starts = np.r_[np.arange(0, span * FS, win * FS), np.arange(N - span * FS, N - win * FS + 1, win * FS)].astype(int)
    p = proj_power(res, starts, f0, lambda t: n * phase_at(t), win) / S
    pc = np.mean([proj_power(res, starts, f0 + d, None, win) / S for d in (-1.5, 1.5)], axis=0)
    # noise expectation for a 2 s rectangular projection: E = 1/win (Hz-eq); use the control's mean for robustness
    return starts / FS + win / 2, p, pc


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "v12"
    for ifo in ("H1", "L1"):
        state = pickle.load(open(SCR + f"cache/mains_{tag}_{ifo}.pkl", "rb"))
        tpl = np.load(SCR + f"cache/tpl_{tag}_{ifo}.npy") if tag != "v12" else get(ifo, "mains")
        res = partial(ifo) - tpl
        for f0, n in ((60, 1), (120, 2), (180, 3)):
            tw, p, pc = edge_profile(res, ifo, f0, n, state.phase_at)
            e = (p - pc)                         # Hz-eq excess per window over the control
            head, tail = e[:64], e[64:]
            print(f"{tag} {ifo} {f0}: control mean {pc.mean():.3f} ; excess Hz-eq.s: "
                  f"first 0-4 s {head[:2].sum() * 2:.1f}, 4-16 s {head[2:8].sum() * 2:.1f}, 16-128 s {head[8:].sum() * 2:.1f}; "
                  f"last 4 s {tail[-2:].sum() * 2:.1f}, 116-124 s before end {tail[-8:-2].sum() * 2:.1f}, rest {tail[:-8].sum() * 2:.1f}")
            print("    head (2 s):", np.round(e[:12], 1), " tail:", np.round(e[-12:], 1))
