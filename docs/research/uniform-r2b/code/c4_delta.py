"""Part 1c, step 4: shared phase + per-harmonic OU phase offset delta_n (deltaphase.py). In-sample AM/PM and
paired held-out gap scores vs the edge-fixed v1.2 fit."""
import pickle
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa
from deltaphase import fit_delta, tracked_template


def with_delta(comp, seg, state, tpl):
    xx, _ = comp._prepare(seg)
    t_dec, dfit = fit_delta(state, xx, FS)
    times = seg.times
    tpl2 = tpl - state.template(times) + tracked_template(state, dfit, times, t_dec)
    return dfit, tpl2


def paired_gaps(res_a, res_b, ifo, sa, sb, gaps, f0, n):
    from a2_edges import proj_power
    z = np.load(UNI + "cache/psd_smooth.npz")
    S = np.interp(f0, z["f"], z[ifo])
    d = np.diff(np.r_[0, gaps.astype(int), 0]); st = np.flatnonzero(d == 1)
    pa = proj_power(res_a, st, f0, lambda t: n * sa.phase_at(t), 8.0) / S
    pb = proj_power(res_b, st, f0, lambda t: n * sb.phase_at(t), 8.0) / S
    return np.mean(pa), np.mean(pb), np.mean(pb - pa), np.std(pb - pa) / np.sqrt(len(pa))


if __name__ == "__main__":
    for ifo in sys.argv[1:] or ("L1", "H1"):
        x = partial(ifo)
        gaps = gap_mask(len(x))
        comp, seg, state, tpl = fit(ifo, x)
        dfit, tpl2 = with_delta(comp, seg, state, tpl)
        for n, (s, tau, d, Pd, c, dll) in dfit.items():
            print(f"{ifo} n={n}: ML delta rms {s} rad, tau {tau} s, dLL {dll:.1f}; smoothed delta rms "
                  f"{np.std(d):.4f}", flush=True)
        for f0, n in ((60, 1), (120, 2), (180, 3)):
            *_, s0 = ampm(x - tpl, tpl, ifo, f0, n, state)
            *_, s1 = ampm(x - tpl2, tpl2, ifo, f0, n, state)
            print(f"  {ifo} {f0}: slowPM {s0['slowPM']:.3f} -> {s1['slowPM']:.3f} Hz-eq ({s0['slowPMr']:.2f}x -> "
                  f"{s1['slowPMr']:.2f}x); slowAM {s0['slowAM']:.3f} -> {s1['slowAM']:.3f}; sbPM {s0['sbPM']:.3f} -> "
                  f"{s1['sbPM']:.3f}; sbAM {s0['sbAM']:.3f} -> {s1['sbAM']:.3f}", flush=True)
        # held-out
        _, _, sg, tg = fit(ifo, x, gaps=gaps)
        dg, tg2 = with_delta(comp, seg, sg, tg)
        for f0, n in ((60, 1), (120, 2), (180, 3)):
            a, b, dd, se = paired_gaps(x - tg, x - tg2, ifo, sg, sg, gaps, f0, n)
            print(f"  {ifo} {f0} held-out gap line power (Hz-eq): v1.2-fix {a:.3f} -> +delta {b:.3f}; "
                  f"paired diff {dd:+.3f} +- {se:.3f}", flush=True)
        pickle.dump(dfit, open(SCR + f"cache/delta_{ifo}.pkl", "wb"))
        np.save(SCR + f"cache/tpl_delta_{ifo}.npy", tpl2)
