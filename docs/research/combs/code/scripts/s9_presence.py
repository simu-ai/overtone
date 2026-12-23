"""Presence of the candidate combs in other O1 hours: the prototype's presence test on raw L1/H1 strain
(GWOSC 4 kHz bulk files; no mains/calibration subtraction: teeth within 0.5 Hz of 60n Hz and calibration
lines are excluded by the component anyway). Longest NaN-free stretch (<= 3840 s) containing the event."""
import sys, time, numpy as np
import overtone.models as om
om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
from overtone.models.comb.model import CombComponent
from overtone.core import Segment, Interval
from gwpy.timeseries import TimeSeries
DL = "/private/tmp/claude-501/s/888114121113/scratchpad/combs2/dl/"
EV = {"GW150914": (1126259462.4, (-4, 1), {"L1": "/Users/thijs/Projects/overtone/data/L-L1_LOSC_4_V1-1126256640-4096.hdf5",
                                          "H1": "/Users/thijs/Projects/overtone/data/H-H1_LOSC_4_V1-1126256640-4096.hdf5"}),
      "GW151012": (1128678900.4, (-4, 1), {"L1": DL + "L-L1_LOSC_4_V1-1128677376-4096.hdf5"}),
      "GW151226": (1135136350.6, (-8, 1), {"L1": DL + "L-L1_LOSC_4_V1-1135132672-4096.hdf5"})}
for ev, (gps, pr, files) in EV.items():
    for ifo, fn in files.items():
        ts = TimeSeries.read(fn, format="hdf5.gwosc"); x = ts.value; fs = ts.sample_rate.value; t0 = ts.t0.value
        good = np.isfinite(x); ie = int((gps - t0) * fs)
        a = ie; b = ie
        while a > 0 and good[a - 1]: a -= 1
        while b < len(x) and good[b]: b += 1
        n = min(b - a, int(3840 * fs)); n -= n % 4096 * 0
        n = (n // (1 << 14)) * (1 << 14)
        s = max(a, min(ie - n // 2, b - n)); x = x[s:s + n]
        seg = Segment(x.astype(np.float64), fs, t0 + s / fs, ifo, ev, masks=(Interval(gps + pr[0], gps + pr[1]),))
        base = CombComponent.default_settings()["combs"][ifo]
        # control combs: same spacing, offset moved half a spacing (no comb expected there), to calibrate the test
        ctl = tuple({**c, "name": "CTL " + c["name"], "offset": c.get("offset", 0.0) + c["spacing"] / 2 + 0.0371,
                     "sideband_orders": (), "lattice": None} for c in base)
        ctl += tuple(dict(name=f"CTL 1Hz+{o}", spacing=0.999974419, offset=o, fmax=60.0) for o in (0.4, 0.6, 0.85)) if ifo == "L1" else ()
        ctl += tuple(dict(name=f"CTL 1.9464+{o}", spacing=1.946428155, offset=o, fmax=60.0) for o in (0.31, 0.67, 1.33)) if ifo == "L1" else ()
        comp = CombComponent({"combs": {ifo: base + ctl}})
        tt = time.time(); st = comp.fit(seg)
        print(f"{ev} {ifo}: {n/fs:.0f} s used, fit {time.time()-tt:.0f} s", flush=True)
        for c in st.combs:
            top = np.argsort(-c.snr2)[:4]
            print(f"   {c.name:16s} present={c.present!s:5s} sig teeth {c.n_sig:4d} (shifted copies max {c.n_null}) of {c.n_allowed:5d} (thr {c.threshold:.1f}), stack z {c.stack_z:.1f}; "
                  f"kept {len(c.k)}; top: " + ", ".join(f"{c.k[i]*c.spacing+c.offset:.3f} Hz |a| {abs(c.amp[i])/(1-1/c.snr2[i]):.2e} snr2 {c.snr2[i]:.0f}" for i in top), flush=True)
        import pickle; pickle.dump(st, open(f"/private/tmp/claude-501/s/888114121113/scratchpad/combs2/presence_{ev}_{ifo}.pkl", "wb"))
