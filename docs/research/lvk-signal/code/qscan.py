"""Time-frequency look at the merger of the residual (full band, whitened by the residual's own PSD, no band-pass):
ours (signal v1.3) vs the LVK max-L template subtracted, plus the known-noise-removed strain.

Q-transform (gwpy, Q 4-64, 15-1024 Hz, tile energy normalised by the per-frequency median over a 64 s chunk) on the
whitened series. Statistic: the largest normalised tile energy in [-0.5, +0.2] s about the merger (mean of the
detectors' fitted peaks), over 15-1024 Hz and over 15-300 Hz, against the same statistic at 300 off-source times (64 s chunks clear of the protected
window). Also the loudest tile's time and frequency.

Usage: qscan.py EVENT [RUN_STEM]  (default RUN_STEM <EVENT>-generic-spin: the LVK template is subtracted from the
same cleaned data, the noise fits are the run's) -> scratch json + npz, figure via --fig."""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from gwpy.timeseries import TimeSeries

from overtone.core import Decomposition, registry
from overtone.pipeline import residual_psd, signal_of, whiten_full

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/lvk-signal"
Q, FR, WIN, CH = (4, 64), (15, 1024), (-0.5, 0.2), 64.0
LOW = 300.0                                     # Hz: the second statistic, tiles <= LOW (where a leftover would live)


def series(ev, stem):
    dec = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{stem}_smart_filters.pkl")
    event = dec.event
    comp, sig = signal_of(dec)
    clean = {i: s.data - dec.known_noise(i) for i, s in event.segments.items()}
    if comp.name == "external_signal":
        h_lvk = {i: dec.signal(i) for i in clean}
        ours = registry.get("signal")({"window": comp.settings["window"]})
        st = ours.fit_event(event.with_data(clean))
        h_ours = {i: ours.template(st[i], s) for i, s in event.segments.items()}
        t_peak = float(np.mean([event.segments[i].t0 + st[i].t_peak for i in clean]))
    else:
        h_ours = {i: dec.signal(i) for i in clean}
        ext = registry.get("external_signal")({"event": ev, "window": comp.settings["window"]})
        st = ext.fit_event(event.with_data(clean))
        h_lvk = {i: ext.template(st[i], s) for i, s in event.segments.items()}
        t_peak = float(np.mean([event.segments[i].t0 + sig[i].t_peak for i in clean]))
    out = {}
    for ifo, seg in event.segments.items():
        f, P = residual_psd(dec, ifo)            # the run's residual outside the protected window (same for both)
        out[ifo] = {k: whiten_full(x, seg.fs, f, P) for k, x in
                    (("clean", clean[ifo]), ("ours", clean[ifo] - h_ours[ifo]), ("lvk", clean[ifo] - h_lvk[ifo]))}
        out[ifo]["seg"] = seg
    return dec, out, t_peak


def qmap(x, seg, centre, half=0.6):
    i0 = int(round((centre - CH / 2 - seg.t0) * seg.fs))
    ts = TimeSeries(x[i0:i0 + int(CH * seg.fs)], sample_rate=seg.fs, t0=seg.t0 + i0 / seg.fs)
    return ts.q_transform(qrange=Q, frange=FR, outseg=(centre - half, centre + half), whiten=False, norm="median",
                          tres=0.002, fres=200, logf=True)


def peak(q, centre, fmax=None):
    t = q.times.value - centre
    f = q.frequencies.value
    k = (t >= WIN[0]) & (t <= WIN[1])
    m = f <= (fmax or np.inf)
    v = q.value[k][:, m]
    j = np.unravel_index(np.argmax(v), v.shape)
    return float(v[j]), float(t[k][j[0]]), float(f[m][j[1]])


def main(ev, stem):
    dec, S, t_peak = series(ev, stem)
    prot = [m for s in dec.event.segments.values() for m in s.masks if m.purpose == "protected"]
    p0, p1 = min(m.start for m in prot), max(m.end for m in prot)
    rng = np.random.default_rng(3)
    res, maps = {"event": ev, "stem": stem, "t_peak": t_peak}, {}
    for ifo, d in S.items():
        seg = d["seg"]
        r = {}
        for key in ("clean", "ours", "lvk"):
            q = qmap(d[key], seg, t_peak)
            e, t, f = peak(q, t_peak)
            eb, tb, fb = peak(q, t_peak, LOW)
            r[key] = {"E_max": e, "t": t, "f": f, "E_low": eb, "t_low": tb, "f_low": fb}
            maps[f"{ifo}_{key}"] = q.value
            maps["t"], maps["f"] = q.times.value - t_peak, q.frequencies.value
        null = []
        lo, hi = seg.t0 + CH, seg.t0 + seg.duration - CH
        while len(null) < 300:                   # off-source: the residual (ours; identical to LVK's there)
            c = rng.uniform(lo, hi)
            if c + CH / 2 > p0 - 2 and c - CH / 2 < p1 + 2:
                continue
            q = qmap(d["ours"], seg, c)
            null.append((peak(q, c)[0], peak(q, c, LOW)[0]))
        null = np.array(null)
        for key in ("clean", "ours", "lvk"):
            r[key]["p"] = float((1 + np.sum(null[:, 0] >= r[key]["E_max"])) / (1 + len(null)))
            r[key]["p_low"] = float((1 + np.sum(null[:, 1] >= r[key]["E_low"])) / (1 + len(null)))
        r["null_q50_q90_q99"] = [float(x) for x in np.quantile(null[:, 0], (0.5, 0.9, 0.99))]
        r["null_low_q50_q90_q99"] = [float(x) for x in np.quantile(null[:, 1], (0.5, 0.9, 0.99))]
        res[ifo] = r
        print(ev, ifo, json.dumps(r), flush=True)
    json.dump(res, open(f"{OUT}/{ev}_qscan.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/{ev}_qscan.npz", **maps)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else f"{sys.argv[1]}-generic-spin")
