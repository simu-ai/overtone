"""(2) Held-out prediction of the narrow-line models in 240-330 Hz: refit mains, comb, calibration and the
resonance bands in 240-330 Hz with an extra 5 s protected window (merger + 300 s, same shape -4..+1 s), on the
snapshot's partial residual (data minus every other component), and save the window templates.
Signal safety check: the resonance (restricted) and comb refits are repeated with a x1000 burst in the window."""
import time, copy, numpy as np
from overtone.core import Decomposition, Interval
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/"
if __name__ == "__main__":
    dec = Decomposition.load(SCR + "run_v13.pkl")
    ev = dec.event
    TM = ev.gps + 300.0
    HO = Interval(TM - 4.0, TM + 1.0)
    comps = {c.name: c for c in dec.components}
    out = {}
    _s = ev.segments["H1"]
    i0 = int((TM - 32 - _s.t0) * _s.fs); i1 = int((TM + 32 - _s.t0) * _s.fs)
    W = slice(i0, i1)
    for name in ("calibration", "comb", "mains", "resonance"):
        c = comps[name]
        if name == "resonance":
            c = copy.deepcopy(c)
            bands = {ifo: tuple((b.lo, b.hi, "C") for b in dec.states["resonance"][ifo].bands
                                if b.hi > 238 and b.lo < 332) for ifo in ev.segments}
            print("resonance bands 240-330:", bands)
            c.settings = dict(c.settings, bands=bands, census=False, workers=1)
        others = [o for o in dec.components if o.name != name]
        partial = {ifo: seg.data - sum(dec.templates[o.name][ifo] for o in others) for ifo, seg in ev.segments.items()}
        evp = ev.with_data(partial)
        evh = type(ev)(ev.name, ev.gps, {i: type(s)(s.data, s.fs, s.t0, s.ifo, s.event, s.masks + (HO,))
                                         for i, s in evp.segments.items()})
        ctx = {r: dec.states[r] for r in c.requires} or None
        runs = [("ho", evh)]
        if name in ("resonance", "comb"):
            bur = {}
            for i, s in evh.segments.items():
                t = s.t0 + s.times
                b = s.data.copy(); k = (t >= HO.start + 1) & (t < HO.start + 3); b[k] += 1000 * np.std(s.data)
                bur[i] = b
            runs.append(("burst", evh.with_data(bur)))
        if name == "resonance":   # in-sample restricted refit too (the snapshot template has all bands)
            runs.append(("in", evp))
        for tag, e in runs:
            t0 = time.time()
            st = c.fit_event(e, context=ctx)
            for ifo, seg in e.segments.items():
                out[f"{name}_{tag}_{ifo}"] = c.template(st[ifo], seg)[W]
            print(name, tag, f"{time.time() - t0:.0f} s", flush=True)
        for ifo in ev.segments:
            out[f"{name}_full_{ifo}"] = dec.templates[name][ifo][W]
            out[f"{name}_partial_{ifo}"] = partial[ifo][W]
            if f"{name}_burst_{ifo}" in out:
                print(name, ifo, "burst template identical:", np.array_equal(out[f"{name}_burst_{ifo}"], out[f"{name}_ho_{ifo}"]))
    np.savez(SCR + "ringdown/holdout.npz", tm=TM, i0=i0, **out)
    print("done")
