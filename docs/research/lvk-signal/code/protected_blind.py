"""Do the noise fits see the protected window? For each noise component of a finished run: refit it (one pass, its
run state as `previous`, the run's other templates subtracted) on (a) the run's partial data, (b) the same again
(determinism), (c) the partial data with a different signal inside the protected window (our v1.3 template minus
the LVK template, both cut to the protected window). Bit-identical (a) = (c) means the fit is blind to the window.
Also: how far our v1.3 template reaches outside the protected window. Usage: protected_blind.py RUN_STEM"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from overtone.core import Decomposition


def main():
    stem = sys.argv[1]
    dec = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{stem}_smart_filters.pkl")
    ev = dec.event
    ours = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{stem.replace('-lvk', '-generic-spin')}_smart_filters.pkl")
    inside = {i: ~s.fit_mask() for i, s in ev.segments.items()}
    for i, s in ev.segments.items():
        h = ours.templates["signal"][i]
        print(f"{i}: our v1.3 template outside the protected window: {np.count_nonzero(h[~inside[i]])} nonzero samples, "
              f"max {np.abs(h[~inside[i]]).max():.2e} (peak {np.abs(h).max():.2e})", flush=True)
    delta = {i: np.where(inside[i], ours.templates["signal"][i] - dec.signal(i), 0.0) for i in ev.segments}
    only = sys.argv[2:] or [c.name for c in dec.components if c.kind == "noise"]
    for c in dec.components:
        if c.kind != "noise" or c.name not in only:
            continue
        part = {i: s.data - sum(dec.templates[o.name][i] for o in dec.components if o is not c)
                for i, s in ev.segments.items()}
        ctx = {r: dec.states[r] for r in c.requires} if c.requires else None

        def fit(data):
            e = ev.with_data(data)
            st = c.fit_event(e, previous=dec.states[c.name], context=ctx) if ctx else c.fit_event(e, previous=dec.states[c.name])
            return {i: c.template(st[i], s) for i, s in ev.segments.items()}

        a = fit(part)
        b = fit(part)
        d = fit({i: part[i] + delta[i] for i in part})
        for i in ev.segments:
            print(f"{c.name:12s} {i} repeat identical={np.array_equal(a[i], b[i])} "
                  f"signal-swapped identical={np.array_equal(a[i], d[i])} "
                  f"max|diff|/max={np.max(np.abs(a[i] - d[i])) / max(np.abs(a[i]).max(), 1e-300):.2e}", flush=True)


if __name__ == "__main__":   # the resonance fit spawns worker processes
    main()
