"""Real-data burst test of resonance v1.1: on a saved run's partial residual (data minus every other component),
fit the resonance component with and without a hard-edged x1000 burst inside the protected window; every
hyperparameter, envelope and the template must be bit-identical.

uv run python docs/research/line-gap/code/burst_real.py RUNFILE IFO"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from overtone.core import Decomposition

def main():
    run, ifo = sys.argv[1], sys.argv[2]
    dec = Decomposition.load(run)
    c0 = next(c for c in dec.components if c.name == "resonance")
    comp = type(c0)({**c0.settings, "gap_fill": 24.0, "template_guard": 0.0})
    seg = dec.event.segments[ifo]
    partial = seg.data - sum(dec.templates[o.name][ifo] for o in dec.components if o.name != "resonance")
    ok = seg.fit_mask()
    burst = partial.copy()
    prot = np.flatnonzero(~ok)
    inner = prot[len(prot) // 10: -len(prot) // 10]           # hard edges inside the window
    burst[inner] += 1000 * np.std(partial[ok])
    ctx = {r: dec.states[r][ifo] for r in comp.requires}
    a = comp.fit(seg.with_data(partial), None, ctx)
    b = comp.fit(seg.with_data(burst), None, ctx)
    same = [len(a.bands) == len(b.bands)]
    for x, y in zip(a.bands, b.bands):
        same.append((x.lo, x.hi) == (y.lo, y.hi))
        if x.fit is not None:
            same += [np.array_equal(getattr(x.fit, k), getattr(y.fit, k)) for k in ("nu", "gamma", "power")]
            same += [x.fit.R == y.fit.R, np.array_equal(x.envelope, y.envelope), np.array_equal(x.variance, y.variance)]
    ta, tb = comp.template(a, seg), comp.template(b, seg)
    print(f"{run} {ifo}: {len(a.bands)} bands, {len(prot)} protected samples; states identical: {all(same)}; "
          f"template identical: {np.array_equal(ta, tb)}")


if __name__ == "__main__":
    main()
