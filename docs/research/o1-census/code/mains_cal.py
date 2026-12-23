"""Tracker log-likelihood with the GW150914 (default) mains settings vs a re-calibration on this hour."""
import sys, time, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/census")
from evcfg import load_event, evdir
from overtone.core import registry
ev, ifo, maxiter = sys.argv[1], sys.argv[2], int(sys.argv[3])
seg = load_event(ev).segments[ifo]
m = registry.get("mains")()
x, use = m._prepare(seg); s0 = m._ifo_settings(ifo)
t = time.perf_counter(); ll0 = m._track(x, seg.fs, s0, exclude=~use, iterations=2).loglik; dt = time.perf_counter() - t
print(ev, ifo, "default", {k: s0[k] for k in ("sigma", "ell", "slow")}, "loglik", ll0, f"({dt:.1f} s per eval)", flush=True)
evals = []
orig = m._track
def counted(*a, **k):
    r = orig(*a, **k); evals.append(r.loglik); return r
m._track = counted
t = time.perf_counter(); new = m.calibrate([seg], maxiter=maxiter); dt = time.perf_counter() - t
s1 = {k: new[k][ifo] for k in ("sigma", "ell", "slow")}
m2 = registry.get("mains")(new); ll1 = m2._track(x, seg.fs, m2._ifo_settings(ifo), exclude=~use, iterations=2).loglik
# also the other detector's default settings, as a scale for "how much do settings matter"
other = "L1" if ifo == "H1" else "H1"
so = {**s0, **{k: m.settings[k][other] for k in ("sigma", "ell", "slow")}}
llo = orig(x, seg.fs, so, exclude=~use, iterations=2).loglik
print(ev, ifo, "recalibrated", s1, "loglik", ll1, "gain", ll1 - ll0, f"other-ifo settings {llo - ll0:+.1f}", f"({len(evals)} evals, {dt:.0f} s)", flush=True)
pickle.dump(dict(ev=ev, ifo=ifo, s0=s0, ll0=ll0, s1=s1, ll1=ll1, ll_other=llo, n_use=int(use.sum()), evals=evals),
            open(evdir(ev) / f"mains_cal_{ifo}.pkl", "wb"))
