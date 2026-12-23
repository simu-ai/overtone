"""Part 2d, second half: does a heteroscedastic (time-varying PSD) or Student-t measurement likelihood change the mains
fit or its hyperparameters? Real data, edge-fixed fit. For each likelihood: tracker log-likelihood, ML nu on a grid,
phase / template change vs the Gaussian constant-R fit, held-out gap score, slow PM; and a profile over the wobble
sigma (x0.7, x1, x1.4) to see whether the hyperparameter optimum moves."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mainsfit import *  # noqa
import robust_ekf as rk

rk.install()


def scale_for(ifo, t):
    tv = np.load(SCR + f"cache/tvpsd_{ifo}.npz")
    out = []
    for n in (1, 2, 3):
        kf = np.argmin(np.abs(tv["f"] - 60 * n))
        out.append(np.exp(np.interp(t, tv["t"], tv["G"][:, kf].astype(float))))
    return np.array(out)


def run(ifo, x, hetero, nu, settings=None, gaps=None, extra=False):
    rk.CFG["nu"] = nu
    rk.CFG["scale"] = None
    if hetero:
        t = np.arange(int(len(x) / FS * 2)) / 2.0
        rk.CFG["scale"] = scale_for(ifo, t)
    try:
        return fit(ifo, x, settings, gaps=gaps, extra=extra)
    finally:
        rk.CFG["nu"], rk.CFG["scale"] = None, None


if __name__ == "__main__":
    for ifo in sys.argv[1:] or ("L1", "H1"):
        x = partial(ifo)
        gaps = gap_mask(len(x))
        _, _, s0, t0 = run(ifo, x, False, None)
        ref = np.load(SCR + f"cache/tpl_fix_{ifo}.npy")
        print(f"{ifo} Gaussian const R: loglik {s0.loglik:.1f}", flush=True)
        results = {}
        for hetero in (False, True):
            for nu in (None, 5.0, 10.0, 20.0, 50.0, 200.0):
                if not hetero and nu is None:
                    results[(hetero, nu)] = s0.loglik
                    continue
                _, _, s, _ = run(ifo, x, hetero, nu)
                results[(hetero, nu)] = s.loglik
                print(f"   hetero={hetero} nu={nu}: loglik {s.loglik:.1f} (vs Gaussian const {s.loglik - s0.loglik:+.1f}); "
                      f"phase change rms {np.std((s.phi - s0.phi)[s0.params['use']]):.2e} rad", flush=True)
        best = max(results, key=results.get)
        print(f"{ifo}: ML likelihood choice hetero={best[0]} nu={best[1]}", flush=True)
        for key in ((False, None), best):
            comp, seg, s, tpl = run(ifo, x, *key, extra=True)
            _, _, sg, tg = run(ifo, x, *key, gaps=gaps, extra=True)
            gs = gap_score(x - tg, ifo, sg, gaps)
            line = []
            for f0, n in ((60, 1), (120, 2), (180, 3)):
                *_, sm = ampm(x - tpl, tpl, ifo, f0, n, s)
                line.append(f"{f0}: slowPM {sm['slowPM']:.3f} gap {gs[f0][0]:.3f}+-{gs[f0][1]:.3f}")
            dt = tpl - t0 if key != (False, None) else tpl - ref
            print(f"   {key}: template change rms {np.std(dt):.2e} (template rms {np.std(tpl):.2e}) | " + " | ".join(line),
                  flush=True)
        # hyperparameter profile: wobble sigma x (0.7, 1, 1.4)
        base = mm.MainsComponent.default_settings()
        for key in ((False, None), best):
            prof = []
            for fac in (0.7, 1.0, 1.4):
                st = {**base, "sigma": {**base["sigma"], ifo: base["sigma"][ifo] * fac}}
                _, _, s, _ = run(ifo, x, *key, settings=st)
                prof.append(s.loglik)
            prof = np.array(prof) - prof[1]
            print(f"   sigma profile {key}: lnL(x0.7, x1, x1.4) - lnL(x1) = {np.round(prof, 1)}", flush=True)
