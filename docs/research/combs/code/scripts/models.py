"""Comb model definitions shared by CV, scoring and the burst test."""
import numpy as np, pickle, pandas as pd
from cl import *
from s1_teeth import clean_mask, CAT, VIOLIN, CALF

SUBD = 0.026525
SPECS = {   # name: ifo, list of (Delta, delta) sub-combs, catalogue family, fmin, fmax
    "H1_16":     ("H1", [(16.0, 0.0)], "H1 16 Hz comb", 15.0, 2000.0),
    "H1_8odd":   ("H1", [(16.0, 8.0)], "H1 16 Hz comb", 15.0, 2000.0),
    "L1_1":      ("L1", [(0.999974419, 0.250694)], "L1 1 Hz comb", 15.0, 2000.0),
    "L1_1.9464": ("L1", [(1.946428155, m * SUBD) for m in (0, 1, 2, -1, -2)], "L1 1.9464", 15.0, 2000.0),
    "L1_1.9464_nosb": ("L1", [(1.946428155, 0.0)], "L1 1.9464", 15.0, 2000.0),
    "L1_0.1":    ("L1", [(0.1, 0.0)], "0.1 Hz grid", 15.0, 2000.0),
}

def model_mask(ifo, f, fam):
    """teeth a comb model may use: no violin band, mains harmonic (+-0.5 Hz), calibration line, or catalogued
    line of another family within 0.05 Hz."""
    return clean_mask(ifo, f, fam)

class Comb:
    def __init__(self, name, yw, u):
        self.name = name; ifo, subs, fam, fmin, fmax = SPECS[name]
        self.ifo, self.subs, self.fam, self.fmin, self.fmax = ifo, subs, fam, fmin, fmax
        self.n_full = u.sum(); self.parts = []
        cache = SCR / f"noise_{name}.pkl"
        nz = pickle.load(open(cache, "rb")) if cache.exists() else None
        newnz = []
        for j, (D, d) in enumerate(subs):
            P = 1 / D
            if nz is None:
                nul = tooth_null(yw, u, P, d, fmax)
                med = np.median(nul, 0) / np.log(2); tm = np.sort(nul, 0)[:10].mean(0) * 12 / 10 * 0.83
                noise = np.maximum(med, np.mean(np.sort(nul, 0)[:11], 0))
                newnz.append(noise)
            else:
                noise = nz[j]
            K = len(noise); f = np.arange(K) * D + d
            ok = (f >= fmin) & model_mask(ifo, f, fam)
            self.parts.append(dict(P=P, d=d, K=K, f=f, ok=ok, noise=noise))
        if nz is None: pickle.dump(newnz, open(cache, "wb"))
        # de-duplicate teeth that coincide (within 1/(2T)) with teeth of an earlier sub-comb
        seen = np.concatenate([p["f"][p["ok"]] for p in self.parts[:1]]) if self.parts else np.array([])
        for p in self.parts[1:]:
            if len(seen):
                dist = np.min(np.abs(p["f"][:, None] - seen[None, :]), 1) if len(seen) * p["K"] < 5e7 else np.ones(p["K"])
                p["ok"] &= dist > 0.5 / T
            seen = np.r_[seen, p["f"][p["ok"]]]
        cat = CAT[(CAT.ifo == ifo) & CAT.family.str.contains(fam, regex=False)].f.values
        for p in self.parts:
            p["cat"] = np.zeros(p["K"], bool)
            for g in cat:
                i = int(round((g - p["d"]) * p["P"]))
                if 0 <= i < p["K"] and abs(p["f"][i] - g) < 2e-3: p["cat"][i] = True

    def amps(self, yw, train):
        return [comb_amps(yw, train, p["P"], p["d"], self.fmax)[0][:p["K"]] for p in self.parts]

    def coefs(self, A, train, kind, fcut=None, thr_p=0.01, extra=None):
        out = []; scale = self.n_full / train.sum()
        nteeth = sum(p["ok"].sum() for p in self.parts)
        for p, a in zip(self.parts, A):
            nz = p["noise"] * scale; Z = np.abs(a) ** 2 / nz
            ok = p["ok"].copy()
            if fcut is not None: ok &= p["f"] <= fcut
            if extra is not None: ok &= extra(p)
            if kind == "cat": sel = p["cat"].copy(); c = np.where(sel, a, 0)
            elif kind == "sig": sel = ok & (Z > -np.log(thr_p / nteeth)); c = np.where(sel, a, 0)
            elif kind == "all": c = np.where(ok, a, 0)
            elif kind == "shrink": c = np.where(ok, a * np.clip(1 - 1 / np.maximum(Z, 1e-12), 0, None), 0)
            elif kind == "sigshrink":
                sel = ok & (Z > -np.log(thr_p / nteeth)); c = np.where(sel, a * np.clip(1 - 1 / Z, 0, None), 0)
            out.append(c)
        return out

    def template(self, C, times=None, n=N):
        m = np.zeros(n if times is None else len(times))
        for p, c in zip(self.parts, C):
            nzk = np.nonzero(c)[0]
            if len(nzk) == 0: continue
            m += evaluate(c[:nzk.max() + 1], p["P"], p["d"], n=n, times=times)
        return m

    def model(self, kind, **kw):
        def fn(yw, train):
            A = self.amps(yw, train); return self.template(self.coefs(A, train, kind, **kw))
        return fn
