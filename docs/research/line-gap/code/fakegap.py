"""Fake-gap held-out test: refit one noise component with an extra protected interval placed off-source, and
measure the residual's line-band power vs time around the fake gap (truth = real data there) and around the real gap.

uv run python docs/research/line-gap/code/fakegap.py RUNFILE IFO COMP[,COMP] OFFSET OUTTAG
(resonance: v1.0 = gap_fill None, v1.1g2 = template_guard 2, v1.1 = the default; the "orig" fit is the saved v1.0 run)
"""
import sys, time, warnings, pickle
warnings.filterwarnings("ignore")
import numpy as np
from dataclasses import replace
from overtone.core import Decomposition
from overtone.core.segment import Interval

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/line-gap/"


def bands_of(comp, state, ifo):
    if comp.name == "resonance":
        return [(b.lo, b.hi) for b in state.bands if b.fit is not None]
    return list(comp.occupied(state, ifo))


def band_power(r, fs, bands, rate=4.0):
    """(n_bands, M) |complex envelope|^2 of r in each band (sharp FFT mask), at `rate` Hz."""
    n = len(r); T = n / fs
    M = int(round(rate * T))
    X = np.fft.rfft(r)
    out = []
    for lo, hi in bands:
        j = np.arange(int(np.ceil(lo * T)), int(np.floor(hi * T)) + 1)
        jc = int(round((lo + hi) / 2 * T))
        sub = np.zeros(M, complex)
        sub[(j - jc) % M] = X[j]
        e = np.fft.ifft(sub) * (M * 2 / n)
        out.append(np.abs(e) ** 2)
    return np.array(out)


def profile(P, t, centre, far):
    """sum over bands of power / its far mean, per 1 s bin of t - centre in [-60, 60)."""
    norm = P[:, far].mean(1, keepdims=True)
    S = (P / norm).mean(0)
    edges = np.arange(-60, 61, 1.0)
    idx = np.digitize(t - centre, edges) - 1
    prof = np.array([S[idx == k].mean() if np.any(idx == k) else np.nan for k in range(len(edges) - 1)])
    return edges[:-1] + 0.5, prof


def main():
    run, ifo, comps, offset, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), float(sys.argv[4]), sys.argv[5]
    t0 = time.time()
    dec = Decomposition.load(run)
    print("load", round(time.time() - t0), flush=True)
    ev = dec.event; seg = ev.segments[ifo]; gps = ev.gps
    prot = [m for m in seg.masks if m.purpose == "protected"][0]
    a, b = prot.start - gps, prot.end - gps
    fake = Interval(gps + offset + a, gps + offset + b)
    segf = replace(seg, masks=seg.masks + (fake,))
    assert (~segf.fit_mask()).sum() > (~seg.fit_mask()).sum()
    fs = seg.fs; n = seg.n
    t = seg.t0 + np.arange(int(round(4.0 * n / fs))) / 4.0 - gps
    res = {"run": run, "ifo": ifo, "offset": offset, "protect": (a, b)}
    import copy
    jobs = []
    for name in comps:
        if name == "resonance":
            jobs += [("resonance", "resonance_v10", {"gap_fill": None}),
                     ("resonance", "resonance_v11g2", {"gap_fill": 24.0, "template_guard": 2.0}),
                     ("resonance", "resonance_v11", {"gap_fill": 24.0, "template_guard": 0.0})]
        else:
            jobs.append((name, name, {}))
    for name, key, over in jobs:
        c0 = next(c for c in dec.components if c.name == name)
        c = type(c0)({**c0.settings, **over})
        if name == "resonance":
            c.settings.setdefault("gap_fill", 24.0); c.settings.setdefault("template_guard", 2.0)

        others = sum(dec.templates[o.name][ifo] for o in dec.components if o.name != name)
        partial = seg.data - others
        ctx = {r: dec.states[r][ifo] for r in c.requires} if c.requires else None
        tt = time.time()
        st = c.fit(segf.with_data(partial), None, ctx) if ctx is not None else c.fit(segf.with_data(partial), None)
        tf = time.time() - tt
        tpl_f = c.template(st, segf)
        tpl_o = dec.templates[name][ifo]
        bands = bands_of(c, dec.states[name][ifo], ifo)
        if not bands:
            print(f"{key}: no bands", flush=True); continue
        r_o, r_f = partial - tpl_o, partial - tpl_f
        Po, Pf = band_power(r_o, fs, bands), band_power(r_f, fs, bands)
        Pd = band_power(tpl_f - tpl_o, fs, bands)
        Praw = band_power(partial, fs, bands)
        mid_real, mid_fake = (a + b) / 2, offset + (a + b) / 2
        far = (np.abs(t - mid_real) > 100) & (np.abs(t - mid_fake) > 100) & (t - t[0] > 60) & (t[-1] - t > 60)
        d = {"bands": bands, "fit_seconds": tf}
        for k, P in (("orig", Po), ("fake", Pf)):
            for where, cen in (("real", mid_real), ("fakeloc", mid_fake)):
                x, p = profile(P, t, cen, far)
                d[f"{k}_{where}"] = p
        # template difference relative to the residual floor (far mean of orig residual)
        norm = Po[:, far].mean(1, keepdims=True)
        x, p = profile(Pd / norm * Po[:, far].mean(1, keepdims=True) / Po[:, far].mean(1, keepdims=True), t, mid_fake, far)
        S = (Pd / norm).mean(0)
        edges = np.arange(-60, 61, 1.0); idx = np.digitize(t - mid_fake, edges) - 1
        d["diff_fakeloc"] = np.array([S[idx == k].mean() for k in range(len(edges) - 1)])
        S = (Praw / norm).mean(0); idx = np.digitize(t - mid_fake, edges) - 1
        d["raw_fakeloc"] = np.array([S[idx == k].mean() for k in range(len(edges) - 1)])
        d["x"] = x
        # per band: excess residual power within fake gap +-20 s (fake fit) vs same window orig fit
        w = np.abs(t - mid_fake) < (b - a) / 2 + 20
        d["band_excess_fake"] = (Pf[:, w].mean(1) / norm[:, 0])
        d["band_excess_orig"] = (Po[:, w].mean(1) / norm[:, 0])
        wr = np.abs(t - mid_real) < (b - a) / 2 + 20
        d["band_excess_real"] = (Po[:, wr].mean(1) / norm[:, 0])
        res[key] = d
        def s(p): return f"{np.nanmean(p[40:80]):.3f}"
        print(f"{key}: fit {tf:.0f}s, {len(bands)} bands; mean excess +-20 s: orig@fake {s(d['orig_fakeloc'])} "
              f"fake@fake {s(d['fake_fakeloc'])} orig@real {s(d['orig_real'])}  diff@fake {s(d['diff_fakeloc'])}",
              flush=True)
    pickle.dump(res, open(OUT + f"diag_{tag}.pkl", "wb"))


if __name__ == "__main__":
    main()
