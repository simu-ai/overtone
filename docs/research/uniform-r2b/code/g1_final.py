"""Final check of the proposed mains v1.3 (patched copy of src/overtone/models/mains in the scratch folder, imported as
``mains_v13``): edge fix + L1 60 Hz carrier envelope. Against the snapshot's v1.2 template:
  - line residue in the first/last 64 s and mid-segment; L1 60 Hz AM/PM spectra;
  - round-1 metric on 64 s cells (hour-mean excess, z > 10 / expectation, KS, AD) for 15-60 and 60-300 Hz, and the
    hour-mean 64 s excess at the L1 60 Hz carrier and its sidebands;
  - held-out gaps (8 s every 64 s excluded from the fit);
  - hard-edged burst inside the protected window: template must not change;
  - sigma(36+36) and BNS range (docs/research/combs/code/scripts/fom.py, median 64 s Welch)."""
import pickle
import sys

import numpy as np

HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
sys.path.insert(0, HERE.rsplit("/", 2)[0] + "/combs/code/scripts")
sys.path.insert(0, HERE.rsplit("/", 2)[0] + "/uniform/code")
from r2b import *  # noqa
sys.path.insert(0, SCR + "pkg")
from mains_v13.model import MainsComponent as V13  # noqa
from a3_variants import edge_metric, mid_metric  # noqa
from mainsfit import gap_mask, gap_score, ampm  # noqa  (mainsfit patches the v1.2 module only)
import common as c1  # noqa
from s1_metric import stats  # noqa
from fom import sigma2, bns_range  # noqa


def fit13(ifo, x, gaps=None):
    comp = V13()
    seg = segment(ifo, x)
    if gaps is None:
        st = comp.fit(seg)
        return comp, seg, st, comp.template(st, seg)
    # held-out: exclude the gaps exactly as mainsfit.fit does for v1.2 (the body of MainsComponent.fit, with
    # the gap samples removed from the usable samples)
    import mains_v13.model as m13
    from dataclasses import replace
    xx, use = comp._prepare(seg)
    use = use & ~gaps
    s = comp._ifo_settings(ifo)
    track = comp._track(xx, FS, s, exclude=~use)
    coeffs = np.array([m13.refit_coupling(track, xx, FS, n)[0] for n in track.harmonics])
    extra = comp._fit_extra(track, xx, FS, s)
    env = {n: m13.fit_envelope(track, xx, FS, n, coeffs[track.harmonics.index(n)], p)
           for n, p in s.get("envelope", {}).items() if n in track.harmonics}
    st = replace(track, coeffs=coeffs, params={**track.params, "extra": extra, "envelope": env})
    return comp, seg, st, comp.template(st, seg)


def welch64(x, average="median"):
    n = int(64 * FS); w = np.hanning(n); norm = FS * (w ** 2).sum(); P = []
    for s in range(0, len(x) - n + 1, n // 2):
        if s + n > (TC - 30) * FS and s < (TC + 30) * FS:
            continue
        X = np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w); P.append(2 * np.abs(X) ** 2 / norm)
    from scipy.signal._spectral_py import _median_bias
    P = np.array(P)
    if average == "mean":
        return np.fft.rfftfreq(n, 1 / FS), P.mean(0)
    return np.fft.rfftfreq(n, 1 / FS), np.median(P, 0) / _median_bias(len(P))


def burst_test(ifo, x):
    t = np.arange(len(x)) / FS
    w = (t >= PROT[0] + 0.5) & (t < PROT[1] - 0.5)
    xb = x.copy()
    xb[w] += 1e-18 * np.cos(2 * np.pi * 60.2 * t[w])        # hard-edged, ~1e4 x the line, at the AM sideband
    _, _, _, ta = fit13(ifo, x)
    _, _, _, tb = fit13(ifo, xb)
    return np.max(np.abs(ta - tb)), np.max(np.abs(ta))


if __name__ == "__main__":
    out = {}
    for ifo in sys.argv[1:] or ("L1", "H1"):
        x = partial(ifo)
        old = get(ifo, "mains")
        comp, seg, st, tpl = fit13(ifo, x)
        np.save(SCR + f"cache/tpl_v13_{ifo}.npy", tpl)
        pickle.dump(st, open(SCR + f"cache/mains_v13_{ifo}.pkl", "wb"))
        st12 = pickle.load(open(SCR + "cache/mains_v12_" + ifo + ".pkl", "rb"))
        r_old, r_new = x - old, x - tpl
        print(f"== {ifo}", flush=True)
        e0, e1 = edge_metric(r_old, ifo, st12), edge_metric(r_new, ifo, st)
        m0, m1 = mid_metric(r_old, ifo, st12), mid_metric(r_new, ifo, st)
        for f0 in (60, 120, 180):
            print(f"  edge {f0} Hz (Hz-eq.s, first+last 64 s): v1.2 {sum(e0[f0]):.1f} -> v1.3 {sum(e1[f0]):.1f}; "
                  f"mid-segment per 64 s v1.2 {m0[f0][0]:.1f} -> v1.3 {m1[f0][0]:.1f}", flush=True)
        for f0, n in ((60, 1), (180, 3)):
            *_, a0 = ampm(r_old, old, ifo, f0, n, st12)
            *_, a1 = ampm(r_new, tpl, ifo, f0, n, st)
            print(f"  {f0} Hz model frame (Hz-eq): slowPM {a0['slowPM']:.3f} -> {a1['slowPM']:.3f}, slowAM "
                  f"{a0['slowAM']:.3f} -> {a1['slowAM']:.3f}, sbAM {a0['sbAM']:.3f} -> {a1['sbAM']:.3f}, sbPM "
                  f"{a0['sbPM']:.3f} -> {a1['sbPM']:.3f}", flush=True)
        # round-1 metric, 64 s cells; hour-mean at the 60 Hz carrier and sidebands
        for name, r in (("v1.2", r_old), ("v1.3", r_new)):
            f, t, Z = c1.normalised(r, 64.0)
            m = Z.mean(0)
            df = f[1] - f[0]
            car = np.sum(m[(f >= 59.95) & (f <= 60.06)] - 1) * df
            lo = np.sum(m[(f >= 59.70) & (f <= 59.89)] - 1) * df
            hi = np.sum(m[(f >= 60.11) & (f <= 60.30)] - 1) * df
            s = [stats(f, Z, b, 64.0) for b in ((15, 60), (60, 300))]
            print(f"  {name}: 64 s hour-mean excess at 60 Hz carrier {car:.3f}, lower sb {lo:.3f}, upper sb {hi:.3f} Hz-eq; "
                  f"min cell-mean within 59.6-60.4 Hz {m[(f > 59.6) & (f < 60.4)].min():.2f}; "
                  + "; ".join(f"{b}: excess {q['fexcess_Hz']:.2f} Hz-eq, z>10/exp {q['frac>10/exp']:.1f}, KS {q['KS_D']:.4f}, AD {q['AD']:.1f}"
                              for b, q in zip(("15-60", "60-300"), s)), flush=True)
        fw, P0 = welch64(r_old)
        _, P1 = welch64(r_new)
        print(f"  sigma(36+36) {100 * (np.sqrt(sigma2(fw, P1) / sigma2(fw, P0)) - 1):+.4f} %, BNS {bns_range(fw, P0):.3f} -> "
              f"{bns_range(fw, P1):.3f} Mpc (median 64 s Welch)", flush=True)
        fw, P0 = welch64(r_old, "mean")
        _, P1 = welch64(r_new, "mean")
        k = (fw > 59.5) & (fw < 60.5)
        from scipy.ndimage import median_filter
        fl = median_filter(P0, size=257, mode="nearest")
        print(f"  sigma(36+36) {100 * (np.sqrt(sigma2(fw, P1) / sigma2(fw, P0)) - 1):+.4f} %, BNS {bns_range(fw, P0):.3f} -> "
              f"{bns_range(fw, P1):.3f} Mpc (mean 64 s Welch); 59.5-60.5 Hz mean PSD / floor {np.mean((P0 / fl)[k]):.2f} -> "
              f"{np.mean((P1 / fl)[k]):.2f} (min {np.min((P1 / fl)[k]):.2f})", flush=True)
        # held-out gaps: v1.2-fix (mainsfit) vs v1.3
        gaps = gap_mask(len(x))
        _, _, sg, tg = fit13(ifo, x, gaps)
        g13 = gap_score(x - tg, ifo, sg, gaps)
        tg12 = np.load(SCR + f"cache/tplgap_fix_{ifo}.npy")
        sg12 = pickle.load(open(SCR + f"cache/mainsgap_fix_{ifo}.pkl", "rb"))
        g12 = gap_score(x - tg12, ifo, sg12, gaps)
        for f0 in (60, 120, 180):
            print(f"  held-out gaps {f0} Hz: v1.2+edge-fix {g12[f0][0]:.3f} +- {g12[f0][1]:.3f} -> v1.3 {g13[f0][0]:.3f} "
                  f"+- {g13[f0][1]:.3f} Hz-eq", flush=True)
        d, a = burst_test(ifo, x)
        print(f"  burst in the protected window: max |template change| {d:.3e} (template max {a:.3e})", flush=True)
