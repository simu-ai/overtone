"""The prototype CombComponent on the real hour: runtime, teeth kept, sigma, line ratios, burst test, in-window
prediction in artificial 5 s protected windows."""
import numpy as np, pickle, sys, time
pass
import overtone.models as om
om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
from overtone.models.comb.model import CombComponent
from overtone.core import Segment, Interval
from fom import sigma2, bns_range
from wcv import *


def welch64(x):
    n = int(64 * FS); w = np.hanning(n); norm = FS * (w ** 2).sum(); P = []
    for s in range(0, N - n + 1, n // 2):
        if s + n > (TM - 30) * FS and s < (TM + 30) * FS: continue
        X = np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w); P.append(2 * np.abs(X) ** 2 / norm)
    from scipy.signal._spectral_py import _median_bias
    P = np.array(P); return np.fft.rfftfreq(n, 1 / FS), np.median(P, 0) / _median_bias(len(P))


if __name__ == "__main__":
    ifo = sys.argv[1]
    res = load(ifo)
    prot = (Interval(GPS - 4, GPS + 1),)
    seg = Segment(res, FS, T0, ifo, "GW150914", masks=prot)
    comp = CombComponent()
    t0 = time.time(); st = comp.fit(seg); t1 = time.time(); tm = comp.template(st, seg); t2 = time.time()
    print(f"{ifo}: fit {t1-t0:.1f} s, template {t2-t1:.1f} s")
    for c in st.combs:
        print(f"   {c.name:16s} present={c.present!s:5s} teeth kept {len(c.k):5d}  sig {c.n_sig} (copies max {c.n_null}), "
              f"stack z {c.stack_z:.1f}  (snr2>30: {(c.snr2>30).sum()})")
    np.save(SCR / f"proto_tmpl_{ifo}.npy", tm); pickle.dump(st, open(SCR / f"proto_state_{ifo}.pkl", "wb"))
    f, P0 = welch64(res); _, P1 = welch64(res - tm)
    s0, s1 = np.sqrt(sigma2(f, P0)), np.sqrt(sigma2(f, P1))
    b0, b1 = bns_range(f, P0), bns_range(f, P1)
    print(f"   sigma(36+36) {100*(s1/s0-1):+.3f} %; BNS {b0:.3f} -> {b1:.3f} Mpc ({100*(b1/b0-1):+.3f} %)")
    pickle.dump(dict(f=f, P0=P0, P1=P1), open(SCR / f"proto_psd_{ifo}.pkl", "wb"))
    # burst test: hard-edged loud noise burst inside the protected window
    x2 = res.copy(); i0, i1 = int((GPS - 3 - T0) * FS), int((GPS + 0.5 - T0) * FS)
    x2[i0:i1] += 1e-17 * np.random.default_rng(5).standard_normal(i1 - i0)
    st2 = comp.fit(Segment(x2, FS, T0, ifo, "GW150914", masks=prot))
    same = all(np.array_equal(a.k, b.k) and np.array_equal(a.amp, b.amp) for a, b in zip(st.combs, st2.combs))
    print("   burst test: states identical to the bit:", same,
          "; max |template diff|:", np.abs(comp.template(st2, seg) - tm).max())
    # in-window prediction: 60 extra protected 5 s windows, fitted at once; whitened gain inside them
    yw, u = get_white(ifo)
    fw, C = whitener(ifo, None, None)
    rng = np.random.default_rng(11); wins = []
    while len(wins) < 60:
        s = rng.uniform(20, 3815)
        if abs(s - TM) < 40 or any(abs(s - q) < 12 for q in wins): continue
        wins.append(s)
    masks = prot + tuple(Interval(T0 + s, T0 + s + 5) for s in wins)
    st3 = comp.fit(Segment(res, FS, T0, ifo, "GW150914", masks=masks))
    tm3 = comp.template(st3, seg)
    mw_in, mw_out = apply_white(tm3, fw, C), apply_white(tm, fw, C)
    test = np.zeros(N, bool)
    for s in wins: test[int((s + 0.5) * FS):int((s + 4.5) * FS)] = True     # interior of each window
    g_pred = np.sum(yw[test] ** 2) - np.sum((yw[test] - mw_in[test]) ** 2)
    g_full = np.sum(yw[test] ** 2) - np.sum((yw[test] - mw_out[test]) ** 2)
    err = np.sum((mw_in[test] - mw_out[test]) ** 2)
    print(f"   in-window (60 x 4 s interiors): gain predicted {g_pred:.1f}, gain with the full-data fit {g_full:.1f}, "
          f"comb power there {np.sum(mw_out[test]**2):.1f}; |pred - full|^2 = {err:.2f} (whitened units, sd of gain ~{2*np.sqrt(np.sum(mw_out[test]**2)):.1f})")
