"""Realistic in-window prediction: one extra 5 s protected window per fit (as for an event), NW fits; whitened gain
in the 4 s interior per comb, prediction vs the full-data fit."""
import numpy as np, pickle, sys
import overtone.models as om
om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
from overtone.models.comb.model import CombComponent, CombState
from overtone.core import Segment, Interval
from wcv import *
ifo = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 16
res = load(ifo); prot = (Interval(GPS - 4, GPS + 1),)
seg = Segment(res, FS, T0, ifo, "GW150914", masks=prot)
comp = CombComponent(); st = pickle.load(open(SCR / f"proto_state_{ifo}.pkl", "rb"))
yw, u = get_white(ifo); fw, C = whitener(ifo, None, None)
full = [apply_white(comp.template(CombState([a]), seg), fw, C) for a in st.combs]
rng = np.random.default_rng(21); acc = np.zeros((len(st.combs), 4)); tot = np.zeros(4)
for w in range(NW):
    while True:
        s = rng.uniform(20, 3815)
        if abs(s - TM) > 40: break
    st1 = comp.fit(Segment(res, FS, T0, ifo, "GW150914", masks=prot + (Interval(T0 + s, T0 + s + 5),)))
    i0, i1 = int((s + 0.5) * FS), int((s + 4.5) * FS); y = yw[i0:i1]
    sp = np.zeros(i1 - i0); sf = np.zeros(i1 - i0)
    for j, (b, mf) in enumerate(zip(st1.combs, full)):
        mp = apply_white(comp.template(CombState([b]), seg), fw, C)[i0:i1]; f_ = mf[i0:i1]
        acc[j] += [np.sum(y**2) - np.sum((y - mp)**2), np.sum(y**2) - np.sum((y - f_)**2), np.sum(f_**2), np.sum((mp - f_)**2)]
        sp += mp; sf += f_
    tot += [np.sum(y**2) - np.sum((y - sp)**2), np.sum(y**2) - np.sum((y - sf)**2), np.sum(sf**2), np.sum((sp - sf)**2)]
    print(f"window {w} at {s:.0f} s: total gain pred {tot[0]:.1f} full {tot[1]:.1f} power {tot[2]:.1f}", flush=True)
for c, a in zip(st.combs, acc):
    print(f"{ifo} {c.name:14s} gain pred {a[0]:8.1f} full {a[1]:8.1f} power {a[2]:8.1f} |pred-full|^2 {a[3]:7.2f}")
print(f"{ifo} TOTAL ({NW} x 4 s) gain pred {tot[0]:.1f} full {tot[1]:.1f} power {tot[2]:.1f} |pred-full|^2 {tot[3]:.2f}; sd(gain) ~ {2*np.sqrt(tot[2]):.1f}")
