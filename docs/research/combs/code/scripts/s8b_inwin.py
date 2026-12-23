"""In-window prediction per comb: fit with 60 extra 5 s protected windows (as s8) and with fewer windows; score
whitened gain inside the window interiors per comb, prediction vs full-data fit."""
import numpy as np, pickle, sys, time
import overtone.models as om
om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
from overtone.models.comb.model import CombComponent, CombState
from overtone.core import Segment, Interval
from wcv import *
ifo = sys.argv[1]; nwin = int(sys.argv[2]) if len(sys.argv) > 2 else 60
res = load(ifo); prot = (Interval(GPS - 4, GPS + 1),)
seg = Segment(res, FS, T0, ifo, "GW150914", masks=prot)
comp = CombComponent(); st = pickle.load(open(SCR / f"proto_state_{ifo}.pkl", "rb"))
yw, u = get_white(ifo); fw, C = whitener(ifo, None, None)
rng = np.random.default_rng(11); wins = []
while len(wins) < nwin:
    s = rng.uniform(20, 3815)
    if abs(s - TM) < 40 or any(abs(s - q) < 12 for q in wins): continue
    wins.append(s)
st3 = comp.fit(Segment(res, FS, T0, ifo, "GW150914", masks=prot + tuple(Interval(T0 + s, T0 + s + 5) for s in wins)))
test = np.zeros(N, bool)
for s in wins: test[int((s + 0.5) * FS):int((s + 4.5) * FS)] = True
tot_full = np.zeros(N); tot_pred = np.zeros(N)
for a, b in zip(st.combs, st3.combs):
    mf = apply_white(comp.template(CombState([a]), seg), fw, C); mp = apply_white(comp.template(CombState([b]), seg), fw, C)
    tot_full += mf; tot_pred += mp
    gp = np.sum(yw[test] ** 2) - np.sum((yw[test] - mp[test]) ** 2); gf = np.sum(yw[test] ** 2) - np.sum((yw[test] - mf[test]) ** 2)
    print(f"{ifo} {nwin} windows  {a.name:14s} kept {len(a.k):5d}/{len(b.k):5d}  gain pred {gp:8.1f}  full {gf:8.1f}  power {np.sum(mf[test]**2):8.1f}  |pred-full|^2 {np.sum((mp[test]-mf[test])**2):8.1f}", flush=True)
gp = np.sum(yw[test] ** 2) - np.sum((yw[test] - tot_pred[test]) ** 2); gf = np.sum(yw[test] ** 2) - np.sum((yw[test] - tot_full[test]) ** 2)
print(f"{ifo} {nwin} windows  TOTAL gain pred {gp:.1f} full {gf:.1f} power {np.sum(tot_full[test]**2):.1f}")
