import numpy as np, pickle, time
from overtone.core.driver import Decomposition
from overtone.data import DATA_DIR
t0=time.time()
d = Decomposition.load(DATA_DIR/"runs"/"GW150914_smart_filters.pkl")
print("loaded", time.time()-t0, [(c.name, c.kind, c.version) for c in d.components])
for c in d.components: print(c.name, c.settings)
for ifo, seg in d.event.segments.items():
    np.save(f"raw_{ifo}.npy", seg.data)
    for c in d.components:
        np.save(f"tmpl_{c.name}_{ifo}.npy", d.templates[c.name][ifo])
    pickle.dump(d.states["mains"][ifo], open(f"mains_{ifo}.pkl","wb"))
    print(ifo, seg.t0, seg.fs, seg.n, [ (m.start,m.end,m.purpose) for m in seg.masks])
print([ (h.index, h.seconds) for h in d.history])
