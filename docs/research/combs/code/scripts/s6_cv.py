import numpy as np, pickle, sys, time
from wcv import *
from models import *
name = sys.argv[1]; ifo = SPECS[name][0]
yw, u = get_white(ifo); t0 = time.time()
cb = Comb(name, yw, u); print(name, "noise ready", round(time.time() - t0), "s; teeth usable:", sum(p["ok"].sum() for p in cb.parts), "catalogue:", sum(p["cat"].sum() for p in cb.parts))
FCUT = {"L1_1": 60.0, "L1_1.9464": 60.0, "L1_1.9464_nosb": 60.0, "H1_16": None, "H1_8odd": None, "L1_0.1": None}[name]
models = {"cat": cb.model("cat"), "sig": cb.model("sig"), "all": cb.model("all"), "shrink": cb.model("shrink"),
          "sigshrink": cb.model("sigshrink")}
if FCUT:
    for fc in (40.0, 60.0, 100.0):
        models[f"shrink<={fc:.0f}Hz"] = cb.model("shrink", fcut=fc)
    models["all<=60Hz"] = cb.model("all", fcut=FCUT)
if name == "L1_0.1":
    lat = pickle.load(open(SCR / "teeth_L1_0.1.pkl", "rb"))
    from s3_lattice import ab
    def nonneg(p):
        m = np.rint(p["f"] * 10).astype(int); out = np.zeros(p["K"], bool)
        for i in np.where(p["ok"])[0]:
            a, b = ab(int(m[i])); out[i] = a >= 0 and b >= 0
        return out
    models["lattice_shrink"] = cb.model("shrink", extra=nonneg); models["lattice_sig"] = cb.model("sig", extra=nonneg)
    for fc in (200.0, 500.0, 1000.0):
        models[f"shrink<={fc:.0f}Hz"] = cb.model("shrink", fcut=fc)
        models[f"lattice_shrink<={fc:.0f}Hz"] = cb.model("shrink", fcut=fc, extra=nonneg)
res = {}
for fname, folds in [("cv16", folds_blocks(u)), ("win5", folds_windows(u))]:
    t1 = time.time(); r = cv_multi(yw, folds, models, "sig"); res[fname] = r
    for mn, (G, sd, dG, dsd) in r.items():
        print(f"  {fname:5s} {mn:15s} held-out gain {G:9.1f} +- {sd:6.1f};  minus 'sig': {dG:+8.1f} +- {dsd:5.1f}", flush=True)
    print(f"  [{time.time()-t1:.0f}s]", flush=True)
pickle.dump(res, open(SCR / f"cv_{name}.pkl", "wb"))
