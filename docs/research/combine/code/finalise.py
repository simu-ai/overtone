"""Apply combine.injection_null's scan_margin (8 s; added after the production run) to the saved nulls: drop the
injections whose template support lies within 8 s of the +-256 s scan edges, store ``keep`` and recompute every
p_<variant> in data/runs/<EVENT>-lvk_null.npz. Idempotent.

uv run python docs/research/combine/code/finalise.py"""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np

import runs
from analyse import keep_mask, pval

for e in runs.all_events():
    p = runs.RUNS / f"{e}-lvk_null.npz"
    if not p.exists():
        print(f"{e}: no null")
        continue
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    protect = json.loads((runs.RUNS / f"{e}-lvk_mask.json").read_text())["protect"]
    keep = keep_mask(d, protect)
    d["keep"] = keep
    on = float(d["rho2_on"])
    ifos = [k[len("z_on_"):] for k in d if k.startswith("z_on_")]
    for k in list(d):
        if not k.startswith("rho2_") or k == "rho2_on":
            continue
        v = k[len("rho2_"):]
        kk = keep[d["select_index"]] if v == "own" else keep
        d[f"p_{v}"] = np.asarray(pval(on, d[k][kk]))
        for i in ifos:
            if f"z_{v}_{i}" in d:
                d[f"p_{v}_{i}"] = np.asarray(pval(float(d[f"z_on_{i}"]), d[f"z_{v}_{i}"][kk]))
    np.savez_compressed(p, **d)
    print(f"{e}: kept {int(keep.sum())}/{len(keep)}")
