"""Descriptive read-out of results.npz/json: the best and worst cell of every test decoded, and the near-merger
depletion profile (stacked on-source / null mean) of the echo delay curve and of the absolute-time maps.

uv run python docs/research/shortwin/code/describe.py [tag] -> ../describe<_tag>.json"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402
from stack import TESTS, DESCRIPTIVE  # noqa: E402

OUT = HERE.parent


def decode(t, i):
    fam, key = {**TESTS, **DESCRIPTIVE}[t]
    if key.endswith("_sc"):
        nt = len(lib.TS_SC) - 1
        b, k = divmod(i, nt)
        return f"t/M {lib.TS_SC[k]:.3g}-{lib.TS_SC[k + 1]:.3g}, f/f220 {lib.FS_SC[b]:.2f}-{lib.FS_SC[b + 1]:.2f}"
    if key.endswith("_ab"):
        nt = len(lib.TS_AB) - 1
        b, k = divmod(i, nt)
        return (f"{lib.TS_AB[k] * 1e3:g}-{lib.TS_AB[k + 1] * 1e3:g} ms, "
                f"{lib.FS_AB[b]:.0f}-{lib.FS_AB[b + 1]:.0f} Hz")
    grid = {"echo_M": (lib.D_M, "M"), "echo_pre_M": (lib.D_M, "M"), "echo_S": (lib.D_S * 1e3, "ms"),
            "comb_M": (lib.C_M, "M"), "comb_S": (lib.C_S * 1e3, "ms")}[key]
    return f"{key} at {grid[0][i]:.4g} {grid[1]}"


def main(tag=""):
    tg = f"_{tag}" if tag else ""
    R = np.load(OUT / f"results{tg}.npz")
    res = json.loads((OUT / f"results{tg}.json").read_text())
    d = {"cells": {}}
    for t, v in res["tests"].items():
        fam, key = {**TESTS, **DESCRIPTIVE}[t]
        s = (lib.TF_SL if fam == "tf" else lib.ECHO_SL)[key]
        on, mu = R[f"on_{fam}"][s], R[f"mu_{fam}"][s]
        d["cells"][t] = {"max": decode(t, v["argmax"]), "max_z": v["max_z"], "max_ratio": float(on[v["argmax"]] / mu[v["argmax"]]),
                         "min": decode(t, v["argmin"]), "min_z": v["min_z"],
                         "min_ratio": float(on[v["argmin"]] / mu[v["argmin"]])}
    s = lib.ECHO_SL["echo_S"]
    r = R["on_echo"][s] / R["mu_echo"][s]
    sd = R["sd_echo"][s] / R["mu_echo"][s]
    prof = {}
    for a, b in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 300), (300, 2000)):
        m = (lib.D_S * 1e3 >= a) & (lib.D_S * 1e3 < b)
        prof[f"{a}-{b} ms"] = {"ratio": float(np.mean(r[m])), "sd_single": float(np.mean(sd[m]))}
    d["echo_S_depletion"] = prof
    s = lib.ECHO_SL["echo_M"]
    r = R["on_echo"][s] / R["mu_echo"][s]
    profm = {}
    for a, b in ((0, 12), (12, 40), (40, 100), (100, 300), (300, 1000), (1000, 10001)):
        m = (lib.D_M >= a) & (lib.D_M < b) & R["cols_echo"][s]
        profm[f"{a}-{b} M"] = float(np.mean(r[m]))
    d["echo_M_depletion"] = profm
    nt = len(lib.TS_AB) - 1
    for key in ("post_ab", "pre_ab"):
        s = lib.TF_SL[key]
        rr = (R["on_tf"][s] / R["mu_tf"][s]).reshape(-1, nt)
        d[f"{key}_ratio_band_mean"] = {f"{lib.TS_AB[k] * 1e3:g}-{lib.TS_AB[k + 1] * 1e3:g} ms": float(np.mean(rr[:, k]))
                                       for k in range(nt)}
    (OUT / f"describe{tg}.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
