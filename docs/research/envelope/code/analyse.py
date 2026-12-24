"""Tables from the envelope pickles: block-power variance ratio vs surrogates, modulation-spectrum excess per decade,
narrow envelope lines (data vs surrogates), on-source (+-32 s) vs off-source 64-s windows.

uv run python docs/research/envelope/code/analyse.py GW150914 [...]
"""
import pickle
import sys

import numpy as np

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/envelope"
DEC = [(1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 10), (10, 50)]
EVENTS = sys.argv[1:]


def modratio(d, S, lo, hi):
    k = (d["fm"] >= lo) & (d["fm"] < hi)
    sm = np.mean([s["mod"][k].mean() for s in S])
    ss = np.std([s["mod"][k].mean() for s in S])
    return d["mod"][k].mean() / sm, ss / sm


def lines(d, S, thr=3.0, fmin=2e-3):
    """Envelope lines: long-periodogram bins where data / (max over surrogates, 9-bin smoothed) > thr,
    and data / local running median > 30."""
    from scipy.ndimage import maximum_filter1d, median_filter
    fl, P = d["fl"], d["modl"]
    smax = maximum_filter1d(np.max([s["modl"] for s in S], 0), 5)
    loc = median_filter(P, 201)
    k = (fl > fmin) & (P > thr * smax) & (P > 30 * loc)
    idx = np.where(k)[0]
    # merge neighbours, keep the max
    out = []
    for i in idx:
        if out and i - out[-1][0] <= 3:
            if P[i] > P[out[-1][0]]:
                out[-1] = (i, )
            continue
        out.append((i, ))
    return [(fl[i], P[i] / loc[i], P[i] / smax[i]) for (i, ) in out]


def onoff(d, half=32):
    t, p, g = d["t1"], d["p1"], d["g1"]
    on = (np.abs(t) <= half) & g
    stat = lambda m: (p[m].mean(), p[m].std())
    s_on = stat(on)
    offs = []
    for c in np.arange(t[0] + half, t[-1] - half, 2 * half):
        m = (np.abs(t - c) <= half) & g & (np.abs(t) > 3 * half)
        if m.sum() > 1.5 * half:
            offs.append(stat(m))
    offs = np.array(offs)
    pm = (1 + np.sum(offs[:, 0] >= s_on[0])) / (len(offs) + 1)
    ps = (1 + np.sum(offs[:, 1] >= s_on[1])) / (len(offs) + 1)
    return s_on, pm, ps, offs


MODE = "gated" if "--gated" in EVENTS else "all"
EVENTS = [e for e in EVENTS if not e.startswith("--")]
for e in EVENTS:
    R = pickle.load(open(f"{OUT}/{e}.pkl", "rb"))
    for ifo, r in R.items():
        gf = r["data"]["_gatefrac"], [s["_gatefrac"] for s in r["sur"]]
        D = {k: v[MODE] for k, v in r["data"].items() if k[0] != "_"}
        S = [{k: v[MODE] for k, v in s.items() if k[0] != "_"} for s in r["sur"]]
        print(f"\n##### {e} {ifo} [{MODE}] gated frac data {gf[0]:.4f} sur {gf[1]}  raw-power share <10/15/20/30 Hz: "
              + " ".join(f"{v:.3f}" for v in r["lowshare"].values()))
        print("variant  | block-power var ratio data/sur at T=" + ",".join(str(T) for T in D["raw"]["bvar"])
              + " | mod-spec ratio per decade 1mHz..50Hz (sur rel. sd) | on-source mean,sd p-values")
        for v in D:
            bv = [D[v]["bvar"][T] / np.mean([s[v]["bvar"][T] for s in S]) for T in D[v]["bvar"]]
            mr = [modratio(D[v], [s[v] for s in S], lo, hi) for lo, hi in DEC]
            (m, sd), pm, ps, offs = onoff(D[v])
            print(f"{v:6s} | " + " ".join(f"{x:6.2f}" for x in bv) + " | "
                  + " ".join(f"{a:6.2f}({b:.2f})" for a, b in mr)
                  + f" | on mean {m:.3f} p={pm:.2f}, sd {sd:.3f} p={ps:.2f} (off sd med {np.median(offs[:,1]):.3f})")
        for v in ("raw", "white", "b16", "b32", "b64", "b128"):
            L = lines(D[v], [s[v] for s in S])
            if L:
                L = sorted(L, key=lambda z: -z[1])[:8]
                print(f"  lines {v}: " + ", ".join(f"{f:.4f}Hz(x{a:.0f},sur x{b:.0f})" for f, a, b in L))
