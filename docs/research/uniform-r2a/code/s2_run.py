"""Resonance prototype on the frozen v0.2 residual: backfitted cluster fits (Jacobi sweeps with gap in-painting),
greedy mode building, held-out comparison of model kinds per cluster, production template.

Sweep 0: every cluster, kind F (fixed sinusoids), its Welch candidates, on the faded residual.
Sweep 1: X_i = rfft(w (x - T_all)) + Z_i  (others removed, own previous template in-painted), greedy build (C).
Sweep 2: same input from sweep-1 templates: refit kinds L, C, Cg, Fg/F on the sweep-1 mode set, both
         production (only protected/guard samples missing) and held-out (10 s gaps every 64 s also missing).
Writes cache/run_<ifo>.pkl (fits, held-out scores) and cache/template_<ifo>_<variant>.npy.
"""
import os, sys, pickle, time
import numpy as np
from multiprocessing import Pool
from r2common import *
from s1_clusters import guard_miss, heldout
from resonance.band import extract, synth_add, noise_power, FLAT
from resonance.fit import build_cluster, fit_cluster, smooth, find_modes, local_R
from overtone.modulation import coupling_gate

ST = pickle.load(open(SCR1 + "cache/states.pkl", "rb"))
KINDS = ("L", "C", "Cg", "Fg", "F")


def excluded(ifo):
    out = []
    for n in range(1, 34):
        out.append((60.0 * n, max(0.06, 0.015 * n)))
    for l in ST["calibration"][ifo].lines:
        out.append((l.frequency, 0.03))
    for c in ST["comb"][ifo].combs:
        for k in c.k:
            out.append((k * c.spacing + c.offset, 0.02))
    return out


def env_gain(ifo, t):
    gt, g = gain(ifo)
    return np.interp(t, gt, g)


def work_spectrum(ifo, tpl):
    """rfft of w (x - template): the faded residual of everything modelled so far."""
    x = load(ifo, "res")
    if tpl is not None:
        x = x - tpl
    return np.fft.rfft(faded(x))


def cluster_input(Xw, Zc, c, ifo):
    X = Xw if Zc is None else Xw.copy()
    if Zc is not None:
        js, v = Zc
        X[js] += v                                   # own previous template in-painted (others stay removed)
    y = extract(X, N, FS, c["j0"], c["fsd"]) / np.sqrt(2 * S_at(ifo, c["fc"]))
    return y


def sparse_template(s, c):
    """Template spectrum of envelope s (normalised units) as (bins, values)."""
    M = len(s)
    Z = {}
    scale = np.sqrt(2 * S_at(c["ifo"], c["fc"]))
    from resonance.band import _k_range, rrc
    k = _k_range(M)
    js = c["j0"] + k
    S = np.fft.fft(s * scale) * (N / (2 * M))
    v = S[k % M] * rrc(k, M)
    return js, v


def template_time(Zs):
    Z = np.zeros(N // 2 + 1, complex)
    for js, v in Zs:
        np.add.at(Z, js, v)
    return np.fft.irfft(Z, N)


def _job(args):
    """One cluster task in a worker. mode: 'sweep0' | 'build' | 'kinds'."""
    mode, c, y, g, prev = args
    fsd = c["fsd"]
    t = np.arange(len(y)) / fsd
    miss = guard_miss(t, fsd)
    Rx = local_R(y, miss, fsd)
    allowed = (c["lo"] - c["fc"], c["hi"] - c["fc"])
    out = dict(key=(c["ifo"], c["j0"]))
    t0 = time.time()
    try:
        if mode == "sweep0":
            nus = c["nu0"][(c["nu0"] >= allowed[0]) & (c["nu0"] <= allowed[1])][:8]
            if len(nus) == 0:
                return out
            # fixed sinusoids first: they cannot absorb a neighbour's line (a broad pedestal could), so after
            # this sweep every band sees its neighbours' carriers removed to ~0.1 %
            f = fit_cluster(y, miss, fsd, T, nus, "F", R_expected=Rx)
            out["prod"] = {"C": f}
        elif mode == "build":
            f = build_cluster(y, miss, fsd, T, kind="C", R_expected=Rx, allowed=allowed)
            if f is not None:
                # prune modes whose carrier and pedestal are both negligible is left to the held-out stage
                out["prod"] = {"C": f}
        elif mode == "kinds":
            nus = prev.nu
            gap, score = heldout(t, fsd)
            sc = score & ~miss
            res = {}
            prod = {}
            for kind in KINDS:
                kw = dict(g=g if kind.endswith("g") else None, R_expected=Rx)
                if kind.startswith("C") and kind != "C":
                    kw.update(gamma0=prev.gamma, power0=np.maximum(prev.power, 1e-2))
                elif kind == "L":
                    kw.update(gamma0=np.maximum(prev.gamma, 1e-4), power0=None)
                fp = prev if kind == "C" else fit_cluster(y, miss, fsd, T, nus, kind, **kw)
                prod[kind] = fp
                fh = fit_cluster(y, miss | gap, fsd, T, fp.nu, kind, g=kw.get("g"), R_expected=Rx,
                                 gamma0=np.maximum(fp.gamma, 1e-4) if fp.kind[0] in "LC" else None,
                                 power0=np.maximum(fp.power, 1e-2) if fp.kind[0] in "LC" else None)
                s, V, ll, _ = smooth(fh, y, miss | gap, g=kw.get("g"))
                res[kind] = dict(after=float(np.mean(np.abs(y[sc] - s[sc]) ** 2)), V=float(np.mean(V[sc])),
                                 R=fh.R, fit=fh)
            res["before"] = float(np.mean(np.abs(y[sc]) ** 2))
            res["Rref"] = prev.R
            # shared-cause gate on the dominant mode (option (a) of the brief)
            j = int(np.argmax(np.abs(prev.power) + 1e-9))
            z = np.where(miss, 0, y) * np.exp(-2j * np.pi * prev.nu[j] * t)
            try:
                gr = coupling_gate(t, z, g, ~miss)
            except Exception as e:                      # noqa
                gr = None
            res["gate"] = gr
            out["heldout"] = res
            out["prod"] = prod
    except Exception as e:                              # noqa
        out["error"] = repr(e)
    out["sec"] = time.time() - t0
    return out


def run(ifo, workers=3):
    cl = [c for c in pickle.load(open(SCR + "cache/clusters.pkl", "rb"))[ifo]]
    exc = excluded(ifo)
    keep = []
    for c in cl:
        nu = np.array([v for v in c["nu0"] if not any(abs(v + c["fc"] - f) < h for f, h in exc)])
        # a cluster whose band (flat part) contains a mains harmonic is left to the mains model
        if any(abs(f - c["fc"]) < 1.0 for f in (60.0, 120.0, 180.0)):    # tracked mains (and its sidebands)
            print(ifo, "skip (mains in band)", round(c["fc"], 3)); continue
        if len(nu) == 0:
            continue
        c["nu0"] = nu
        keep.append(c)
    cl = keep
    import os
    if os.environ.get("ONLY"):
        fs_ = [float(v) for v in os.environ["ONLY"].split(",")]
        cl = [c for c in cl if any(abs(c["fc"] - f) < 0.5 for f in fs_)]
    print(ifo, len(cl), "clusters", flush=True)
    t_env = {c["j0"]: np.arange(int(round(c["fsd"] * T))) / c["fsd"] for c in cl}
    state = {"clusters": cl}
    Zs = {}
    tpl = None
    with Pool(workers) as pool:
        for sweep, mode in enumerate(("sweep0", "build", "kinds")):
            t0 = time.time()
            Xw = work_spectrum(ifo, tpl)
            jobs = []
            for c in cl:
                y = cluster_input(Xw, Zs.get(c["j0"]), c, ifo)
                g = env_gain(ifo, t_env[c["j0"]])
                prev = state.get(("prev", c["j0"]))
                if mode == "kinds" and prev is None:
                    continue
                jobs.append((mode, c, y, g, prev))
            jobs.sort(key=lambda j: -j[1]["fsd"] * (1 + len(j[1]["nu0"])))
            results = pool.map(_job, jobs, chunksize=1)
            Znew = {}
            for (m_, c, y, g, prev), r in zip(jobs, results):
                if "error" in r:
                    print("  ERROR", ifo, round(c["fc"], 3), r["error"], flush=True)
                if "prod" not in r:
                    continue
                fit = r["prod"]["C"]
                state[("prev", c["j0"])] = fit
                state[(mode, c["j0"])] = r
                t = t_env[c["j0"]]
                miss = guard_miss(t, c["fsd"])
                s, V, ll, _ = smooth(fit, y, miss, g=g)
                Znew[c["j0"]] = sparse_template(s, c)
            Zs = Znew
            state[("Z", sweep)] = Zs
            tpl = template_time(Zs.values())
            np.save(SCR + f"cache/template_{ifo}_sweep{sweep}{os.environ.get('TAG', '')}.npy", tpl)
            print(ifo, mode, f"{time.time() - t0:.0f} s", flush=True)
            pickle.dump(state, open(SCR + f"cache/run_{ifo}{os.environ.get('TAG', '')}.pkl", "wb"))
    return state


if __name__ == "__main__":
    for ifo in sys.argv[1:] or ("H1", "L1"):
        run(ifo)
