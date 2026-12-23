"""Choose a kind per cluster by held-out prediction, build the production template, and evaluate:
round-1 metric (hour-mean excess by class, 64 s stripes, z > 10 cells), held-out removal, sigma(36+36) / BNS range.
Writes cache/final_<ifo>.npz (template per variant), cache/eval.pkl, and prints the tables used in the report."""
import sys, pickle
import numpy as np, pandas as pd
from scipy.signal import welch
from r2common import *
from s1_clusters import guard_miss
from s2_run import KINDS, work_spectrum, cluster_input, env_gain, sparse_template, template_time
from resonance.fit import smooth
sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/combs/code/scripts")
import fom
from s2_inventory import inventory

CHOICES = ("L", "C", "Cg", "Fg")      # candidates for the per-cluster decision ("F" is Fg with c = 0)


# the response component's g(t) is built from these violin modes: for them, held-out Cg is circular
REFERENCE = {"H1": (991.75, 995.65, 998.81, 1472.45, 1484.08), "L1": (499.60, 503.11, 1012.25, 1014.73, 1017.81)}
NPAR = {"L": 3, "C": 3, "Cg": 3, "Fg": 1, "F": 1}       # per mode (+2 for c in the g kinds, + R)


def decide(h, prod=None, modes_f=(), ifo=None):
    """Option (a) is Fg if the gate passed, else F.  Returns (best, a, best_heldout).

    best_heldout: smallest held-out residual among L, C, Cg and (a) (the brief's rule).
    best: the same, with two guards found on L1:
      - Cg is not admitted for bands that contain a response reference mode (g contains the band itself);
      - (a) is admitted only if its full-data lnL is within AIC of the best stochastic kind.  A 10 s gap is
        shorter than the coherence of a 30-50 mHz pedestal, so held-out cannot see a pedestal that a fixed
        sinusoid leaves (L1 516.94: (a) wins held-out 3.8 vs 4.9 but leaves 36 Hz-eq on the full data, C 2.0)."""
    a = "Fg" if (h["gate"] is not None and h["gate"].passed) else "F"
    cands = {k: h[k]["after"] for k in ("L", "C", "Cg")}
    cands[a] = h[a]["after"]
    best_ho = min(cands, key=cands.get)
    if prod is None:
        return best_ho, a, best_ho
    ref = ifo is not None and any(abs(f - r) < 0.05 for f in modes_f for r in REFERENCE[ifo])
    c2 = dict(cands)
    if ref:
        c2.pop("Cg")
    m = len(prod["C"].nu)
    aic = {k: prod[k].ll - (NPAR[k] * m + (2 if k.endswith("g") else 0)) for k in prod}
    if max(aic[k] for k in c2 if k in ("L", "C", "Cg")) > aic[a]:
        c2.pop(a)
    return min(c2, key=c2.get), a, best_ho


def build(ifo):
    st = pickle.load(open(SCR + f"cache/run_{ifo}.pkl", "rb"))
    cl = st["clusters"]
    tpl1 = np.load(SCR + f"cache/template_{ifo}_sweep1.npy")
    Xw = work_spectrum(ifo, tpl1)
    Z1 = st[("Z", 1)]
    rows, Zs = [], {v: [] for v in ("best", "ho", "C", "L", "a")}
    for c in cl:
        r = st.get(("kinds", c["j0"]))
        if r is None or "heldout" not in r:
            continue
        h = r["heldout"]
        best, a, best_ho = decide(h, r["prod"], r["prod"]["C"].nu + c["fc"], ifo)
        y = cluster_input(Xw, Z1.get(c["j0"]), c, ifo)
        t = np.arange(len(y)) / c["fsd"]
        miss = guard_miss(t, c["fsd"])
        g = env_gain(ifo, t)
        for v, kind in (("best", best), ("ho", best_ho), ("C", "C"), ("L", "L"), ("a", a)):
            f = r["prod"][kind]
            s, V, ll, _ = smooth(f, y, miss, g=g)
            Zs[v].append(sparse_template(s, c))
        fb = r["prod"][best]
        Rref = h["Rref"]
        before = h["before"] - Rref
        row = dict(ifo=ifo, fc=c["fc"], fsd=c["fsd"], m=len(fb.nu), violin=c["violin"], best=best, best_ho=best_ho, a=a,
                   gate_p=(h["gate"].p_value if h["gate"] is not None else np.nan),
                   gate_c=(h["gate"].coupling if h["gate"] is not None else np.nan),
                   before=before, sec=r["sec"])
        for k in KINDS:
            row[f"after_{k}"] = h[k]["after"] - Rref
        row["modes"] = np.round(fb.nu + c["fc"], 4).tolist()
        row["gamma_mHz"] = np.round(1e3 * fb.gamma, 3).tolist()
        row["power"] = np.round(fb.power, 2).tolist()
        row["c_best"] = fb.c
        rows.append(row)
    out = {v: template_time(z) for v, z in Zs.items()}
    np.savez(SCR + f"cache/final_{ifo}.npz", **out)
    return pd.DataFrame(rows), out


def band_excess(f, Z, bands, part=None):
    m = Z.mean(0) - 1
    if part == "pos":
        m = np.clip(m, 0, None)
    elif part == "neg":
        m = np.clip(m, None, 0)
    df = f[1] - f[0]
    k = np.zeros(len(f), bool)
    for lo, hi in bands:
        k |= (f >= lo) & (f < hi)
    return float(np.sum(m[k]) * df)


def metrics(ifo, x, bands):
    """Round-1 style numbers on 64 s cells (S recomputed from x), in the resonance bands and per broad band."""
    f, t, Z = normalised(x, 64.0)
    d = {}
    d["exc_bands"] = band_excess(f, Z, bands)
    d["exc_bands_pos"] = band_excess(f, Z, bands, "pos")       # residue above the floor
    d["exc_bands_neg"] = band_excess(f, Z, bands, "neg")       # over-subtraction (notches below the floor)
    for lo, hi in ((15, 60), (60, 300), (300, 1000), (1000, 2000)):
        k = (f >= lo) & (f < hi)
        z = Z[:, k]
        d[f"exc_{lo}_{hi}"] = float(np.sum(z.mean(0) - 1) * (f[1] - f[0]))
        d[f"z10_{lo}_{hi}"] = float(np.mean(z > 10) / np.exp(-10))
        d[f"sig_{lo}_{hi}"] = int(np.sum(z.mean(0) > 1.75))          # significant 64 s bins (hour-mean)
    inv, thr = inventory(ifo, x)
    d["inv"] = inv.groupby("cls").excess_Hz.agg(["count", "sum"])
    fw, P = welch(x, fs=FS, nperseg=int(16 * FS), noverlap=int(8 * FS), average="median")
    d["sigma"] = float(np.sqrt(fom.sigma2(fw, P)))
    d["bns"] = float(fom.bns_range(fw, P))
    # no credit for going below the floor: the smoother's template removes part of the noise in a stochastic
    # line's core (Wiener notch) outside the protected window, but not inside it (there it is a prediction)
    Pc = np.maximum(P, FLOOR[ifo](fw))
    d["sigma_floor"] = float(np.sqrt(fom.sigma2(fw, Pc)))
    d["bns_floor"] = float(fom.bns_range(fw, Pc))
    return d


def _floor_fn(ifo):
    from scipy.ndimage import median_filter
    fw, P = welch(load(ifo, "res"), fs=FS, nperseg=int(16 * FS), noverlap=int(8 * FS), average="median")
    S = median_filter(P, size=int(4.0 / (fw[1] - fw[0])) | 1, mode="nearest")
    return lambda f: np.interp(f, fw, S)


class _Floors(dict):
    def __missing__(self, ifo):
        self[ifo] = _floor_fn(ifo)
        return self[ifo]


FLOOR = _Floors()


if __name__ == "__main__":
    try:
        ev = pickle.load(open(SCR + "cache/eval.pkl", "rb"))
    except FileNotFoundError:
        ev = {}
    for ifo in sys.argv[1:] or ("H1", "L1"):
        df, tpl = build(ifo)
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
        print(df.drop(columns=["gamma_mHz", "power"]).round(3).to_string())
        res = load(ifo, "res")
        st = pickle.load(open(SCR + f"cache/run_{ifo}.pkl", "rb"))
        bands = [(c["fc"] - 0.35 * c["fsd"], c["fc"] + 0.35 * c["fsd"]) for c in st["clusters"]]
        ev[ifo] = dict(table=df, before=metrics(ifo, res, bands))
        for v in ("best", "ho", "C", "a"):
            ev[ifo][v] = metrics(ifo, res - tpl[v], bands)
        for v in ("before", "best", "ho", "C", "a"):
            d = ev[ifo][v]
            print(ifo, v, {k: (round(val, 3) if isinstance(val, float) else val) for k, val in d.items() if k != "inv"})
            print(d["inv"])
    pickle.dump(ev, open(SCR + "cache/eval.pkl", "wb"))
