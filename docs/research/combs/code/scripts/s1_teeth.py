"""Per-tooth exact-frequency amplitudes (chirp-z), local null, significance on 'clean' teeth (not within reach of
another catalogued line, violin band, mains harmonic or calibration line)."""
import numpy as np, pickle, time, sys, pandas as pd
from cl import *
CAT = pd.read_csv("/Users/thijs/Projects/overtone/docs/research/residual-lines/residual_lines.csv")
def get_prep(ifo):
    f = SCR / f"y_{ifo}.npy"
    if f.exists(): return np.load(f), np.load(SCR / f"u_{ifo}.npy")
    y, u = prep(load(ifo), load(ifo, "use")); np.save(f, y); np.save(SCR / f"u_{ifo}.npy", u); return y, u

COMBS = {  # name: (ifo, Delta, delta, fmin, catalogue family substring)
    "H1_16": ("H1", 16.0, 0.0, 15.0, "H1 16 Hz comb"),
    "H1_8odd": ("H1", 16.0, 8.0, 15.0, "H1 16 Hz comb"),
    "L1_1": ("L1", 0.999974, 0.2507, 15.0, "L1 1 Hz comb"),
    "L1_0.9865": ("L1", 0.9865, 0.0135, 15.0, "L1 0.9865"),
    "L1_1.9464": ("L1", 1.946431, 0.0, 15.0, "L1 1.9464"),
    "L1_0.1": ("L1", 0.1, 0.0, 15.0, "0.1 Hz grid"),
    "H1_0.1": ("H1", 0.1, 0.0, 15.0, "0.1 Hz grid"),
}
VIOLIN = {"H1": [(299, 304), (484, 509), (598, 607), (906, 908), (987, 1011), (1455, 1500), (1919, 1973)],
          "L1": [(305, 316), (498, 518), (611, 631), (918, 920), (990, 1033), (1456, 1512), (1908, 1991)]}
CALF = {"H1": (35.9, 36.7, 37.3, 331.9, 1083.7), "L1": (33.7, 34.7, 35.3, 331.3, 1083.1)}

BROAD = ("stochastic / broadened", "wandering frequency", "partially coherent")

def clean_mask(ifo, f, fam, w=0.005, wbroad=0.05, wcal=0.01):
    """Teeth free of other lines. Fixed-frequency (stable) catalogued lines of other families: +-5 mHz (the hour
    resolution is 0.26 mHz; the old +-50 mHz wrongly dropped e.g. the L1 35.2498 Hz tooth next to the 35.3007 Hz
    calibration line). Broadened/wandering lines: +-50 mHz. Calibration lines: +-10 mHz. Violin bands, n*60+-0.5 Hz."""
    ok = np.ones(len(f), bool)
    sel = (CAT.ifo == ifo) & ~CAT.family.str.contains(fam, regex=False)
    for g, cl in zip(CAT[sel].f.values, CAT[sel]["class"].values):
        ok &= np.abs(f - g) > (wbroad if cl in BROAD else w)
    for a, b in VIOLIN[ifo]: ok &= ~((f > a) & (f < b))
    for n in range(1, 34): ok &= np.abs(f - 60 * n) > 0.5
    for c in CALF[ifo]: ok &= np.abs(f - c) > wcal
    return ok

def teeth_stats(y, u, D, d, fmin, fmax=2000.0):
    a, _, _ = comb_amps(y, u, 1 / D, d, fmax)
    nul = tooth_null(y, u, 1 / D, d, fmax)
    K = min(len(a), nul.shape[1]); a = a[:K]; nul = nul[:, :K]
    f = np.arange(K) * D + d
    noise = np.median(nul, 0) / np.log(2) * 12 / 12.0
    Z = np.abs(a) ** 2 / noise
    sel = f >= fmin
    return dict(f=f[sel], a=a[sel], noise=noise[sel], Z=Z[sel], Znull=(nul / noise)[:, sel], k=np.arange(K)[sel])

def summarize(name, s, ifo, fam):
    cm = clean_mask(ifo, s["f"], fam); s["clean"] = cm
    K = cm.sum(); thr = -np.log(0.01 / K); sig = (s["Z"] > thr) & cm; s["sig"] = sig; s["thr"] = thr
    sub = cm & ~sig
    ex = (s["Z"][sub] - 1).sum(); exn = (s["Znull"][:, sub] - 1).sum(1)
    incat = CAT[(CAT.ifo == ifo) & CAT.family.str.contains(fam, regex=False)].f.values
    s["n_cat"] = len(incat)
    print(f"{name}: {len(cm)} teeth, {K} clean; thr Z>{thr:.1f}: {sig.sum()} significant clean (catalogue family: {len(incat)}); "
          f"sub-threshold clean sum(Z-1) = {ex:.1f} vs null sums {np.round(np.median(exn),1)} (IQR {np.round(np.percentile(exn,25),1)}..{np.round(np.percentile(exn,75),1)}), sd(Exp) {np.sqrt(sub.sum()):.1f}")
    top = np.argsort(-np.where(cm, s["Z"], 0))[:10]
    print("   top clean:", [(round(s["f"][i], 4), round(s["Z"][i], 1)) for i in top])
    print("   signif freqs:", np.round(s["f"][sig], 3).tolist())

if __name__ == "__main__":
    names = sys.argv[1:] or list(COMBS)
    for name in names:
        ifo, D, d, fmin, fam = COMBS[name]
        y, u = get_prep(ifo); t0 = time.time()
        s = teeth_stats(y, u, D, d, fmin)
        summarize(name, s, ifo, fam); print(f"   [{time.time()-t0:.1f}s]")
        pickle.dump(s, open(SCR / f"teeth_{name}.pkl", "wb"))
