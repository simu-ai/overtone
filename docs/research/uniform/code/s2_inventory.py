"""Inventory of significant structure in the normalised residual spectrogram (64 s x 1/64 Hz), classified."""
import sys, pickle
import numpy as np, pandas as pd
from scipy import stats as ss
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *

REPO = "/Users/thijs/Projects/overtone/"
st = pickle.load(open(SCR + "cache/states.pkl", "rb"))
cat = pd.read_csv(REPO + "docs/research/residual-lines/residual_lines.csv")


def footprint(ifo):
    fp = []
    m = st["mains"][ifo]
    for n in m.harmonics:
        fp.append((60.0 * n, max(0.05, 0.015 * n), f"mains n={n} (tracked)"))
    for h in m.params["extra"]:
        fp.append((60.0 * h.n, max(0.05, 0.015 * h.n), f"mains n={h.n} (template)"))
    for l in st["calibration"][ifo].lines:
        fp.append((l.frequency, 0.03, f"cal {l.frequency:.1f}"))
    for c in st["comb"][ifo].combs:
        for k in c.k:
            fp.append((k * c.spacing + c.offset, 0.02, f"comb {c.name}"))
    return fp


def violin(f):
    return (295 <= f <= 320) or (480 <= f <= 520) or (980 <= f <= 1045) or (1450 <= f <= 1540) or (1900 <= f <= 2050)


def label(ifo, f0, f1):
    hits = [lab for (fc, tol, lab) in footprint(ifo) if f0 - tol <= fc <= f1 + tol]
    if hits:
        return "a", sorted(set(hits))[0] + (f" (+{len(set(hits))-1})" if len(set(hits)) > 1 else "")
    c = cat[(cat.ifo == ifo) & (cat.f >= f0 - 0.03) & (cat.f <= f1 + 0.03)]
    known = ""
    if len(c):
        r = c.iloc[np.argmax(c.ratio.values)]
        known = f"{r.family}" + (f" / {r.known_label}" if isinstance(r.known_label, str) else "")
    return None, known


def inventory(ifo, x, seconds=64.0, smooth_hz=4.0, pfa=1e-6):
    f, t, Z = normalised(x, seconds, smooth_hz)
    k = (f >= 15) & (f < 2000)
    f, Z = f[k], Z[:, k]
    nt = Z.shape[0]
    m = Z.mean(0)
    r = np.median(Z, 0) / np.log(2)
    thr = ss.gamma.isf(pfa, nt, scale=1 / nt)
    sig = m > thr
    idx = np.flatnonzero(sig)
    groups = []
    if len(idx):
        start = prev = idx[0]
        for i in idx[1:]:
            if i - prev > 3:
                groups.append((start, prev)); start = i
            prev = i
        groups.append((start, prev))
    df = f[1] - f[0]
    rows = []
    for a, b in groups:
        lo, hi = max(a - 2, 0), min(b + 3, len(f))
        exc = np.sum(m[lo:hi] - 1) * df
        exc_med = np.sum(r[lo:hi] - 1) * df
        p = Z[:, lo:hi].sum(1) - (hi - lo)           # excess power per column
        pos = np.clip(p, 0, None)
        top = np.sort(pos)[::-1]
        frac_top3 = top[:3].sum() / max(pos.sum(), 1e-12)
        width = (b - a + 1) * df
        cls, lab = label(ifo, f[a], f[b])
        if cls is None:
            cls = "b-violin" if violin(f[a]) else ("c" if width >= 0.5 else "b")
        if frac_top3 > 0.5 and exc_med < 0.3 * exc:
            cls = "e"                                  # transient-dominated
        rows.append(dict(ifo=ifo, f_lo=f[a], f_hi=f[b], f_peak=f[a + np.argmax(m[a:b + 1])], width=width,
                         peak=m[a:b + 1].max(), excess_Hz=exc, excess_med_Hz=exc_med, top3=frac_top3,
                         tcv=np.std(p) / max(np.mean(p), 1e-12), cls=cls, label=lab))
    return pd.DataFrame(rows), thr


if __name__ == "__main__":
    out = []
    for ifo in ("H1", "L1"):
        x = load(ifo, "res")
        inv, thr = inventory(ifo, x)
        print(ifo, "threshold on hour-mean", round(thr, 3), "n groups", len(inv))
        # null check: same pipeline on coloured noise
        out.append(inv)
    inv = pd.concat(out)
    inv.to_csv(SCR + "cache/inventory_64s.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    for ifo in ("H1", "L1"):
        d = inv[inv.ifo == ifo]
        print(ifo, d.groupby("cls").excess_Hz.agg(["count", "sum"]).round(3))
        print(d[d.cls != "b-violin"].sort_values("excess_Hz", ascending=False).head(45).round(4).to_string())
