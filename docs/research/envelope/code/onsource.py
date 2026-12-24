"""On-source power excess check: per detector-event rank p, Fisher, and a stacked z-mean whose null draws one random
off-source time per event (same for H1 and L1). Variants of the on-source window. Gated, 1-s block power.

uv run python docs/research/envelope/code/onsource.py
"""
import pickle

import numpy as np

OUT = "/private/tmp/claude-501/s/888114121113/scratchpad/envelope"
EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
R = {e: pickle.load(open(f"{OUT}/{e}.pkl", "rb")) for e in EVENTS}
rng = np.random.default_rng(3)


def windows(d, inner, outer):
    """mean 1-s power for on-source (inner<=|t|<=outer) and for the same-shaped window around each off-source centre."""
    t, p, g = d["t1"], d["p1"], d["g1"]
    on = (np.abs(t) <= outer) & (np.abs(t) >= inner) & g
    cs = np.arange(t[0] + outer + 10, t[-1] - outer - 10, 2 * outer)
    cs = cs[np.abs(cs) > 3 * outer]
    off = []
    for c in cs:
        m = (np.abs(t - c) <= outer) & (np.abs(t - c) >= inner) & g
        off.append(p[m].mean() if m.sum() > 0.5 * (outer - inner) else np.nan)
    return p[on].mean(), cs, np.array(off)


RAW = {e: pickle.load(open(f"{OUT}/{e}_raw.pkl", "rb")) for e in EVENTS}


def src(variant, e, ifo, v):
    if variant == "envelope.py":
        return R[e][ifo]["data"][v]["gated"]
    return RAW[e][ifo][variant][v]


for variant in ["envelope.py", "residual", "strain"]:
  print(f"\n=== {variant} ===  stacked z (IQR-standardised mean) and stacked rank (mean per-det p; robust)")
  for v in ["b32", "b64", "b128", "b512"]:
    for inner, outer in [(0, 32), (16, 32), (32, 64), (64, 128)]:
        z_on, nulls, ps, rk = [], [], [], []
        for e in EVENTS:
            per, prk = {}, {}
            for ifo in ("H1", "L1"):
                on, cs, off = windows(src(variant, e, ifo, v), inner, outer)
                ok = np.isfinite(off)
                med = np.median(off[ok]); sig = (np.percentile(off[ok], 75) - np.percentile(off[ok], 25)) / 1.349
                z_on.append((on - med) / sig)
                ps.append((1 + np.sum(off[ok] >= on)) / (ok.sum() + 1))
                per[ifo] = (off - med) / sig
                srt = np.sort(off[ok])
                prk[ifo] = np.where(ok, (1 + len(srt) - np.searchsorted(srt, off, side="left")) / (len(srt) + 1), np.nan)
            ok = np.isfinite(per["H1"]) & np.isfinite(per["L1"])
            nulls.append((per["H1"][ok], per["L1"][ok], prk["H1"][ok], prk["L1"][ok]))
        obs, obr = np.mean(z_on), np.mean(ps)
        nmc = 20000
        null, nullr = np.zeros(nmc), np.zeros(nmc)
        for h, l, hr, lr in nulls:
            j = rng.integers(0, len(h), nmc)
            null += h[j] + l[j]
            nullr += hr[j] + lr[j]
        null /= 10
        nullr /= 10
        pst = (1 + np.sum(null >= obs)) / (nmc + 1)
        prs = (1 + np.sum(nullr <= obr)) / (nmc + 1)
        print(f"{v:5s} |t| {inner:3d}-{outer:3d} s: z {obs:+.2f} p={pst:.3f}; rank {obr:.2f} p={prs:.3f} | per-det p "
              + " ".join(f"{p:.2f}" for p in ps))
