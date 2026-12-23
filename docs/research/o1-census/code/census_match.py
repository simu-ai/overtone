"""Cross-event line matching (H1/L1 separately) of the census catalogues; frequency-shift null."""
import numpy as np, pandas as pd, pickle, sys
CEN = "/private/tmp/claude-501/s/888114121113/scratchpad/census"
EVS = ["GW150914", "GW151012", "GW151226"]
TOL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.002
VIOL = [(480, 530), (960, 1060), (1440, 1600), (1900, 2050)]
L = {e: pd.read_pickle(f"{CEN}/ev/{e}/lines_cls.pkl") for e in EVS}
S = {e: pickle.load(open(f"{CEN}/ev/{e}/spectra.pkl", "rb")) for e in EVS}
def ratio_at(e, ifo, f):
    d = S[e][(ifo, 64)]; i = int(round(f / (d["f"][1] - d["f"][0]))); return float(d["ratio"][i-1:i+2].max())
def family(ifo, f, rows):
    if any(a <= f <= b for a, b in VIOL): return "violin (quad)"
    if ifo == "H1" and 299 <= f <= 304 or ifo == "L1" and 300 <= f <= 316 and not abs(f - 300) < 0.3: return "BS/other violin region 300-316 Hz"
    n = round(f / 60)
    if n >= 1 and abs(f - 60 * n) < 0.3: return f"mains n={n}"
    cal = {"H1": [35.9, 36.7, 37.3, 331.9, 1083.7], "L1": [33.7, 34.7, 35.3, 331.3, 1083.1]}[ifo]
    for c in cal:
        if abs(f - c) < 0.02: return f"calibration {c}"
    fams = [r.get("family") for r in rows if isinstance(r.get("family"), str)]
    if fams: return fams[0]
    o1 = [r["o1"] for r in rows if r["o1"]]
    return ("O1: " + o1[0].split("[")[0].replace("O1:", "").strip()) if o1 else "unidentified"
def cluster(ifo, tol, shift=None):
    pts = []
    for e in EVS:
        g = L[e][L[e].ifo == ifo]
        f = g.f.values + (shift[e] if shift else 0)
        pts += [(fv, e, i) for fv, i in zip(f, g.index)]
    pts.sort()
    cl, cur = [], [pts[0]]
    for p in pts[1:]:
        if p[0] - cur[0][0] <= tol and p[1] not in {q[1] for q in cur}: cur.append(p)
        else: cl.append(cur); cur = [p]
    cl.append(cur)
    return cl
def pair_matches(ifo, tol, shift=None):
    c = cluster(ifo, tol, shift); out = {}
    for a in range(3):
        for b in range(a + 1, 3):
            out[(EVS[a], EVS[b])] = sum(1 for k in c if {EVS[a], EVS[b]} <= {q[1] for q in k})
    out["all3"] = sum(1 for k in c if len(k) == 3)
    return out
rng = np.random.default_rng(0)
rows = []
for ifo in ["H1", "L1"]:
    obs = pair_matches(ifo, TOL)
    nul = [pair_matches(ifo, TOL, {e: (0 if e == "GW150914" else rng.uniform(0.05, 0.45) * rng.choice([-1, 1])) for e in EVS}) for _ in range(40)]
    print(ifo, "N lines", {e: int((L[e].ifo == ifo).sum()) for e in EVS})
    for k in obs: print(f"   {k}: {obs[k]} matched vs chance {np.mean([n[k] for n in nul]):.1f} (max {max(n[k] for n in nul)})")
    for k in cluster(ifo, TOL):
        evs = {q[1]: L[q[1]].loc[q[2]] for q in k}
        r = dict(ifo=ifo, f=float(np.mean([q[0] for q in k])), n_events=len(k),
                 spread_mHz=1e3 * (max(q[0] for q in k) - min(q[0] for q in k)))
        r["family"] = family(ifo, r["f"], [dict(v) for v in evs.values()])
        for e in EVS:
            tag = e[2:]
            if e in evs:
                v = evs[e]; r[f"f_{tag}"] = round(v.f, 5); r[f"ratio_{tag}"] = round(v.ratio, 2); r[f"class_{tag}"] = v.cls
            else:
                r[f"f_{tag}"] = np.nan; r[f"ratio_{tag}"] = round(ratio_at(e, ifo, r["f"]), 2); r[f"class_{tag}"] = "absent"
        r["o1"] = next((v.o1 for v in evs.values() if v.o1), "")
        rows.append(r)
M = pd.DataFrame(rows)
M.to_csv(f"{CEN}/line_matches.csv", index=False); M.to_pickle(f"{CEN}/line_matches.pkl")
pd.set_option("display.width", 250)
print(pd.crosstab([M.ifo, M.family.str.slice(0, 40)], M.n_events))
