import numpy as np, pickle, pandas as pd
from s1_spectra_lib import peaks
from o1list import O1
S = pickle.load(open("spectra.pkl","rb"))
from common import DUR
_s = (3840/DUR)**0.5
SIG = {16: 0.0668*_s, 64: 0.1363*_s}; THR = {16: 1+7.4*SIG[16], 64: 1+7.4*SIG[64]}
print("thresholds", THR)
CAL = {"H1": [35.9, 36.7, 331.9, 1083.7], "L1": [34.7, 35.3, 331.3, 1083.1]}
CAL_UNMODELLED = {"H1": [37.3], "L1": [33.7]}
def own_label(ifo, f):
    n = round(f/60)
    if n >= 1 and abs(f-60*n) < 0.3: return f"mains {60*n} Hz (residual after tracker)" if n<=3 and (ifo=='H1' or True) else f"mains harmonic {60*n} Hz"
    for c in CAL[ifo]:
        if abs(f-c) < 0.02: return f"calibration {c} (residual after model)"
    for c in CAL_UNMODELLED[ifo]:
        if abs(f-c) < 0.02: return f"calibration {c} (NOT in package model)"
    return ""
def o1_label(ifo, f, tol):
    d = O1[(O1.ifo==ifo)&(O1.lo-tol<=f)&(O1.hi+tol>=f)]
    if d.empty: return ""
    d = d.assign(dist=np.abs(d.f-f)).sort_values("dist")
    r = d.iloc[0]; return f"O1: {r.comment} [{r.kind}, {r.f:.4f}]"

def catalogue(seg, xkey="ratio"):
    rows = []
    for ifo in ["H1","L1"]:
        d = S[(ifo, seg)]; f, r = d["f"], d[xkey]; df = f[1]-f[0]
        pk = peaks(f, r, THR[seg])
        th = 1 + 3*SIG[seg]; cap = int(0.5/df)
        for j, i in enumerate(pk):
            lim_lo = (pk[j-1]+i)//2+1 if j>0 else i-cap
            lim_hi = (pk[j+1]+i)//2 if j<len(pk)-1 else i+cap
            lim_lo = max(lim_lo, i-cap); lim_hi = min(lim_hi, i+cap)
            lo = i; hi = i
            while lo > lim_lo and r[lo-1] > th: lo -= 1
            while hi < lim_hi and r[hi+1] > th: hi += 1
            y0,y1,y2 = np.log(r[i-1:i+2]); den = y0-2*y1+y2
            fpk = f[i] + (0.5*(y0-y2)/den if den else 0)*df
            a=b=i
            while a>lim_lo and r[a-1] > r[i]/2: a-=1
            while b<lim_hi and r[b+1] > r[i]/2: b+=1
            rows.append(dict(ifo=ifo, f=fpk, ratio=r[i], excess=np.sum(r[lo:hi+1]-1)*df,
                             strain_rms=np.sqrt(max(np.sum(d["psd"][lo:hi+1]-d["cont"][lo:hi+1])*df,0)),
                             fwhm=(b-a+1)*df, run=(hi-lo+1)*df))
    return pd.DataFrame(rows)

c64 = catalogue(64); c16 = catalogue(16)
# 1/16-only peaks (no 1/64 peak within 0.1 Hz): broad features
extra = []
for _, r in c16.iterrows():
    g = c64[c64.ifo==r.ifo]
    if (np.abs(g.f - r.f) < 0.1).sum() == 0: extra.append(r)
extra = pd.DataFrame(extra); extra["res"] = "1/16"
c64["res"] = "1/64"
cat = pd.concat([c64, extra], ignore_index=True).sort_values(["ifo","f"], ignore_index=True)
# merge broad clusters: consecutive peaks with fwhm>0.25 Hz within 1 Hz
cat["broad"] = cat.fwhm > 0.25
cat["own"] = [own_label(i, f) for i, f in zip(cat.ifo, cat.f)]
cat["o1"] = [o1_label(i, f, 0.01) for i, f in zip(cat.ifo, cat.f)]
cat = cat[(cat.f>=10)&(cat.f<=2000)].reset_index(drop=True)
cat.to_pickle("cat2.pkl")
for ifo in ["H1","L1"]:
    g = cat[cat.ifo==ifo]
    print(ifo, "N", len(g), "(1/64:", (g.res=='1/64').sum(), ", 1/16-only:", (g.res=='1/16').sum(), ") broad", g.broad.sum(),
          "O1-matched", (g.o1!='').sum(), "own-labelled", (g.own!='').sum(), "unlabelled", ((g.o1=='')&(g.own=='')).sum())
    # chance O1 matches: shift by random offsets
    rng = np.random.default_rng(0); ch = []
    for k in range(200):
        sh = rng.uniform(0.05, 0.45) * rng.choice([-1,1])
        ch.append(sum(o1_label(ifo, f+sh, 0.01)!='' for f in g.f.values))
    print("   chance matches when shifting peaks by U(0.05,0.45) Hz: mean %.1f, 95%% %.0f" % (np.mean(ch), np.quantile(ch,0.95)))
