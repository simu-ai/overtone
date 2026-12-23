"""Blind comb scan on L1 narrow lines with 0.1 Hz-grid lines removed (they alias into many spacings)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,"/private/tmp/claude-501/s/888114121113/scratchpad/lines")
from s2_combscan import scan
CEN="/private/tmp/claude-501/s/888114121113/scratchpad/census"
VIOL=[(480,530),(960,1060),(1440,1600),(1900,2050)]
D=np.exp(np.arange(np.log(0.9),np.log(20),4e-6)); rng=np.random.default_rng(3)
for e in ["GW150914","GW151012","GW151226"]:
    for ifo in ["L1","H1"]:
        L=pd.read_pickle(f"{CEN}/ev/{e}/lines_cls.pkl")
        g=L[(L.ifo==ifo)&(L.res=='1/64')&(L.fwhm64<=0.05)&(L.f<=1000)&(L.f>=15)]
        m=np.ones(len(g),bool)
        for a,b in VIOL: m&=~g.f.between(a,b).values
        f=np.sort(g.f.values[m])
        if ifo=="L1": f=f[np.abs(f*10-np.round(f*10))/10>0.004]
        else: f=f[(np.abs(f/16-np.round(f/16))*16>0.004)&(np.abs(f-np.round(f-0.5)-0.5)>0.004)]
        b,off=scan(f,D,0.004)
        nul=np.array([scan(np.sort(f+rng.uniform(-2,2,len(f))),D,0.004)[0] for _ in range(6)])
        out=[]; seen=[]
        for i in np.argsort(-b):
            if b[i]<5 or len(seen)>=4: break
            if any(abs(np.log(D[i]/s))<0.01 for s in seen): continue
            seen.append(D[i]); w=(D>D[i]/1.2)&(D<D[i]*1.2); nm=nul[:,w].max(1)
            out.append(f"D={D[i]:.5f} off={off[i]:.3f} n={b[i]} (null max {nm.max()})")
        print(e, ifo, len(f), "lines (0.1-grid / 16 Hz / 1 Hz+0.5 removed):", "; ".join(out))
