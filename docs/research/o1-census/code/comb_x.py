"""Members and stacked significance of the blind-scan combs in every event."""
import numpy as np, pandas as pd, pickle
CEN="/private/tmp/claude-501/s/888114121113/scratchpad/census"; EVS=["GW150914","GW151012","GW151226"]
VIOL=[(480,530),(960,1060),(1440,1600),(1900,2050)]
def narrow(L, ifo, fmax=1000):
    g=L[(L.ifo==ifo)&(L.res=='1/64')&(L.fwhm64<=0.05)&(L.f<=fmax)&(L.f>=15)]
    m=np.ones(len(g),bool)
    for a,b in VIOL: m&=~g.f.between(a,b).values
    return g[m]
def stack(S, ifo, teeth):
    d=S[(ifo,64)]; f=d["f"]; r=d["ratio"]; df=f[1]-f[0]
    i=np.round(teeth/df).astype(int); i=i[(i>2)&(i<len(f)-2)]
    return np.mean(np.log(np.max(np.stack([r[i-1],r[i],r[i+1]]),0)))
CO=[("L1",0.966014,0.9596,15,300),("L1",1.163801,0.5777,15,300),("L1",1.9464,21.4110-11*1.9464,15,140),("L1",0.999974,0.2507,15,140),
    ("L1",0.9865,18.757-19*0.9865,15,140),("H1",1.0,0.5,10,300),("H1",16.0,0.0,16,2000)]
rng=np.random.default_rng(0)
rows=[]
for e in EVS:
    L=pd.read_pickle(f"{CEN}/ev/{e}/lines_cls.pkl"); S=pickle.load(open(f"{CEN}/ev/{e}/spectra.pkl","rb"))
    for ifo,D,b,lo,hi in CO:
        g=narrow(L,ifo,2000 if D==16 else 1000); g=g[g.f.between(lo,hi)]
        n=np.round((g.f-b)/D); dev=g.f-(b+n*D); m=np.abs(dev)<0.004
        mem=g[m]
        teeth=np.arange(np.ceil((lo-b)/D),np.floor((hi-b)/D)+1)*D+b
        obs=stack(S,ifo,teeth); nul=np.array([stack(S,ifo,teeth+rng.uniform(0.1,0.4)*min(D,1)*rng.choice([-1,1])) for _ in range(200)])
        z=(obs-nul.mean())/nul.std()
        if len(mem)>=3:
            A=np.vstack([n[m],np.ones(m.sum())]).T; (Df,bf),*_=np.linalg.lstsq(A,mem.f.values,rcond=None)
        else: Df=bf=np.nan
        rows.append(dict(event=e,ifo=ifo,D=D,offset=b,members=len(mem),lines=len(g),chance=len(g)*min(1,0.008/D),D_fit=Df,stack_z=z,
                         f_members=" ".join(f"{x:.3f}" for x in mem.f.values[:25])))
R=pd.DataFrame(rows); R.to_pickle(f"{CEN}/combs_x.pkl")
pd.set_option("display.width",250); pd.set_option("display.max_colwidth",120)
print(R.drop(columns="f_members").round({"D_fit":6,"stack_z":1,"chance":1}).to_string())
for _,r in R[(R.D.isin([0.966014,1.163801]))].iterrows(): print(r.event, r.D, r.f_members)
