import numpy as np, pandas as pd, pickle
from numpy.polynomial import legendre
from bb import T
L = pd.read_pickle("lines_stats.pkl"); Z = pickle.load(open("envelopes.pkl","rb"))
B=1/16
out=[]
for _, r in L.iterrows():
    _k = min((k for k in Z if k[0]==r.ifo), key=lambda k: abs(k[1]-r.f)); t, z, ok, s2 = Z[_k]
    zz=z[ok]; tt=t[ok]; n=len(zz); u=2*tt/T-1
    Ptot = np.mean(np.abs(zz)**2) - s2
    best=None
    for dfq in np.linspace(-3/T,3/T,61):
        e=np.exp(2j*np.pi*dfq*tt); c=np.vdot(e,zz)/n; res=np.mean(np.abs(zz-c*e)**2)
        if best is None or res<best[0]: best=(res,dfq)
    e=np.exp(2j*np.pi*best[1]*tt)
    coh = {}
    for K in (0,2,6):
        V=legendre.legvander(u,K)*e[:,None]; cc,*_=np.linalg.lstsq(V,zz,rcond=None)
        coh[K] = 1-(np.mean(np.abs(zz-V@cc)**2)-s2)/Ptot if Ptot>0 else np.nan
    p2 = np.abs(zz)**2; top = np.sort(p2)[::-1]
    conc = top[:max(1,n//10)].sum()/p2.sum()       # fraction of band power in the 10% loudest samples
    exc = Ptot/s2
    if exc < 0.25: cls = "weak (unclassifiable)"
    elif exc < 2 and coh[6] < 0.5: cls = "low-SNR noise-like excess"
    elif coh[0] >= 0.9: cls = "stable sinusoid"
    elif coh[2] >= 0.9: cls = "stable, slow drift"
    elif coh[6] >= 0.9: cls = "deterministic, modulated"
    elif conc > 0.5 and conc > r.conc_ref + 0.1: cls = "intermittent"
    elif coh[6] < 0.5 and r.m_a > 0.35: cls = "stochastic / broadened"
    elif r.m_a < 0.3 and r.ph_rms > 1: cls = "wandering frequency"
    else: cls = "partially coherent"
    out.append(dict(nonstat=s2/r.s2_med, exc=exc, coh0=coh[0], coh2=coh[2], coh6=coh[6], conc10=conc, cls=cls))
L = pd.concat([L, pd.DataFrame(out)], axis=1)
L.to_pickle("lines_cls.pkl")
print(pd.crosstab(L.cls, L.ifo))
s = L[(L.f>=20)&(L.f<=500)]
print("20-500 Hz:"); print(pd.crosstab(s.cls, s.ifo))
