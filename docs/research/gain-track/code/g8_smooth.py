"""time-resolution trade-off: fast g (B=1 L1 / 1/2 H1) low-passed at different cutoffs; wide (+-0.25 Hz) residual score."""
from gproto import *
import pandas as pd
from bb import baseband as bbf
S=pickle.load(open(f"{LINES}/spectra.pkl","rb")); C0=0.0929266260946366
def cont_at(ifo,f): d=S[(ifo,64)]; return np.interp(f,d["f"],d["cont"])
def lowpass(t,g,fc):
    dt=t[1]-t[0]; G=np.fft.rfft(g-g.mean()); nu=np.fft.rfftfreq(len(g),dt)
    m=np.clip((fc*1.25-nu)/(0.5*fc),0,1); m=np.sin(np.pi/2*m)**2   # flat to 0.75 fc, zero above 1.25 fc
    return g.mean()+np.fft.irfft(G*m,len(g))
ifo=sys.argv[1]; Bfast=1.0 if ifo=="L1" else 0.5
xk=np.load(f"{LINES}/{ifo}_k.npy"); xr=np.load(f"{LINES}/{ifo}_raw.npy")
Xk_,Xkw_,w=prep_g(xk); xpk=prep(xk); xpr=prep(xr)
targets={"L1":[("violin",1012.2483),("violin",1024.51),("violin",503.1054),("pcal2",331.3)],
         "H1":[("violin",995.6450),("violin",1484.0771),("violin",991.7455),("pcal2",331.9)]}[ifo]
rows=[]
for kind,f0 in targets:
    x=xpk if kind=="violin" else xpr
    f=refine(np.fft.rfft(x*np.hanning(len(x))),f0,0.003)[0]
    t,g,ok=estimate_g((Xk_,Xkw_),w,ifo,Bfast,exclude=(f,))
    row=dict(ifo=ifo,f=round(f,2))
    for fc in [0.015,0.03,0.06,0.12,0.25,0.5]:
        if fc>Bfast/2: continue
        gs=lowpass(t,g,fc); Bf,nc=basis(f,6,g_func(t,gs),"fixed"); beta=ls_fit(x,Bf,nc); r=x-evaluate(Bf,beta)
        Xr=np.fft.rfft(np.where(good_mask(),r,0)); sc=[]
        for Bs_ in (1/16,1/4):
            tt,zr=bbf(Xr,f,Bs_); okk=valid_times(tt,Bs_); sc.append(np.mean(np.abs(zr[okk])**2)/(C0*16*Bs_*cont_at(ifo,f)))
        row[fc]=np.round(sc,2)
    rows.append(row); print(row,flush=True)
pd.DataFrame(rows).to_pickle(f"{OUT}/smooth_{ifo}.pkl")
