from gproto import *
import pandas as pd
from bb import baseband as bbf
S=pickle.load(open(f"{LINES}/spectra.pkl","rb")); C0=0.0929266260946366
def cont_at(ifo,f): d=S[(ifo,64)]; return np.interp(f,d["f"],d["cont"])
ifo=sys.argv[1]
xk=np.load(f"{LINES}/{ifo}_k.npy"); xr=np.load(f"{LINES}/{ifo}_raw.npy")
Xk_,Xkw_,w=prep_g(xk)
targets=[("violin",f) for f in REF[(ifo,"slow")][:4 if ifo=="H1" else 3]]+[("violin",REF[(ifo,"slow")][-1])]
targets+=[(n,CAL[ifo][n]) for n in ("pcal2","pcal3","pcal1","xT")]
Bs=[1/16,1/4,1/2] if ifo=="H1" else [1/16,1/4,1.0]
xpk=prep(xk); xpr=prep(xr); rows=[]
for kind,f0 in targets:
    x=xpk if kind=="violin" else xpr
    f=refine(np.fft.rfft(x*np.hanning(len(x))),f0,0.003)[0]
    def score(r):
        Xr=np.fft.rfft(np.where(good_mask(),r,0)); out=[]
        for Bs_ in (1/16,1/4):
            tt,zr=bbf(Xr,f,Bs_); ok=valid_times(tt,Bs_)
            out.append(np.mean(np.abs(zr[ok])**2)/(C0*16*Bs_*cont_at(ifo,f)))
        return out
    row=dict(ifo=ifo,kind=kind,f=round(f,3))
    Bf,nc=basis(f,6); beta=ls_fit(x,Bf,nc); row["static"]=score(x-evaluate(Bf,beta))
    c=1.0
    for B in Bs:
        t,g,ok=estimate_g((Xk_,Xkw_),w,ifo,B,exclude=(f,))
        if B==1/16 and kind in ("pcal1","xT"):
            Bf,nc=basis(f,6,g_func(t,g),"free"); beta=ls_fit(x,Bf,nc)
            c=(beta[-2]-1j*beta[-1])/(beta[0]-1j*beta[1]); row["c"]=np.round(c,2)
        # fixed coupling c: template = Re[(1 + c g) P_K e^{iwt}] -> basis on P*(1+Re c g) for cos and Im part mixes quadratures
        gfn=g_func(t,g)
        def Bfix(tt,K=6,f=f,gfn=gfn,c=c):
            u=2*tt/DUR-1; P=legendre.legvander(u,K); gg=gfn(tt); wv=2*np.pi*f*tt
            # Re[(a)(1+c g) e^{iwt}], a=ar - i ai  (so Re[a e^{iwt}] = ar cos + ai sin)
            m=1+c*gg; E=m*np.exp(1j*wv)
            A=np.empty((len(tt),2*(K+1))); A[:,0::2]=P*np.real(E)[:,None]; A[:,1::2]=P*np.imag(E)[:,None]; return A
        beta=ls_fit(x,Bfix,2*7); row[f"gain_B{B:g}"]=score(x-evaluate(Bfix,beta))
    rows.append(row); print({k:(np.round(v,2) if not isinstance(v,str) else v) for k,v in row.items()},flush=True)
pd.DataFrame(rows).to_pickle(f"{OUT}/proto_{ifo}.pkl")
