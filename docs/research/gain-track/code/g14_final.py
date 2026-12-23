"""final prototype: gain-aware line templates with the recommended per-detector g (leave-one-out for reference lines)."""
from gproto import *
import pandas as pd
from bb import baseband as bbf
S=pickle.load(open(f"{LINES}/spectra.pkl","rb")); C0=0.0929266260946366
def cont_at(ifo,f): d=S[(ifo,64)]; return np.interp(f,d["f"],d["cont"])
def lowpass(t,g,fc):
    G=np.fft.rfft(g-g.mean()); nu=np.fft.rfftfreq(len(g),t[1]-t[0])
    m=np.clip((fc*1.25-nu)/(0.5*fc),0,1); m=np.sin(np.pi/2*m)**2; return g.mean()+np.fft.irfft(G*m,len(g))
CFG={"H1":(0.5,0.03),"L1":(1.0,0.12)}
C35={"H1":{"pcal1":0.40+1.05j,"xT":0.24+1.22j},"L1":{"pcal1":-0.37+0.76j,"xT":-0.32+0.90j}}
ifo=sys.argv[1]; B,fc=CFG[ifo]
xk=np.load(f"{LINES}/{ifo}_k.npy"); xr=np.load(f"{LINES}/{ifo}_raw.npy"); n=len(xk)
Xk,Xkw,w=prep_g(xk); xpk=prep(xk); xpr=prep(xr)
targets=[("violin",f) for f in REF[(ifo,"slow")]]+[(nm,CAL[ifo][nm]) for nm in ("pcal2","pcal3","pcal1","xT")]
rows=[]; spec={}
for kind,f0 in targets:
    x=xpk if kind=="violin" else xpr
    f=refine(np.fft.rfft(x*np.hanning(n)),f0,0.003)[0]
    t,g,ok=estimate_g((Xk,Xkw),w,ifo,B,exclude=(f,)); gs=lowpass(t,g,fc); gfn=g_func(t,gs)
    c=C35[ifo].get(kind,1.0)
    def Bfix(tt,K=6,f=f,gfn=gfn,c=c):
        u=2*tt/DUR-1; P=legendre.legvander(u,K); E=(1+c*gfn(tt))*np.exp(2j*np.pi*f*tt)
        A=np.empty((len(tt),2*(K+1))); A[:,0::2]=P*np.real(E)[:,None]; A[:,1::2]=P*np.imag(E)[:,None]; return A
    Bs,ncs=basis(f,6)
    rs=x-evaluate(Bs,ls_fit(x,Bs,ncs)); rg=x-evaluate(Bfix,ls_fit(x,Bfix,14))
    row=dict(ifo=ifo,kind=kind,f=round(f,3))
    for lab,r in [("static",rs),("gain",rg)]:
        Xr=np.fft.rfft(np.where(good_mask(),r,0))
        for Bs_ in (1/16,1/4):
            tt,zr=bbf(Xr,f,Bs_); okk=valid_times(tt,Bs_); row[f"{lab}_{'narrow' if Bs_<0.1 else 'wide'}"]=np.mean(np.abs(zr[okk])**2)/(C0*16*Bs_*cont_at(ifo,f))
        if kind in ("violin","pcal2") and (f0==REF[(ifo,'slow')][2] or kind=="pcal2"):
            # residual spectrum around the line (64 s Welch, segments clear of the merger)
            fw,p=welch_excl(r,64.0,avg="mean"); k=np.abs(fw-f)<0.6; spec[(kind,lab)]=(fw[k]-f,p[k]/cont_at(ifo,f))
    if kind in ("violin","pcal2") and (f0==REF[(ifo,'slow')][2] or kind=="pcal2"):
        fw,p=welch_excl(x,64.0,avg="mean"); k=np.abs(fw-f)<0.6; spec[(kind,"data")]=(fw[k]-f,p[k]/cont_at(ifo,f)); spec[(kind,"f")]=f
    rows.append(row); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
pd.DataFrame(rows).to_pickle(f"{OUT}/final_{ifo}.pkl"); save_pk(spec,f"spec_{ifo}.pkl")
