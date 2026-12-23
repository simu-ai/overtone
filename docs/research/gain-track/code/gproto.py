"""Prototype: gain track estimated from reference lines on unprotected samples only, and gain-aware line fits."""
from gt import *
sys.path.insert(0,"/Users/thijs/Projects/overtone/src")
from overtone.dsp import fade_gaps
from gate import highpass
from proto_lib import USE, FITUSE, prep, ls_fit, evaluate
REF={("H1","slow"):[991.7455,994.2773,994.6459,995.6450,997.8874,998.8052,1472.4507,1484.0771],
     ("H1","fast"):[991.7455,995.6450,998.8052,1472.4507,1484.0771],
     ("L1","slow"):[499.6011,503.1054,1012.2483,1014.7285,1017.8122,1024.5100],
     ("L1","fast"):[499.6011,503.1054,1012.2483,1014.7285,1017.8122]}
def prep_g(x, use=USE):
    y,w=fade_gaps(x,use,FS,0.5); y=highpass(y)
    return np.fft.rfft(y), np.fft.rfft(y*np.hanning(len(y))), w
def estimate_g(XX, w, ifo, B, exclude=(), K=6, interp="linear"):
    X,Xw=XX; refs=[f for f in REF[(ifo,"fast" if B>0.25 else "slow")] if all(abs(f-e)>0.01 for e in exclude)]
    gap=np.where(w<1)[0]/FS        # zeroed/faded sample times
    M=[]
    for f0 in refs:
        f=refine(Xw,f0,0.003)[0]; t,z=baseband(X,f,B)
        pad=3.0/B+1.0
        ok=(t>pad)&(t<DUR-pad)
        if len(gap): ok&=~((t>gap.min()-pad)&(t<gap.max()+pad))
        V=legendre.legvander(2*t/DUR-1,K)
        # neighbouring lines inside the baseband: model them (Legendre-2 envelope at their offset) jointly
        P=np.abs(Xw)**2; k0=int(round(f*DUR)); hw=int(0.95*B*DUR); seg=P[k0-hw:k0+hw+1]; off=(np.arange(-hw,hw+1))/DUR
        cand=np.where((np.abs(off)>0.02)&(seg>1e-4*P[k0]))[0]
        nb=[]
        for i in cand[np.argsort(seg[cand])[::-1]]:
            if all(abs(off[i]-o)>0.02 for o in nb): nb.append(off[i])
            if len(nb)>=4: break
        cols=[V]+[legendre.legvander(2*t/DUR-1,2)*np.exp(2j*np.pi*(f0n+(f-f))*t)[:,None] for f0n in nb]
        A=np.hstack(cols); c=np.linalg.lstsq(A[ok],z[ok],rcond=None)[0]
        main=V@c[:K+1]; other=A[:,K+1:]@c[K+1:]
        M.append(((z-other)/main-1).real)
    g=np.mean(M,0); gi=g.copy(); gi[~ok]=np.interp(t[~ok],t[ok],g[ok])
    return t, gi, ok
def g_func(t,g):
    from scipy.interpolate import interp1d
    return interp1d(t,g,kind="cubic",bounds_error=False,fill_value=(g[0],g[-1]))
def basis(f,K,gfn=None,mode="static"):
    def Bf(tt):
        u=2*tt/DUR-1; P=legendre.legvander(u,K)
        if mode=="fixed": P=P*(1+gfn(tt))[:,None]
        if mode=="free": P=np.hstack([P,gfn(tt)[:,None]])
        wv=2*np.pi*f*tt; A=np.empty((len(tt),2*P.shape[1])); A[:,0::2]=P*np.cos(wv)[:,None]; A[:,1::2]=P*np.sin(wv)[:,None]; return A
    return Bf, 2*(K+1)+(2 if mode=="free" else 0)
