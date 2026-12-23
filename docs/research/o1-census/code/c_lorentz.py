"""Whittle fit of Lorentzian (+ Hann-window coherent-line alternative) to the hour periodogram of
stochastic-looking lines: linewidth, Q, and is a Lorentzian better than a sinusoid?"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from bb import *
L=pd.read_pickle("lines_cls.pkl")
rows=[]
FIX={'H1':[13.930,27.417,27.500,27.719,28.213,40.935,41.013,46.089,452.885,299.45,302.22,303.305],'L1':[306.204,315.072,27.896]}
def hann_kernel(d):  # power response of Hann window vs offset in bins (approx, main lobe & sidelobes)
    d=np.asarray(d,float); x=np.pi*d
    with np.errstate(divide="ignore",invalid="ignore"):
        W=np.where(np.abs(d)<1e-9,0.5,0.5*np.sin(x)/x/(1-d**2)*np.where(np.abs(np.abs(d)-1)<1e-9,1,1))
    W=np.where(np.abs(np.abs(d)-1)<1e-9,0.25,W)
    return (W/0.5)**2
for ifo in ["H1","L1"]:
    X,Xw=hour_fft(ifo); P=np.abs(Xw)**2
    for fl in FIX[ifo]:
        fr,_=refine(Xw,fl,0.006)
        r=pd.Series(dict(f=fr,cls="",ratio=np.nan,o1=""))
        k0=int(round(r.f*T)); h=int(0.03*T); kk=np.arange(k0-h,k0+h+1); p=P[kk]; fk=kk/T
        c0=np.median(np.concatenate([P[k0-int(0.5*T):k0-int(0.2*T)],P[k0+int(0.2*T):k0+int(0.5*T)]]))
        def nll_lor(th):
            f0,lg,la,lc=th; G=np.exp(lg); m=np.exp(la)/(1+((fk-f0)/(G/2))**2)+np.exp(lc)
            return np.sum(np.log(m)+p/m)
        best=None
        for G0 in [2e-4,1e-3,5e-3,2e-2]:
            th0=[r.f,np.log(G0),np.log(max(p.max(),c0)),np.log(c0)]
            o=minimize(nll_lor,th0,method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-7,fatol=1e-6))
            if best is None or o.fun<best.fun: best=o
        def nll_sin(th):
            f0,la,lc=th; m=np.exp(la)*hann_kernel((fk-f0)*T)+np.exp(lc); return np.sum(np.log(m)+p/m)
        o2=minimize(nll_sin,[fk[np.argmax(p)],np.log(p.max()),np.log(c0)],method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-7))
        G=np.exp(best.x[1])
        rows.append(dict(ifo=ifo,f=best.x[0],cls=r.cls,ratio=r.ratio,fwhm_mHz=G*1e3,Q=best.x[0]/G,tau_s=1/(np.pi*G),
                         dlnL_lor_vs_sin=o2.fun-best.fun, o1=r.o1[:50]))
R=pd.DataFrame(rows); R.to_pickle("lorentz_fixed.pkl")
pd.set_option("display.width",220); pd.set_option("display.max_colwidth",50)
print(R.round({"f":4,"ratio":1,"fwhm_mHz":3,"Q":0,"tau_s":1,"dlnL_lor_vs_sin":1}).to_string())
