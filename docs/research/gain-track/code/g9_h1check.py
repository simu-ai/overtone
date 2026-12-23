"""H1: coupling of 35-Hz lines and pcal2 to g, low (<10 mHz) vs high (10-60 mHz) modulation band, per half hour; time-domain IV."""
from gproto import *
def bandpass(t,y,lo,hi):
    Y=np.fft.rfft(y-y.mean()); nu=np.fft.rfftfreq(len(y),t[1]-t[0]); return np.fft.irfft(Y*((nu>lo)&(nu<=hi)),len(y))
for ifo in ["H1","L1"]:
    xk=np.load(f"{LINES}/{ifo}_k.npy"); xr=np.load(f"{LINES}/{ifo}_raw.npy")
    Xk,Xkw,w=prep_g(xk); Xr,Xrw,_=prep_g(xr)
    B=1/4
    refs=REF[(ifo,"slow")]; half=len(refs)//2
    tA,gA,ok=estimate_g((Xk,Xkw),w,ifo,B,exclude=refs[1::2]); _,gB,_=estimate_g((Xk,Xkw),w,ifo,B,exclude=refs[0::2])
    for name in ("pcal1","xT","pcal2"):
        f=refine(Xrw,CAL[ifo][name],0.003)[0]; t,z=baseband(Xr,f,B)
        V=legendre.legvander(2*t/DUR-1,6); c=np.linalg.lstsq(V[ok],z[ok],rcond=None)[0]; m=z/(V@c)-1
        out=[]
        for lo,hi in [(0.0015,0.01),(0.01,0.03),(0.03,0.06)]:
            a=bandpass(t,gA,lo,hi); b=bandpass(t,gB,lo,hi); mr=bandpass(t,m.real,lo,hi); mi=bandpass(t,m.imag,lo,hi)
            for nm,sel in [("1st",ok&(t<GPS-T0)),("2nd",ok&(t>GPS-T0))]:
                den=np.dot(a[sel],b[sel]); out.append(f"{1e3*lo:.0f}-{1e3*hi:.0f}mHz {nm}: {np.dot(a[sel],mr[sel])/den:+.2f}{np.dot(a[sel],mi[sel])/den:+.2f}i")
        print(ifo,name," | ".join(out))
