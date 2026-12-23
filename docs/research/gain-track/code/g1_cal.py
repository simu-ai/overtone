"""complex basebands of calibration lines in the raw strain; modulation m(t)=z/<z>-1 and its noise."""
from gt import *
B=1/16; res={}
for ifo in ["H1","L1"]:
    X,Xw=hour_fft(ifo,"raw")
    for name,f0 in CAL[ifo].items():
        f,_=refine(Xw,f0,0.01)
        t,z=baseband(X,f,B); ok=valid_times(t,B)
        # remove residual frequency offset: fit linear phase
        ph=np.unwrap(np.angle(z[ok])); p=np.polyfit(t[ok],ph,1); z=z*np.exp(-1j*np.polyval(p,t))
        tt=t[ok]; zz=z[ok]; A=np.mean(zz); m=zz/A-1
        # noise: off-line basebands +-(0.15..0.45) Hz
        offs=[o for o in np.r_[-0.45:-0.1:0.05, 0.15:0.5:0.05] ]
        nz=np.array([np.mean(np.abs(baseband(X,f+o,B)[1][ok])**2) for o in offs])
        s=np.sqrt(np.median(nz)/2)/abs(A)    # per-quadrature rel. noise per 16 s sample
        mr=legdetrend(tt,m.real); mi=legdetrend(tt,m.imag)
        res[(ifo,name)]=dict(f=f,t=tt,z=zz,A=A,m=m,noise=s)
        print(f"{ifo} {name:6s} f={f:.4f} |A|={abs(A):.3e}  rel noise/16s per quad {100*s:.3f}%  "
              f"m.real rms {100*m.real.std():.3f}% (K6-detr {100*mr.std():.3f}%)  m.imag rms {100*m.imag.std():.3f}% (detr {100*mi.std():.3f}%)  freq offset {p[0]/2/np.pi*1e6:.2f} uHz")
save_pk(res,"cal_bb.pkl")
