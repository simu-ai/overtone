"""cross-validated agreement of the calibration-line gain estimate with the violin gain estimate vs smoothing;
H1 vs L1; g at the merger and its in-painting error."""
from gproto import *
def lowpass(t,g,fc):
    G=np.fft.rfft(g-g.mean()); nu=np.fft.rfftfreq(len(g),t[1]-t[0])
    m=np.clip((fc*1.25-nu)/(0.5*fc),0,1); m=np.sin(np.pi/2*m)**2; return g.mean()+np.fft.irfft(G*m,len(g))
B=1/4; TR={}
for ifo in ["H1","L1"]:
    xk=np.load(f"{LINES}/{ifo}_k.npy"); xr=np.load(f"{LINES}/{ifo}_raw.npy")
    Xk,Xkw,w=prep_g(xk); Xr,Xrw,_=prep_g(xr)
    t,gv,ok=estimate_g((Xk,Xkw),w,ifo,B)
    Ms={}
    for name in ("pcal1","xT","pcal2"):
        f=refine(Xrw,CAL[ifo][name],0.003)[0]; _,z=baseband(Xr,f,B)
        V=legendre.legvander(2*t/DUR-1,6); c=np.linalg.lstsq(V[ok],z[ok],rcond=None)[0]; Ms[name]=z/(V@c)-1
    halves=[ok&(t<GPS-T0), ok&(t>GPS-T0)]
    print(f"== {ifo}")
    for fc in [0.004,0.008,0.016,0.03,0.06]:
        gvs=lowpass(t,np.where(ok,gv,np.interp(t,t[ok],gv[ok])),fc)
        ms={k:lowpass(t,m.real,fc)+1j*lowpass(t,m.imag,fc) for k,m in Ms.items()}
        rs=[];rms=[]; gc_all=np.zeros(len(t))
        for h in (0,1):
            tr,te=halves[h],halves[1-h]
            num=np.zeros(len(t)); den=0
            for k,m in ms.items():
                c=np.vdot(gvs[tr],m[tr])/np.vdot(gvs[tr],gvs[tr])       # coupling learnt on the other half
                resid=m[tr]-c*gvs[tr]; s2=np.mean(np.abs(resid)**2)/2
                wk=abs(c)**2/s2; num+=wk*np.real(m/c); den+=wk
            gc=num/den; gc_all[te]=gc[te]
            rs.append(np.corrcoef(gc[te],gvs[te])[0,1]); rms.append(np.std(gc[te]-gvs[te]))
        print(f"  cutoff {1e3*fc:4.0f} mHz (~{1/(2*fc):4.0f} s): violin g rms {100*gvs[ok].std():.3f}%  cal-line g rms {100*gc_all[ok].std():.3f}%  cross-validated r = {rs[0]:.2f}/{rs[1]:.2f}  rms(cal - violin) = {100*rms[0]:.3f}/{100*rms[1]:.3f}%")
        if abs(fc-0.008)<1e-9: TR[ifo]=dict(t=t,gv=gvs,gc=gc_all,ok=ok)
    TR[ifo]["gv_raw"]=gv
save_pk(TR,"xval_tracks.pkl")
# H1 vs L1
rng=np.random.default_rng(5)
for fc in [0.008,0.03]:
    a=lowpass(TR["H1"]["t"],TR["H1"]["gv_raw"],fc); b=lowpass(TR["L1"]["t"],TR["L1"]["gv_raw"],fc); ok=TR["H1"]["ok"]&TR["L1"]["ok"]
    r=np.corrcoef(a[ok],b[ok])[0,1]; n=len(a); nl=[np.corrcoef(a[ok],np.roll(b,rng.integers(n//6,5*n//6))[ok])[0,1] for _ in range(2000)]
    print(f"H1 vs L1 gain (cutoff {1e3*fc:.0f} mHz): r={r:+.2f}, circular-shift null 95% |r| {np.quantile(np.abs(nl),.95):.2f}, 99% {np.quantile(np.abs(nl),.99):.2f}")
