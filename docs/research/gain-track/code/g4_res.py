"""violin common mode at 4 s resolution: signal vs noise spectra from split halves; cal-only estimator; agreement vs smoothing."""
from gt import *
from scipy.signal import welch
RES=pickle.load(open(f"{LINES}/violin_resid.pkl","rb")); CB=load_pk("cal_bb.pkl")
out={}
for ifo in ["H1","L1"]:
    X,Xw=hour_fft(ifo,"k")
    ks=[k for k in RES if k[0]==ifo and RES[k][1].std()<0.006]
    for B in [1/4,1/16]:
        M=[]
        for k in ks:
            f,_=refine(Xw,k[1],0.003)
            t,z=baseband(X,f,B); ok=valid_times(t,B,pad=2.0/(1/16)+4); tt=t[ok]; zz=z[ok]
            u=2*tt/DUR-1; V=legendre.legvander(u,6)
            # fit only away from the merger gap edges: valid_times already excludes them
            c=np.linalg.lstsq(V,zz,rcond=None)[0]; fit=V@c
            M.append(zz/fit-1)
        M=np.array(M); out[(ifo,B)]=(tt,M,ks)
        g=M.real.mean(0); gA=M.real[0::2].mean(0); gB=M.real[1::2].mean(0)
        print(f"{ifo} B=1/{int(1/B)}: n={len(tt)} rms g {100*g.std():.3f}%  split r={np.corrcoef(gA,gB)[0,1]:.2f}  noise(full g) ~{100*np.std(gA-gB)/2:.3f}%")
save_pk(out,"violin_bb.pkl")
# spectra at B=1/4: contiguous stretch before the merger gap
for ifo in ["H1","L1"]:
    tt,M,ks=out[(ifo,1/4)]
    seg=tt<(GPS-T0-60); seg&=np.r_[True,np.diff(tt)<4.5]
    gA=M.real[0::2].mean(0)[seg]; gB=M.real[1::2].mean(0)[seg]
    # signal spectrum ~ cross-spectrum of halves, noise of full mean ~ psd((A-B)/2)
    from scipy.signal import csd
    fs=1/4.0*4  # sample rate 0.25 Hz
    fr,Sab=csd(gA,gB,fs=0.25,nperseg=64); _,Nn=welch((gA-gB)/2,fs=0.25,nperseg=64)
    print(ifo,"freq(mHz) | signal PSD (cross) | noise PSD of full mean | S/N")
    for i in range(1,len(fr),3): print(f"  {1e3*fr[i]:6.1f}  {Sab.real[i]:.2e}  {Nn[i]:.2e}  {Sab.real[i]/Nn[i]:7.2f}")
