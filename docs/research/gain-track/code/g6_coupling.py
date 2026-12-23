"""complex coupling of calibration lines, mains lines and the broadband noise floor to the violin gain track,
per fluctuation-frequency band, with an instrumental-variable (split-half) estimator:
c(nu) = CSD(gA, m) / CSD(gA, gB)  (noise in g does not bias it)."""
from gt import *
from scipy.signal import csd, stft
SEL={"H1":([991.7455,995.6450,998.8052,1472.4507,1484.0771],1/2),"L1":([499.6011,503.1054,1012.2483,1014.7285,1017.8122],1.0)}
BANDS=[(0.002,0.01),(0.01,0.03),(0.03,0.1),(0.1,0.25)]
def mod_series(X,Xw,f0,B,K=6,amp_only=False,refine_f=True):
    f=refine(Xw,f0,0.003)[0] if refine_f else f0
    t,z=baseband(X,f,B); ok=valid_times(t,B,pad=36.0); tt=t[ok]; zz=z[ok]
    if amp_only: zz=np.abs(zz).astype(complex)
    V=legendre.legvander(2*tt/DUR-1,K); c=np.linalg.lstsq(V,zz,rcond=None)[0]; return tt, zz/(V@c)-1
def gtracks(ifo,B):
    fl,_=SEL[ifo]; X,Xw=hour_fft(ifo,"k")
    M=np.array([mod_series(X,Xw,f,B)[1].real for f in fl]); t=mod_series(X,Xw,fl[0],B)[0]
    return t, M[0::2].mean(0), M[1::2].mean(0), M.mean(0)
def coupling(t,gA,gB,m,fs,nps):
    m=np.asarray(m,complex)
    a=_coupling(t,gA,gB,m.real,fs,nps); b=_coupling(t,gA,gB,m.imag,fs,nps)
    return [x+1j*y for x,y in zip(a,b)]
def _coupling(t,gA,gB,m,fs,nps):
    seg=t<(GPS-T0-60)   # contiguous pre-merger stretch (~42 min); post-merger stretch handled separately
    out=[]
    for s in [seg, t>(GPS-T0+60)]:
        fr,Sam=csd(gA[s],m[s],fs=fs,nperseg=nps); _,Sab=csd(gA[s],gB[s],fs=fs,nperseg=nps)
        out.append((fr,Sam*s.sum(),Sab*s.sum()))
    fr=out[0][0]; Sam=out[0][1]+out[1][1]; Sab=out[0][2]+out[1][2]
    res=[]
    for lo,hi in BANDS:
        k=(fr>lo)&(fr<=hi)
        if k.sum()==0: res.append(np.nan); continue
        # csd(x,y) = E[conj(X) Y]; gA real so ratio is the complex coupling of m to g
        res.append((Sam[k].sum()/Sab[k].sum()).real)
    return res
def boot_err(t,gA,gB,m,fs,nps,nb=40,rng=np.random.default_rng(0)):
    # error by circularly shifting m relative to g (null distribution of the estimator)
    vals=[]
    for _ in range(nb):
        s=rng.integers(len(m)//5,4*len(m)//5); vals.append(coupling(t,gA,gB,np.roll(m,s),fs,nps))
    v=np.array(vals); return np.sqrt(np.nanmean(np.abs(v)**2,0)/2)   # per-component rms of null
if __name__=="__main__":
    R={}
    for ifo in ["H1","L1"]:
        Xr,Xrw=hour_fft(ifo,"raw"); Xk,Xkw=hour_fft(ifo,"k")
        for B in sorted({1/4, SEL[ifo][1]}):
            t,gA,gB,g=gtracks(ifo,B); nps=int(256*B)
            print(f"\n== {ifo}  B={B}  (bands mHz: {[(1e3*a,1e3*b) for a,b in BANDS]})")
            targets=[]
            for name,f0 in CAL[ifo].items():
                if name=="xctrl": continue
                if B>1/4 and f0<40 and ifo=="L1": continue
                targets.append((name,Xr,Xrw,f0,False))
            for n in (1,2,3): targets.append((f"mains{60*n}",Xr,Xrw,60.0*n,True))
            for name,X,Xw,f0,amp in targets:
                tt,m=mod_series(X,Xw,f0,B,amp_only=amp,refine_f=not amp)
                c=coupling(t,gA,gB,m,B,nps); e=boot_err(t,gA,gB,m,B,nps)
                R[(ifo,B,name)]=(c,e)
                print(f"  {name:9s}"+"  ".join(f"{x.real:+.2f}{x.imag:+.2f}i(±{s:.2f})" if np.isfinite(x) else "   --   " for x,s in zip(c,e)))
            # broadband noise floor: log of median |STFT|^2 across bins in band, segments of 1/B s centred on t
            x=np.load(f"{LINES}/{ifo}_k.npy")
            from gate import highpass
            nseg=int(FS/B)
            for lo,hi in [(80,300),(300,480),(600,950),(1100,1400),(1550,1900)]:
                idx=(t*FS).astype(int)-nseg//2; okk=(idx>0)&(idx+nseg<len(x))
                F=np.fft.rfftfreq(nseg,1/FS); kb=(F>=lo)&(F<=hi); w=np.hanning(nseg)
                lp=np.full(len(t),np.nan)
                for i in np.where(okk)[0]:
                    seg=x[idx[i]:idx[i]+nseg]; P=np.abs(np.fft.rfft((seg-seg.mean())*w))[kb]**2
                    lp[i]=np.log(np.median(P))
                lp=np.where(np.isfinite(lp),lp,np.nanmedian(lp))
                lp=legdetrend(t,lp)
                # amplitude modulation = half the log-power modulation
                c=coupling(t,gA,gB,lp/2+0j,B,nps); e=boot_err(t,gA,gB,lp/2+0j,B,nps)
                R[(ifo,B,f"noise{lo}-{hi}")]=(c,e)
                print(f"  noise {lo:4d}-{hi:4d}"+"  ".join(f"{x.real:+.2f}(±{s:.2f})" if np.isfinite(x) else " -- " for x,s in zip(c,e)))
    save_pk(R,"coupling.pkl")
