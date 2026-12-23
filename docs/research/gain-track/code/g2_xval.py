"""violin-based g(t) vs calibration-line modulations: complex coupling, correlation, null, and kappa_T proxy."""
from gt import *
RES=pickle.load(open(f"{LINES}/violin_resid.pkl","rb")); CB=load_pk("cal_bb.pkl")
rng=np.random.default_rng(3)
def gtrack(ifo, keys=None):
    ks=[k for k in RES if k[0]==ifo and RES[k][1].std()<0.006] if keys is None else keys   # drop 515.86 / 1025.15 (noisy)
    t=RES[ks[0]][0]; I=np.array([RES[k][1] for k in ks]); Q=np.array([RES[k][2] for k in ks])
    return t, I.mean(0), Q.mean(0), ks, I
def shiftnull(a,b,n=2000):
    m=len(a); out=[]
    for _ in range(n):
        s=rng.integers(m//6,m-m//6); bb=np.roll(b,s); out.append(np.abs(np.vdot(a,bb))/np.sqrt(np.vdot(a,a).real*np.vdot(bb,bb).real))
    return np.array(out)
G={}
for ifo in ["H1","L1"]:
    t,g,q,ks,I=gtrack(ifo)
    # split-half reproducibility of g itself
    gA=I[0::2].mean(0); gB=I[1::2].mean(0); r=np.corrcoef(gA,gB)[0,1]
    # noise of g: from split-half difference
    sn=np.std(gA-gB)/2; print(f"{ifo}: violin g from {len(ks)} lines, rms {100*g.std():.3f}%, split-half r={r:.2f}, noise rms of full g ~{100*sn:.3f}% ; quadrature common mode rms {100*q.std():.3f}%")
    G[ifo]=(t,g,q)
    for name in CAL[ifo]:
        d=CB[(ifo,name)]; assert np.allclose(d["t"],t)
        m=legdetrend(t,d["m"].real)+1j*legdetrend(t,d["m"].imag)
        c=np.vdot(g,m)/np.vdot(g,g)    # complex coupling (g real)
        res=m-c*g; se=np.sqrt(np.mean(np.abs(res)**2)/2/np.vdot(g,g).real)
        rr=abs(np.vdot(g,m))/np.sqrt(np.vdot(g,g).real*np.vdot(m,m).real)
        nl=shiftnull(g.astype(complex),m)
        # expected |r| if m = c g + noise(per quad sigma)
        s=d["noise"]; rexp=abs(c)*g.std()/np.sqrt(abs(c)**2*g.std()**2+2*s**2)
        print(f"   {name:6s} {d['f']:8.2f} Hz: coupling c={c.real:+.2f}{c.imag:+.2f}i (+-{se:.2f} per comp)  |c|={abs(c):.2f} arg={np.degrees(np.angle(c)):+.0f} deg   |r|={rr:.2f} (null99 {np.quantile(nl,.99):.2f}; expected if pure c*g {rexp:.2f})")
    # kappa_T proxy: xT - pcal1
    dT=CB[(ifo,"xT")]["m"]-CB[(ifo,"pcal1")]["m"]; dT=legdetrend(t,dT.real)+1j*legdetrend(t,dT.imag)
    sT=np.hypot(CB[(ifo,"xT")]["noise"],CB[(ifo,"pcal1")]["noise"])
    print(f"   xT-pcal1: real rms {100*dT.real.std():.3f}%  imag rms {100*dT.imag.std():.3f}%  noise expect {100*sT:.3f}% per comp; coupling to g {(np.vdot(g,dT)/np.vdot(g,g)):.2f}")
    m1=CB[(ifo,"xT")]["m"]; m2=CB[(ifo,"pcal1")]["m"]
    m1=legdetrend(t,m1.real)+1j*legdetrend(t,m1.imag); m2=legdetrend(t,m2.real)+1j*legdetrend(t,m2.imag)
    print(f"   corr(xT, pcal1) real {np.corrcoef(m1.real,m2.real)[0,1]:+.2f} imag {np.corrcoef(m1.imag,m2.imag)[0,1]:+.2f}")
save_pk(G,"g_violin.pkl")
