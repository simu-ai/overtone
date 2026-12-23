"""g across the protected window: in-painting error, value at the merger, and the burst-independence test."""
from gproto import *
def lowpass(t,g,fc):
    G=np.fft.rfft(g-g.mean()); nu=np.fft.rfftfreq(len(g),t[1]-t[0])
    m=np.clip((fc*1.25-nu)/(0.5*fc),0,1); m=np.sin(np.pi/2*m)**2; return g.mean()+np.fft.irfft(G*m,len(g))
CFG={"H1":(0.5,0.03),"L1":(1.0,0.12)}
tm=GPS-T0; res={}
for ifo in ["H1","L1"]:
    B,fc=CFG[ifo]; xk=np.load(f"{LINES}/{ifo}_k.npy")
    Xk,Xkw,w=prep_g(xk); t,g,ok=estimate_g((Xk,Xkw),w,ifo,B); gs=lowpass(t,g,fc)
    gap=~ok&(t>100)&(t<DUR-100); L=t[gap].max()-t[gap].min()
    # in-painting error on fake gaps of the same length elsewhere (linear interpolation of the smoothed track)
    errs=[]
    for c in np.arange(200,DUR-200,7.0):
        if abs(c-tm)<120: continue
        k=(t>c-L/2)&(t<c+L/2); kk=ok&~k
        gi=np.interp(t[k],t[kk],gs[kk]); errs.append(gs[k][np.argmin(abs(t[k]-c))]-gi[np.argmin(abs(t[k]-c))])
    errs=np.array(errs)
    gm=np.interp(tm,t,gs)
    print(f"{ifo}: missing g span {L:.1f} s around the merger; g(merger) = {100*gm:+.3f}% (linear in-paint); in-paint error at gap centre rms {100*errs.std():.3f}% ; g rms {100*gs[ok].std():.3f}%")
    res[ifo]=dict(t=t,g=gs,ok=ok,gm=gm,err=errs.std())
    # independence: hard-edged burst inside the protected window
    n=len(xk); tt=np.arange(n)/FS; win=(tt>=tm-4)&(tt<tm+1)
    rng=np.random.default_rng(1); burst=np.zeros(n); sel=(tt>=tm-3)&(tt<tm-1); burst[sel]=1e-18*rng.standard_normal(sel.sum())
    burst[(tt>=tm-0.5)&(tt<tm+0.5)]+=1e-17   # a step pair (hard edges), far larger than the strain
    Xb,Xbw,wb=prep_g(xk+burst); _,gb,_=estimate_g((Xb,Xbw),wb,ifo,B)
    print(f"   burst test (protected-window gating): max|g_burst - g| = {np.abs(gb-g).max():.3e}")
    allu=np.ones(n,bool); Xc,Xcw,wc=prep_g(xk,use=allu); Xcb,Xcbw,wcb=prep_g(xk+burst,use=allu)
    _,gc,_=estimate_g((Xc,Xcw),wc,ifo,B); _,gcb,_=estimate_g((Xcb,Xcbw),wcb,ifo,B)
    print(f"   control (no gating): max|g_burst - g| = {100*np.abs(gcb-gc).max():.3f}% (rms {100*np.std(gcb-gc):.3f}%)")
    # gain-aware template of the strongest violin + pcal2: compare with and without burst
    xr=np.load(f"{LINES}/{ifo}_raw.npy")
    for kind,f0 in [("violin",REF[(ifo,"slow")][0]),("pcal2",CAL[ifo]["pcal2"])]:
        base=xk if kind=="violin" else xr
        T=[]
        for xx,gg in [(base,g),(base+burst,gb)]:
            xp=prep(xx); f=refine(np.fft.rfft(xp*np.hanning(n)),f0,0.003)[0]
            Bf,nc=basis(f,6,g_func(t,lowpass(t,gg,fc)),"fixed"); beta=ls_fit(xp,Bf,nc); T.append(evaluate(Bf,beta))
        print(f"   {kind} {f0}: max|template_burst - template| = {np.abs(T[1]-T[0]).max():.3e} (template max {np.abs(T[0]).max():.2e})")
save_pk(res,"window.pkl")
