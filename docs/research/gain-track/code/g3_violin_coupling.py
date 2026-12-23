from gt import *
RES=pickle.load(open(f"{LINES}/violin_resid.pkl","rb"))
for ifo in ["H1","L1"]:
    ks=[k for k in RES if k[0]==ifo and RES[k][1].std()<0.006]
    for j,k in enumerate(ks):
        oth=[o for o in ks if o!=k]; g=np.mean([RES[o][1] for o in oth],0)
        m=RES[k][1]+1j*RES[k][2]; c=np.vdot(g,m)/np.vdot(g,g)
        res=m-c*g; se=np.sqrt(np.mean(np.abs(res)**2)/2/np.vdot(g,g).real)
        print(f"{ifo} {k[1]:8.2f}: c={c.real:.3f}{c.imag:+.3f}i  +-{se:.3f}   resid rms {100*np.sqrt(np.mean(np.abs(res)**2)/2):.3f}%")
    g=np.mean([RES[o][1] for o in ks],0); q=np.mean([RES[o][2] for o in ks],0)
    print(ifo,"corr(common quad, common inphase) %.2f"%np.corrcoef(g,q)[0,1])
