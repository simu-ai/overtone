import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S=pickle.load(open("spec_base.pkl","rb"))
fig,ax=plt.subplots(1,2,figsize=(13,4))
for a,ifo in zip(ax,["L1","H1"]):
    f,p=S[ifo+"64"]; sl=np.abs(f-60)<6
    a.semilogy(f[sl],p[sl]); a.set_title(ifo+" resid 64s")
    for o in (-4.5,-3.5,-2.5,-1,-0.5,0.5,1,2.5,3.5,4.5): a.axvline(60+o,color='k',lw=0.3)
fig.savefig("dbg60.png",dpi=80)
f,p=S["L1"]; 
for lo,hi in [(55,56),(56.5,57.5),(57.5,58.5),(58.5,59),(59,59.5),(59.5,59.85),(60.15,60.5),(60.5,61),(61,61.5),(61.5,62.5),(62.5,63.5),(64,65)]:
    s=(f>=lo)&(f<hi); print(lo,hi,"%.3e"%np.median(p[s]))
