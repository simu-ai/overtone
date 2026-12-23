import numpy as np, pickle, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out=pickle.load(open("s4_sb.pkl","rb"))
fig,ax=plt.subplots(2,2,figsize=(12,6))
for j,(ifo,n) in enumerate([("L1",1),("L1",3)]):
  for i,frame in enumerate(["tracked","fixed"]):
    fr,P=out[(ifo,n,"resid",frame)]; fl=np.median(P[(np.abs(fr)>0.3)&(np.abs(fr)<0.9)])
    a=ax[i,j]; a.semilogy(fr,P/fl,lw=0.5); a.set_xlim(-0.35,0.35); a.set_title(f"{ifo} n={n} {frame}")
    for s in (1,-1):
      sl=np.abs(fr-s*0.2103)<0.02; k=np.argsort(P[sl])[::-1][:5]
      print(ifo,n,frame,s, np.round(fr[sl][k],5), np.round(P[sl][k]/fl,1), "sum excess in +-0.02:", round(np.sum(P[sl]/fl-1),1))
fig.savefig("dbg_sb.png",dpi=80)
