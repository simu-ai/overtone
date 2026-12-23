from gt import *
from scipy.signal import welch, csd
RES=pickle.load(open(f"{LINES}/violin_resid.pkl","rb"))
out=load_pk("violin_bb.pkl")
for ifo in ["H1","L1"]:
    X,Xw=hour_fft(ifo,"k")
    ks=[k for k in RES if k[0]==ifo and RES[k][1].std()<0.006]
    for B in [1/8]:
        M=[]
        for k in ks:
            f,_=refine(Xw,k[1],0.003)
            t,z=baseband(X,f,B); ok=valid_times(t,B,pad=36.0); tt=t[ok]; zz=z[ok]
            V=legendre.legvander(2*tt/DUR-1,6); c=np.linalg.lstsq(V,zz,rcond=None)[0]; M.append(zz/(V@c)-1)
        M=np.array(M); out[(ifo,B)]=(tt,M,ks)
save_pk(out,"violin_bb.pkl")
for ifo in ["H1","L1"]:
  for B in [1/4,1/8]:
    tt,M,ks=out[(ifo,B)]; dt=1/B
    seg=tt<(GPS-T0-60)
    I=M.real[:,seg]
    # per-line PSD and pairwise cross spectra average
    n=len(I); fr,_=welch(I[0],fs=B,nperseg=int(256/dt))
    C=np.zeros(len(fr)); P=np.zeros(len(fr)); cnt=0
    for i in range(n):
        P+=welch(I[i],fs=B,nperseg=int(256/dt))[1]/n
        for j in range(i+1,n):
            C+=csd(I[i],I[j],fs=B,nperseg=int(256/dt))[1].real; cnt+=1
    C/=cnt
    print(f"{ifo} B=1/{int(1/B)}  mHz: common(cross) / mean single-line PSD")
    print("   "+"  ".join(f"{1e3*fr[i]:.0f}:{C[i]/P[i]:.2f}" for i in range(1,len(fr))))
