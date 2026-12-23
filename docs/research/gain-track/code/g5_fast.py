"""fast common modulation: pairwise cross-spectra of isolated violin lines at 1-2 s resolution."""
from gt import *
from scipy.signal import welch, csd
SEL={"H1":([991.7455,995.6450,998.8052,1472.4507,1484.0771],1/2),"L1":([499.6011,503.1054,1012.2483,1014.7285,1017.8122],1.0)}
fast={}
for ifo,(fl,B) in SEL.items():
    X,Xw=hour_fft(ifo,"k"); M=[]
    for f0 in fl:
        f,_=refine(Xw,f0,0.003); t,z=baseband(X,f,B); ok=valid_times(t,B,pad=36.0); tt=t[ok]; zz=z[ok]
        V=legendre.legvander(2*tt/DUR-1,6); c=np.linalg.lstsq(V,zz,rcond=None)[0]; M.append(zz/(V@c)-1)
    M=np.array(M); fast[ifo]=(tt,M,fl,B)
    seg=tt<(GPS-T0-60); nps=int(256*B)
    for lab,A in [("in",M.real[:,seg]),("quad",M.imag[:,seg])]:
        n=len(A); fr=welch(A[0],fs=B,nperseg=nps)[0]; C=np.zeros(len(fr)); P=np.zeros(len(fr)); cnt=0
        for i in range(n):
            P+=welch(A[i],fs=B,nperseg=nps)[1]/n
            for j in range(i+1,n): C+=csd(A[i],A[j],fs=B,nperseg=nps)[1].real; cnt+=1
        C/=cnt; df=fr[1]
        edges=[0,0.01,0.03,0.06,0.1,0.15,0.2,0.3,0.5]
        s=" ".join(f"{1e3*lo:.0f}-{1e3*hi:.0f}:{100*np.sqrt(max(C[(fr>lo)&(fr<=hi)].sum()*df,0)):.3f}/{100*np.sqrt(P[(fr>lo)&(fr<=hi)].sum()*df):.2f}" for lo,hi in zip(edges[:-1],edges[1:]) if hi<=B/2+1e-9)
        print(f"{ifo} {lab:4s} band(mHz): common rms% / single-line rms%  {s}")
save_pk(fast,"violin_fast.pkl")
