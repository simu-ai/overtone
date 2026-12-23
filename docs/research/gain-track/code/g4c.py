from gt import *
from scipy.signal import welch, csd
out=load_pk("violin_bb.pkl")
for ifo in ["H1","L1"]:
    B=1/4; tt,M,ks=out[(ifo,B)]; seg=tt<(GPS-T0-60); I=M.real[:,seg]; Q=M.imag[:,seg]; n=len(I)
    for lab,A in [("inphase",I),("quad",Q)]:
        fr=welch(A[0],fs=B,nperseg=64)[0]; C=np.zeros(len(fr)); cnt=0
        for i in range(n):
            for j in range(i+1,n): C+=csd(A[i],A[j],fs=B,nperseg=64)[1].real; cnt+=1
        C/=cnt; df=fr[1]
        for lo,hi in [(0,0.01),(0.01,0.03),(0.03,0.06),(0.06,0.077),(0.077,0.125)]:
            m=(fr>lo)&(fr<=hi); print(f"{ifo} {lab:7s} {1e3*lo:4.0f}-{1e3*hi:4.0f} mHz: common rms {100*np.sqrt(max(C[m].sum()*df,0)):.3f}%")
