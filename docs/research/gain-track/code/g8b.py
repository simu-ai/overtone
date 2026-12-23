from gt import *
from scipy.signal import welch
F=load_pk("violin_fast.pkl")
for ifo in ["H1","L1"]:
    tt,M,fl,B=F[ifo]; seg=tt<(GPS-T0-60)
    for i,f in enumerate(fl):
        fr,P=welch(M.real[i,seg],fs=B,nperseg=int(256*B)); df=fr[1]
        print(ifo,f," ".join(f"{1e3*lo:.0f}-{1e3*hi:.0f}:{100*np.sqrt(P[(fr>lo)&(fr<=hi)].sum()*df):.2f}" for lo,hi in [(0.01,0.06),(0.06,0.1),(0.1,0.25),(0.25,0.5)] if hi<=B/2))
    X,Xw=hour_fft(ifo,"k")
    # strong neighbours within 0.3 Hz of each ref line in the hour periodogram
    P=np.abs(Xw)**2; fax=np.arange(len(P))/DUR
    for f in fl:
        k=(np.abs(fax-f)<0.3)&(np.abs(fax-f)>0.01); kk=np.argsort(P[k])[-3:]
        print("   nbrs of",f, np.round(fax[k][kk]-f,4), np.round(P[k][kk]/P[np.argmin(np.abs(fax-f))],5))
