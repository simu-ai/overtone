"""In-phase (AM) vs quadrature (PM) content of the carrier-demodulated residual around 0.21 Hz."""
import numpy as np, pickle
from scipy.signal import welch as sw
from mh import *
res={}
for ifo in ["L1","H1"]:
    trk=track(ifo); x,uf=prepare(other(ifo))
    b=Bands(x,uf,trk,(1,2,3,5),bw=2.0)
    for i,n in enumerate(b.harmonics):
        c,fit,B=fit_one(b.Z[i],b.phi,n,b.t,b.span,b.use,64.0)
        a=B@c; y=b.Z[i]*np.exp(-1j*n*b.phi); r=(y-a)
        u=b.use
        rI=np.real(r*np.conj(a)/np.abs(a)); rQ=np.imag(r*np.conj(a)/np.abs(a))
        rI[~u]=0; rQ[~u]=0
        f,pI=sw(rI,2.0,nperseg=256); _,pQ=sw(rQ,2.0,nperseg=256)
        sb=(f>0.17)&(f<0.25); flr=(f>0.35)&(f<0.8)
        exI=pI[sb].sum()/np.median(pI[flr])/sb.sum(); exQ=pQ[sb].sum()/np.median(pQ[flr])/sb.sum()
        # modulation depth: rms of in-band (0.17-0.25 Hz) excess over |a|
        dI=np.sqrt(max(0,(pI[sb]-np.median(pI[flr])).sum()*(f[1]-f[0])))/np.sqrt(np.mean(np.abs(a[u])**2))
        dQ=np.sqrt(max(0,(pQ[sb]-np.median(pQ[flr])).sum()*(f[1]-f[0])))/np.sqrt(np.mean(np.abs(a[u])**2))
        print(f"{ifo} n={n}: 0.17-0.25 Hz excess I {exI:6.2f} Q {exQ:6.2f}; rms modulation depth I {dI:.2e} Q {dQ:.2e}")
        res[(ifo,n)]=(f,pI,pQ)
        if ifo=="L1" and n==1:
            k=np.argmax(pI*sb); print("   peak f", f[k], "FWHM-ish bins >half:", f[sb][pI[sb]>pI[k]/2])
pickle.dump(res,open("s4c_iq.pkl","wb"))
