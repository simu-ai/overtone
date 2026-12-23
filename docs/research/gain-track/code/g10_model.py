"""physical response model: loop gain at the 35-Hz lines, f_c share, kappa_T limit, predictions for mains,
GW150914 effect, g inside the protected window, H1 vs L1."""
from gproto import *
from scipy.signal import welch
FC={"H1":341.0,"L1":388.0}
# couplings (16-s analysis g2/g3): value, per-component error
C35={"H1":{"pcal1":(0.40+1.05j,0.13),"xT":(0.24+1.22j,0.12)},"L1":{"pcal1":(-0.37+0.76j,0.10),"xT":(-0.32+0.90j,0.10)}}
CP2={"H1":(1.00-0.06j,0.13),"L1":(0.76-0.08j,0.06)}
VIOL={"H1":[(995.64,0.868+0.108j,.024),(991.75,0.910+0.019j,.027),(998.81,0.996+0.081j,.026),(994.28,0.963+0.093j,.028),(997.89,1.018+0.101j,.032),(994.65,0.918+0.110j,.042),(1472.45,1.150+0.112j,.042),(1484.08,0.884+0.128j,.044)],
      "L1":[(499.60,0.983+0.139j,.028),(503.11,0.877+0.124j,.032),(1012.25,0.998+0.052j,.019),(1014.73,1.047+0.027j,.020),(1017.81,0.949+0.087j,.020),(1024.51,0.995+0.126j,.030)]}
S=lambda f,fc: (1j*f/fc)/(1+1j*f/fc)
MODEL={}
for ifo in ["H1","L1"]:
    print(f"===== {ifo}")
    # loop gain at the Pcal line: c = 1/(1+G)
    for nm,(c,e) in C35[ifo].items():
        G=1/c-1; print(f"  {nm}: 1/(1+G) = {c:.2f} -> G = {abs(G):.2f} at {np.degrees(np.angle(G)):.0f} deg")
    c,e=C35[ifo]["pcal1"]; f1=CAL[ifo]["pcal1"]
    # Monte Carlo errors on |G|, phase, UGF (Bode-consistent power law n = -phase/90)
    rng=np.random.default_rng(0); cs=c+e*(rng.standard_normal(4000)+1j*rng.standard_normal(4000)); Gs=1/cs-1
    ph=np.angle(Gs); n=-ph/(np.pi/2); ugf=f1*np.abs(Gs)**(1/n)
    G1=1/c-1; n1=-np.angle(G1)/(np.pi/2); ugf1=f1*abs(G1)**(1/n1)
    print(f"  |G(f1)| {abs(G1):.2f} [{np.percentile(abs(Gs),16):.2f},{np.percentile(abs(Gs),84):.2f}], phase {np.degrees(np.angle(G1)):.0f} [{np.degrees(np.percentile(ph,16)):.0f},{np.degrees(np.percentile(ph,84)):.0f}], UGF (Bode power law) {ugf1:.0f} Hz [{np.percentile(ugf,16):.0f},{np.percentile(ugf,84):.0f}]")
    Gf=lambda f,G1=G1,n1=n1,f1=f1: G1*(f/f1)**(-n1)
    MODEL[ifo]=dict(G1=G1,n=n1,f1=f1)
    for fm in (60,120,180):
        print(f"  predicted coupling of a displacement-coupled line at {fm} Hz: 1/(1+G) = {1/(1+Gf(fm)):.2f} (amplitude part Re = {(1/(1+Gf(fm))).real:.2f})")
    # f_c share beta: data = pcal2 + violin LOO couplings
    best=None
    for beta in np.linspace(-3,3,601):
        vf=np.array([v[0] for v in VIOL[ifo]]); norm_all=(1+beta*S(vf,FC[ifo]))
        chi=0
        for i,(f,cv,ev) in enumerate(VIOL[ifo]):
            pred=(1+beta*S(f,FC[ifo]))/np.mean(np.delete(norm_all,i)); chi+=abs(cv-pred)**2/ev**2
        cp,ep=CP2[ifo]; pred=(1+beta*S(CAL[ifo]["pcal2"],FC[ifo]))/np.mean(norm_all); chi+=abs(cp-pred)**2/ep**2
        if best is None or chi<best[1]: best=(beta,chi)
        if abs(beta)<1e-9: chi0=chi
        if abs(beta-1)<1e-9: chi1=chi
    print(f"  f_c share: best beta=dlnfc/dlnkC={best[0]:.2f} chi2={best[1]:.1f} (dof {2*len(VIOL[ifo])+2-1}); chi2(beta=0)={chi0:.1f}; chi2(beta=1)={chi1:.1f}")
save_pk(MODEL,"loopmodel.pkl")
# --- GW150914 effect: SNR-weighted response change per unit g
x={i:np.load(f"{LINES}/{i}_k.npy") for i in ["H1","L1"]}
for ifo in ["H1","L1"]:
    s=np.load(f"{LINES}/tmpl_signal_{ifo}.npy"); i0=int((GPS-T0-32)*FS); seg=s[i0:i0+64*FS]
    f,P=welch(x[ifo][int((GPS-T0-600)*FS):int((GPS-T0-40)*FS)],fs=FS,nperseg=4*FS)
    H=np.fft.rfft(seg*np.hanning(len(seg)) if False else seg); fh=np.fft.rfftfreq(len(seg),1/FS)
    w=np.abs(H)**2/np.interp(fh,f,P); w[(fh<20)|(fh>1000)]=0
    m=MODEL[ifo]; Gf=m["G1"]*(np.maximum(fh,1)/m["f1"])**(-m["n"]); r=1/(1+Gf)
    avg=np.sum(w*r)/np.sum(w)
    fpk=np.sum(w*fh)/np.sum(w)
    print(f"{ifo}: SNR-weighted <1/(1+G)> = {avg:.2f} (|.|={abs(avg):.2f}); weight centroid {fpk:.0f} Hz; |1/(1+G)| max {np.abs(r[(fh>20)&(fh<300)]).max():.2f} at {fh[(fh>20)&(fh<300)][np.argmax(np.abs(r[(fh>20)&(fh<300)]))]:.0f} Hz")
    MODEL[ifo]["snr_avg"]=avg
save_pk(MODEL,"loopmodel.pkl")
