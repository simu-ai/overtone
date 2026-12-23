from gt import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import csd
FIG="/Users/thijs/Projects/overtone/docs/research/gain-track"
plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":0.3})
tm=GPS-T0
# ---------- fig1: tracks, spectrum, window
TR=load_pk("xval_tracks.pkl"); W=load_pk("window.pkl"); F=load_pk("violin_fast.pkl")
fig=plt.figure(figsize=(10,7.2)); gs=fig.add_gridspec(3,2,height_ratios=[1,1,1.1])
for i,ifo in enumerate(["H1","L1"]):
    a=fig.add_subplot(gs[i,:]); d=TR[ifo]; ok=d["ok"]; t=d["t"]/60
    a.plot(np.where(W[ifo]["ok"],W[ifo]["t"],np.nan)/60,100*W[ifo]["g"],color="0.75",lw=0.5,label="violin g, fast (" + ("1 s, <0.12 Hz" if ifo=="L1" else "2 s, <0.03 Hz")+")")
    a.plot(np.where(ok,d["t"],np.nan)/60,100*d["gv"],color=COL[ifo],lw=1.4,label="violin g (<8 mHz)")
    a.plot(np.where(ok&(np.abs(d["t"]-tm)>90)&(d["t"]>60)&(d["t"]<DUR-60),d["t"],np.nan)/60,100*d["gc"],color="k",lw=0.9,ls="--",label="calibration-line g, cross-validated (<8 mHz)")
    a.axvline(tm/60,color="0.4",lw=0.6,ls=":"); a.set_ylabel(f"{ifo} gain g [%]"); a.legend(loc="upper left",ncol=3,fontsize=7.5)
    a.set_xlim(0,DUR/60); a.set_ylim(-2.2,2.2) if ifo=="L1" else a.set_ylim(-1.3,1.3)
    if i==1: a.set_xlabel("time since GPS 1126256896 [min]  (dotted: GW150914)")
a=fig.add_subplot(gs[2,0])
for ifo in ["H1","L1"]:
    tt,M,fl,B=F[ifo]; seg=tt<tm-60; A=M.real[:,seg]; n=len(A); nps=int(256*B)
    fr=None; C=0; cnt=0
    for i in range(n):
        for j in range(i+1,n):
            fr,c=csd(A[i],A[j],fs=B,nperseg=nps); C=C+c.real; cnt+=1
    C/=cnt; k=fr>0
    a.loglog(fr[k],np.clip(C[k],1e-12,None),color=COL[ifo],lw=1.2,label=ifo)
a.set_xlabel("modulation frequency [Hz]"); a.set_ylabel("common-mode PSD of g [1/Hz]"); a.set_ylim(1e-9,1e-3); a.legend(fontsize=8)
a.set_title("spectrum shared by the violin lines (pairwise cross-spectra)",fontsize=8.5)
a=fig.add_subplot(gs[2,1])
for ifo in ["H1","L1"]:
    d=W[ifo]; k=np.abs(d["t"]-tm)<150; t=d["t"][k]-tm; g=100*d["g"][k]; ok=d["ok"][k]
    a.plot(np.where(ok,t,np.nan),g,color=COL[ifo],lw=1.1,label=ifo)
    a.plot(np.where(~ok,t,np.nan),g,color=COL[ifo],lw=1.1,ls=":")
    a.errorbar([0.6 if ifo=="L1" else -0.6],[100*d["gm"]],yerr=[100*d["err"]],color=COL[ifo],capsize=3,fmt="o",ms=3)
a.axvspan(-4,1,color="0.85",label="protected window"); a.set_xlabel("time from merger [s]"); a.set_ylabel("g [%]")
a.set_title("g near the merger: dotted = in-painted, bar = in-paint error",fontsize=8.5); a.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_gain_tracks.png",dpi=110); plt.close(fig)
# ---------- fig2: couplings vs model
MOD=load_pk("loopmodel.pkl")
C35={"H1":{"pcal1":(0.40+1.05j,0.13),"xT":(0.24+1.22j,0.12)},"L1":{"pcal1":(-0.37+0.76j,0.10),"xT":(-0.32+0.90j,0.10)}}
CP2={"H1":(1.00-0.06j,0.13),"L1":(0.76-0.08j,0.06)}
VI={"H1":(0.96+0.09j,0.03),"L1":(0.98+0.09j,0.03)}
fig,ax=plt.subplots(1,2,figsize=(10,4.2))
a=ax[0]; fgrid=np.geomspace(20,1500,400)
for ifo in ["H1","L1"]:
    m=MOD[ifo]; G=m["G1"]*(fgrid/m["f1"])**(-m["n"]); r=1/(1+G)
    a.plot(r.real,r.imag,color=COL[ifo],lw=1,alpha=0.7,label=f"{ifo} 1/(1+G(f)), 20 Hz-1.5 kHz model")
    for nm,(c,e) in list(C35[ifo].items())+[("pcal2",CP2[ifo]),("violins",VI[ifo])]:
        a.add_patch(plt.Circle((c.real,c.imag),e,color=COL[ifo],alpha=0.25)); a.plot(c.real,c.imag,"o",color=COL[ifo],ms=4)
        a.annotate(f"{nm} {CAL[ifo].get(nm,'')}",(c.real,c.imag),fontsize=7,xytext=(4,3 if ifo=="H1" else -9),textcoords="offset points")
    for fm in (35,50,60,100):
        G=m["G1"]*(fm/m["f1"])**(-m["n"]); r=1/(1+G); a.plot(r.real,r.imag,"x",color=COL[ifo],ms=5)
        a.annotate(f"{fm}",(r.real,r.imag),fontsize=6.5,color=COL[ifo],xytext=(-10,3),textcoords="offset points")
a.axhline(0,color="0.5",lw=0.5); a.axvline(0,color="0.5",lw=0.5); a.set_aspect("equal"); a.set_xlim(-1,2); a.set_ylim(-0.6,1.9)
a.set_xlabel("Re coupling to g"); a.set_ylabel("Im coupling to g"); a.legend(fontsize=7,loc="lower right")
a.set_title("complex coupling of each line (16 s analysis, 1σ circles)",fontsize=8.5)
a=ax[1]
for ifo in ["H1","L1"]:
    m=MOD[ifo]; G=m["G1"]*(fgrid/m["f1"])**(-m["n"]); r=1/(1+G)
    a.semilogx(fgrid,np.abs(r),color=COL[ifo],label=f"{ifo} |1/(1+G)|"); a.semilogx(fgrid,np.degrees(np.angle(r))/100,color=COL[ifo],ls="--",lw=0.9,label=f"{ifo} phase/100°")
a.axhline(1,color="0.5",lw=0.5); a.set_xlabel("frequency [Hz]"); a.set_ylabel("response change per unit g")
a.set_title("strain response per unit sensing-gain change g\n(loop model fitted to the 35 Hz lines)",fontsize=8.5); a.legend(fontsize=7.5); a.set_xlim(20,1500)
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_coupling_model.png",dpi=110); plt.close(fig)
# ---------- fig3: noise floor and mains
CC=load_pk("coupling_comb.pkl")
items=["noise80-300","noise300-480","noise600-950","noise1100-1400","noise1550-1900","mains60","mains120","mains180","pcal2"]
labels=["floor 80-300","floor 300-480","floor 600-950","floor 1100-1400","floor 1550-1900","mains 60","mains 120","mains 180","Pcal 331"]
fig,ax=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
for a,band,ttl in [(ax[0],1,"modulation 10-250 mHz"),(ax[1],0,"modulation 2-10 mHz")]:
    for j,ifo in enumerate(["H1","L1"]):
        y=[CC[(ifo,k)][band][0].real for k in items]; e=[CC[(ifo,k)][band][1] for k in items]
        a.errorbar(np.arange(len(items))+(-0.12 if ifo=="H1" else 0.12),y,yerr=e,fmt="o",color=COL[ifo],ms=4,capsize=2,label=ifo)
    a.axhline(0,color="0.3",lw=0.8); a.axhline(1,color="0.3",lw=0.8,ls="--")
    a.set_xticks(range(len(items))); a.set_xticklabels(labels,rotation=40,ha="right"); a.set_title(ttl,fontsize=9); a.set_ylim(-5.5,4)
ax[0].set_ylabel("amplitude coupling to g\n(0: not modulated, 1: like the lines)"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_floor_mains.png",dpi=110); plt.close(fig)
# ---------- fig4: prototype
import pandas as pd
fig,ax=plt.subplots(1,3,figsize=(11,3.6))
SP=load_pk("spec_L1.pkl")
for a,kind in [(ax[0],"violin"),(ax[1],"pcal2")]:
    for lab,col,lw in [("data","0.6",0.8),("static","k",0.9),("gain",COL["L1"],1.2)]:
        fr,p=SP[(kind,lab)]; a.semilogy(fr,p,color=col,lw=lw,label={"data":"data (mains+cal removed)" if kind=="violin" else "raw data","static":"Legendre-6 line fit","gain":"(1+g) x Legendre-6"}[lab])
    a.set_xlabel(f"offset from {SP[(kind,'f')]:.2f} Hz [Hz]"); a.set_ylabel("PSD / continuum"); a.set_title(f"L1 {'violin' if kind=='violin' else 'Pcal'} line, 64 s Welch",fontsize=8.5); a.legend(fontsize=7)
    a.set_xlim(-0.6,0.6)
a=ax[2]
rows=[]
for ifo in ["H1","L1"]:
    D=pd.read_pickle(f"{OUT}/final_{ifo}.pkl"); D=D[D.static_wide<100]
    for _,r in D.iterrows(): rows.append((ifo,r.kind,r.f,r.static_narrow,r.gain_narrow))
for k,(ifo,kind,f,s,g) in enumerate(rows):
    a.plot([k,k],[s,g],color=COL[ifo],lw=1); a.plot(k,s,"o",mfc="white",color=COL[ifo],ms=4); a.plot(k,g,"o",color=COL[ifo],ms=4)
a.set_yscale("log"); a.axhline(1,color="0.4",lw=0.6,ls="--")
a.set_xticks(range(len(rows))); a.set_xticklabels([f"{i[0]} {i[2]:.0f}" if i[2]>100 else f"{i[0]} {i[2]:.1f}" for i in rows],rotation=70,fontsize=6.5)
a.set_ylabel("residual line power / noise (±1/32 Hz)"); a.set_title("open: static fit, filled: gain-aware",fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_prototype.png",dpi=110); plt.close(fig)
import os; print({f:os.path.getsize(f"{FIG}/{f}")//1024 for f in os.listdir(FIG)})
