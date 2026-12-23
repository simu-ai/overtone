import numpy as np, pandas as pd, pickle, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
CEN="/private/tmp/claude-501/s/888114121113/scratchpad/census"; OUT="/Users/thijs/Projects/overtone/docs/research/o1-census"
EVS=["GW150914","GW151012","GW151226"]; COL={"H1":"#d6604d","L1":"#4393c3"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
M=pd.read_pickle(f"{CEN}/line_matches.pkl")
# ---- fig1: census presence
fig,axs=plt.subplots(2,1,figsize=(10,5.2),sharex=True)
cm=plt.get_cmap("Greys")
for ax,ifo in zip(axs,["H1","L1"]):
    g=M[M.ifo==ifo]
    for k,e in enumerate(EVS):
        t=e[2:]; h=g[g[f"class_{t}"]!="absent"]
        ax.scatter(h.f, np.full(len(h),k)+np.where(h.n_events==3,0,np.where(h.n_events==2,0.12,-0.12)), s=4+6*np.log10(h[f"ratio_{t}"].clip(1,1e7)),
                   c=[cm(0.35+0.25*n) for n in h.n_events], edgecolors="none")
    ax.set_yticks(range(3)); ax.set_yticklabels(EVS); ax.set_xscale("log"); ax.set_xlim(10,2050); ax.set_ylim(-0.6,2.6)
    ax.set_title(f"{ifo}: lines in the known-noise-removed hour (dot size ~ log ratio); shade = number of events with the line (±2 mHz)",fontsize=9,loc="left",color=COL[ifo])
for n in (1,2,3): axs[0].scatter([],[],s=25,color=cm(0.35+0.25*n),label=f"in {n} event{'s' if n>1 else ''}")
axs[0].legend(fontsize=8,ncol=3,loc="upper left",frameon=False)
axs[1].set_xlabel("frequency [Hz]"); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_census.png",dpi=110)
# ---- fig2: families heatmap
C=pd.read_pickle(f"{CEN}/combs_x.pkl")
lab={(0.999974,"L1"):"L1 1 Hz comb +0.25 Hz",(1.9464,"L1"):"L1 1.9464 Hz comb",(0.9865,"L1"):"L1 0.9865 Hz comb",(1.0,"H1"):"H1 1 Hz comb +0.5 Hz",(16.0,"H1"):"H1 16 Hz comb"}
rows=[]; 
for (D,ifo),name in lab.items():
    rows.append([name]+[float(C[(C.event==e)&(C.ifo==ifo)&(C.D==D)].stack_z.iloc[0]) for e in EVS])
rows.append(["L1 11.985 Hz comb (n=2,3,5,6,7)"]+[None]*3)
Z=pd.DataFrame(rows,columns=["family"]+EVS).set_index("family")
# 11.985 comb: stacked z on its teeth from the 1/64 Hz spectra
rng=np.random.default_rng(0)
for e in EVS:
    S=pickle.load(open(f"{CEN}/ev/{e}/spectra.pkl","rb")); d=S[("L1",64)]; f=d["f"]; r=d["ratio"]; df=f[1]-f[0]
    def st(te): i=np.round(te/df).astype(int); return np.mean(np.log(np.max(np.stack([r[i-1],r[i],r[i+1]]),0)))
    te=np.arange(1,9)*11.9848; nul=[st(te+rng.uniform(0.1,0.4)*rng.choice([-1,1])) for _ in range(200)]
    Z.loc["L1 11.985 Hz comb (n=2,3,5,6,7)",e]=(st(te)-np.mean(nul))/np.std(nul)
Z=Z.astype(float); pickle.dump(Z,open(f"{CEN}/family_z.pkl","wb"))
fig,ax=plt.subplots(figsize=(7,3.4))
im=ax.imshow(Z.clip(0,None).values,cmap="Blues",vmin=0,vmax=25,aspect="auto")
for i in range(Z.shape[0]):
    for j in range(3):
        v=Z.values[i,j]; ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=9,color="white" if v>14 else "black")
ax.set_xticks(range(3)); ax.set_xticklabels(EVS); ax.set_yticks(range(len(Z))); ax.set_yticklabels(Z.index)
ax.set_title("Comb families: stacked z of the teeth vs shifted-teeth null",fontsize=9,loc="left")
fig.colorbar(im,ax=ax,label="stacked z (clipped at 0)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_combs.png",dpi=110)
# ---- fig3: gain tracks
fig,axs=plt.subplots(3,1,figsize=(10,6.4),sharex=False)
for ax,e in zip(axs,EVS):
    R=pickle.load(open(f"{CEN}/ev/{e}/gain_census.pkl","rb"))
    for ifo in ["H1","L1"]:
        s=R[(ifo,"slow")]; ax.plot(s["t"]/60,100*s["g"],color=COL[ifo],lw=1,label=f"{ifo}: rms {100*s['rms']:.2f} %, split-half r {s['r_split']:.2f}")
    ax.axhline(0,color="0.8",lw=0.6); ax.set_ylabel("g [%]"); ax.legend(fontsize=8,frameon=False,loc="upper right",ncol=2)
    ax.set_title(f"{e}: common in-phase modulation of the strongest violin modes (16 s samples)",fontsize=9,loc="left")
axs[-1].set_xlabel("time from segment start [min]"); fig.tight_layout(); fig.savefig(f"{OUT}/fig3_gain_tracks.png",dpi=110)
# ---- fig4: couplings
T=pd.read_pickle(f"{CEN}/gain_table.pkl")
items=[("pcal2","fast","Pcal 331 Hz (Re)"),("noise600-950","fast","floor 600-950 Hz"),("noise1100-1400","slow","floor 1100-1400 Hz, 2-10 mHz"),
       ("noise300-480","fast","floor 300-480 Hz"),("noise80-300","fast","floor 80-300 Hz"),("mains180","fast","mains 180 Hz |z|"),("mains60","fast","mains 60 Hz |z|")]
fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for ax,ifo in zip(axs,["H1","L1"]):
    for k,e in enumerate(EVS):
        r=T[(T.event==e)&(T.ifo==ifo)].iloc[0]
        y=np.arange(len(items))+(k-1)*0.22
        x=[np.real(r[f"{n}_{b}"]) for n,b,_ in items]; er=[r[f"{n}_{b}_err"] for n,b,_ in items]
        ax.errorbar(x,y,xerr=er,fmt="o",ms=4,color=COL[ifo],alpha=[1,0.65,0.35][k],label=e,lw=1)
    ax.axvline(0,color="0.7",lw=0.6); ax.axvline(1,color="0.7",lw=0.6,ls="--")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([l for *_,l in items]); ax.set_xlim(-4,7)
    ax.set_title(f"{ifo}: coupling to g (10-100 mHz unless noted)",fontsize=9,loc="left",color=COL[ifo]); ax.set_xlabel("coupling (0 = not modulated, 1 = like the violins)")
    ax.legend(fontsize=8,frameon=False,loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_couplings.png",dpi=110)
# ---- fig5: mains + Lorentz widths
fig,axs=plt.subplots(1,2,figsize=(10,4))
ax=axs[0]; xt=[]
for k,e in enumerate(EVS):
    ex=pickle.load(open(f"{CEN}/ev/{e}/dec_summary.pkl","rb"))["excess"]
    for j,(ifo,f0) in enumerate([("H1",60),("H1",120),("H1",180),("L1",60),("L1",180)]):
        r=ex[(ex.ifo==ifo)&(ex.component=="mains")&(ex.f==f0)].iloc[0]
        x=j+(k-1)*0.25
        ax.plot([x,x],[r.raw,r.residual],color=COL[ifo],alpha=[1,0.65,0.35][k],lw=1.5)
        ax.plot(x,r.residual,"o",color=COL[ifo],alpha=[1,0.65,0.35][k],ms=4,label=e if j==0 else None)
ax.set_yscale("log"); ax.axhline(1,color="0.7",lw=0.6); ax.set_xticks(range(5)); ax.set_xticklabels(["H1 60","H1 120","H1 180","L1 60","L1 180"])
ax.set_ylabel("line excess (raw strain -> residual)"); ax.set_title("Mains v1.2 with GW150914 settings: raw (top) -> residual (dot)",fontsize=9,loc="left")
leg=ax.legend(fontsize=8,frameon=False,title="H1/L1 shade = event",title_fontsize=8)
ax=axs[1]
names=["13.93","27.42","27.50","27.72","28.21","40.94","41.01","46.09","452.9","302.2","303.3"]
for k,e in enumerate(EVS):
    Lz=pd.read_pickle(f"{CEN}/ev/{e}/lorentz_fixed.pkl")
    h=Lz[Lz.ifo=="H1"].reset_index(drop=True).drop(index=9).reset_index(drop=True)
    ax.plot(np.arange(len(h))+(k-1)*0.2,h.fwhm_mHz,"o",color=COL["H1"],alpha=[1,0.65,0.35][k],ms=4,label=e)
    l=Lz[(Lz.ifo=="L1")].iloc[:2]
    ax.plot(len(h)+np.arange(2)+(k-1)*0.2,l.fwhm_mHz,"s",color=COL["L1"],alpha=[1,0.65,0.35][k],ms=4)
ax.set_xticks(range(len(names)+2)); ax.set_xticklabels(names+["L1 306.2","L1 315.1"],rotation=60,fontsize=8)
ax.set_ylabel("Lorentzian FWHM [mHz]"); ax.set_yscale("log"); ax.set_yticks([0.7,1,2,3,5,8]); ax.set_yticklabels(["0.7","1","2","3","5","8"]); ax.minorticks_off(); ax.set_title("Stochastic lines: Lorentzian FWHM (H1 o, L1 squares)",fontsize=9,loc="left")
ax.legend(fontsize=8,frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_mains_stochastic.png",dpi=110)
print(Z.round(1))
