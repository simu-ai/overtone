"""Summary of the gain census: combine modulation bands (inverse variance per component)."""
import numpy as np, pickle, pandas as pd
CEN="/private/tmp/claude-501/s/888114121113/scratchpad/census"; EVS=["GW150914","GW151012","GW151226"]
def comb(c, e, idx):
    c=np.asarray(c)[idx]; e=np.asarray(e)[idx]; ok=np.isfinite(c)&(e>0); w=1/e[ok]**2
    return (c[ok]*w).sum()/w.sum(), 1/np.sqrt(w.sum())
rows=[]
for ev in EVS:
    R=pickle.load(open(f"{CEN}/ev/{ev}/gain_census.pkl","rb"))
    for ifo in ["H1","L1"]:
        s=R[(ifo,"slow")]; fb=R[(ifo,"fast")]
        r=dict(event=ev, ifo=ifo, n_ref=len(R["refs"][ifo]), g_rms16=100*s["rms"], g_common16=100*s["common"], split_r=s["r_split"],
               g_fast_total=100*np.sqrt(np.sum(np.square(fb["bandrms"]))))
        for name in ["pcal2","pcal1","xT","mains60","mains180","noise80-300","noise300-480","noise600-950","noise1100-1400"]:
            c,e=R[(ifo,0.25,name)]
            for lab,idx in (("slow",[0]),("fast",[1,2])):
                m,se=comb(c,e,idx); r[f"{name}_{lab}"]=m; r[f"{name}_{lab}_err"]=se
        # loop gain from pcal1 (fast bands): c = 1/(1+G)
        c=r["pcal1_fast"]; G=1/c-1; r["G_pcal1"]=f"{abs(G):.2f}∠{np.degrees(np.angle(G)):.0f}°"
        rows.append(r)
T=pd.DataFrame(rows); T.to_pickle(f"{CEN}/gain_table.pkl")
pd.set_option("display.width",250)
def f(x,e): return f"{x.real:+.2f}{x.imag:+.2f}i±{e:.2f}" if abs(x.imag)>1e-9 else f"{x.real:+.2f}±{e:.2f}"
for _,r in T.iterrows():
    print(f"{r.event} {r.ifo}: g16 {r.g_rms16:.2f}% (common {r.g_common16:.2f}%, split r {r.split_r:.2f}, {r.n_ref} refs), fast total {r.g_fast_total:.2f}%, G(pcal1)={r.G_pcal1}")
    for name in ["pcal2","pcal1","xT","mains60","mains180","noise80-300","noise300-480","noise600-950","noise1100-1400"]:
        print(f"    {name:15s} slow {f(r[name+'_slow'],r[name+'_slow_err']):22s} fast {f(r[name+'_fast'],r[name+'_fast_err'])}")
for ev in EVS:
    R=pickle.load(open(f"{CEN}/ev/{ev}/gain_census.pkl","rb")); print(ev, "H1-L1:", R[("HL",8)], R[("HL",2)])
