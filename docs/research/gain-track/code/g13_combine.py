from gt import *
R=load_pk("coupling.pkl")
def comb(c,e,idx):
    c=np.array(c)[idx]; e=np.array(e)[idx]; ok=np.isfinite(c)&(e>0); w=1/e[ok]**2
    return (np.sum(w*c[ok])/w.sum(), 1/np.sqrt(w.sum()))
out={}
for (ifo,B,name),(c,e) in sorted(R.items(), key=lambda k:(k[0][0],k[0][2],k[0][1])):
    fastB = 0.5 if ifo=="H1" else 1.0
    if name.startswith(("pcal1","xT")) and B!=0.25: continue
    if not name.startswith(("pcal1","xT")) and B!=fastB: continue
    lo=comb(c,e,[0]); hi=comb(c,e,[1,2,3])
    out[(ifo,name)]=(lo,hi)
    print(f"{ifo} {name:16s}  2-10 mHz: {lo[0]:.2f} ±{lo[1]:.2f}    10-250 mHz: {hi[0]:.2f} ±{hi[1]:.2f}")
save_pk(out,"coupling_comb.pkl")
