import numpy as np, pickle
from mh import *
out={}
for ifo in ["H1","L1"]:
    x=other(ifo)-tmpl("mains",ifo)
    f,p=welch(x,16.0); out[ifo]=(f,p)
    f64,p64=welch(x,64.0); out[ifo+"64"]=(f64,p64)
pickle.dump(out,open("spec_base.pkl","wb"))
f,p=out["L1"]
for n in (17,):
    sl=np.abs(f-60*n)<6
    for ff,pp in zip(f[sl],p[sl]/np.median(p[sl])): 
        if pp>3: print(ff,round(pp,1))
