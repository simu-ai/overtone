import pickle, numpy as np, sys
sys.path.insert(0,"/private/tmp/claude-501/s/888114121113/scratchpad/lines")
from s1_spectra_lib import peaks
S=pickle.load(open("spectra.pkl","rb"))
for k,d in S.items():
    f=d["f"]; n=d["null"]; m=(f>100)&(f<1000)
    mad=np.median(np.abs(n[:,m]-1))*1.4826
    thr={16:1.5,64:2.0}[k[1]]
    fp=[len(peaks(f,x,thr)) for x in n]
    worst=[f[np.argmax(x*((f>10)&(f<2000)))] for x in n]
    print(k, "std %.3f robust %.3f"%(n[:,m].std(),mad), "false peaks", fp, "max at", np.round(worst,1), "max", np.round(n[:,(f>10)&(f<2000)].max(1),2))
print("outside violin bands:")
V=[(480,530),(960,1060),(1440,1600),(1900,2050)]
from common import DUR
s=(3840/DUR)**0.5
for k,d in S.items():
    f=d["f"]; thr=1+7.4*{16:0.0668,64:0.1363}[k[1]]*s
    out=[]
    for x in d["null"]:
        p=peaks(f,x,thr); p=[i for i in p if not any(a<=f[i]<=b for a,b in V)]; out.append(len(p))
    print(k, round(thr,2), out)
