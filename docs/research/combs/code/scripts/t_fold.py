import numpy as np, time
from cl import *
rng=np.random.default_rng(1)
n=N; t=np.arange(n)/FS
for P,delta in [(1/16,0.0),(1/0.999974,0.2507),(10.0,0.0)]:
    K=int((2000-delta)*P)+1
    ks=rng.choice(np.arange(5,K),6,replace=False)
    a_true=np.zeros(K,complex); a_true[ks]=rng.normal(size=6)+1j*rng.normal(size=6)
    x=np.zeros(n)
    for k in ks: x+=np.real(a_true[k]*np.exp(2j*np.pi*(k/P+delta)*t))
    use=np.ones(n,bool); use[int(2566*FS):int(2571*FS)]=False
    t1=time.time(); a,W,C=comb_amps(x,use,P,delta); t2=time.time()
    err=np.abs(a-a_true).max()/np.abs(a_true).max()
    xt=evaluate(np.where(np.abs(a_true)>0,a,0),P,delta); t3=time.time()
    print(P,delta,K,"amp relerr",err,"tmpl rel rms",np.std(xt-x)/np.std(x),"fold s",round(t2-t1,2),"eval s",round(t3-t2,2))
