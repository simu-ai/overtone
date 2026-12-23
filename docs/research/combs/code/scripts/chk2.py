import numpy as np
from cl import *
y=np.load(SCR/"y_L1.npy"); u=np.load(SCR/"u_L1.npy")
t=np.arange(N)/FS; yu=y[u]; tu=t[u]
D=0.999974; d=0.2507
a,_,_=comb_amps(y,u,1/D,d)
for k in [548, 35, 1901]:
    f0=k*D+d
    for o in [0,7,-7,11]:
        ff=f0+o/T
        dft=2*np.mean(yu*np.exp(-2j*np.pi*ff*tu))
        ao,_,_=comb_amps(y,u,1/D,d+o/T)
        print(k, o, round(ff,5), abs(dft), abs(ao[k]))
