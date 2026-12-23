import numpy as np
from cl import *
y=np.load(SCR/"y_L1.npy"); u=np.load(SCR/"u_L1.npy")
X=np.fft.rfft(y*u); f=np.fft.rfftfreq(N,1/FS); P=np.abs(X)**2
for f0 in [548.2365,1901.9855,846.4305,552.7864,401.519,977.635,35.2498]:
    i=int(round(f0*T)); loc=P[i-400:i+400]; med=np.median(loc)
    j=i-5+np.argmax(P[i-5:i+6])
    print(f0, "peak at",f[j],"ratio",P[j]/med, " ratio within +-0.5Hz max", (P[i-2000:i+2000]/med).max(), f[i-2000+np.argmax(P[i-2000:i+2000])])
