import numpy as np, sys
exec(open("/private/tmp/claude-501/s/888114121113/scratchpad/census/g_census.py").read().split("R = {\"refs\"")[0])
import bb
from gate import smooth_gate, highpass
x=np.load("L1_k.npy"); tm=GPS-T0; i0=int((tm+PROT[0])*FS); i1=int((tm+PROT[1])*FS)
y=x.copy(); y[i0:i1]+=1e-18*np.random.default_rng(0).standard_normal(i1-i0); y[int((tm-0.5)*FS):int((tm+0.5)*FS)]+=1e-17
def gtrack(z):
    z=highpass(z)*smooth_gate(); X=np.fft.rfft(z); Xw=np.fft.rfft(z*np.hanning(len(z)))
    return np.mean([mod_series(X,Xw,f,1/16)[1].real for f in (499.6018,503.1058,511.0207,1016.2732)],0)
a=gtrack(x); b=gtrack(y); print(EVENT, "max |dg| with hard burst in protected window:", np.abs(a-b).max(), "g rms", a.std())
z=y.copy(); z[int((tm+40)*FS):int((tm+41)*FS)]+=1e-17   # control: same burst outside the excluded span
c=gtrack(z); print("control (burst at +40 s, outside the gate): max |dg|", np.abs(a-c).max())
