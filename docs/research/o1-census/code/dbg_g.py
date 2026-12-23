import numpy as np, sys
sys.argv=["x"]
exec(open("/private/tmp/claude-501/s/888114121113/scratchpad/census/g_census.py").read().split("R = {\"refs\"")[0])
X,Xw=hour_fft("L1","k")
for B in (1/16,):
    for f in [499.6011, 503.1054, 1012.2483, 1014.7285, 1017.8122]:
        t,m=mod_series(X,Xw,f,B)
        print(f, B, "rms re %.4f im %.4f"%(m.real.std(), m.imag.std()), "max |m| %.3f"%np.abs(m).max(), "argmax t", t[np.argmax(np.abs(m))])
