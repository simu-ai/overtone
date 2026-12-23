import numpy as np, sys
exec(open("/private/tmp/claude-501/s/888114121113/scratchpad/census/g_census.py").read().split("R = {\"refs\"")[0])
for ifo in ["L1","H1"]:
    X,Xw=hour_fft(ifo,"k")
    refs=pick_refs(ifo, n=12, min_snr=100)
    M=[];
    for f in refs:
        t,m=mod_series(X,Xw,f,1/16); M.append(m.real)
        print(ifo, f"{f:.4f}", "snr %.0f"%L[(L.ifo==ifo)&(np.abs(L.f-f)<1e-3)].snr.iloc[0], "rms %.4f"%m.real.std(), "max %.3f at t=%.0f"%(np.abs(m.real).max(), t[np.argmax(np.abs(m.real))]))
    M=np.array(M); C=np.corrcoef(M); np.set_printoptions(precision=2, suppress=True, linewidth=200); print(C)
