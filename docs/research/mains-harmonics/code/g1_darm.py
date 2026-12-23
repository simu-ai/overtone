import numpy as np, glob
from overtone.models.mains.witness import read_aux, line_snr, bandlimit
W = {"H1": "PEM-CS_MAG_LVEA_OUTPUTOPTICS_Y_DQ", "L1": "PEM-CS_MAG_LVEA_OUTPUTOPTICS_X_DQ"}
for ifo in ["H1","L1"]:
    for p in sorted(glob.glob(f"/Users/thijs/Projects/overtone/data/aux_GW170814/{ifo[0]}-{ifo}_AUXR-*.h5"))[:10]:
        d,fs,_=read_aux(p,"LSC-DARM_OUT_DQ"); w,_,_=read_aux(p,W[ifo])
        d=bandlimit(d,fs,40,250)
        print(ifo, p[-17:-6], "DARM", " ".join(f"{n}:{line_snr(d,fs,60*n,fftlength=16):.0f}" for n in (1,2,3,4)), "| MAG", " ".join(f"{n}:{line_snr(w,fs,60*n,fftlength=16):.0f}" for n in (1,2,3,4)))
