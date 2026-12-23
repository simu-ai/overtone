import numpy as np, h5py
from overtone.models.mains.tracker import harmonic_bands
from overtone.models.mains.witness import line_snr
for ifo in ["H1","L1"]:
    fn=f"dl170814/{ifo[0]}-{ifo}_GWOSC_4KHZ_R1-1186739814-4096.hdf5"
    with h5py.File(fn) as h:
        x=h["strain/Strain"][()]; print(ifo, len(x)/4096, np.isnan(x).sum())
    x=np.nan_to_num(x)
    seg=x[:1024*4096]
    print(ifo, " ".join(f"{n}:{line_snr(seg,4096,60*n,half=0.25,fftlength=64):.1f}" for n in range(1,21)))
