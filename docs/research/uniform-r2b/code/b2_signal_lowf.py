"""Part 1b, signal safety of the strain witness: how much GW150914 power is below 0.45 Hz inside the protected
window? The run's signal template, through the same witness chain (FIR decimation to 8 Hz, 0.04-0.45 Hz band-pass),
compared with the strain's own witness in the window; and the window's share of the low-passed signal energy."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from r2b import *  # noqa
from scipy.signal import decimate, butter, sosfiltfilt

if __name__ == "__main__":
    sos = butter(4, [0.04, 0.45], btype="band", fs=8.0, output="sos")
    for ifo in ("H1", "L1"):
        def wit(x):
            x8 = decimate(decimate(decimate(x, 8, ftype="fir"), 8, ftype="fir"), 8, ftype="fir")
            return sosfiltfilt(sos, x8)
        s, raw = get(ifo, "signal"), get(ifo, "raw")
        ws, wr = wit(s), wit(raw)
        t8 = np.arange(len(ws)) / 8
        win = (t8 >= PROT[0]) & (t8 < PROT[1])
        inner = (t8 > 64) & (t8 < t8[-1] - 64)
        print(f"{ifo}: signal template rms (full band) in window {np.std(s[int(PROT[0]*FS):int(PROT[1]*FS)]):.2e}; "
              f"low-passed (0.04-0.45 Hz) signal rms in window {np.std(ws[win]):.2e} vs strain witness rms in window "
              f"{np.std(wr[win]):.2e} / over the hour {np.std(wr[inner]):.2e}: ratio {np.std(ws[win]) / np.std(wr[inner]):.1e}")
