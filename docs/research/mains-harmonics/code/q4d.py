import numpy as np, pickle, sys
sys.path.insert(0, "/private/tmp/claude-501/s/888114121113/scratchpad/lines")
from fom import sigma2, efficiency
from s1_fom3_lite import smear
r = pickle.load(open("q4c.pkl", "rb"))
f, P0 = r["current+harm"]; s0 = np.sqrt(sigma2(f, P0)); e0 = efficiency(f, P0, smear(f, P0, 4))
for lab in r:
    f, P = r[lab]; s = np.sqrt(sigma2(f, P)); e = efficiency(f, P, smear(f, P, 4))
    print(f"{lab:22s} sigma {100*(s/s0-1):+.4f}%  4s-PSD {100*(s*e/(s0*e0)-1):+.4f}%")
