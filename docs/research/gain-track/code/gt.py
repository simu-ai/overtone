"""shared helpers for the gain-track study (reuses ../lines)."""
import sys, numpy as np, pickle
LINES="/private/tmp/claude-501/s/888114121113/scratchpad/lines"
sys.path.insert(0, LINES)
import os; os.chdir(LINES)   # caches there use relative paths
from common import *
from bb import hour_fft, baseband, valid_times, refine, T
from numpy.polynomial import legendre
OUT="/private/tmp/claude-501/s/888114121113/scratchpad/gain-track"
CAL={"H1":{"xT":35.9,"pcal1":36.7,"xctrl":37.3,"pcal2":331.9,"pcal3":1083.7},
     "L1":{"xctrl":33.7,"pcal1":34.7,"xT":35.3,"pcal2":331.3,"pcal3":1083.1}}
def legdetrend(t, y, K=6, w=None):
    u=2*t/DUR-1; V=legendre.legvander(u,K)
    c=np.linalg.lstsq(V if w is None else V*w[:,None], y if w is None else y*w, rcond=None)[0]
    return y-V@c
def load_pk(name): return pickle.load(open(f"{OUT}/{name}","rb"))
def save_pk(obj,name): pickle.dump(obj,open(f"{OUT}/{name}","wb"))
