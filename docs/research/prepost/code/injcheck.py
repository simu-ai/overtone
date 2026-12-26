"""Check of stat.py's binned injection against a time-domain one: white noise of 5 % of the unit whitened level
added over [p1, p1 + 64 s] of the whitened residual (prep.py with PREPOST_INJ), GW190521_074359.

PREPOST_INJ=0.05,64 PREPOST_SCR=<scratch>/prepost/injcheck uv run python docs/research/prepost/code/prep.py \
    GW190521_074359 --workers 1
uv run python docs/research/prepost/code/injcheck.py"""
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pstat", HERE / "stat.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
B = Path("/private/tmp/claude-501/s/888114121113/scratchpad/prepost")
X, TI = 0.05, 64.0
for ifo in ("H1", "L1"):
    D0 = S.DetEvent(np.load(B / "bins/GW190521_074359.npz"), ifo)
    D1 = S.DetEvent(np.load(B / "injcheck/GW190521_074359.npz"), ifo)
    for T in (16.0, 64.0, 256.0):
        L0 = D0.stats(np.array([0.0]), T)[0][0]
        L1 = D1.stats(np.array([0.0]), T)[0][0]
        a0, a1, b0, b1 = D0.edges(np.array([0.0]), T)
        c1 = min(b1[0], int(np.ceil((D0.p1 + TI) / D0.dt)) - D0.k0)
        pred = np.log1p(X * (D0.C2[:, c1] - D0.C2[:, b0[0]]) / (D0.C2[:, b1[0]] - D0.C2[:, b0[0]]))
        print(f"{ifo} T={T:g}: time-domain dL {np.round(L1 - L0, 4)}\n            binned dL {np.round(pred, 4)}")
