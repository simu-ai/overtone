"""Are the noise templates bit-identical between the two signal choices? <EVENT>-lvk (external_signal) against
<EVENT>-generic-spin (signal v1.3), same generic configuration. Usage: noise_identity.py EVENT"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from overtone.core import Decomposition

ev = sys.argv[1]
a = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{ev}-lvk_smart_filters.pkl")
b = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{ev}-generic-spin_smart_filters.pkl")
print("passes", len(a.history), len(b.history), "converged", a.converged, b.converged)
for c in a.components:
    if c.kind != "noise":
        continue
    for ifo in a.event.segments:
        x, y = a.templates[c.name][ifo], b.templates[c.name][ifo]
        print(f"{c.name:12s} {ifo} identical={np.array_equal(x, y)} max|diff|/max|x|={np.max(np.abs(x - y)) / max(np.max(np.abs(x)), 1e-300):.2e}")
for ifo in a.event.segments:
    print(ifo, "known_noise identical", np.array_equal(a.known_noise(ifo), b.known_noise(ifo)))
