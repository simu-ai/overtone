"""False-alarm rate of the presence test on pure Gaussian noise (256 s, 4096 Hz), 40 seeds, 3 combs each."""
import numpy as np, overtone.models as om
om.__path__.append("/Users/thijs/Projects/overtone/docs/research/combs/code")
from overtone.models.comb.model import CombComponent
from overtone.core import Segment
S = {"combs": {"H1": (dict(name="a", spacing=1.7, offset=0.3, fmax=400.0), dict(name="b", spacing=0.1, offset=0.0, fmax=400.0),
                      dict(name="c", spacing=16.0, offset=0.0, fmax=2000.0))}, "exclude": {"H1": ()}}
comp = CombComponent(S); fa = 0; sig = []
for seed in range(40):
    x = np.random.default_rng(100 + seed).standard_normal(4096 * 256)
    st = comp.fit(Segment(x, 4096.0, 1e9, "H1", "noise"))
    fa += sum(c.present for c in st.combs); sig += [c.n_sig for c in st.combs]
print(f"false presences: {fa} of {40*3}; teeth over threshold: {sum(sig)} in {40*3} combs (expected ~{0.01*120:.1f})")
