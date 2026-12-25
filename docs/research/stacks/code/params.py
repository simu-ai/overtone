"""Source parameters (posterior medians, C01:Mixed) of the 39 -lvk events -> docs/research/stacks/params.json.

Detector-frame total and final mass, final spin, chi_eff, mass ratio; the 220 ringdown frequency and quality
factor from Berti, Cardoso & Will (2006) fits; observing run from GPS."""
import glob
import json
import sys

import h5py
import numpy as np

sys.path.insert(0, __file__.rsplit("/stacks/", 1)[0] + "/combine/code")
import runs
from overtone.data import DATA_DIR, PE_FILES

MSUN_S = 4.925490947e-6
OUT = __file__.rsplit("/code/", 1)[0]


def run_of(gps):
    return "O1" if gps < 1.14e9 else "O2" if gps < 1.2e9 else "O3a" if gps < 1.254e9 else "O3b"


out = {}
for name in runs.all_events():
    gps = json.loads((runs.RUNS / f"{name}-lvk_summary.json").read_text())["gps"]
    p = glob.glob(str(DATA_DIR / "pe" / f"*{PE_FILES.get(name, name)}_PEDataRelease*.h5"))[0]
    with h5py.File(p, "r") as f:
        lab = "C01:Mixed" if "C01:Mixed" in f else "C01:IMRPhenomXPHM"
        s = f[lab]["posterior_samples"]
        med = {k: float(np.median(s[k])) for k in ("total_mass", "final_mass", "final_spin", "chi_eff",
                                                   "mass_ratio", "total_mass_source")}
    a, Mf = med["final_spin"], med["final_mass"] * MSUN_S
    f220 = (1.5251 - 1.1568 * (1 - a) ** 0.1292) / (2 * np.pi * Mf)
    Q220 = 0.7 + 1.4187 * (1 - a) ** -0.4990
    out[name] = {**med, "gps": gps, "run": run_of(gps), "label": lab, "M_s": med["total_mass"] * MSUN_S,
                 "f220": f220, "Q220": Q220, "tau220": Q220 / (np.pi * f220)}
    print(name, run_of(gps), f"M={med['total_mass']:.1f} Mf={med['final_mass']:.1f} af={a:.2f} "
          f"chi={med['chi_eff']:.2f} f220={f220:.0f}")
json.dump(out, open(f"{OUT}/params.json", "w"), indent=1)
