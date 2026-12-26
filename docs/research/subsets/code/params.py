"""Source parameters of every registered event with a PE file: posterior medians of the analysis the template comes
from (pe.load: C01:IMRPhenomXPHM for GWTC-2.1/3, C00:IMRPhenomXPHM-SpinTaylor for GWTC-4.0), the 220 ringdown
frequency (Berti, Cardoso & Will 2006 fit; detector-frame final mass), the published network SNR and the observing
run. -> docs/research/subsets/params.json

uv run python docs/research/subsets/code/params.py [EVENT ...]"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np

from overtone import pipeline
from overtone.data import EVENTS, PE_FILES
from overtone.models.external_signal import pe

MSUN_S = 4.925490947e-6
OUT = Path(__file__).resolve().parents[1] / "params.json"
KEYS = ("total_mass", "total_mass_source", "chirp_mass", "chirp_mass_source", "mass_ratio", "chi_eff", "chi_p",
        "final_mass", "final_mass_source", "final_spin", "redshift")


def run_of(gps):
    return ("O1" if gps < 1.14e9 else "O2" if gps < 1.2e9 else "O3a" if gps < pe.O3B_START else "O3b"
            if gps < pe.O4A_START else "O4a")


def main(names):
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in names:
        s, meta = pe.load(name, pe.release_for(name))
        med = {k: float(np.median(s[k])) for k in KEYS if k in s.dtype.names}
        a, Mf = med["final_spin"], med["final_mass"] * MSUN_S
        f220 = (1.5251 - 1.1568 * (1 - a) ** 0.1292) / (2 * np.pi * Mf)
        gps = EVENTS[name]
        out[name] = {**med, "gps": gps, "run": run_of(gps), "label": meta["label"], "release": meta["release"],
                     "f220": f220, "snr": pipeline.PUBLISHED[name]["snr"]}
        print(name, out[name]["run"], f"M={med['total_mass_source']:.1f} q={med['mass_ratio']:.2f} "
              f"chi={med['chi_eff']:.2f} af={a:.2f} f220={f220:.0f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(PE_FILES, key=lambda e: EVENTS[e]))
