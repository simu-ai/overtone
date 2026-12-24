"""Cross-event table of the <EVENT>-lvk runs and the posterior-marginalised leftover combination.
Usage: table.py -> prints markdown rows and writes docs/research/lvk-signal/combined.json"""
import json

import numpy as np

from overtone.data import DATA_DIR
from overtone.pipeline import combine_leftover

EVENTS = ["GW150914", "GW151226", "GW170104", "GW170814", "GW190521"]
R = DATA_DIR / "runs"
S = {e: json.loads((R / f"{e}-lvk_summary.json").read_text()) for e in EVENTS if (R / f"{e}-lvk_summary.json").exists()}
O = {e: json.loads((R / f"{e}-generic-spin_summary.json").read_text()) for e in S}
print("| event | LVK SNR H1 / L1 / net (A) | ours H1 / L1 / net | match H1 / L1 | removed ours → LVK (gap) | "
      "leftover ρ² (p) ours → LVK | posterior: ρ² median [10–90 %] | net p median (share < 0.05) | "
      "H1 p median (share) | L1 p median (share) | passes |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
ev = {}
for e, s in S.items():
    c, o, pl = s["template_comparison"], O[e], s.get("leftover_posterior")
    row = (f"| {e} | {s['snr_H1']:.2f} / {s['snr_L1']:.2f} / {s['network_snr']:.2f} ({s['signal_amplitude']:.3f}) | "
           f"{c['ours_snr_H1']:.2f} / {c['ours_snr_L1']:.2f} / {c['ours_network_snr']:.2f} | "
           f"{c['match_H1']:.3f} / {c['match_L1']:.3f} | {c['removed_ours']:.1f} → {c['removed_lvk']:.1f} "
           f"({c['removed_gap']:+.1f}) | {o['leftover_rho2']:.1f} ({o['leftover_p']:.2f}) → {s['leftover_rho2']:.1f} "
           f"({s['leftover_p']:.2f}) | ")
    if pl:
        q = pl["rho2_q10_q50_q90"]
        row += (f"{q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}] (null {pl['null_median']:.1f} / {pl['null_q99']:.1f}) | "
                f"{pl['p_median_net']:.2f} ({pl['p_frac_below_0.05_net']:.2f}) | "
                f"{pl['p_median_H1']:.2f} ({pl['p_frac_below_0.05_H1']:.2f}) | "
                f"{pl['p_median_L1']:.2f} ({pl['p_frac_below_0.05_L1']:.2f}) | ")
        z = np.load(R / f"{e}-lvk_leftover_posterior.npz")
        ev[e] = {"rho2_mean": pl["rho2_mean"], "null_rho2": z["null_rho2"]}
    else:
        row += "– | – | – | – | "
    row += f"{s['passes']}{'' if s['converged'] else ' (not conv.)'} |"
    print(row)
if ev:
    comb = combine_leftover(ev)
    print(json.dumps(comb, indent=1))
    json.dump(comb, open("/Users/thijs/Projects/overtone/docs/research/lvk-signal/combined.json", "w"), indent=1)
