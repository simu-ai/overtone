"""Off-source normalisation check of the wavelet-packet coefficients (prep.describe) over all detector-events, and
the on-source reference rms against the whole-span rms -> ../describe.json, ../describe.npz.

uv run python docs/research/wavelet/code/describe.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402
import stack  # noqa: E402

GAUSS = np.array([2.6998e-3, 6.334e-5, 5.733e-7])


def main():
    names = sorted(stack.PRM)
    keys = ["rms", "rsig", "kurt", "tails"]
    D = {k: [] for k in keys}
    ratio = []
    for n in names:
        z = np.load(stack.SCR / "feat" / f"{n}.npz")
        for ifo in ("H1", "L1"):
            for k in keys:
                D[k].append(z[f"{ifo}_desc_{k}"])
            ratio.append(z[f"{ifo}_sig_on"] / z[f"{ifo}_desc_rms"])
    D = {k: np.array(v) for k, v in D.items()}
    ratio = np.array(ratio)
    out = {"detector_events": len(D["rms"])}
    for j in lib.LEVELS:
        sl = lib.LEVEL_SL[j]
        fc = lib.NODE_FC[sl]
        mid = (fc > 20) & (fc < 1000)
        out[f"L{j}"] = {
            "rms_median_all": float(np.median(D["rms"][:, sl])),
            "rms_p05_p95": [float(v) for v in np.percentile(D["rms"][:, sl], [5, 95])],
            "rsig_over_rms_median": float(np.median(D["rsig"][:, sl] / D["rms"][:, sl])),
            "kurt_median": float(np.median(D["kurt"][:, sl])),
            "kurt_median_20_1000Hz": float(np.median(D["kurt"][:, sl][:, mid])),
            "kurt_frac_nodes_gt_0p5": float(np.mean(D["kurt"][:, sl] > 0.5)),
            "tail_ratio_to_gauss_median_3_4_5": [float(v) for v in np.median(D["tails"][:, sl], (0, 1)) / GAUSS],
            "tail_ratio_to_gauss_mean_3_4_5": [float(v) for v in np.mean(D["tails"][:, sl], (0, 1)) / GAUSS],
            "on_ref_rms_over_span_rms_median": float(np.nanmedian(ratio[:, sl])),
            "on_ref_rms_over_span_rms_p05_p95": [float(v) for v in np.nanpercentile(ratio[:, sl], [5, 95])],
        }
    # nodes with the most non-Gaussian off-source coefficients (median over detector-events)
    km = np.median(D["kurt"], 0)
    top = np.argsort(km)[::-1][:12]
    out["most_kurtotic_nodes"] = [{"node": f"L{lib.NODE_L[i]} {lib.NODE_FC[i]:.0f} Hz", "kurt_median": float(km[i]),
                                   "rms_median": float(np.median(D["rms"][:, i]))} for i in top]
    (HERE.parent / "describe.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE.parent / "describe.npz", rms_med=np.median(D["rms"], 0),
                        rms_p=np.percentile(D["rms"], [5, 95], 0), rsig_med=np.median(D["rsig"], 0),
                        kurt_med=km, kurt_p=np.percentile(D["kurt"], [5, 95], 0),
                        tails_mean=np.mean(D["tails"], 0), ratio_med=np.nanmedian(ratio, 0))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
