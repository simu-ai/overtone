"""Run the smart-filters pipeline on one event and save the run and a JSON summary.

    uv run python scripts/run_event.py GW151226 [--workers 8] [--summary-only]

Writes data/runs/<EVENT>_smart_filters.pkl (with --compact: <EVENT>_states.pkl and <EVENT>_residual_full.npz), <EVENT>_summary.json and <EVENT>_residual_whitened.npz (the
full-band whitened residual +-32 s around the merger, the stacking input); with the LVK signal also
<EVENT>_leftover_posterior.npz (the posterior-marginalised leftover per draw and its off-source null). A new event needs one entry in
overtone.data.EVENTS / _H1_FILES (GPS and the GWOSC 4 kHz file url) and, for the mass comparison, in
overtone.pipeline.PUBLISHED.
"""
import argparse
import json
import time
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np

from overtone.core import Decomposition
from overtone.data import DATA_DIR
from overtone.pipeline import fullband_stats, run, save_residual, save_whitened, summarise, whitened_residual


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("event")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. a variant run)")
    ap.add_argument("--drop", nargs="*", default=[], help="components to leave out (variant runs)")
    ap.add_argument("--config", default="generic", choices=("generic", "gw150914"))
    ap.add_argument("--signal", default="auto", choices=("auto", "lvk", "ours"),
                    help="signal component: auto = the LVK PE sample when the event has a PE file (generic), else ours")
    ap.add_argument("--posterior", type=int, default=100, help="posterior draws for the marginalised leftover (0: off)")
    ap.add_argument("--summary-only", action="store_true", help="re-summarise a saved run, no refit")
    ap.add_argument("--compact", action="store_true",
                    help="no full run pickle: save the states only (<run>_states.pkl, the strain is re-downloaded on "
                         "load) and the full-span residual file <run>_residual_full.npz (pipeline.save_residual)")
    a = ap.parse_args()
    out = DATA_DIR / "runs"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.event}{a.tag}"
    pkl, js = out / f"{stem}_smart_filters.pkl", out / f"{stem}_summary.json"
    if a.compact:
        pkl = out / f"{stem}_states.pkl"
    if a.summary_only:
        dec = Decomposition.load(pkl)
        info = json.loads(js.read_text()) if js.exists() else {}
        info = {k: info[k] for k in ("gps", "t0", "duration", "cropped", "load_seconds", "fit_seconds", "passes",
                                     "converged", "component_seconds", "warnings", "dropped", "config", "protect",
                                     "signal_model") if k in info}
    else:
        dec, info = run(a.event, workers=a.workers, drop=tuple(a.drop), config=a.config, signal=a.signal)
        print(f"{a.event}: fit {info['fit_seconds']:.0f} s, {info['passes']} passes, converged {info['converged']}")
        dec.save(pkl, include_data=not a.compact)
    t = time.perf_counter()
    summary = summarise(dec, info, posterior=a.posterior)
    arrays = summary.pop("_posterior_arrays", None)
    if arrays is not None:                          # per-draw rows and the off-source null (cross-event combination)
        rows = arrays["rows"]
        np.savez_compressed(out / f"{stem}_leftover_posterior.npz", null_rho2=arrays["null_rho2"],
                            **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    wr = whitened_residual(dec)
    summary["fullband"] = fullband_stats(dec, wr)
    save_whitened(dec, out / f"{stem}_residual_whitened.npz", wr)
    if a.compact:
        save_residual(dec, out / f"{stem}_residual_full.npz")
    summary["summary_seconds"] = time.perf_counter() - t
    js.write_text(json.dumps(_jsonable(summary), indent=1))
    print(f"wrote {pkl.name}, {js.name}; network SNR {summary['network_snr']:.1f}, "
          f"masses {summary['m1_det']:.1f} + {summary['m2_det']:.1f} (detector frame)")


if __name__ == "__main__":
    main()
