"""Raw path vs pipeline residual on the 39 earlier events: per detector-event post/pre log ratio L (each band, T = 1 ...
60 s) raw vs pipeline (correlation), the fake-merger spread per detector-event and of the stack (null widths), and
the sensitivity cost per band (stacked null sd raw / pipeline, and x50 at local p < 0.01 of the all-events stack).

uv run python docs/research/subsets/code/validate.py   ->  docs/research/subsets/validate.json, validate.png"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import subsets as S  # noqa: E402

OUT = HERE.parent


def main():
    events = [l.strip() for l in open("/private/tmp/claude-501/s/888114121113/scratchpad/batch2/queue39.txt") if l.strip()]
    res = {}
    for which in ("raw", "pipeline"):
        dets = S.load(which, set(events))
        on, fake = S.build(dets)
        G = S.draws(dets, fake, sorted({d[0] for d in dets}, key=lambda e: S.PARAMS[e]["gps"]))
        use = S.usable(on)
        sel = np.ones(len(dets), bool)
        o, nl = S.stack(on, G, use, sel)["L"]
        sd_det = np.array([[np.nanstd(fake["L"][s][j], 0) for j in range(len(dets))] for s in range(len(S.SCALES))])
        res[which] = dict(keys=[f"{e}|{i}" for e, i, _ in dets], on=on["L"], use=use, sd_det=sd_det,
                          sd_stack=np.nanstd(nl, 0), on_stack=o, mu_stack=np.nanmean(nl, 0))
    a, b = res["raw"], res["pipeline"]
    assert a["keys"] == b["keys"], "detector-events differ"
    ok = a["use"] & b["use"]
    out = {"n_dets": len(a["keys"]), "scales": S.SCALES.tolist(),
           "bands": ["full"] + [f"{x:.0f}-{y:.0f}" for x, y in zip(np.geomspace(20, 2000, 9)[:-1],
                                                                  np.geomspace(20, 2000, 9)[1:])]}
    r = np.full((len(S.SCALES), S.NB), np.nan)
    for s in range(len(S.SCALES)):
        for k in range(S.NB):
            x, y = a["on"][s, ok[s], k], b["on"][s, ok[s], k]
            r[s, k] = np.corrcoef(x, y)[0, 1]
    out["corr_on_L"] = r.tolist()
    out["sd_det_ratio_median"] = np.nanmedian(a["sd_det"] / b["sd_det"], 1).tolist()     # (scale, band)
    out["sd_stack_ratio"] = (a["sd_stack"] / b["sd_stack"]).tolist()
    out["sd_stack_raw"], out["sd_stack_pipeline"] = a["sd_stack"].tolist(), b["sd_stack"].tolist()
    out["z_stack_raw"] = ((a["on_stack"] - a["mu_stack"]) / a["sd_stack"]).tolist()
    out["z_stack_pipeline"] = ((b["on_stack"] - b["mu_stack"]) / b["sd_stack"]).tolist()
    json.dump(out, open(OUT / "validate.json", "w"), indent=1)
    np.savez_compressed("/private/tmp/claude-501/s/888114121113/scratchpad/batch2/validate.npz",
                        on_raw=a["on"], on_pipe=b["on"], ok=ok, sd_raw=a["sd_det"], sd_pipe=b["sd_det"])
    for s, T in enumerate(S.SCALES):
        print(f"T={T:g}: corr " + " ".join(f"{v:.2f}" for v in r[s]) + " | stack sd ratio "
              + " ".join(f"{v:.2f}" for v in a["sd_stack"][s] / b["sd_stack"][s]))


if __name__ == "__main__":
    main()
