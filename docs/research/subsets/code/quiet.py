"""Post-hoc diagnostic (not pre-registered): is the on-source pre/post pair quieter than fake pairs?
Per detector-event, scale and band: the percentile of |L_on| among |L_fake| and of |K_on| among |K_fake| (0.5
expected; low = on-source closer to 0 than a random time), and the percentile of the on-source pre and post window
power and excess kurtosis among the fake pre / post windows (level, not ratio).

uv run python docs/research/subsets/code/quiet.py raw|pipeline  ->  docs/research/subsets/quiet_<which>.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import subsets as S  # noqa: E402


def main(which):
    dets = S.load(which)
    out = {"which": which, "n_dets": len(dets), "scales": S.SCALES.tolist(), "rows": {}}
    acc = {k: np.full((len(S.SCALES), len(dets), S.NB), np.nan) for k in
           ("absL", "absK", "Ppre", "Ppost", "Kpre", "Kpost")}
    for j, (e, ifo, D) in enumerate(dets):
        grid = np.arange(np.ceil(D.lo / S.STEP) * S.STEP, D.hi, S.STEP)
        for s, T in enumerate(S.SCALES):
            if not D.valid(np.array([0.0]), T, real=True)[0]:
                continue
            tau = grid[D.valid(grid, T)]
            allt = np.r_[0.0, tau]
            a0, a1, b0, b1 = D.edges(allt, T)
            Pa, Ka = D.window(a0, a1)
            Pb, Kb = D.window(b0, b1)
            L, K = np.log(Pb / Pa).T, (Kb - Ka).T
            if not np.all(np.isfinite(L[0])):
                continue
            with np.errstate(invalid="ignore"):
                for key, v in (("absL", np.abs(L)), ("absK", np.abs(K)), ("Ppre", Pa.T), ("Ppost", Pb.T),
                               ("Kpre", Ka.T), ("Kpost", Kb.T)):
                    f = v[1:]
                    acc[key][s, j] = np.nanmean(f < v[0], 0)
    for key, a in acc.items():
        m = np.nanmean(a, 1)                     # (scale, band)
        n = np.sum(np.isfinite(a[:, :, 0]), 1)
        out["rows"][key] = {"mean_percentile": m.round(3).tolist(), "n": n.tolist(),
                            "se_uniform": (1 / np.sqrt(12 * n)).round(3).tolist()}
        print(key, "mean percentile per scale (full band):", m[:, 0].round(3), " bands mean:",
              np.nanmean(m[:, 1:], 1).round(3), " se", (1 / np.sqrt(12 * n)).round(3)[0])
    json.dump(out, open(HERE.parent / f"quiet_{which}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
