"""Score inject.py's stacks against stack.py's null: per realisation, injection type and eps the max z and p of every
test; eps50 / eps90 over the fake-time realisations (p < 0.01), and the on-source detection threshold.

uv run python docs/research/shortwin/code/sensitivity.py  -> ../sensitivity.json"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402
from stack import TESTS, PRM  # noqa: E402

SCR = Path(os.environ.get("SHORTWIN", "/private/tmp/claude-501/s/888114121113/scratchpad/shortwin"))


def main():
    R = np.load(HERE.parent / "results.npz")
    N = np.load(SCR / "null.npz")
    J = np.load(SCR / "inject.npz")
    eps, types = J["eps"], [str(t) for t in J["types"]]
    nreal = J["tf"].shape[0]
    P = np.zeros((nreal, len(types), len(eps), len(TESTS)))
    for j, (t, (fam, key)) in enumerate(TESTS.items()):
        sl = (lib.TF_SL if fam == "tf" else lib.ECHO_SL)[key]
        c = R[f"cols_{fam}"][sl]
        mu, sd = R[f"mu_{fam}"][sl][c], R[f"sd_{fam}"][sl][c]
        v = J[fam][..., sl][..., c]
        zmax = np.nanmax((v - mu) / sd, axis=-1)
        nm = np.sort(N[f"nmax_{t}"])
        P[..., j] = (1 + len(nm) - np.searchsorted(nm, zmax, side="left")) / (1 + len(nm))
    r_net = np.array([PRM[n]["rho_rd_net"] / PRM[n]["network_snr"] for n in PRM])
    rd_det = np.array([PRM[n]["rho_rd"][i] for n in PRM for i in ("H1", "L1")])
    out = {"eps": eps.tolist(), "types": types, "tests": list(TESTS), "n_fake_realisations": nreal - 1,
           "rho_rd_over_network_snr_median": float(np.median(r_net)),
           "rho_rd_det_median": float(np.median(rd_det)), "by_type": {}}
    det = P < 0.01
    for it, ty in enumerate(types):
        o = {}
        for j, t in enumerate(TESTS):
            frac = det[1:, it, :, j].mean(axis=0)

            def first(q):
                k = np.flatnonzero(frac >= q)
                return float(eps[k[0]]) if len(k) else None
            on = np.flatnonzero(det[0, it, :, j])
            o[t] = {"frac_detected": frac.tolist(), "eps50": first(0.5), "eps90": first(0.9),
                    "on_source_eps": float(eps[on[0]]) if len(on) else None,
                    "p_on_source": P[0, it, :, j].tolist(), "p_eps0_fake_median": float(np.median(P[1:, it, 0, j]))}
        out["by_type"][ty] = o
    (HERE.parent / "sensitivity.json").write_text(json.dumps(out, indent=1))
    for ty in types:
        print(ty, {t: (v["eps50"], v["eps90"], v["on_source_eps"]) for t, v in out["by_type"][ty].items()})
    np.save(SCR / "sens_P.npy", P)


if __name__ == "__main__":
    main()
