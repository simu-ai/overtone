"""Stack the injections (inject.py) and score them against the null (stack.py's results.npz): per type, amplitude
and post test the detection fraction (p < 0.01) over the 20 fake-time sets, and on-source -> ../sensitivity.json.

uv run python docs/research/wavelet/code/sens.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import inject  # noqa: E402
import lib  # noqa: E402
import stack  # noqa: E402

NPW = inject.NPW


def post_offsets():
    """Map the inject row (post windows only) into the stack row: list of (inject slice, stack index array)."""
    full = np.arange(stack.D).reshape(1, -1)
    sp = stack.split(full)
    parts = []
    i = 0
    for k in ("vsum", "vcnt", "bsum", "csum", "ccnt"):
        idx = sp[k][0][:NPW].ravel()
        parts.append((slice(i, i + len(idx)), idx))
        i += len(idx)
    assert i == inject.DP
    return parts


def main():
    names, real = inject.realisations()
    R = np.load(HERE.parent / "results.npz")
    parts = post_offsets()
    rows = [stack.event_rows(n) for n in names]
    inj = [np.load(stack.SCR / "inj" / f"{n}.npy", mmap_mode="r") for n in names]
    nset = real.shape[0]
    res = {}
    for ti, typ in enumerate(inject.TYPES):
        res[typ] = {}
        for ai, amp in enumerate(inject.AMPS[typ]):
            acc = np.zeros((nset, stack.D))
            for e in range(len(names)):
                b = np.array(rows[e][real[:, e]], np.float64)
                v = np.array(inj[e][:, ti, ai], np.float64)
                for sl, idx in parts:
                    b[:, idx] = v[:, sl]
                acc += b
            st = lib.stack_stats(**stack.split(acc))
            out = {}
            for f in lib.FAMILIES:
                with np.errstate(invalid="ignore", divide="ignore"):
                    z = (st[f][:, lib.POSTW] - R[f"{f}_mu"][lib.POSTW]) / R[f"{f}_sd"][lib.POSTW]
                z = np.where(np.isfinite(R[f"{f}_z"][lib.POSTW])[None], z, np.nan)
                mz = np.nanmax(z.reshape(nset, -1), 1)
                nm = R[f"{f}_post_nullmax"]
                p = (np.sum(nm[None, :] >= mz[:, None], 1) + 1) / (len(nm) + 1)
                out[f] = {"frac_fake": float(np.mean(p[1:] < 0.01)), "on_source_p": float(p[0]),
                          "median_max_z_fake": float(np.median(mz[1:]))}
            res[typ][str(amp)] = out
            print(typ, amp, {f: round(o["frac_fake"], 2) for f, o in out.items()}, flush=True)
    summ = {}
    for typ in inject.TYPES:
        summ[typ] = {}
        for f in lib.FAMILIES:
            fr = [(float(a), res[typ][str(a)][f]["frac_fake"], res[typ][str(a)][f]["on_source_p"])
                  for a in inject.AMPS[typ]]
            a50 = next((a for a, x, _ in fr if x >= 0.5), None)
            a90 = next((a for a, x, _ in fr if x >= 0.9), None)
            aon = next((a for a, _, p in fr if p < 0.01), None)
            summ[typ][f] = {"a50": a50, "a90": a90, "on_source": aon}
    (HERE.parent / "sensitivity.json").write_text(json.dumps({"summary": summ, "detail": res}, indent=1))
    for typ, d in summ.items():
        print(typ, d)


if __name__ == "__main__":
    main()
