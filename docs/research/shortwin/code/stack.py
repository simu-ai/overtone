"""Stacks of the prep.py features: on-source, 10000 null stacks of fake merger times, z per cell, per-test max z
and p, the calibrated global min-p (prereg.json).

uv run python docs/research/shortwin/code/stack.py [--exclude EVENT ...] [--tag name]
  -> ../results<_tag>.json, ../results<_tag>.npz (on-source maps, z, null mean/sd), <scratch>/shortwin/null<_tag>.npz
     (the null max-z per test, for inject.py)"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import lib  # noqa: E402

SCR = Path(os.environ.get("SHORTWIN", "/private/tmp/claude-501/s/888114121113/scratchpad/shortwin"))
PRM = json.loads((HERE.parent / "params.json").read_text())
NN, SEED = 10000, 20261227
TESTS = {"T1M": ("tf", "post_sc"), "T1S": ("tf", "post_ab"), "T2M": ("echo", "echo_M"), "T2S": ("echo", "echo_S"),
         "T2cM": ("echo", "comb_M"), "T2cS": ("echo", "comb_S"), "T3M": ("tf", "pre_sc"), "T3S": ("tf", "pre_ab")}
DESCRIPTIVE = {"D_echo_pre_M": ("echo", "echo_pre_M")}
POST = ("T1M", "T1S", "T2M", "T2S", "T2cM", "T2cS")


def eligibility(names):
    """Number of eligible events per tf / echo column (band and cap rules, not gates)."""
    ntf, nec = np.zeros(lib.NTF), np.zeros(lib.NECHO)
    nsc, nab = len(lib.TS_SC) - 1, len(lib.TS_AB) - 1
    for n in names:
        ev = lib.Event(n, PRM[n])
        e = np.zeros(lib.NTF, bool)
        for k in ("post_sc", "pre_sc"):
            s = lib.TF_SL[k].start
            m = ev.band_ok_sc[:, None] & ev.bin_ok_sc[None, :]
            e[s:s + nsc * (len(lib.FS_SC) - 1)] = m.ravel()
        for k in ("post_ab", "pre_ab"):
            e[lib.TF_SL[k]] = True
        ntf += e
        c = np.zeros(lib.NECHO, bool)
        c[lib.ECHO_SL["echo_M"]] = ev.d_ok_M
        c[lib.ECHO_SL["echo_pre_M"]] = ev.d_ok_M
        c[lib.ECHO_SL["echo_S"]] = True
        c[lib.ECHO_SL["comb_M"]] = ev.c_ok_M
        c[lib.ECHO_SL["comb_S"]] = ev.c_ok_S
        nec += c
    _ = nab
    return ntf, nec


def load(name):
    z = np.load(SCR / "feat" / f"{name}.npz")
    tf_on = np.stack([z["H1_tf_on"], z["L1_tf_on"]])
    tf_fk = np.stack([z["H1_tf_fake"], z["L1_tf_fake"]])               # (2, 600, NTF) float16
    with np.errstate(invalid="ignore"):
        ec_on = np.nanmean(np.stack([z["H1_echo_on"], z["L1_echo_on"]]), axis=0)
        ec_fk = np.nanmean(np.stack([z["H1_echo_fake"].astype(np.float32), z["L1_echo_fake"].astype(np.float32)]),
                           axis=0)
    return tf_on, tf_fk, ec_on, ec_fk


def stack_on(rows):
    """nanmean over rows."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(rows, axis=0)


def test_stats(on_tf, on_ec, mu, sd, cols):
    """{test: (max z, argmax column, min z)} of stacked on-source vectors."""
    out = {}
    for t, (fam, key) in {**TESTS, **DESCRIPTIVE}.items():
        v = on_tf if fam == "tf" else on_ec
        s = (lib.TF_SL if fam == "tf" else lib.ECHO_SL)[key]
        c = cols[fam][s]
        z = (v[s] - mu[fam][s]) / sd[fam][s]
        z[~c] = np.nan
        out[t] = (float(np.nanmax(z)), int(np.nanargmax(z)), float(np.nanmin(z)), int(np.nanargmin(z)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = f"_{a.tag}" if a.tag else ""
    names = [n for n in sorted(PRM) if n not in a.exclude]
    ntf, nec = eligibility(names)
    cols = {"tf": ntf >= lib.MIN_EVENTS, "echo": nec >= lib.MIN_EVENTS}
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    S = {"tf": np.zeros((NN, lib.NTF)), "echo": np.zeros((NN, lib.NECHO), np.float32)}
    C = {"tf": np.zeros((NN, lib.NTF), np.int16), "echo": np.zeros((NN, lib.NECHO), np.int16)}
    on_rows = {"tf": [], "echo": []}
    for i, n in enumerate(names):
        tf_on, tf_fk, ec_on, ec_fk = load(n)
        on_rows["tf"] += [tf_on[0], tf_on[1]]
        on_rows["echo"].append(ec_on)
        idx = rng.integers(tf_fk.shape[1], size=NN)
        for d in range(2):
            v = tf_fk[d][idx].astype(np.float64)
            ok = np.isfinite(v)
            S["tf"] += np.where(ok, v, 0)
            C["tf"] += ok
        for j in range(0, NN, 2500):
            v = ec_fk[idx[j:j + 2500]]
            ok = np.isfinite(v)
            S["echo"][j:j + 2500] += np.where(ok, v, 0)
            C["echo"][j:j + 2500] += ok
        if i % 20 == 0:
            print(i, n, f"{time.time() - t0:.0f} s", flush=True)
    null, mu, sd = {}, {}, {}
    for fam in ("tf", "echo"):
        with np.errstate(invalid="ignore", divide="ignore"):
            null[fam] = (S[fam] / C[fam]).astype(np.float32)
        del S[fam]
        mu[fam] = np.nanmean(null[fam], axis=0)
        sd[fam] = np.nanstd(null[fam], axis=0)
    on = {fam: stack_on(np.array(on_rows[fam])) for fam in ("tf", "echo")}
    # null max z per test
    nmax = {}
    for t, (fam, key) in {**TESTS, **DESCRIPTIVE}.items():
        s = (lib.TF_SL if fam == "tf" else lib.ECHO_SL)[key]
        c = cols[fam][s]
        z = (null[fam][:, s][:, c] - mu[fam][s][c]) / sd[fam][s][c]
        nmax[t] = np.nanmax(z, axis=1)
    st = test_stats(on["tf"], on["echo"], mu, sd, cols)
    res = {"events": len(names), "excluded": a.exclude, "n_null": NN, "tests": {}}
    pn = {}
    for t in {**TESTS, **DESCRIPTIVE}:
        zmax, arg, zmin, argmin = st[t]
        p = (1 + np.sum(nmax[t] >= zmax)) / (1 + NN)
        r = np.argsort(np.argsort(-nmax[t]))
        pn[t] = (r + 1) / NN                                  # each null stack's own p
        res["tests"][t] = {"max_z": zmax, "p": float(p), "argmax": arg, "min_z": zmin, "argmin": argmin,
                           "null_max_z_q99": float(np.quantile(nmax[t], 0.99)),
                           "null_max_z_median": float(np.median(nmax[t]))}
    for lab, group in (("global_8", tuple(TESTS)), ("global_post6", POST)):
        mp_on = min(res["tests"][t]["p"] for t in group)
        mp_null = np.min([pn[t] for t in group], axis=0)
        res[lab] = {"min_p": mp_on, "p": float((1 + np.sum(mp_null <= mp_on)) / (1 + NN)),
                    "best": min(group, key=lambda t: res["tests"][t]["p"])}
    (HERE.parent / f"results{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez(HERE.parent / f"results{tag}.npz", on_tf=on["tf"], on_echo=on["echo"], mu_tf=mu["tf"], sd_tf=sd["tf"],
             mu_echo=mu["echo"], sd_echo=sd["echo"], cols_tf=cols["tf"], cols_echo=cols["echo"], n_tf=ntf,
             n_echo=nec)
    np.savez(SCR / f"null{tag}.npz", **{f"nmax_{t}": v for t, v in nmax.items()},
             **{f"pn_{t}": v for t, v in pn.items()})
    print(json.dumps({t: (round(v["max_z"], 2), round(v["p"], 4)) for t, v in res["tests"].items()}))
    print(res["global_8"], res["global_post6"], f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
