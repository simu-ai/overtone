"""Sensitivity (prereg.json): an extra ringdown at the merger, or an echo train (5 alternating-sign ringdown copies at
k*Delta, Delta = 300 M or 0.1 s), added in whitened units with per-detector SNR eps * rho_rd(det), into the real
residual at the merger (realisation 0) and at 30 sets of fake merger times. The features are recomputed on +-18 s
chunks (channels are linear: noise and injection outputs are added before squaring), stacked like stack.py, and
scored against stack.py's null.

uv run python docs/research/shortwin/code/inject.py [--workers 4] [--check]
  -> <scratch>/shortwin/inject.npz, ../sensitivity.json"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402

import lib  # noqa: E402
from prep import load_series, PRM  # noqa: E402

SCR = Path(os.environ.get("SHORTWIN", "/private/tmp/claude-501/s/888114121113/scratchpad/shortwin"))
EPS = np.array([0, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2])
TYPES = ("ringdown", "echo300M", "echo0.1s")
NREAL, SEED, HALF = 31, 7, 18.1


def unit_ringdown(n, i0, ev, fs):
    """Unit-norm damped sinusoid (phase 0) starting at sample i0 of a length-n array (the filter's shape)."""
    h = lib.whitened_ringdown(ev.f220, ev.tau, fs, None, None)
    m = len(h) // 2
    x = np.zeros(n)
    a, b = max(i0, 0), min(i0 + m, n)
    if b > a:
        x[a:b] = h[a - i0:b - i0]
    return x


def injection(kind, n, iref, ev, fs):
    if kind == "ringdown":
        return unit_ringdown(n, iref, ev, fs)
    D = 300 * ev.M if kind == "echo300M" else 0.1
    return sum((-1) ** k * unit_ringdown(n, iref + int(round(k * D * fs)), ev, fs) for k in range(1, 6)) / np.sqrt(5)


def chunk(S, tref):
    i0 = S.idx(tref - HALF)
    i1 = S.idx(tref + HALF)
    return lib.Series(S.x[i0:i1].copy(), S.w[i0:i1].copy(), S.t0 + i0 / S.fs, S.fs)


def one(name, check=False):
    t_start = time.time()
    prm = PRM[name]
    ev = lib.Event(name, prm)
    rng = np.random.default_rng(SEED + int(prm["fakes"][0] * 4) % 100000)
    fk = np.array(prm["fakes"])[rng.integers(len(prm["fakes"]), size=NREAL - 1)]
    refs0 = np.concatenate([[0.0], fk])
    z = np.load(SCR / "feat" / f"{name}.npz")
    tf = np.full((NREAL, len(TYPES), len(EPS), 2, lib.NTF), np.nan, np.float32)
    ec = np.full((NREAL, len(TYPES), len(EPS), 2, lib.NECHO), np.nan, np.float32)
    r = None
    for d, ifo in enumerate(("H1", "L1")):
        S, _, _, r = load_series(name, ifo, r)
        norms = {tuple((k.split(":")[0], int(k.split(":")[1]))): v
                 for k, v in zip(z[f"{ifo}_norm_keys"], z[f"{ifo}_norm_vals"])}
        amp = prm["rho_rd"][ifo]
        for ir, r0 in enumerate(refs0[:1] if check else refs0):
            tref = r0 + prm["peak"][ifo]
            C = chunk(S, tref)
            iref = int(C.idx(tref))
            refs = np.array([tref])
            Xn = sfft.rfft(C.x, workers=1)
            Xi = [sfft.rfft(injection(k, C.n, iref, ev, C.fs) * C.w, workers=1) for k in TYPES]
            parts = {(it, ie): [] for it in range(len(TYPES)) for ie in range(len(EPS))}
            for kind, b, fa, fb in ev.channels():
                an = lib.channel_outputs(Xn, C.n, C.fs, ev, None, None, kind, fa, fb)
                for it in range(len(TYPES)):
                    ai = lib.channel_outputs(Xi[it], C.n, C.fs, ev, None, None, kind, fa, fb)
                    for ie, e in enumerate(EPS):
                        if it and e == 0:
                            continue
                        a = an + (e * amp) * ai
                        p = (a.real ** 2 + a.imag ** 2) / norms[(kind, b)]
                        f = (lib.echo_from_power(C, ev, p, refs) if kind == "mf"
                             else lib.tf_from_power(C, ev, p, refs, kind, b))
                        parts[(it, ie)].append((kind, b, f))
            for (it, ie), pp in parts.items():
                if not pp:
                    continue
                a_tf, a_ec = lib.assemble(ev, 1, pp)
                tf[ir, it, ie, d], ec[ir, it, ie, d] = a_tf[0], a_ec[0]
            for it in range(1, len(TYPES)):
                tf[ir, it, 0, d], ec[ir, it, 0, d] = tf[ir, 0, 0, d], ec[ir, 0, 0, d]
        if check:
            on_tf, on_ec = z[f"{ifo}_tf_on"], z[f"{ifo}_echo_on"]
            dt = np.nanmax(np.abs(tf[0, 0, 0, d] - on_tf))
            de = np.nanmax(np.abs(ec[0, 0, 0, d] - on_ec))
            same = (np.isnan(tf[0, 0, 0, d]) == np.isnan(on_tf)).mean(), (np.isnan(ec[0, 0, 0, d]) == np.isnan(on_ec)).mean()
            print(name, ifo, "max |chunk - full|: tf", dt, "echo", de, "nan agreement", same, flush=True)
    with np.errstate(invalid="ignore"):
        ec = np.nanmean(ec, axis=3)
    return name, tf, ec, time.time() - t_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", nargs="*")
    a = ap.parse_args()
    if a.check is not None:
        for n in a.check:
            one(n, check=True)
        return
    names = sorted(PRM)
    S_tf = np.zeros((NREAL, len(TYPES), len(EPS), lib.NTF))
    C_tf = np.zeros_like(S_tf)
    S_ec = np.zeros((NREAL, len(TYPES), len(EPS), lib.NECHO))
    C_ec = np.zeros_like(S_ec)
    with ProcessPoolExecutor(a.workers) as ex:
        for name, tf, ec, dt in ex.map(one, names):
            for d in range(2):
                ok = np.isfinite(tf[:, :, :, d])
                S_tf += np.where(ok, tf[:, :, :, d], 0)
                C_tf += ok
            ok = np.isfinite(ec)
            S_ec += np.where(ok, ec, 0)
            C_ec += ok
            print(f"{name}: {dt:.0f} s", flush=True)
    with np.errstate(invalid="ignore"):
        np.savez(SCR / "inject.npz", tf=(S_tf / C_tf).astype(np.float32), echo=(S_ec / C_ec).astype(np.float32),
                 eps=EPS, types=np.array(TYPES))


if __name__ == "__main__":
    main()
