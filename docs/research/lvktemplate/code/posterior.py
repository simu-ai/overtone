"""Posterior spread of the leftover statistic: subtract ~N random LVK posterior samples instead of the max-L one.

The residual of sample k is r_k = r_maxL + (h_maxL - h_k); h only lives inside the protected window, so the leftover
null (windows clear of it) is that of r_maxL, and by linearity z_k(t) = z_maxL(t) + MF(h_maxL - h_k)(t). The first
term is computed exactly as overtone.pipeline.leftover (+-256 s, residual PSD, 76 templates); the second on the
protected window +- 1 s with the same PSD interpolated to its resolution, rescaled to the 512 s sigma (it is a few SNR units, so the
interpolation error is negligible). Check: N=0 (Delta = 0) reproduces leftover() on the max-L residual.
Usage: posterior.py EVENT [N]"""
import json
import sys
import time
from dataclasses import replace

sys.path.insert(0, "/Users/thijs/Projects/overtone/docs/research/lvktemplate/code")
import numpy as np

import lvk
from compare import OUT, prot_of
from overtone.core import Decomposition
from overtone.models.signal.model import _condition, _masses, _series, chirp_mass, inband_duration
from overtone.pipeline import LEFTOVER_FAMILY
from pycbc.filter import matched_filter, sigma
from pycbc.psd import interpolate
from scipy.ndimage import maximum_filter1d

HALF, WINDOW = 256.0, 0.005


def family(sig):
    ref = next(iter(sig.values()))
    mc = chirp_mass(ref.m1, ref.m2)
    pts = {(ref.m1, ref.m2, float(ref.chi))}
    for fm in LEFTOVER_FAMILY[0]:
        for qq in LEFTOVER_FAMILY[1]:
            for cc in LEFTOVER_FAMILY[2]:
                pts.add(_masses(mc * fm, qq) + (float(cc),))
    return sorted(pts)


def main(ev, N=100):
    t0 = time.time()
    dec = Decomposition.load(f"/Users/thijs/Projects/overtone/data/runs/{ev}-generic-spin_smart_filters.pkl")
    event = dec.event
    comp = next(c for c in dec.components if c.name == "signal")
    sig = dec.states["signal"]
    ifos = list(event.segments)
    s, meta = lvk.load(ev)
    pml = s[np.argmax(s["log_likelihood"])]
    rng = np.random.default_rng(7)
    draws = s[rng.choice(len(s), N, replace=False)]
    clean, hml, data, psds = {}, {}, {}, {}
    for ifo, seg in event.segments.items():
        clean[ifo] = seg.data - dec.known_noise(ifo)
        hml[ifo], _ = lvk.strain_on_segment(pml, meta["f_ref"], seg, event.gps, prot_of(seg))
        rseg = replace(seg, data=clean[ifo] - hml[ifo])
        data[ifo] = _condition(_series(rseg, event.gps - HALF, event.gps + HALF))
        psds[ifo] = comp._psd(rseg, event.gps, data[ifo].delta_f, len(data[ifo]) // 2 + 1)
    dt = float(data[ifos[0]].delta_t)
    hd = int(np.floor(comp.settings["max_delay"] / dt + 1e-9))
    nw = int(round(2 * WINDOW / dt))
    t_on = float(np.mean([event.segments[i].t0 + sig[i].t_peak for i in ifos]))
    pts = family(sig)
    # --- base: leftover() on the max-L residual, keeping null arrays and complex z near t_on -------------------
    zmax = {i: None for i in ifos}
    netmax, longest, t_first = None, 0.0, None
    base = []                                       # per template: {ifo: complex z on the on-source slice}
    short = {}
    for m1, m2, c in pts:
        try:
            snrs = comp._snr(m1, m2, data, psds, c)
        except (RuntimeError, ValueError):
            continue
        longest = max(longest, inband_duration(chirp_mass(m1, m2), comp.settings["f_lower"]))
        a = {i: np.abs(z.numpy()) for i, (z, _) in snrs.items()}
        t0z = float(snrs[ifos[0]][0].start_time)
        if t_first is None:
            t_first = t0z
            k0 = (int(round((t_on - t0z) / dt)) - nw // 2) % nw
            nb = (len(a[ifos[0]]) - k0) // nw
            centres = t_first + (k0 + nw * (np.arange(nb) + 0.5)) * dt
            on = int(np.argmin(np.abs(centres - t_on)))
            j0 = k0 + on * nw                       # on-source block [j0, j0 + nw)
            sl = slice(j0 - 2 * hd, j0 + nw + 2 * hd)
        net = a[ifos[0]] ** 2
        for i in ifos[1:]:
            net = net + maximum_filter1d(a[i] ** 2, 2 * hd + 1, mode="constant", cval=0.0)
        b = net[k0:k0 + nb * nw].reshape(nb, nw).max(axis=1)
        netmax = b if netmax is None else np.maximum(netmax, b)
        for i in ifos:
            wide = maximum_filter1d(a[i], 2 * hd + 1, mode="constant", cval=0.0)
            b = wide[k0:k0 + nb * nw].reshape(nb, nw).max(axis=1)
            zmax[i] = b if zmax[i] is None else np.maximum(zmax[i], b)
        base.append({i: snrs[i][0].numpy()[sl].copy() for i in ifos})
        short[(m1, m2, c)] = {i: float(sigma(snrs[i][1], psd=psds[i], low_frequency_cutoff=comp.settings["f_lower"]))
                              for i in ifos}
    prot = [m for seg in event.segments.values() for m in seg.masks if m.purpose == "protected"]
    p0, p1 = min(m.start for m in prot), max(m.end for m in prot)
    clear = ((centres + WINDOW + 1.0 < p0) | (centres - WINDOW - longest - 1.0 > p1)) & \
            (centres - WINDOW - longest - 1.0 > t_first)
    null = np.flatnonzero(clear)
    null_net = netmax[null]
    null_z = {i: zmax[i][null] for i in ifos}
    t_slice0 = t_first + (j0 - 2 * hd) * dt         # absolute time of base slice index 0
    used = [p for p in pts if p in short]
    print(ev, "base done", round(time.time() - t0), "s; on-source", netmax[on], {i: zmax[i][on] for i in ifos},
          flush=True)

    def stat(zs):
        """On-source statistics from {ifo: [complex slice per template]} (same windowing as leftover)."""
        net_best, z_best = 0.0, {i: 0.0 for i in ifos}
        for k in range(len(used)):
            a = {i: np.abs(zs[i][k]) for i in ifos}
            net = a[ifos[0]] ** 2
            for i in ifos[1:]:
                net = net + maximum_filter1d(a[i] ** 2, 2 * hd + 1, mode="constant", cval=0.0)
            inner = slice(2 * hd, 2 * hd + nw)
            net_best = max(net_best, float(net[inner].max()))
            for i in ifos:
                w = maximum_filter1d(a[i], 2 * hd + 1, mode="constant", cval=0.0)
                z_best[i] = max(z_best[i], float(w[inner].max()))
        return net_best, z_best

    def pval(x, nul):
        return float((1 + np.sum(nul >= x)) / (1 + len(nul)))

    zs0 = {i: [b[i] for b in base] for i in ifos}
    n0, z0 = stat(zs0)
    rows = [{"sample": "maxL", "rho2": n0, "p": pval(n0, null_net),
             **{f"z_{i}": z0[i] for i in ifos}, **{f"p_{i}": pval(z0[i], null_z[i]) for i in ifos}}]
    # --- short-span machinery for the deltas ---------------------------------------------------------------
    gps = event.gps
    tpl_cache, psd_s = {}, {}
    for idx in range(N):
        p = draws[idx]
        zs = {i: [] for i in ifos}
        for ifo, seg in event.segments.items():
            hk, _ = lvk.strain_on_segment(p, meta["f_ref"], seg, gps, prot_of(seg))
            dseg = replace(seg, data=hml[ifo] - hk)
            a, b = prot_of(seg)
            dts = _condition(_series(dseg, min(a - 3, b + 3 - 68), b + 3))   # >= protected window +- 1 s, >= 64 s
            if ifo not in psd_s:
                psd_s[ifo] = interpolate(psds[ifo], dts.delta_f, length=len(dts) // 2 + 1)
            for k, (m1, m2, c) in enumerate(used):
                key = (m1, m2, c, len(dts))
                if key not in tpl_cache:
                    tpl = comp._template(m1, m2, dts, c)
                    tpl_cache[key] = tpl
                tpl = tpl_cache[key]
                zd = matched_filter(tpl, dts, psd=psd_s[ifo], low_frequency_cutoff=comp.settings["f_lower"])
                s_short = float(sigma(tpl, psd=psd_s[ifo], low_frequency_cutoff=comp.settings["f_lower"]))
                zd = zd.numpy() * s_short / short[(m1, m2, c)][ifo]
                # align: z index j of the short series <-> absolute time dts.start + j dt
                off = int(round((t_slice0 - float(dts.start_time)) / dt))
                L = len(base[k][ifo])
                zs[ifo].append(base[k][ifo] + zd[off:off + L])
        n1, z1 = stat(zs)
        rows.append({"sample": int(idx), "rho2": n1, "p": pval(n1, null_net),
                     **{f"z_{i}": z1[i] for i in ifos}, **{f"p_{i}": pval(z1[i], null_z[i]) for i in ifos},
                     "logL": float(p["log_likelihood"]), "mass_1": float(p["mass_1"]),
                     "mass_2": float(p["mass_2"]), "chi_eff": float(p["chi_eff"])})
        if idx % 10 == 0:
            print(ev, idx, round(time.time() - t0), rows[-1], flush=True)
    json.dump({"event": ev, "null_n": int(len(null)), "rows": rows,
               "null_rho2_q": [float(np.quantile(null_net, q)) for q in (0.5, 0.9, 0.99)]},
              open(f"{OUT}/{ev}_posterior.json", "w"), indent=1)
    print(ev, "done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
