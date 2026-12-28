"""Preparing residuals for cross-event combination: a transient (glitch) mask and an injection-calibrated null for
the leftover check. Research: docs/research/2026-12-25-combine-prep.md.

Nothing here fits noise. The mask is computed on a finished run's residual and only ever multiplies residuals
handed to later statistics (it never feeds back into a noise fit); the injection null adds and subtracts signal
templates on the saved residual and re-runs the signal stage's amplitude fit.

Transient mask (:func:`transient_mask`, :func:`gate_window`). On the full-band whitened residual (0 Hz to Nyquist,
no band-pass), per detector:

- scale: sigma = 1.4826 MAD of the off-source samples (``off``; default |t| > 30 s and ``edge`` s from the ends);
- flags: samples with |x| / sigma > ``z_thr``, and running means of (x / sigma)^2 over each of ``windows`` s above
  m_L x q_L, where m_L is the off-source median of that running mean and q_L = max(chi^2_L isf(``alpha``) / chi^2_L
  median, ``floor``): the event's own off-source level times the Gaussian tail at false-alarm ``alpha`` per window;
- gates: every flagged stretch widened by ``pad`` s on each side, stretches closer than ``merge`` s joined, zeroed,
  with an inverse-Tukey (cos^2) taper of ``taper`` s on each side (:func:`gate_window`);
- merger zone (``zone``, s from the merger, default -1 ... +0.5): flags there are reported but never zeroed; a gate
  that would reach into the zone (taper included) is clipped so the window is exactly 1 inside the zone;
- the first and last ``edge`` s (FFT whitening wraps there) are not flagged.

Fake merger times (:func:`zone_gates`, :func:`zone_window`). A null built from fake merger times must see the same
mask as the merger: the zone [t_ref - 1, t_ref + 0.5] around the fake time t_ref ungated exactly as the real zone is
(a glitch there enters the window), and the real merger's zone gated like any other time. Both are rebuilt from a
stored mask record (its ``flags`` hold every flagged stretch, in-zone ones included, so no re-flagging is needed);
for t_ref = 0 the gates equal the stored ones bit for bit.

Injection null (:func:`injection_null`). The leftover check (:func:`overtone.pipeline.leftover`) compares the
on-source statistic with off-source windows of the residual, which never had a template fitted to them; at the LVK
max-likelihood template the on-source residual had (the sample was chosen on this very noise), so the naive p is
conservative. Here the event's own template is injected at off-source times, the signal stage is emulated on each
injection and the leftover statistic is computed at the injection time; the calibrated p compares the on-source
statistic with that distribution. The pipeline's own signal stage is only the common amplitude refit (variant
"amp"); the noise-fitting happened in the LVK max-L choice, emulated linearly (the template moves by the noise's
projection on the posterior cloud's well-measured directions, "lin*") or by selection among posterior draws ("own",
:func:`select_refit`; under-fits). Details in :func:`injection_null`. The statistic at each injection uses the
linearity of the matched filter, as :func:`overtone.pipeline.posterior_leftover` does: z = z_resid (kept from the
scan) - MF(fit change).
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np

MASK_DEFAULTS = dict(z_thr=6.0, windows=(0.0625, 1.0), alpha=1e-7, floor=(1.0, 1.5), pad=0.25, taper=0.25,
                     merge=0.5, zone=(-1.0, 0.5), edge=8.0)


# ---------------------------------------------------------------- transient mask

def _runs(flag):
    """[start, end) index pairs of the True runs of a boolean array."""
    d = np.diff(np.r_[0, flag.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def gate_window(t, gates, taper):
    """Window on times ``t`` (s): 0 inside every gate (start, end), cos^2 ramps of ``taper`` s outside each edge, 1
    elsewhere."""
    w = np.ones(len(t))
    for a, b in gates:
        i0, i1 = np.searchsorted(t, (a - taper, b + taper))
        if i1 <= i0:
            continue
        tt = t[i0:i1]
        d = np.maximum(a - tt, tt - b)              # distance outside the zeroed core (<= 0 inside)
        g = np.where(d <= 0, 0.0, np.sin(0.5 * np.pi * np.clip(d / taper, 0, 1)) ** 2)
        w[i0:i1] = np.minimum(w[i0:i1], g)
    return w


def _clip_to_zone(gates, zone, taper):
    out = []
    z0, z1 = zone
    for a, b in gates:
        if b + taper <= z0 or a - taper >= z1:
            out.append((a, b))
            continue
        if a < z0 - taper:
            out.append((a, min(b, z0 - taper)))
        if b > z1 + taper:
            out.append((max(a, z1 + taper), b))
    return out


def _cores(stretches, pad, merge):
    """Gate cores (before the zone clip): flagged stretches (start, end) widened by ``pad``, those closer than
    ``merge`` joined."""
    cores = []
    for ta, tb in stretches:                        # widen, then join stretches closer than merge
        lo, hi = ta - pad, tb + pad
        if cores and lo - cores[-1][1] < merge:
            cores[-1][1] = max(cores[-1][1], hi)
        else:
            cores.append([lo, hi])
    return [tuple(c) for c in cores]


def zone_gates(record, t_ref=0.0):
    """Gates of a stored mask record (:func:`transient_mask`'s or :func:`overtone.rawpath.mask_record`'s dict: needs
    ``flags``, ``taper``, ``settings`` pad / merge / zone) with the merger zone moved to the reference time
    ``t_ref`` (s from the real merger; a fake merger time): every flagged stretch is gated as by the mask rule, the
    real merger's zone included, and gates reaching into [t_ref + zone[0], t_ref + zone[1]] are clipped exactly as
    for the real merger. ``t_ref=0`` reproduces ``record["gates"]``; ``t_ref=None`` gives the gates with no zone."""
    s = record["settings"]
    cores = _cores([(f["start"], f["end"]) for f in record["flags"]], s["pad"], s["merge"])
    if t_ref is None:
        return cores
    z0, z1 = s["zone"]
    return _clip_to_zone(cores, (t_ref + z0, t_ref + z1), record["taper"])


def zone_window(record, t, t_ref=0.0):
    """Gate window on times ``t`` (s from the real merger) for reference time ``t_ref`` (:func:`zone_gates`)."""
    return gate_window(t, zone_gates(record, t_ref), record["taper"])


def transient_mask(x, fs, t, off=None, **settings):
    """Transient mask of one detector's full-band whitened residual ``x`` (sampled at ``fs``, times ``t`` in s from
    the merger); rule and settings in the module docstring (MASK_DEFAULTS). Returns a dict: ``gates`` (zeroed
    stretches, s from the merger), ``taper``, ``zone``, ``flags`` (one row per flagged stretch: start, end, peak
    |x|/sigma, peak running power / off-source median, whether it lies in the merger zone and whether it was gated),
    ``window`` (the gate window on ``t``), ``fraction_zeroed`` (sum of 1 - window over the samples), ``sigma``,
    ``thresholds``."""
    from scipy.ndimage import uniform_filter1d
    from scipy.stats import chi2
    s = {**MASK_DEFAULTS, **settings}
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    idx = np.arange(n)
    inner = (idx >= s["edge"] * fs) & (idx < n - s["edge"] * fs)
    if off is None:
        off = (np.abs(t) > 30.0) & inner
    sigma = 1.4826 * float(np.median(np.abs(x[off])))
    z = x / sigma
    flag = (np.abs(z) > s["z_thr"]) & inner
    power_peak = np.zeros(n)
    thresholds = {"z": s["z_thr"]}
    for L_s, fl in zip(s["windows"], s["floor"]):
        L = max(2, int(round(L_s * fs)))
        pw = uniform_filter1d(z * z, L, mode="nearest")
        m = float(np.median(pw[off][::max(1, L // 2)]))
        q = max(float(chi2.isf(s["alpha"], L) / chi2.median(L)), fl)
        thresholds[f"power_{L_s:g}s"] = q
        hot = (pw > m * q) & inner
        if hot.any():                              # a hot running mean flags its whole window
            hot = uniform_filter1d(hot.astype(np.float64), L, mode="constant") > 0
            flag |= hot & inner
        power_peak = np.maximum(power_peak, pw / m)
    starts, ends = _runs(flag)
    cores = _cores([(t[a], t[b - 1]) for a, b in zip(starts, ends)], s["pad"], s["merge"])
    gates = _clip_to_zone(cores, s["zone"], s["taper"])
    flags = []
    for a, b in zip(starts, ends):
        ta, tb = float(t[a]), float(t[b - 1])
        in_zone = tb >= s["zone"][0] and ta <= s["zone"][1]
        gated = any(g0 <= tb and g1 >= ta for g0, g1 in gates)
        flags.append({"start": ta, "end": tb, "peak_z": float(np.abs(z[a:b]).max()),
                      "peak_power": float(power_peak[a:b].max()), "in_zone": bool(in_zone), "gated": bool(gated)})
    w = gate_window(t, gates, s["taper"])
    return {"gates": gates, "taper": s["taper"], "zone": tuple(s["zone"]), "flags": flags, "window": w,
            "fraction_zeroed": float(np.sum(1 - w) / n), "sigma": sigma, "thresholds": thresholds,
            "settings": {k: v for k, v in s.items()}}


def dec_mask(dec, ifo_psd=None, **settings):
    """:func:`transient_mask` of every detector of a finished run (Decomposition-like: event, residual()), the
    residual whitened full band by its own PSD (``ifo_psd``: {ifo: (f, psd)}; default pipeline.residual_psd).
    Returns {ifo: mask dict}."""
    from overtone.pipeline import residual_psd, whiten_full
    out = {}
    for ifo, seg in dec.event.segments.items():
        f, P = ifo_psd[ifo] if ifo_psd else residual_psd(dec, ifo)
        x = whiten_full(dec.residual(ifo), seg.fs, f, P)
        t = seg.t0 + seg.times - dec.event.gps
        out[ifo] = transient_mask(x, seg.fs, t, **settings)
    return out


# ---------------------------------------------------------------- injection null: the signal stage

# ---------------------------------------------------------------- injection null: the signal stage

def select_refit(c_res, c_inj, sig2, select="own"):
    """Signal stage by selection on one injection. ``c_res``: (n_ifo, n_lag, n_cand) inner products <r, h_k(lag)> of
    the noise with each candidate shifted by each lag (the middle lag = no shift); ``c_inj``: (n_ifo, n_lag, n_cand)
    <h_inj, h_k(lag)>; ``sig2``: (n_ifo, n_cand) <h_k, h_k>. d = r + h_inj. Picks the candidate (and, for
    "profile", the lag) with the largest amplitude-profiled likelihood c^2 / (2 s), c = Sum_ifo <d, h_k>, s =
    Sum_ifo <h_k, h_k> (c <= 0 scores 0), then refits the common amplitude A = c / s. Returns (k, lag index, A,
    score of the pick, score of every candidate at the middle lag)."""
    c = (np.asarray(c_res) + np.asarray(c_inj)).sum(axis=0)          # (n_lag, n_cand)
    s = np.asarray(sig2).sum(axis=0)                                   # (n_cand,)
    score = np.where(c > 0, c * c / (2 * s), 0.0)
    mid = c.shape[0] // 2
    if select == "own":
        k, j = int(np.argmax(score[mid])), mid
    elif select == "profile":
        j, k = np.unravel_index(int(np.argmax(score)), score.shape)
        j, k = int(j), int(k)
    else:
        raise ValueError(f"select_refit: select {select!r}")
    return k, j, float(c[j, k] / s[k]), float(score[j, k]), score[mid]


def linear_basis(gram, use, remove=None, tol=1e-9):
    """Orthonormal basis of the span of atoms ``use`` (indices into the atoms' Gram matrix ``gram``, inner products
    <a_i, a_j>), with the direction of atom ``remove`` (its projection on that span) taken out. Returns M (n_atoms x
    m): basis vector j = Sum_i M[i, j] a_i, so M^T gram M = I."""
    use = list(use)
    D = 1 / np.sqrt(np.diag(gram)[use])             # unit-norm atoms first (their norms differ by orders)
    G = gram[np.ix_(use, use)] * np.outer(D, D)
    lam, V = np.linalg.eigh(G)
    keep = lam > tol * lam.max()
    M0 = D[:, None] * V[:, keep] / np.sqrt(lam[keep])
    if remove is not None:
        c = M0.T @ gram[use, remove]
        if np.linalg.norm(c) > 0:
            c = c / np.linalg.norm(c)
            _, _, vt = np.linalg.svd(np.eye(len(c)) - np.outer(c, c))
            M0 = M0 @ vt[:len(c) - 1].T
    M = np.zeros((len(gram), M0.shape[1]))
    M[use] = M0
    return M


def _whitener(psd, fs, n, f_lower):
    """1 / sqrt(S(f) fs / 2) on the rfft grid of length ``n``, zero below f_lower (pipeline.whiten_full's units: white
    noise of PSD S comes out with unit variance, so <a, b> = Sum a_w b_w)."""
    f = np.fft.rfftfreq(n, 1 / fs)
    fp = np.arange(len(psd)) * float(psd.delta_f)
    S = np.interp(f, fp, np.asarray(psd))
    W = np.zeros(len(f))
    ok = (f >= f_lower) & (S > 0)
    W[ok] = 1 / np.sqrt(S[ok] * fs / 2)
    return W


def _whiten(x, W):
    return np.fft.irfft(np.fft.rfft(x) * W, len(x))


#: linear signal-stage variants: (eigenvalue threshold of the posterior cloud's principal directions or None for
#: none, whether the common time-shift direction is taken out)
LINEAR = {"amp": (None, False), "lin": (0.5, True), "lin_time": (0.5, False), "lin_02": (0.2, True),
          "lin_01": (0.1, True)}


def injection_null(dec, n=100, candidates=400, seed=11, gates=None, half=256.0, window=0.005, family=None,
                   linear=("amp", "lin", "lin_time", "lin_02", "lin_01"), select=("own",), select_n=30, lags=0,
                   pad=8.0, min_spacing=1.0, max_atoms=40, scan_margin=8.0, verbose=False, debug=False):
    """Injection-calibrated null of the leftover check for a run whose signal is the LVK template (external_signal).
    ``dec``: Decomposition-like (event, components, states, residual(), signal()); ``gates``: {ifo: window array}
    multiplying the residual (the transient mask; the same window on-source and off-source; the leftover PSD is
    still estimated from the ungated residual, so the mask never enters a noise estimate). Injections: ``n``
    off-source leftover windows, evenly spread over those whose injected template (the protected window shifted, +-1
    s) stays off the protected window and the gates and ``scan_margin`` s inside the scan span (+-``half``; the
    filters' edge effects break the linear update there), at least ``min_spacing`` s apart.

    Signal-stage emulations, each giving a null (rho^2 of the network statistic and per-ifo z at every injection):

    - linear (``linear``, LINEAR): the fit moves the template by the projection of the injection's noise on a
      subspace of whitened waveform space: "amp" the template itself (the pipeline's own amplitude refit only); "lin"
      also the principal directions of the event's posterior cloud (``candidates`` random draws, whitened by the
      leftover PSD) whose variance exceeds 0.5 (a well-measured direction has variance ~1 in these units: the
      linear-Gaussian max-likelihood estimate moves by exactly that projection), without the common time-shift
      direction (the LVK likelihood is time-marginalised, so the max-L sample's time is a conditional draw: in that
      direction the residual keeps noise of unit variance, as if unfitted); "lin_time" keeps the time direction;
      "lin_02", "lin_01" use thresholds 0.2 and 0.1 (at most ``max_atoms`` directions).
    - selection (``select``): the max-L choice by picking the candidate with the largest amplitude-profiled
      likelihood (:func:`select_refit`), then the common amplitude refit. The candidates are draws about the
      on-source data, not about the injection, so this under-fits (tests/test_combine.py's toy shows it). Run on
      ``select_n`` of the injections only, evenly spread (each pick needs its own matched filters).

    Returns a dict of arrays and numbers (see the code): ``rho2_on``, ``p_naive``, per variant ``rho2_<v>`` and
    ``p_<v>``, the eigenvalues of the cloud, the basis sizes and the on-source check ``proj_on_<v>`` (squared norm
    of the on-source residual's projection on the variant's subspace; ~0 if the LVK fit removed that noise, ~m
    otherwise) with its injection counterpart ``proj_<v>``."""
    from dataclasses import replace
    from pycbc.filter import matched_filter, sigma
    from pycbc.psd import interpolate
    from scipy.ndimage import maximum_filter1d
    from overtone.models.signal.model import _condition, _series
    from overtone.pipeline import LEFTOVER_FAMILY, _leftover_scan, _pval, signal_of
    family = LEFTOVER_FAMILY if family is None else family
    comp, sig = signal_of(dec)
    if comp.name != "external_signal":
        raise ValueError("injection_null: the run's signal is not the LVK template")
    event = dec.event
    ifos = list(event.segments)
    res = {i: dec.residual(i) * (gates[i] if gates else 1.0) for i in ifos}
    seg0 = event.segments[ifos[0]]
    fs = seg0.fs
    f_lower = comp.settings["f_lower"]
    A_run = float(next(iter(sig.values())).amplitude)

    # 1. eligible injection windows (first scan: the null set and the window grid)
    raw = {i: dec.residual(i) for i in ifos}            # the PSD is estimated from the ungated residual
    scan0 = _leftover_scan(dec, res, half, window, family, psd_residuals=raw)
    nw, on, centres = scan0["nw"], scan0["on"], scan0["centres"]
    prot = [m for m in seg0.masks if m.purpose == "protected"]
    pa, pb = min(m.start for m in prot), max(m.end for m in prot)
    ia, ib = int(np.ceil((pa - seg0.t0) * fs)), int(np.floor((pb - seg0.t0) * fs))
    L = ib - ia
    pad_n = int(pad * fs)
    nb = int(2 ** np.ceil(np.log2(L + 2 * pad_n)))
    ok_all = np.ones(seg0.n, dtype=bool)
    if gates:
        for i in ifos:
            ok_all &= gates[i] >= 1.0
    cum = np.r_[0, np.cumsum(~ok_all)]
    margin = int(fs)
    i_lo, i_hi = (event.gps - half - seg0.t0) * fs, (event.gps + half - seg0.t0) * fs
    edge_w = int(np.ceil(2 * scan0["hd"] / nw)) + 1     # the kept block (+-2 max_delay) must lie inside the series
    elig = []
    for w in scan0["null"]:
        if w < edge_w or w >= len(scan0["netmax"]) - edge_w:
            continue
        shift = (int(w) - on) * nw
        a, b = ia + shift - margin, ib + shift + margin
        if a < 0 or b > seg0.n or (a < ib + margin and b > ia - margin) or cum[b] - cum[a] > 0:
            continue
        if ia - pad_n + shift < 0 or ia - pad_n + shift + nb > seg0.n:     # the whitened buffer (step 3)
            continue
        if (min(ia + shift - i_lo, i_hi - ib - shift) < scan_margin * fs):  # off the scan span's edges
            continue
        elig.append(int(w))
    elig = np.array(elig, dtype=int)
    pick = []
    if len(elig):
        for w in elig[np.unique(np.round(np.linspace(0, len(elig) - 1, min(n, len(elig)))).astype(int))]:
            if not pick or (centres[w] - centres[pick[-1]]) >= min_spacing:
                pick.append(int(w))
    pick = np.array(pick, dtype=int)
    shifts = (pick - on) * nw
    if verbose:
        print(f"{event.name}: {len(elig)} eligible windows, {len(pick)} injections", flush=True)

    # 2. second scan keeping the z blocks at the injection windows
    scan = _leftover_scan(dec, res, half, window, family, keep=True, keep_at=pick, psd_residuals=raw)
    used, sig_full, base, hd = scan["used"], scan["sigmas"], scan["kept"], scan["hd"]

    # 3. candidates (random posterior draws, not the run's sample) and the atoms, whitened on a buffer
    samples, meta = comp._samples(event)
    k_run = int(next(iter(sig.values())).sample)
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(len(samples)), [k_run])
    cand = np.sort(rng.choice(pool, min(candidates, len(pool)), replace=False))
    Wb, rw = {}, {}
    H = {i: np.zeros((len(cand), L)) for i in ifos}
    for i in ifos:
        Wb[i] = _whitener(scan["psds"][i], fs, nb, f_lower)
        rw[i] = _whiten(res[i], _whitener(scan["psds"][i], fs, event.segments[i].n, f_lower)).astype(np.float32)
    for c_i, k in enumerate(cand):
        for i in ifos:
            H[i][c_i] = comp.strain(samples[k], meta, event.segments[i])[0][ia:ib]

    def wbuf(i, x):                                   # whitened buffer of a strain stretch over [ia, ib)
        buf = np.zeros(nb)
        buf[pad_n:pad_n + L] = x
        return _whiten(buf, Wb[i])

    Hw = {i: np.array([wbuf(i, x) for x in H[i]], dtype=np.float64) for i in ifos}
    # drop broken draws (non-finite or > 10x the median whitened norm: a failed waveform generation)
    norm = np.sqrt(sum(np.sum(Hw[i] ** 2, axis=1) for i in ifos))
    good = np.isfinite(norm) & (norm < 10 * np.median(norm[np.isfinite(norm)]))
    n_bad = int(np.sum(~good))
    cand = cand[good]
    for i in ifos:
        H[i], Hw[i] = H[i][good], Hw[i][good].astype(np.float32)
    h_run = {i: dec.signal(i)[ia:ib] / A_run for i in ifos}            # unit-amplitude run template (strain)
    hdot = {i: np.gradient(h_run[i]) * fs for i in ifos}               # common time-shift direction
    # principal directions of the whitened cloud (network: the detectors' buffers concatenated)
    X = np.concatenate([Hw[i] for i in ifos], axis=1)
    X -= X.mean(axis=0)
    lam, U = np.linalg.eigh((X @ X.T).astype(np.float64))
    del X
    order = np.argsort(lam)[::-1]
    lam, U = np.clip(lam[order], 0, None), U[:, order]
    eig = lam / max(len(cand) - 1, 1)
    K = int(min(max_atoms, np.sum(eig > 0.1)))
    coef = U[:, :K] / np.sqrt(np.maximum(lam[:K], 1e-300))               # PC_j = Sum_k coef[k, j] (H_k - mean)
    atoms = {i: [h_run[i], hdot[i]] + list(((H[i] - H[i].mean(axis=0)).T @ coef).T) for i in ifos}
    Aw = {i: np.array([wbuf(i, a) for a in atoms[i]], dtype=np.float32) for i in ifos}
    n_at = len(atoms[ifos[0]])
    gram = sum(Aw[i].astype(np.float64) @ Aw[i].T.astype(np.float64) for i in ifos)
    bases = {}
    for v in linear:
        thr, drop_t = LINEAR[v]
        use = [0] + ([2 + j for j in range(K) if eig[j] > thr] if thr is not None else [])
        if drop_t:
            use = use + [1]
        bases[v] = linear_basis(gram, use, remove=1 if drop_t else None)

    def noise_ip(arrs, a0):                           # <noise slice starting at a0, atom/candidate rows> per ifo
        return {i: arrs[i] @ rw[i][a0:a0 + nb] for i in ifos}

    # 4. matched-filter blocks of the atoms (reference position: the run's template)
    mf_cache, psd_s = {}, {}
    blk = len(base[0][ifos[0]])

    def mf_block(i, x, shift=0):
        """(n_templates, blk) z-block of strain x over [ia, ib) at the on-source window, x delayed by ``shift``."""
        seg = event.segments[i]
        full = np.zeros(seg.n)
        full[ia:ib] = x
        dts = _condition(_series(replace(seg, data=full), min(pa - 3, pb + 3 - 68), pb + 3))
        if i not in psd_s:
            psd_s[i] = interpolate(scan["psds"][i], dts.delta_f, length=len(dts) // 2 + 1)
        off = int(round((scan["t_slice0"] - float(dts.start_time)) / scan["dt"])) - shift
        rows = []
        for j, (m1, m2, cc) in enumerate(used):
            tkey = (m1, m2, cc, len(dts))
            if tkey not in mf_cache:
                mf_cache[tkey] = comp._template(m1, m2, dts, cc)
            tpl = mf_cache[tkey]
            if (tkey, i) not in mf_cache:
                mf_cache[(tkey, i)] = float(sigma(tpl, psd=psd_s[i], low_frequency_cutoff=f_lower))
            zd = matched_filter(tpl, dts, psd=psd_s[i], low_frequency_cutoff=f_lower).numpy()
            rows.append(zd[off:off + blk] * mf_cache[(tkey, i)] / sig_full[j][i])
        return np.array(rows)

    inner = slice(2 * hd, 2 * hd + nw)

    def stat(zs):                                     # zs: {ifo: (n_templates, blk)} complex
        a = {i: np.abs(zs[i]) for i in ifos}
        net = a[ifos[0]] ** 2
        for i in ifos[1:]:
            net = net + maximum_filter1d(a[i] ** 2, 2 * hd + 1, axis=1, mode="constant", cval=0.0)
        z_best = {i: float(maximum_filter1d(a[i], 2 * hd + 1, axis=1, mode="constant", cval=0.0)[:, inner].max())
                  for i in ifos}
        return float(net[:, inner].max()), z_best

    needed = sorted({int(j) for M in bases.values() for j in np.flatnonzero(np.abs(M).sum(axis=1) > 0)})
    mf_at = {i: {j: mf_block(i, atoms[i][j]) for j in needed} for i in ifos}
    rho_on, z_on = stat({i: np.array([b[i] for b in base]) for i in ifos})
    kept = {w: {i: np.array([b[i] for b in scan["kept_at"][w]]) for i in ifos} for w in pick}
    out = {"event": event.name, "n_inj": int(len(pick)), "n_eligible": int(len(elig)), "candidates": int(len(cand)),
           "t_inj": centres[pick] - event.gps, "windows": pick, "rho2_on": rho_on,
           **{f"z_on_{i}": z_on[i] for i in ifos},
           "p_naive": _pval(rho_on, scan["netmax"][scan["null"]]), "null_naive": scan["netmax"][scan["null"]],
           "A_run": A_run, "eig": eig[:60], "n_pc": K, "dropped_candidates": n_bad, "netmax_all": scan["netmax"],
           "centres": centres - event.gps, "t_on": scan["t_on"] - event.gps, "null_index": scan["null"]}
    for i in ifos:
        out[f"p_naive_{i}"] = _pval(z_on[i], scan["zmax"][i][scan["null"]])

    # 5. linear variants
    b_on = noise_ip(Aw, ia - pad_n)
    b_on = sum(b_on[i].astype(np.float64) for i in ifos)
    for v, M in bases.items():
        out[f"m_{v}"] = int(M.shape[1])
        out[f"proj_on_{v}"] = float(np.sum((M.T @ b_on) ** 2))
        rho, zz, proj, fits = [], {i: [] for i in ifos}, [], []
        for w, shift in zip(pick, shifts):
            b = noise_ip(Aw, ia - pad_n + shift)
            b = sum(b[i].astype(np.float64) for i in ifos)
            a = M.T @ b
            proj.append(float(a @ a))
            d = M @ a                                  # the fit's change, in atom coefficients
            fits.append(d)
            zs = {i: kept[w][i] - sum(d[j] * mf_at[i][j] for j in needed if d[j] != 0) for i in ifos}
            r2, z = stat(zs)
            rho.append(r2)
            for i in ifos:
                zz[i].append(z[i])
        out[f"rho2_{v}"], out[f"proj_{v}"] = np.array(rho), np.array(proj)
        if debug:
            out[f"fit_{v}"] = np.array(fits)
        out[f"p_{v}"] = _pval(rho_on, out[f"rho2_{v}"])
        for i in ifos:
            out[f"z_{v}_{i}"] = np.array(zz[i])
            out[f"p_{v}_{i}"] = _pval(z_on[i], out[f"z_{v}_{i}"])

    if debug:
        out["atoms"], out["ia_ib"], out["shifts"] = atoms, (ia, ib), shifts

    # 6. selection variants
    if select:
        lag = np.arange(-lags, lags + 1)
        hrun_w = {i: wbuf(i, A_run * h_run[i]) for i in ifos}
        sig2 = np.array([np.einsum("ij,ij->i", Hw[i].astype(np.float64), Hw[i]) for i in ifos])
        c_inj = np.array([[Hw[i] @ np.roll(hrun_w[i], -d).astype(np.float32) for d in lag] for i in ifos])
        c_on = np.array([[Hw[i] @ rw[i][ia - pad_n + d:ia - pad_n + d + nb] for d in lag] for i in ifos])
        run_s2 = sum(float(hrun_w[i] @ hrun_w[i]) for i in ifos)
        c_run = sum(float(hrun_w[i] @ rw[i][ia - pad_n:ia - pad_n + nb]) for i in ifos) + run_s2
        on_scores = (c_on + c_inj).sum(0)[lags]
        on_scores = np.where(on_scores > 0, on_scores ** 2 / (2 * sig2.sum(0)), 0.0)
        out.update(on_score_run=c_run ** 2 / (2 * run_s2), on_score_max=float(on_scores.max()),
                   on_score_median=float(np.median(on_scores)))
        mf_c = {}
        sel_idx = np.unique(np.round(np.linspace(0, len(pick) - 1, min(select_n, len(pick)))).astype(int))
        out["select_index"] = sel_idx
        for s in select:
            rho, zz, ks, As, sc_pick, sc_med = [], {i: [] for i in ifos}, [], [], [], []
            for w, shift in zip(pick[sel_idx], shifts[sel_idx]):
                a0 = ia - pad_n + shift
                c_res = np.array([[Hw[i] @ rw[i][a0 + d:a0 + d + nb] for d in lag] for i in ifos])
                k, j, A, sc, mid = select_refit(c_res, c_inj, sig2, s)
                d = int(lag[j])
                if (k, d) not in mf_c:
                    mf_c[(k, d)] = {i: mf_block(i, H[i][k], d) for i in ifos}
                zs = {i: kept[w][i] + A_run * mf_at[i][0] - A * mf_c[(k, d)][i] for i in ifos}
                r2, z = stat(zs)
                rho.append(r2)
                for i in ifos:
                    zz[i].append(z[i])
                ks.append(int(cand[k]))
                As.append(A)
                sc_pick.append(sc)
                sc_med.append(float(np.median(mid)))
            out[f"rho2_{s}"] = np.array(rho)
            out[f"p_{s}"] = _pval(rho_on, out[f"rho2_{s}"])
            out[f"pick_{s}"], out[f"A_{s}"] = np.array(ks), np.array(As)
            out[f"score_pick_{s}"], out[f"score_median_{s}"] = np.array(sc_pick), np.array(sc_med)
            for i in ifos:
                out[f"z_{s}_{i}"] = np.array(zz[i])
                out[f"p_{s}_{i}"] = _pval(z_on[i], out[f"z_{s}_{i}"])
    return out
