"""Gain track per event (method of docs/research/gain-track: violin modulation tracks, IV couplings).
Run via run.py EVENT g_census.py. Reference violins are chosen per event (strong, stable, isolated)."""
import numpy as np, pandas as pd, pickle, os
from numpy.polynomial import legendre
from scipy.signal import csd
from bb import hour_fft, baseband, valid_times, refine
from common import *
from gate import highpass
EVENT = os.environ["EVENT"]
CAL = {"H1": {"xT": 35.9, "pcal1": 36.7, "pcal2": 331.9, "pcal3": 1083.7},
       "L1": {"pcal1": 34.7, "xT": 35.3, "pcal2": 331.3, "pcal3": 1083.1}}
WIN = {"H1": [(985, 1005), (1470, 1490)], "L1": [(495, 520), (1005, 1030)]}
GW150914_REF = {"H1": [991.7455, 995.6450, 998.8052, 1472.4507, 1484.0771],
                "L1": [499.6011, 503.1054, 1012.2483, 1014.7285, 1017.8122]}
NEIGHBOURS = True
NCAND = int(os.environ.get("NCAND", 6))
BANDS = [(0.002, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.25)]
L = pd.read_pickle("lines_cls.pkl")
def pick_refs(ifo, n=6, min_snr=200):
    g = L[L.ifo == ifo]
    c = g[np.any([g.f.between(a, b) for a, b in WIN[ifo]], axis=0) & g.cls.isin(["stable sinusoid", "stable, slow drift", "deterministic, modulated"]) & (g.snr > min_snr)]
    out = []
    for _, r in c.sort_values("snr", ascending=False).iterrows():
        if np.sum(np.abs(g.f - r.f) < 0.03) > 1: continue          # a catalogue neighbour within 30 mHz
        if all(abs(r.f - o) > 0.1 for o in out): out.append(r.f)
        if len(out) >= n: break
    return sorted(out)
def mod_series(X, Xw, f0, B, K=6, amp_only=False, refine_f=True):
    f = refine(Xw, f0, 0.003)[0] if refine_f else f0
    t, z = baseband(X, f, B); ok = valid_times(t, B, pad=36.0); tt = t[ok]; zz = z[ok]
    if amp_only: zz = np.abs(zz).astype(complex)
    V = legendre.legvander(2 * tt / DUR - 1, K)
    if amp_only or not NEIGHBOURS:
        c = np.linalg.lstsq(V, zz, rcond=None)[0]; return tt, zz / (V @ c) - 1
    # neighbouring lines inside the baseband mask: Legendre-2 envelopes at their offsets, fitted jointly (as gproto)
    P = np.abs(Xw) ** 2; k0 = int(round(f * DUR)); hw = int(0.95 * B * DUR)
    seg = P[k0 - hw:k0 + hw + 1]; off = np.arange(-hw, hw + 1) / DUR
    cand = np.where((np.abs(off) > 0.02) & (seg > 1e-4 * P[k0]))[0]; nb = []
    for i in cand[np.argsort(seg[cand])[::-1]]:
        if all(abs(off[i] - o) > 0.02 for o in nb): nb.append(off[i])
        if len(nb) >= 4: break
    A = np.hstack([V] + [legendre.legvander(2 * tt / DUR - 1, 2) * np.exp(2j * np.pi * o * tt)[:, None] for o in nb])
    c = np.linalg.lstsq(A, zz, rcond=None)[0]
    return tt, (zz - A[:, K + 1:] @ c[K + 1:]) / (V @ c[:K + 1]) - 1
def stretches(t):
    tm = GPS - T0
    return [s for s in (t < tm - 60, t > tm + 60) if s.sum() > 0]
def _coupling(t, gA, gB, m, fs, nps):
    acc = None
    for s in stretches(t):
        if s.sum() < nps: continue
        fr, Sam = csd(gA[s], m[s], fs=fs, nperseg=nps); _, Sab = csd(gA[s], gB[s], fs=fs, nperseg=nps)
        acc = (fr, Sam * s.sum(), Sab * s.sum()) if acc is None else (fr, acc[1] + Sam * s.sum(), acc[2] + Sab * s.sum())
    fr, Sam, Sab = acc
    return [(Sam[(fr > lo) & (fr <= hi)].sum() / Sab[(fr > lo) & (fr <= hi)].sum()).real if ((fr > lo) & (fr <= hi)).any() else np.nan for lo, hi in BANDS]
def coupling(t, gA, gB, m, fs, nps):
    m = np.asarray(m, complex)
    a = _coupling(t, gA, gB, m.real, fs, nps); b = _coupling(t, gA, gB, m.imag, fs, nps)
    return np.array([x + 1j * y for x, y in zip(a, b)])
def boot_err(t, gA, gB, m, fs, nps, nb=40, rng=np.random.default_rng(0)):
    v = np.array([coupling(t, gA, gB, np.roll(m, rng.integers(len(m) // 5, 4 * len(m) // 5)), fs, nps) for _ in range(nb)])
    return np.sqrt(np.nanmean(np.abs(v) ** 2, 0) / 2)
R = {"refs": {}}
for ifo in ["H1", "L1"]:
    Xr, Xrw = hour_fft(ifo, "raw"); Xk, Xkw = hour_fft(ifo, "k")
    cand = pick_refs(ifo, n=NCAND, min_snr=100)
    Mc = np.array([mod_series(Xk, Xkw, f, 1 / 16)[1].real for f in cand]); keep = list(range(len(cand)))
    dropped = []
    while len(keep) > 3:   # drop lines that do not share the common modulation (own envelope physics, lock transients)
        loo = [np.corrcoef(Mc[i], Mc[[j for j in keep if j != i]].mean(0))[0, 1] for i in keep]
        k = int(np.argmin(loo))
        if loo[k] >= 0.6: break
        dropped.append((round(cand[keep[k]], 4), round(loo[k], 2))); keep.pop(k)
    refs = [cand[i] for i in keep][:8]; R["refs"][ifo] = refs; R[("dropped", ifo)] = dropped
    C = np.corrcoef(Mc); R[("candcorr", ifo)] = (cand, C)
    print(f"  candidates {np.round(cand,4).tolist()}\n  dropped (f, loo r): {dropped}")
    print(f"== {EVENT} {ifo} reference violins:", np.round(refs, 4).tolist(),
          " (GW150914 refs present within 3 mHz:", sum(np.min(np.abs(np.array(refs) - f)) < 0.003 for f in GW150914_REF[ifo]), ")")
    # slow track, 16 s: rms, split-half r, noise
    B = 1 / 16
    M = np.array([mod_series(Xk, Xkw, f, B)[1].real for f in refs]); t = mod_series(Xk, Xkw, refs[0], B)[0]
    g, gA, gB = M.mean(0), M[0::2].mean(0), M[1::2].mean(0)
    noise = np.std((gA - gB) / 2); r_split = np.corrcoef(gA, gB)[0, 1]
    common = np.sqrt(max(np.var(g) - noise ** 2, 0))
    loo = [np.corrcoef(M[i], np.delete(M, i, 0).mean(0))[0, 1] for i in range(len(refs))]
    print(f"  16 s: g rms {100*np.std(g):.3f} %, common (noise-corrected) {100*common:.3f} %, split-half r {r_split:.2f}, noise of mean {100*noise:.3f} %; leave-one-out r per line {np.round(loo,2).tolist()}")
    R[(ifo, "slow")] = dict(t=t, g=g, gA=gA, gB=gB, rms=np.std(g), common=common, r_split=r_split, noise=noise, loo=loo, M=M)
    # fast band power: pairwise cross-spectra of the lines at 1 s (L1) / 2 s (H1)
    Bf = 1.0 if ifo == "L1" else 0.5
    Mf = np.array([mod_series(Xk, Xkw, f, Bf)[1].real for f in refs]); tf = mod_series(Xk, Xkw, refs[0], Bf)[0]
    nps = int(256 * Bf); acc = 0; npair = 0
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            S_ = None
            for s in stretches(tf):
                if s.sum() < nps: continue
                fr, Sij = csd(Mf[i][s], Mf[j][s], fs=Bf, nperseg=nps); S_ = Sij * s.sum() if S_ is None else S_ + Sij * s.sum()
            acc = acc + S_.real; npair += 1
    tot = sum(s.sum() for s in stretches(tf) if s.sum() >= nps)
    Sc = acc / npair / tot; dfr = fr[1] - fr[0]
    edges = [0, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5]
    bandrms = [np.sqrt(max(np.sum(Sc[(fr > a) & (fr <= b)]) * dfr, 0)) for a, b in zip(edges[:-1], edges[1:]) if b <= Bf / 2]
    print("  common rms per modulation band (mHz edges", edges, "):", " ".join(f"{100*x:.2f}%" for x in bandrms), f" total {100*np.sqrt(np.sum(np.square(bandrms))):.2f} %")
    R[(ifo, "fast")] = dict(fr=fr, S=Sc, bandrms=bandrms, edges=edges)
    # couplings (IV estimator) at B = 1/4 (and the native fast B for the noise floor)
    for B in sorted({0.25, Bf}):
        NEIGHBOURS = True
        Mb = np.array([mod_series(Xk, Xkw, f, B)[1].real for f in refs]); tb = mod_series(Xk, Xkw, refs[0], B)[0]
        gA, gB = Mb[0::2].mean(0), Mb[1::2].mean(0); nps = int(256 * B)
        NEIGHBOURS = False   # targets (calibration, mains) as in g6_coupling
        targets = [(n, Xr, Xrw, f0, False) for n, f0 in CAL[ifo].items() if not (B > 0.25 and f0 < 40 and ifo == "L1")]
        targets += [(f"mains{60*n}", Xr, Xrw, 60.0 * n, True) for n in (1, 2, 3)]
        for name, X, Xw, f0, amp in targets:
            _, m = mod_series(X, Xw, f0, B, amp_only=amp, refine_f=not amp)
            c = coupling(tb, gA, gB, m, B, nps); e = boot_err(tb, gA, gB, m, B, nps)
            R[(ifo, B, name)] = (c, e)
            print(f"  B={B:.2f} {name:9s}" + "  ".join(f"{x.real:+.2f}{x.imag:+.2f}i(±{s:.2f})" if np.isfinite(x) else "   --   " for x, s in zip(c, e)))
        x = np.load(f"{ifo}_k.npy"); nseg = int(FS / B)
        idx = (tb * FS).astype(int) - nseg // 2; okk = (idx > 0) & (idx + nseg < len(x))
        F = np.fft.rfftfreq(nseg, 1 / FS); w = np.hanning(nseg)
        for lo, hi in [(80, 300), (300, 480), (600, 950), (1100, 1400), (1550, 1900)]:
            kb = (F >= lo) & (F <= hi); lp = np.full(len(tb), np.nan)
            for i in np.where(okk)[0]:
                seg = x[idx[i]:idx[i] + nseg]; lp[i] = np.log(np.median(np.abs(np.fft.rfft((seg - seg.mean()) * w))[kb] ** 2))
            lp = np.where(np.isfinite(lp), lp, np.nanmedian(lp))
            V = legendre.legvander(2 * tb / DUR - 1, 6); lp = lp - V @ np.linalg.lstsq(V, lp, rcond=None)[0]
            c = coupling(tb, gA, gB, lp / 2 + 0j, B, nps); e = boot_err(tb, gA, gB, lp / 2 + 0j, B, nps)
            R[(ifo, B, f"noise{lo}-{hi}")] = (c, e)
            print(f"  B={B:.2f} noise {lo:4d}-{hi:4d}" + "  ".join(f"{x.real:+.2f}(±{s:.2f})" if np.isfinite(x) else " -- " for x, s in zip(c, e)))
# H1 vs L1 slow tracks
from scipy.ndimage import uniform_filter1d
a, b = R[("H1", "slow")], R[("L1", "slow")]
gh, gl = a["g"], np.interp(a["t"], b["t"], b["g"])
for sm in (8, 2):   # 16 s samples: 8 -> ~2 min, 2 -> ~30 s
    x1, x2 = uniform_filter1d(gh, sm), uniform_filter1d(gl, sm)
    r = np.corrcoef(x1, x2)[0, 1]; rng = np.random.default_rng(1)
    nul = [abs(np.corrcoef(x1, np.roll(x2, rng.integers(20, len(x2) - 20)))[0, 1]) for _ in range(400)]
    print(f"H1 vs L1 g (boxcar {16*sm} s): r = {r:+.2f}, |r| null 95% {np.quantile(nul,0.95):.2f}, 99% {np.quantile(nul,0.99):.2f}")
    R[("HL", sm)] = (r, np.quantile(nul, 0.95), np.quantile(nul, 0.99))
pickle.dump(R, open("gain_census.pkl", "wb"))
