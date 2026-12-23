"""Side test in another epoch (GW170814, Aug 2017, 10 x 64 s of L1 auxiliary data): does L1 DARM show the 57.5-59.2 Hz
hump, do accelerometers / microphones / magnetometers show it, and are they coherent with DARM there?
8 s Hann segments, 50 % overlap within each 64 s file, cross-spectra summed over all files.
Null for coherence^2: ~1/N_eff; also compared with the 61-63 Hz control band."""
import numpy as np, h5py, glob
fs = 512; n = 8 * fs; w = np.hanning(n); fr = np.fft.rfftfreq(n, 1 / fs)
files = sorted(glob.glob("/Users/thijs/Projects/overtone/data/aux_GW170814/L-L1_AUXR-*.h5"))
def chans(h):
    out = []
    h.visititems(lambda k, o: out.append(k) if isinstance(o, h5py.Dataset) and o.ndim == 1 and o.shape[0] == 64 * fs else None)
    return [c for c in out if any(s in c for s in ("PEM-CS_ACC", "MIC", "PEM-CS_MAG", "PEM-EX", "PEM-EY", "DARM_IN1"))]
with h5py.File(files[0]) as h: C = chans(h)
D = "LSC/LSC-DARM_IN1_DQ/data"
Sxx = {c: 0 for c in C}; Sxd = {c: 0 for c in C}; K = 0
for fn in files:
    with h5py.File(fn) as h:
        Xd = None
        for c in [D] + [c for c in C if c != D]:
            x = h[c][:].astype(float); x = x - x.mean()
            F = np.array([np.fft.rfft(x[s:s + n] * w) for s in range(0, len(x) - n + 1, n // 2)])
            if c == D: Xd = F
            Sxx[c] = Sxx[c] + np.sum(np.abs(F) ** 2, 0); Sxd[c] = Sxd[c] + np.sum(F * np.conj(Xd), 0)
        K += len(Xd)
band = (fr >= 57.5) & (fr < 59.2); ctl = ((fr >= 55) & (fr < 57)) | ((fr >= 61) & (fr < 63))
print(f"{len(files)} files, {K} half-overlapping 8 s segments (eff. ~{K/1.4:.0f}); coh^2 null ~ {1.4/K:.4f}")
rows = []
for c in C:
    hump = Sxx[c][band].mean() / Sxx[c][ctl].mean()
    coh = np.abs(Sxd[c]) ** 2 / (Sxx[c] * Sxx[D])
    rows.append((hump, coh[band].mean(), coh[ctl].mean(), c.split("/")[0] if False else c.split("/")[1]))
rows.sort(key=lambda r: -r[1])
print("channel                                       PSD(57.5-59.2)/PSD(55-57,61-63)   coh2 band   coh2 control")
for r in rows[:15]: print(f"  {r[3]:44s} {r[0]:8.2f}   {r[1]:.4f}   {r[2]:.4f}")
print("...largest humps:")
for r in sorted(rows, key=lambda r: -r[0])[:8]: print(f"  {r[3]:44s} {r[0]:8.2f}   {r[1]:.4f}   {r[2]:.4f}")
d = Sxx[D]
print("DARM_IN1 relative PSD (0.5 Hz bins 54-64):", " ".join(f"{lo:.1f}:{d[(fr>=lo)&(fr<lo+.5)].mean()/d[ctl].mean():.2f}" for lo in np.arange(54, 64, .5)))
# shapes at 0.125 Hz for the strongest-hump channels (check it is not 60 Hz leakage)
np.savez("/private/tmp/claude-501/s/888114121113/scratchpad/band59/aux170814.npz", fr=fr, **{c.split("/")[1]: Sxx[c] for c in C})
for c in ("PEM/PEM-CS_MIC_EBAY_RACKS_DQ/data", "PEM/PEM-CS_ACC_HAM2_PRM_Z_DQ/data", "PEM/PEM-CS_ACC_LVEAFLOOR_BS_Z_DQ/data", "PEM/PEM-CS_ACC_PSL_TABLE1_Y_DQ/data", D):
    s = Sxx[c] / Sxx[c][ctl].mean(); m = (fr >= 56) & (fr < 61.01)
    print(c.split("/")[1][:34].ljust(34), " ".join(f"{v:.3g}" for v in s[m][::2]))
print("freqs".ljust(34), " ".join(f"{v:.2f}" for v in fr[(fr >= 56) & (fr < 61.01)][::2]))
