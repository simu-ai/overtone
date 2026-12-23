"""(1) Fraction of the GW150914 ringdown's optimal SNR^2 near each modelled narrow line, per detector.
QNM (2,2,0) and (2,2,1) from the Berti-Cardoso-Will fits, M_f = 68 Msun (detector frame), chi_f = 0.67.
PSD: 64 s median Welch (1/64 Hz) of data minus signal (lines present) and of the full residual (lines removed)."""
import numpy as np
from scipy.signal import welch
from scipy.ndimage import median_filter
SCR = "/private/tmp/claude-501/s/888114121113/scratchpad/ringdown/"
MSUN_S = 4.925490947e-6
M, CHI = 68.0, 0.67
def qnm(n):
    f1, f2, f3, q1, q2, q3 = [(1.5251, -1.1568, 0.1292, 0.7, 1.4187, -0.4990),
                              (1.3673, -1.0260, 0.1628, 0.1, 0.5436, -0.4731)][n]
    F = f1 + f2 * (1 - CHI) ** f3; Q = q1 + q2 * (1 - CHI) ** q3
    f = F / (2 * np.pi * M * MSUN_S); return f, Q / (np.pi * f)
QN = {n: qnm(n) for n in (0, 1)}
if __name__ == "__main__":
    print({n: (round(f, 1), round(t * 1e3, 2)) for n, (f, t) in QN.items()})
    COMP = ["response", "mains", "calibration", "comb", "resonance", "signal"]
    res = {}
    for ifo in ("H1", "L1"):
        z = np.load(SCR + f"arr_{ifo}.npz"); fs = float(z["fs"])
        d = z["raw"] - z["signal"]
        r = d - sum(z[c] for c in COMP[:-1])
        out = {}
        for tag, x in (("lines in", d), ("lines out", r)):
            f, P = welch(x, fs=fs, nperseg=int(64 * fs), average="median")
            out[tag] = P
        floor = median_filter(out["lines out"], size=int(4 * 64))      # 4 Hz running median: smooth floor
        # line catalogue 240-330 Hz from the templates: bins where the template PSD > 1 % of the floor
        lines = {}
        for c in ("mains", "calibration", "comb", "resonance"):
            _, Pc = welch(z[c], fs=fs, nperseg=int(64 * fs), average="mean")
            k = np.flatnonzero((f > 230) & (f < 340) & (Pc > 0.1 * floor))
            if len(k):
                grp = np.split(k, np.flatnonzero(np.diff(k) > 2) + 1)
                lines[c] = [(f[g[0]], f[g[-1]], float(np.sum(Pc[g] / floor[g]) * (f[1] - f[0]))) for g in grp]
        res[ifo] = (f, out, floor, lines)
        print(ifo, {c: [(round(a, 2), round(b, 2), round(p, 3)) for a, b, p in v] for c, v in lines.items()})
        df = f[1] - f[0]
        for n, (f0, tau) in QN.items():
            H2 = 1 / ((2 * np.pi * (f - f0)) ** 2 + tau ** -2) + 1 / ((2 * np.pi * (f + f0)) ** 2 + tau ** -2)
            band = (f > 20) & (f < 2000)
            rho = {tag: np.sum((H2 / out[tag])[band]) for tag in out}
            rho_floor = np.sum((H2 / floor)[band])
            print(f"  n={n}: SNR^2 loss from lines vs smooth floor: lines in {1 - rho['lines in'] / rho_floor:+.2e}, "
                  f"lines out {1 - rho['lines out'] / rho_floor:+.2e}")
            tot = rho_floor
            for c, v in lines.items():
                for a, b, p in v:
                    for pad, lab in ((0.0, "width"), (1.0, "+-1Hz")):
                        k = (f >= a - pad - df / 2) & (f <= b + pad + df / 2)
                        frac = np.sum((H2 / floor)[k]) / tot
                        print(f"    {c:12s} {a:7.2f}-{b:7.2f} Hz  {lab:6s} frac SNR^2 {frac:.2e}") if lab == "+-1Hz" or frac > 1e-4 else None
            # all line bins together
            allk = np.zeros(len(f), bool)
            for c, v in lines.items():
                for a, b, p in v:
                    allk |= (f >= a - df / 2) & (f <= b + df / 2)
            allk1 = np.zeros(len(f), bool)
            for c, v in lines.items():
                for a, b, p in v:
                    allk1 |= (f >= a - 1 - df / 2) & (f <= b + 1 + df / 2)
            print(f"  n={n}: all lines 230-340: width {np.sum((H2/floor)[allk])/tot:.2e}, +-1 Hz {np.sum((H2/floor)[allk1])/tot:.2e}")
    np.savez(SCR + "psd.npz", f=f, **{f"{i}_{t}": res[i][1][t] for i in res for t in res[i][1]},
             **{f"{i}_floor": res[i][2] for i in res})
