# Quick look: the H1–L1 arrival-time sign (2026-12-24)

**Question.** The multi-event report says the fitted H1−L1 delay has the wrong sign for GW151226 (−0.7 ms) and
GW170104 (−2.7 ms). Are the signs really wrong? If so, is the cause cycle-skipping, the per-detector peak search, or
a convention bug? Is there a cheap fix, and what does it change for the residual at the merger?

**Primary sources (checked, arXiv PDFs).**
- GW151226, PRL 116 241103: "inferred coalescence time of 03:38:53.647 UTC at LIGO Livingston and 1.1 +0.3/−0.3 ms
  later at LIGO Hanford". So H1−L1 = **+1.1 ms**.
- GW170104, PRL 118 221101: "GW170104 arrived at Hanford ∼3 ms before Livingston" (sky annulus for a delay of
  3.0 +0.4/−0.5 ms). So H1−L1 = **−3.0 ms**. The multi-event report had this from memory as "about +3 ms", which
  was wrong.
- GW150914 (+6.9 ms) and GW170814 (+8 ms) were already in agreement. GW190521 was not checked.

**Convention.** `pipeline.py:306` defines dt = (t0_H1 + t_peak_H1) − (t0_L1 + t_peak_L1). That is absolute GPS
time, H1 minus L1. t_peak is the time of the matched-filter peak, with the template's merger at t = 0. It is not
the coalescence time, but the offset between the two is common to both detectors and cancels in the difference.
H1 and L1 share t0 in every run. There is no convention bug.

**What I tried** (`delaysign/code/scan.py`). I recomputed the complex SNR series with the run's masses and stored
PSDs, on the data with the known noise removed, and upsampled them 16×. From these:
- N(δ) = max_t |z_H(t+δ)|² + |z_L(t)|² over ±12 ms.
- The coherent sky/ψ/ι grid from the coherent quick look (6144 sky pixels): the best coherent ρ² in each 0.25 ms
  delay bin, and the posterior delay.

For GW151226 I also ran the same scan with an aligned-spin IMRPhenomD template close to the catalogue values
(14.9+8.4 M☉ detector frame, χ1z = χ2z = 0.18, taken from memory and not fitted), and with the same masses at zero
spin. `leftover.py` matched-filters the run's GW151226 residual with the spinning template.

| event | run dt | scan peak δ | coherent best δ (post. mean ± sd) | published | net ρ² at published δ (max) |
|---|---|---|---|---|---|
| GW150914 | +7.08 | +7.03 | +7.01 (7.00 ± 0.12) | +6.9 | ≈ max (610.7) |
| GW151226, run template 11+11 χ=0 | −0.73 | −0.75 | −0.78 (−0.19 ± 0.46) | +1.1 | 132.2 (148.5) |
| GW151226, 14.9+8.4 χ=0.18 | | **+0.84** | +0.83 (0.89 ± 0.18) | +1.1 | 174.8 (**176.1**) |
| GW151226, 14.9+8.4 χ=0 | | +1.14 | +1.16 | +1.1 | 47.9 (47.9): wrong template |
| GW170104 | −2.69 | −2.78 | −2.82 (−2.61 ± 0.26) | −3.0 | 194.0 (194.5) |
| GW170814 | +8.30 | +8.27 | +8.28 (8.27 ± 0.21) | +8 | ≈ max (288.3) |
| GW190521 | +2.69 | +2.72 | +2.55 (2.56 ± 1.46) | n/c | (218.3) |

![network SNR vs delay](delaysign/snr_vs_delay.png)

**Findings.**
1. **Only GW151226 is wrong; GW170104 is right.** Its −2.7 ms agrees with the paper's "Hanford ∼3 ms before
   Livingston".
2. **GW151226 is wrong because of template mismatch**, not because of the peak search or a convention bug. With
   the run's non-spinning 11+11 template, the L1 |z| envelope has two maxima 2.6 ms apart: +0.7 ms (|z| 7.54, which
   was picked) and −1.9 ms (|z| 6.0, which would give the correct sign). 2.6 ms is about one cycle at ~380 Hz, so
   this is cycle-skip-like structure in the envelope of a mismatched template. In the free-phase N(δ), the
   published delay sits on a shoulder 16 units of ρ² below the peak. With the spin template the L1 envelope has
   one peak, δ = +0.84 ms (the published value is +1.1 ± 0.3 ms), and network ρ² goes from 148.4 to **176.1
   (+27.7)**. The same masses at zero spin give only 47.9, which shows the mass–spin degeneracy. The auto search
   found 11+11 because that is the best template among non-spinning ones.
3. **Joint maximisation with physical consistency is no fix.** It is already joint (|Δt| ≤ 10 ms). Adding the sky,
   ψ and ι constraint changes nothing for two detectors: the orange and blue profiles overlap, and the coherent best
   point equals the free fit to within 0.15 ms and Δρ² < 0.6 on all five events. With H1 and L1 alone, the sky ring
   allows either sign of the delay.
4. **Effect on the residual near the merger.** For a unit-σ template scaled by its complex SNR,
   ‖d − ẑh‖² = ‖d‖² − |ẑ|². So the spinning template would remove 27.7 more units of noise-weighted signal power
   from the GW151226 protected window (about 19 % of the fitted 148). Matched-filtering the current residual with
   the spinning template gives |z| 3.15 (H1) and 3.29 (L1) at the merger, against an off-source 99.9 % quantile of
   3.8 per detector. That is a sub-threshold but coherent leftover, with network ρ² ≈ 21. For the planned residual
   stacking this is exactly the kind of merger-correlated leftover that would read as a "deviation". GW170104 and
   GW170814 lose ≤ 0.6 in ρ² at the published delay, so nothing changes there.

**Verdict: impactful, for the residual programme.** No sign or convention bug exists, and GW170104 was a false
alarm in our own report. GW151226 shows that the non-spinning template leaves about 19 % of the signal power in
the residual of a spinning, unequal-mass event, and the wrong delay is only the visible symptom.

**Next step.** Add aligned spins to the signal search: a coarse χ_eff grid, for example −0.3…0.6 in steps of 0.1
with χ1z = χ2z, on top of the auto Mc/q stage, at ~10× the grid cost. Then re-measure the leftover |z| at the merger
on all events, and use "leftover matched-filter |z| with a better template" as a standard residual check before
stacking. Also correct the GW170104 statement in docs/research/2026-12-23-multi-event.md.

Files: `docs/research/delaysign/code/{scan.py,leftover.py,fig.py}`, figure `docs/research/delaysign/snr_vs_delay.png`.
