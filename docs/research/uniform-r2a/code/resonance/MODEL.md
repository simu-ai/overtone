---
name: resonance
stage: research
kind: noise
version: 0.1 (prototype; lives in docs/research/uniform-r2a/code/resonance, not in src/)
---

# Resonance model (draft)

## Source (physics)
Narrow lines that are mechanical resonances driven by broadband forces: suspension violin modes (fibre modes of
the test masses ~500 Hz and harmonics ~1000/1500/2000 Hz, beam-splitter violins ~300 and ~600 Hz) and
unidentified stochastic narrow lines (H1 27.72 Hz, 28.21 Hz, 40.94/41.01 Hz and 46.09 Hz, with Q ≈ 1.4–1.9·10⁴ and FWHM 0.6–3 mHz; L1 27.90 Hz, FWHM 1.4 mHz).
A damped harmonic oscillator driven by white force noise has a Lorentzian line: centre f_j, full width at half
maximum gamma_j = 1/(pi tau_j), stationary power sigma_j^2. The violin modes on GW150914 are better described as
a **coherent carrier plus a Lorentzian pedestal**: the carrier's amplitude is constant to ~1 % over the hour (a
rung-up high-Q mode, tau >> 1 h), and 10⁻⁵–10⁻³ of the mode's power sits in a pedestal 0.01–10 mHz wide (amplitude /
phase noise of the mode, i.e. carrier times a stochastic complex factor). Through the DARM loop every
displacement line is also modulated by the sensing-gain wobble: A (1 + c g(t)), c ≈ 1 above 300 Hz (measured on the loud violins: |c| 0.96 on H1, 1.08 on L1).

## Model
Per band (a "cluster" of m modes in f_lo..f_hi): complex envelope y_k at fsd Hz (root-raised-cosine extraction,
roll-off 0.3, so white noise stays white; fsd = smallest power of two with span <= 0.7 fsd, >= 1 Hz),
normalised by sqrt(2 S) with S the floor next to the band:

    y_k = h_k sum_j a_{j,k} + e_k,   e ~ CN(0, R),   h_k = 1 + c g(t_k)  (kinds ending in "g"; else h = 1)

- kind **L**: a_j = complex AR(1): a_{j,k} = rho_j e^{i omega_j} a_{j,k-1} + w, Var w = sigma_j^2 (1 - rho_j^2),
  rho_j = exp(-pi gamma_j / fsd), omega_j = 2 pi (f_j - fc) / fsd.
- kind **C**: a_j = carrier (rho = 1, no drive, prior variance 10 x mean |y|^2) + Lorentzian pedestal at the
  same f_j.
- kind **F** / **Fg**: fixed sinusoids, optionally x (1 + c g). Fg with c from the shared-cause gate is the
  "fixed amplitude x gain" option. On GW150914 it loses held-out to C/Cg on 129 of 132 bands.
Template: Re[ scale * RTS-smoothed (h sum_j a_j)(t) * exp(2 pi i fc t) ], synthesised with the same
root-raised-cosine (band-limited to fc +- 0.65 fsd).

## Parameters
Settings: `bands` {ifo: ((f_lo, f_hi, kind), ...)}, `max_modes` 8, `dll` 15 (log-likelihood gain to add a
mode), `fade` 0.5 s, `guard` 8 (envelope samples within guard/fsd + 1 s of a faded sample are missing),
`sweeps` 3 (sweep 0: fixed sinusoids in every band; sweep 1: greedy build of the band's kind with the other bands removed; sweep 2+: refit), `gain_aware` True (then `requires = ("response",)`).
State: `ResonanceState.bands` = list of `BandState` (lo, hi, j0, fsd, scale, fit: ClusterFit(kind, nu, gamma,
power, R, c, ll), envelope (smoothed, normalised), variance (posterior variance of the envelope)).
The template needs only the state.

## Fitting method
1. Protected samples and the first/last sample are zeroed with a 0.5 s raised-cosine fade (`fade_gaps`); one
   rfft of the faded data.
2. Per band: envelope by root-raised-cosine; samples within the guard of any faded sample are missing (the
   Kalman makes no update there).
3. Modes: Welch (Blackman-Harris, 1024 s) candidate peaks; greedy ML building (start from the strongest, add the
   next candidate if the exact Kalman log-likelihood rises by > `dll`).
4. Hyperparameters (nu_j, log gamma_j, log sigma_j^2, log R, c) by L-BFGS-B on the exact Kalman likelihood;
   the gradient is a central difference computed in ONE batched filter pass (B = 2p + 1 problems).
   R is bounded to [0.5, 2] x the local white level (median/ln 2 of the flat-part periodogram on the longest
   clean stretch), gamma to [0.06/T, 0.05 Hz]; carrier/fixed centres to +-1.5/T after refinement on the full DTFT.
5. RTS smoother -> envelope and its posterior variance; inside the protected window and the guard they are the
   prediction from both sides.
6. Backfitting: sweep 0 fits fixed sinusoids only (a broad pedestal fitted first would absorb a neighbouring
   band's line). In later sweeps each band is refitted on rfft(w (x - all templates)) + its own previous template,
   i.e. with the other bands removed and its own prediction in-painted into the gap (no hole-edge leakage);
   this depends on unprotected samples only.

Signal safety: nothing after step 1 reads a protected sample, so a hard-edged x1000 burst inside the window
leaves the hyperparameters, the smoothed states (inside and outside the window) and the template bit-identical
(unit test on synthetic data; on the real H1 hour, `s4_inject.py`).

## Evidence
`docs/research/2026-12-24-uniform-r2a.md` (held-out removal per band and kind, metric before/after, injection).

## Known limits
- Pedestal bandwidths above ~0.1 Hz (H1 179.2 Hz, the L1 60 Hz AM sidebands) are not lines: out of scope.
- The guard (9 s at fsd = 1) plus the 5 s window is a ~23 s prediction gap: for tau ~ 100 s lines the window
  template has a posterior std ~ 50 % of the line amplitude (kept in the state, small in SNR terms).
- Exact Kalman cost grows with fsd x m^2. All 69 H1 bands take ~10 min per production pass on 3 cores; the
  three default low-frequency H1 bands take ~1 min.
- Outside the window the smoother leaves a Wiener notch in a stochastic line's core (residual < white level).
  A PSD for the signal analysis must not be estimated naively from this residual in the resonance bands.
- Cg is circular for the response component's own reference violin modes; use C there.
- Bands are set per run from a census: violin amplitudes differ by orders of magnitude between epochs.
- Bands containing a tracked mains harmonic are left to the mains model.

## References
docs/research/2026-12-24-uniform-r1.md, docs/research/2026-12-24-gain-track.md,
docs/research/2026-12-23-residual-lines.md
