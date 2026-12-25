# Combine prep: transient mask and injection-calibrated leftover null (combine), 2026-12-25

Goal: before residuals are stacked across the 39 `-lvk` events, (A) mask the loud transients and (B) calibrate the
leftover test, whose p piles up near 1 at the max-L template. Branch `research/combine`. **Signal safety: nothing here
fits noise.** The mask is computed on finished residuals and only multiplies residuals handed to later statistics. The
null re-uses the saved noise fits; it only adds templates, emulates the signal fit and subtracts.

## A. Transient mask (`overtone.combine.transient_mask`, `gate_window`)

**Rule**, per detector, on the full-band whitened residual (0 Hz to Nyquist, whitened by the residual's own PSD; no
band-pass):
- **Scale.** σ = 1.4826 × MAD over the off-source samples (|t| > 30 s, 8 s from the span ends).
- **Flags.**
  - Samples with |x|/σ > 6.
  - Running means of (x/σ)² over 1/16 s and over 1 s above m_L × q_L, where m_L is that running mean's off-source
    median.
  - q_L = max(χ²_L tail at 10⁻⁷ / χ²_L median, floor). The floor is 1 for 1/16 s and 1.5 for 1 s, so
    q = 1.53 and 1.5.
  - A clean Gaussian hour gives ≈ 0.03 false flags.
- **Gates.** Each flagged stretch is widened by 0.25 s on each side. Stretches closer than 0.5 s are joined. The gate
  is zeroed, with a 0.25 s cos² (inverse-Tukey) taper on each side.
- **Merger zone, −1.0 … +0.5 s from the catalogue GPS time.**
  - Flags there are reported but never zeroed.
  - A gate whose zero region or taper would reach into the zone is clipped, so the window is exactly 1 inside it.
- **Ends.** The first and last 8 s are not flagged, because the FFT whitening wraps there.

The same window multiplies the residual everywhere: on-source, in the off-source null windows and at the injections.
It is stored per event in `data/runs/<EVENT>-lvk_mask.json`: gates, a flag table with peak |x|/σ and power, and the
fractions zeroed. `masks.py` writes it, about 10 s per event.

**What it masks** (`masks.png`, left; table in `Notebooks/catalogue.ipynb` §6):
- **Fraction zeroed.** Median 1.5 % of the span (O1/O2 0.3 %, O3 1.7 %), up to 14.9 % (GW190519 L1, a glitchy hour).
  Within ±32 s of the merger the median is 0 %.
- **The nine loud transients of the batch report are all found and gated.** GW191204_171526 H1 at −11.0…−7.7 s
  reaches 657σ here (`masks.png`, right). Its gate zeroes 30 % of the protected window. The others are outside the
  protected window:

  | event | detector | time | peak |
  |---|---|---|---|
  | GW170818 | L1 | +22.9 s | 8σ |
  | GW190512 | L1 | +3.8 s | 6σ |
  | GW190519 | H1 | −21.4 s | 12σ |
  | GW190720 | L1 | +19.9 s | power flag |
  | GW190828_065509 | L1 | +22.7 s | 7σ |
  | GW191215 | L1 | −20.3 s | 24σ |
  | GW191230 | H1 | −10.7 s | 54σ |
  | GW191230 | H1 | +28.3 s | 462σ |
  | GW200208 | H1 | +4.8 s | 11σ |

- **Three other gates reach into a protected window:**
  - GW170729 H1: 4 % of the window.
  - GW200316 L1: 8 %. A train of power flags at −31…−4 s.
  - GW190517 H1: 65 %. See "Anything odd".
- **Merger zone.** Only one flag lies in it: GW190517 H1, not zeroed.

## B. Injection-calibrated leftover null (`overtone.combine.injection_null`)

**The pipeline's own signal stage is one common amplitude refit of a fixed sample.** It has no time or parameter
fit. The fit to noise happened earlier, in the LVK choice of the max-L sample out of ~10⁵ posterior samples. So
re-running "exactly the pipeline's fit" at an injection (variant `amp`) cannot reproduce the bias. Three emulations
were run, each with 100 injections per event. The injections use the event's own template A·h_maxL, placed in
off-source leftover windows that are clear of the protected window and the gates, ≥ 1 s apart and ≥ 8 s inside the
±256 s scan:
- **`amp`**: the pipeline as it is, amplitude refit only.
- **`lin*`**: the linear-Gaussian max-L fit.
  - 400 random posterior draws are whitened with the leftover PSD. In these units a well-measured direction has
    variance ≈ 1.
  - The template moves by the injection noise's projection on span{h, the cloud's principal directions with variance
    > λ}.
  - The common time-shift direction is taken out, because the LVK likelihood is time-marginalised and the max-L
    sample's time is a conditional draw.
  - λ = 0.5 (`lin`, median 8 directions), 0.2 (`lin_02`, 12) or 0.1 (`lin_01`, 15, range 10–19). `lin_time` is
    `lin` with the time direction kept.
- **`own`**: selection. Of the 400 draws, take the one with the best amplitude-profiled likelihood at each injection,
  then refit the amplitude (30 injections per event).

The leftover statistic at each injection is the pipeline's (`_leftover_scan`, the same family, window and gated
residual). It uses the matched filter's linearity, z = z_resid − MF(fit change). The full rescan agrees to < 0.2 %
on GW191204 (`validate_linear.py`) and in a slow test. Cost: ~15 min per event, 6 workers, ~2.5 h in total.

**Results** (39 events; `pvalues.png`, `depletion.png`, `summary.json`):

| null | null median ÷ naive | on-source ρ² ÷ null median (events < 1) | KS p (uniform) | median p | min p | stacked p / Fisher |
|---|---|---|---|---|---|---|
| naive, no mask (batch) | 1 | 0.73 (35) | 8e-11 | 0.86 | 0.25 | – |
| naive, masked | 1 | 0.73 (34) | 1e-9 | 0.83 | 0.25 | 1.00 / 1.00 |
| `amp` | 0.98 | 0.77 (34) | 5e-9 | 0.83 | 0.25 | 1.00 / 1.00 |
| `own` | 0.93 | 0.80 (30) | 4e-6 | 0.80 | 0.17 | 1.00 / 1.00 |
| `lin` (λ > 0.5) | 0.85 | 0.90 (29) | 0.004 | 0.66 | 0.13 | 0.999 / 0.999 |
| `lin_02` | 0.79 | 0.96 (21) | 0.13 | 0.55 | 0.11 | 0.95 / 0.97 |
| **`lin_01`** | **0.75** | **1.03 (18)** | **0.67** | **0.46** | **0.10** | **0.74 / 0.86** |

Stacked p is `pipeline.combine_leftover` with the injection null as each event's null; Fisher is −2Σln p.
- **The amplitude refit changes nothing.** The bias is the LVK fit itself.
- **Selection among 400 draws under-fits,** as the toy in `tests/test_combine.py` predicts. The draws scatter about
  the on-source data, not about the injection.
  - The LVK max-L sample beats all 400 draws on our data in 20/39 events.
  - It is a median 4.7 above the median draw in profiled log-likelihood.
- **The linear fit calibrates once the weakly measured directions are included** (λ > 0.1: calibration splines,
  precession). With `lin_01` the 39 p are consistent with uniform: KS 0.67, 18/39 below the null median.
- **Recombined p: 0.74 stacked, 0.86 Fisher.** No sign of leftover signal under any null.
- **The deficit is local to the merger.** The median of ρ²/null median is
  - 0.73 in the on-source window,
  - 0.81 at 6–20 ms,
  - 0.91 at 20–50 ms,
  - 1.00 ± 0.02 beyond 0.1 s (`depletion.png`, left).

  This is the expected signature of subtracting a template fitted to the noise, not quieter on-source noise.
- **Loud, heavy events lose the most.** The `lin_01` null median drops to 0.6–0.7 at SNR ≳ 15.

**The asymmetry** (`asymmetry.py`). The noise models were fitted where the injections go, but not in the protected
window.
- **Measure.** The matched-filter power of the gated residual with the run's own template, at lags 0.05–0.5 s (the
  shifted template stays ≥ 96 % inside the protected window) against off-source lags.
- **Result.** R = 1.021 ± 0.011, weighted over 78 detector-events; median 1.007; per-detector scatter ±0.09.
- **Meaning.** The noise fits absorb ~2 % of the noise power in the template's directions off-source. The injection
  null is therefore ~2 % low in ρ², about 0.3 units, which makes the calibrated p slightly anti-conservative. That is
  small next to the 25 % fit effect and inside its systematic.

## Caveats

- **The calibrated null depends on the emulation.**
  - The λ threshold moves the median p from 0.66 (λ > 0.5) to 0.46 (λ > 0.1).
  - I take λ > 0.1 because it is the most complete fit the 400-draw cloud resolves. But it is also the variant that
    comes out uniform, so the choice is partly post hoc.
  - The on-source check points the other way. The run's residual keeps 40–60 % of the noise power in those
    directions (median `proj_on`/`proj_inj` 0.42 for λ > 0.5 and 0.60 for λ > 0.1), where a full LVK fit would keep
    0 %. So the linear model is not literally what LVK did; it matches the leftover statistic only in aggregate.
  - For cross-event stacking, use `lin_01` as the null and quote `lin` as the systematic bracket.
- **The PSD is estimated from the ungated residual.**
  - The mask never enters a noise estimate. That fix came after the production run.
  - Six events with > 3 % of their PSD span gated were re-run with it: GW170729, GW190408, GW190517, GW190519,
    GW200224 and GW200316.
  - GW200316's span starts 50 s before the merger (NaN crop). Its 23 s PSD stretch was 68 % gated, and its
    gated-PSD result was garbage (cloud eigenvalues ~1e29).
  - The other 33 events have ≤ 3 % of their PSD span gated (median 0.8 %) and used the gated PSD. On-source and null
    share that PSD, so their p are unaffected to first order.
- **Injections are correlated.** 100 injections in ~450 s of off-source time with templates of 2–15 s, so the
  effective null size is smaller (p resolution 0.01).
- **The mask's 1 s power window gates ±1.25 s around every loud blip,** about 2.5 s each. The O3 hours lose ~1.7 %.

## Anything odd

- **GW190517_055101 H1** is not a glitch. It is a narrow 504.7–504.9 Hz violin-mode line whose residual rises about
  20× in power (200–1000 Hz band) from −16 to +12 s, beating with a period of about 4 s. The full-band rule gates all
  of it except the merger zone. The excursion is centred on the protected window, so it may come from the resonance
  model's interpolation across the gap rather than from the instrument. It needs a look before stacking.
- **Glitchy hours.**
  - GW190519 L1 has 14.9 % of its span zeroed (76 gates).
  - 27 of 39 events have a loudest flag ≥ 300σ. All lie ≥ 28 s from the merger, except GW191204 H1 (−11 s).
- **`own` selection.** The best draw at an injection gains more likelihood over the median draw (7.6) than the run's
  max-L does on-source (4.7), yet it barely lowers the leftover ρ². The family-max statistic reacts to directions the
  full-template likelihood hardly weighs.

## Files

Code: `src/overtone/combine.py` (new), `pipeline._leftover_scan` (new `keep_at`; it returns the window centres).
Tests: `tests/test_combine.py`. Five fast tests: the mask (clean Gaussian, injected glitches, merger zone, taper) and
the signal stage (selection, linear-fit toy). One slow test: the linear update against a full scan.
Research code in `docs/research/combine/code/`:
- `runs.py`: a light run from the saved residual and states, with no strain download.
- `masks.py`, `nulls.py`, `finalise.py`, `asymmetry.py`, `analyse.py`.
- `validate_linear.py` and `add_nb.py`.

Outputs:
- `data/runs/<EVENT>-lvk_{mask.json,null.npz}`.
- `docs/research/combine/{summary.json,asymmetry.json}` and the three figures.
