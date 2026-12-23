import numpy as np
import pytest
from scipy.stats import binom

from overtone.core import Component, Event, Footprint, Interval, Segment, refine
from overtone.diagnostics import (coherence, footprint_check, gaussianity, report, tf_excess,
                                  whiten, whiteness)

FS = 1024.0
T = 128.0
N = int(T * FS)


def white(seed, n=N):
    return np.random.default_rng(seed).normal(size=n)


def sine_gaussian(n, fs, t_peak, f0=150.0, q=12.0, snr=20.0):
    """Burst with sum(h^2) = snr^2, i.e. matched-filter SNR `snr` in unit-variance white noise."""
    t = np.arange(n) / fs - t_peak
    tau = q / (2 * np.pi * f0)
    h = np.exp(-(t / tau) ** 2) * np.sin(2 * np.pi * f0 * t)
    return snr * h / np.sqrt(np.sum(h ** 2))


# Clean-noise thresholds, derived rather than seed-picked.
# kurtosis: SE of the excess kurtosis of n Gaussian samples is sqrt(24/n) = 0.013 for n = 131072,
#   so the 0.1 bound is ~7 sigma.
# 5-sigma tail: expected n * 5.7e-7 = 0.07; P(>3 | Poisson(0.07)) ~ 1e-6.
# tf tiles: 50 %-overlapped 0.5 s tiles, 511 x 255 = 1.3e5 tiles. Tile energy is exponential, so
#   P(E > 25 * median) = 2**-25 = 3e-8 -> 0.004 expected false tiles; the per-frequency median is
#   estimated from 511 tiles (6 % relative error), which inflates that by < 2x. P(>2 | ~0.01) ~ 1e-7.
@pytest.mark.parametrize("seed", range(3))
def test_white_noise_is_clean(seed):
    x = white(seed)
    g = gaussianity(x, FS)
    assert abs(g["excess_kurtosis"]) < 0.1
    assert g["tail_5sigma"] <= 3
    assert g["expected_tail"] == pytest.approx(0.0735, rel=0.01)   # (N - 2 s of edges) * 5.7e-7
    assert tf_excess(x, FS)["n_tiles_over"] <= 2
    assert whiteness(x, FS)["n_excess"] == 0


def test_whiten_unit_variance_of_coloured_noise():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=N))            # strongly red
    x = x - np.convolve(x, np.ones(64) / 64, "same")   # remove the slowest part
    z = whiten(x, FS)[int(2 * FS): -int(2 * FS)]
    assert z.std() == pytest.approx(1.0, abs=0.05)


def test_line_detected():
    t = np.arange(N) / FS
    x = white(10) + 0.1 * np.sin(2 * np.pi * 100.0 * t)
    assert whiteness(x, FS)["n_excess"] >= 1


def test_burst_detected():
    x = white(11) + sine_gaussian(N, FS, 60.0)
    assert tf_excess(x, FS)["n_tiles_over"] >= 1


def test_mask_excludes_samples_from_the_psd():
    # 60 % of the series is 5x louder. The median PSD then follows the loud class unless it is masked.
    x = white(12)
    n_loud = int(0.6 * N)
    x[:n_loud] *= 5
    mask = np.ones(N, dtype=bool)
    mask[:n_loud] = False
    quiet = slice(n_loud + int(4 * FS), N - int(2 * FS))
    assert whiten(x, FS, mask)[quiet].std() == pytest.approx(1.0, abs=0.05)
    assert whiten(x, FS)[quiet].std() < 0.5
    assert abs(gaussianity(x, FS, mask)["excess_kurtosis"]) < 0.1


def shared_burst(seed, delay=0.005, n=int(64 * FS)):
    rng = np.random.default_rng(seed)
    h, l = rng.normal(size=n), rng.normal(size=n)
    h += sine_gaussian(n, FS, 32.0)
    l += sine_gaussian(n, FS, 32.0 + delay)
    return h, l


@pytest.mark.parametrize("seed", range(3))
def test_coherence_finds_shared_burst(seed):
    h, l = shared_burst(seed)
    out = coherence(h, l, FS, t_center=32.0)
    assert out["p_value"] < 0.01          # beats all 200 background windows: p = 1/201
    assert out["stat"] > 0.2


def test_coherence_independent_noise_p_values_are_uniform():
    # Under the null the p-value is uniform, so any single draw fails "p > 0.05" 5 % of the time.
    # Test the rate instead: with 40 independent trials the count of p <= 0.05 is Binomial(40, 0.05)
    # (slightly conservative: p-values are discrete), and exceeding k has probability < 1e-5.
    n_trial = 40
    k = int(binom.isf(1e-5, n_trial, 0.05))
    n = int(32 * FS)
    p = [coherence(white(100 + i, n), white(200 + i, n), FS, t_center=16.0)["p_value"]
         for i in range(n_trial)]
    assert sum(np.array(p) <= 0.05) <= k


# --------------------------------------------------------------------------- report / footprint_check
class Line(Component):
    """Noise component: fits and removes one sinusoid of fixed frequency."""
    name = "line100"
    version = "1"
    kind = "noise"

    def footprint(self, ifo):
        return Footprint(bands=((95.0, 105.0),))

    def fit(self, segment, previous=None):
        m = segment.fit_mask()
        t = segment.times
        A = np.stack([np.sin(2 * np.pi * 100 * t), np.cos(2 * np.pi * 100 * t)], axis=1)
        return np.linalg.lstsq(A[m], segment.data[m], rcond=None)[0]

    def template(self, state, segment):
        t = segment.times
        return state[0] * np.sin(2 * np.pi * 100 * t) + state[1] * np.cos(2 * np.pi * 100 * t)


class Nothing(Line):
    """A noise component with the same footprint that removes nothing."""
    name = "nothing"

    def fit(self, segment, previous=None):
        return np.zeros(2)


def make_dec(components):
    fs, n = 1024.0, int(64 * 1024.0)
    t = np.arange(n) / fs
    segs = {}
    for k, ifo in enumerate(("H1", "L1")):
        x = white(300 + k, n) + 0.3 * np.sin(2 * np.pi * 100 * t + 1.0)
        x[int(40 * fs): int(42 * fs)] += sine_gaussian(n, fs, 41.0, snr=30.0)[int(40 * fs): int(42 * fs)]
        segs[ifo] = Segment(x, fs, 1000.0, ifo, "test", masks=(Interval(1039.0, 1043.0),))
    return refine(Event("test", 1041.0, segs), components, max_passes=2)


def test_report_shows_the_line_removed_and_the_protected_burst():
    df = report(make_dec([Line()]))
    fit = df[df.window == "fit"].set_index(["ifo", "stage"])
    assert len(df) == 2 * 3 * 2
    for ifo in ("H1", "L1"):
        assert fit.loc[(ifo, "raw"), "n_excess"] >= 1
        assert fit.loc[(ifo, "residual"), "n_excess"] == 0
        assert fit.loc[(ifo, "known noise removed"), "n_excess"] == 0
    prot = df[df.window == "protected"]
    assert (prot.n_tiles_over >= 1).all()
    assert (fit.n_tiles_over <= 2).all()


def test_footprint_check_flags_a_line_the_component_left_behind():
    dec = make_dec([Line(), Nothing()])
    out = footprint_check(dec)
    assert out.empty                                   # Line removed it; nothing remains

    dec = make_dec([Nothing()])
    out = footprint_check(dec)
    assert set(out.ifo) == {"H1", "L1"}
    assert (out.component == "nothing").all()
    assert (out.f.sub(100).abs() < 0.2).all()
    assert (out.excess_after > 5).all()
