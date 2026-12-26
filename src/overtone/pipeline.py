"""The smart-filters pipeline as one call per event, and a per-event summary of the finished run.

Two configurations (``config``):

Signal (``signal``, :func:`signal_choice`): in the generic configuration a catalogued event with an LVK PE file
(overtone.data.PE_FILES) gets the LVK posterior sample's waveform (overtone.models.external_signal, max-L, one
common amplitude refit), other events our own search (signal v1.3); the summary then compares the two templates
(:func:`template_comparison`) and can marginalise the leftover check over the posterior (:func:`posterior_leftover`,
:func:`combine_leftover` across events). Research: docs/research/2026-12-24-lvk-signal.md.

- ``"generic"`` (default): no per-event or per-run tuning. Every line list comes from the data or a run catalogue,
  every model is gated for presence: response reference lines from the violin census, mains tracked only where the
  60 Hz line is strong enough (presence gate), calibration lines from the observing run's catalogue with a
  presence gate, the resonance census over 15-2040 Hz with no fixed bands and its exclusions built from the mains,
  calibration and comb states, the signal's auto mass search, and a protected window scaled with the catalogue
  chirp mass (decided before any fit). Research: docs/research/2026-12-23-multi-event.md ("generic configuration").
- ``"gw150914"``: the ``Notebooks/smart_filters.ipynb`` configuration (component order, the resonance census over
  the violin regions excluding the calibration footprint, the O1 line lists), with the auto mass search; the mains
  and calibration presence gates switched off (their v1.3 / v1.1 behaviour).

The summary metrics are the notebooks' own definitions (smart_filters.ipynb sections 3c, 4, 6, 7;
smart_filters_gallery.ipynb section 2).
"""
from __future__ import annotations

import time
import warnings

import numpy as np

NAMES = ("response", "mains", "calibration", "comb", "resonance", "signal")
BANDS = ((15, 60), (60, 300), (300, 1000), (1000, 2000))

#: GWTC-2.1-confident medians from the GWOSC event API (source frame; detector frame = source x (1 + z)); dt_ms: the
#: H1 - L1 arrival time from the discovery papers (docs/research/2026-12-24-delaysign.md)
PUBLISHED = {
    "GW150914": dict(m1=34.6, m2=30.0, z=0.10, snr=26.0, chi_eff=-0.04, dt_ms=6.9),
    "GW151226": dict(m1=14.2, m2=7.5, z=0.10, snr=12.7, chi_eff=0.20, dt_ms=1.1),
    "GW170104": dict(m1=28.7, m2=20.8, z=0.22, snr=13.8, chi_eff=-0.04, dt_ms=-3.0),
    "GW170814": dict(m1=30.9, m2=24.9, z=0.13, snr=17.7, chi_eff=0.08, dt_ms=8.0),
    "GW190412": dict(m1=27.7, m2=9.0, z=0.15, snr=19.8, chi_eff=0.21),
    "GW190521": dict(m1=98.4, m2=57.2, z=0.56, snr=14.3, chi_eff=-0.14),
    # batch 2026-12-25 (GWTC-2.1-confident / GWTC-3-confident medians, GWOSC event API)
    "GW151012": dict(m1=24.8, m2=13.6, z=0.2, snr=9.3, chi_eff=0.12),
    "GW170729": dict(m1=54.7, m2=30.2, z=0.44, snr=10.7, chi_eff=0.29),
    "GW170809": dict(m1=34.1, m2=24.2, z=0.21, snr=12.8, chi_eff=0.07),
    "GW170818": dict(m1=34.8, m2=27.6, z=0.21, snr=12.0, chi_eff=-0.06),
    "GW170823": dict(m1=38.3, m2=29.0, z=0.36, snr=12.2, chi_eff=0.05),
    "GW190408_181802": dict(m1=24.8, m2=18.5, z=0.29, snr=14.6, chi_eff=-0.03),
    "GW190421_213856": dict(m1=42.0, m2=32.0, z=0.45, snr=10.7, chi_eff=-0.1),
    "GW190512_180714": dict(m1=23.2, m2=12.5, z=0.28, snr=12.7, chi_eff=0.02),
    "GW190517_055101": dict(m1=39.2, m2=24.0, z=0.33, snr=10.8, chi_eff=0.49),
    "GW190519_153544": dict(m1=65.1, m2=40.8, z=0.45, snr=15.9, chi_eff=0.33),
    "GW190521_074359": dict(m1=43.4, m2=33.4, z=0.21, snr=25.9, chi_eff=0.1),
    "GW190602_175927": dict(m1=71.8, m2=44.8, z=0.49, snr=13.2, chi_eff=0.12),
    "GW190706_222641": dict(m1=74.0, m2=39.4, z=0.6, snr=13.4, chi_eff=0.28),
    "GW190707_093326": dict(m1=12.1, m2=7.9, z=0.17, snr=13.1, chi_eff=-0.04),
    "GW190720_000836": dict(m1=14.2, m2=7.5, z=0.16, snr=10.9, chi_eff=0.19),
    "GW190727_060333": dict(m1=38.9, m2=30.2, z=0.52, snr=11.7, chi_eff=0.09),
    "GW190728_064510": dict(m1=12.5, m2=8.0, z=0.18, snr=13.1, chi_eff=0.13),
    "GW190828_063405": dict(m1=31.9, m2=25.8, z=0.38, snr=16.5, chi_eff=0.15),
    "GW190828_065509": dict(m1=23.7, m2=10.4, z=0.29, snr=10.2, chi_eff=0.05),
    "GW190915_235702": dict(m1=32.6, m2=24.5, z=0.32, snr=13.1, chi_eff=-0.03),
    "GW191129_134029": dict(m1=10.7, m2=6.7, z=0.16, snr=13.1, chi_eff=0.06),
    "GW191204_171526": dict(m1=11.7, m2=8.4, z=0.13, snr=17.4, chi_eff=0.16),
    "GW191215_223052": dict(m1=24.9, m2=18.1, z=0.35, snr=11.2, chi_eff=-0.04),
    "GW191222_033537": dict(m1=45.1, m2=34.7, z=0.51, snr=12.5, chi_eff=-0.04),
    "GW191230_180458": dict(m1=49.4, m2=37.0, z=0.69, snr=10.4, chi_eff=-0.05),
    "GW200128_022011": dict(m1=42.2, m2=32.6, z=0.56, snr=10.6, chi_eff=0.12),
    "GW200202_154313": dict(m1=10.1, m2=7.3, z=0.09, snr=10.8, chi_eff=0.04),
    "GW200208_130117": dict(m1=37.7, m2=27.4, z=0.4, snr=10.8, chi_eff=-0.07),
    "GW200219_094415": dict(m1=37.5, m2=27.9, z=0.57, snr=10.7, chi_eff=-0.08),
    "GW200224_222234": dict(m1=40.0, m2=32.7, z=0.32, snr=20.0, chi_eff=0.1),
    "GW200225_060421": dict(m1=19.3, m2=14.0, z=0.22, snr=12.5, chi_eff=-0.12),
    "GW200311_115853": dict(m1=34.2, m2=27.7, z=0.23, snr=17.8, chi_eff=-0.02),
    "GW200316_215756": dict(m1=13.1, m2=7.8, z=0.22, snr=10.3, chi_eff=0.13),
    # batch2 2026-12-26 (GWTC-2.1/3 confident BBH at network SNR 8-10, GWTC-4.0 O4a BBH with an XPHM PE analysis)
    "GW190413_052954": dict(m1=33.7, m2=24.2, z=0.56, snr=9.0, chi_eff=-0.04),
    "GW190426_190642": dict(m1=105.5, m2=76.0, z=0.73, snr=8.7, chi_eff=0.23),
    "GW190514_065416": dict(m1=40.9, m2=28.4, z=0.64, snr=8.0, chi_eff=-0.08),
    "GW190527_092055": dict(m1=35.6, m2=22.2, z=0.44, snr=8.0, chi_eff=0.1),
    "GW190725_174728": dict(m1=11.8, m2=6.3, z=0.2, snr=9.1, chi_eff=-0.04),
    "GW190731_140936": dict(m1=41.8, m2=29.0, z=0.56, snr=8.8, chi_eff=0.07),
    "GW190805_211137": dict(m1=46.2, m2=30.6, z=0.92, snr=8.1, chi_eff=0.37),
    "GW190916_200658": dict(m1=43.8, m2=23.3, z=0.77, snr=8.1, chi_eff=0.2),
    "GW190926_050336": dict(m1=41.1, m2=20.4, z=0.55, snr=8.1, chi_eff=-0.02),
    "GW191103_012549": dict(m1=11.8, m2=7.9, z=0.2, snr=8.9, chi_eff=0.21),
    "GW191126_115259": dict(m1=12.1, m2=8.3, z=0.3, snr=8.3, chi_eff=0.21),
    "GW191204_110529": dict(m1=27.3, m2=19.2, z=0.34, snr=8.9, chi_eff=0.05),
    "GW200216_220804": dict(m1=51.0, m2=30.0, z=0.63, snr=8.1, chi_eff=0.1),
    "GW200220_124850": dict(m1=38.9, m2=27.9, z=0.66, snr=8.5, chi_eff=-0.07),
    "GW230601_224134": dict(m1=64.0, m2=44.0, z=0.6, snr=13.4, chi_eff=-0.03),
    "GW230605_065343": dict(m1=17.4, m2=11.0, z=0.21, snr=11.4, chi_eff=0.06),
    "GW230606_004305": dict(m1=37.6, m2=25.7, z=0.48, snr=11.1, chi_eff=-0.11),
    "GW230608_205047": dict(m1=48.0, m2=31.0, z=0.58, snr=10.2, chi_eff=0.04),
    "GW230609_064958": dict(m1=35.4, m2=25.2, z=0.56, snr=10.6, chi_eff=-0.14),
    "GW230624_113103": dict(m1=27.1, m2=16.1, z=0.35, snr=11.4, chi_eff=0.17),
    "GW230627_015337": dict(m1=8.4, m2=5.74, z=0.07, snr=28.7, chi_eff=0.02),
    "GW230628_231200": dict(m1=32.5, m2=27.0, z=0.4, snr=16.4, chi_eff=-0.01),
    "GW230630_125806": dict(m1=51.0, m2=33.0, z=0.83, snr=9.0, chi_eff=0.18),
    "GW230630_234532": dict(m1=10.0, m2=6.6, z=0.21, snr=9.9, chi_eff=-0.04),
    "GW230702_185453": dict(m1=40.0, m2=18.0, z=0.44, snr=10.1, chi_eff=0.05),
    "GW230704_021211": dict(m1=32.6, m2=20.0, z=0.47, snr=9.4, chi_eff=-0.01),
    "GW230704_212616": dict(m1=89.0, m2=50.0, z=1.06, snr=8.7, chi_eff=0.27),
    "GW230706_104333": dict(m1=16.3, m2=11.5, z=0.35, snr=9.2, chi_eff=0.19),
    "GW230707_124047": dict(m1=46.1, m2=36.3, z=0.71, snr=11.9, chi_eff=-0.05),
    "GW230708_053705": dict(m1=29.1, m2=22.7, z=0.55, snr=8.9, chi_eff=0.06),
    "GW230708_230935": dict(m1=64.0, m2=40.0, z=0.59, snr=10.0, chi_eff=0.01),
    "GW230709_122727": dict(m1=45.0, m2=30.0, z=0.74, snr=10.2, chi_eff=0.08),
    "GW230712_090405": dict(m1=32.0, m2=12.5, z=0.37, snr=9.5, chi_eff=-0.02),
    "GW230723_101834": dict(m1=16.6, m2=10.6, z=0.3, snr=10.1, chi_eff=-0.18),
    "GW230726_002940": dict(m1=35.6, m2=27.9, z=0.37, snr=10.5, chi_eff=-0.02),
    "GW230729_082317": dict(m1=12.3, m2=7.6, z=0.31, snr=9.5, chi_eff=0.12),
    "GW230731_215307": dict(m1=10.3, m2=7.9, z=0.22, snr=12.2, chi_eff=-0.05),
    "GW230803_033412": dict(m1=44.0, m2=29.0, z=0.78, snr=9.4, chi_eff=0.07),
    "GW230805_034249": dict(m1=32.2, m2=22.6, z=0.58, snr=9.5, chi_eff=0.06),
    "GW230806_204041": dict(m1=51.0, m2=35.0, z=0.84, snr=9.4, chi_eff=0.08),
    "GW230811_032116": dict(m1=35.4, m2=22.3, z=0.38, snr=13.6, chi_eff=0.03),
    "GW230814_061920": dict(m1=69.0, m2=42.0, z=0.64, snr=11.2, chi_eff=0.07),
    "GW230814_230901": dict(m1=33.7, m2=28.2, z=0.06, snr=43.0, chi_eff=-0.01),
    "GW230819_171910": dict(m1=70.0, m2=35.0, z=0.66, snr=9.9, chi_eff=-0.04),
    "GW230820_212515": dict(m1=62.0, m2=34.0, z=0.65, snr=9.3, chi_eff=0.21),
    "GW230824_033047": dict(m1=53.0, m2=36.0, z=0.74, snr=11.1, chi_eff=-0.01),
    "GW230825_041334": dict(m1=44.0, m2=27.2, z=0.76, snr=8.8, chi_eff=0.29),
    "GW230831_015414": dict(m1=42.0, m2=30.0, z=0.77, snr=8.6, chi_eff=0.04),
    "GW230904_051013": dict(m1=10.6, m2=7.1, z=0.2, snr=10.5, chi_eff=0.05),
    "GW230911_195324": dict(m1=33.9, m2=21.6, z=0.26, snr=11.1, chi_eff=-0.02),
    "GW230914_111401": dict(m1=60.0, m2=37.0, z=0.47, snr=17.2, chi_eff=0.12),
    "GW230919_215712": dict(m1=27.3, m2=21.4, z=0.25, snr=16.8, chi_eff=0.18),
    "GW230920_071124": dict(m1=32.4, m2=23.8, z=0.49, snr=11.1, chi_eff=None),
    "GW230922_020344": dict(m1=39.3, m2=29.2, z=0.31, snr=13.4, chi_eff=0.03),
    "GW230922_040658": dict(m1=76.0, m2=51.0, z=0.96, snr=12.5, chi_eff=0.31),
    "GW230924_124453": dict(m1=28.8, m2=23.2, z=0.42, snr=13.5, chi_eff=0.02),
    "GW230927_043729": dict(m1=35.0, m2=27.1, z=0.55, snr=12.1, chi_eff=0.01),
    "GW230927_153832": dict(m1=21.7, m2=16.6, z=0.23, snr=20.3, chi_eff=0.03),
    "GW230928_215827": dict(m1=54.0, m2=29.0, z=0.77, snr=10.5, chi_eff=0.4),
    "GW230930_110730": dict(m1=34.5, m2=24.4, z=0.76, snr=9.0, chi_eff=0.02),
    "GW231001_140220": dict(m1=76.0, m2=41.0, z=0.7, snr=11.5, chi_eff=-0.04),
    "GW231004_232346": dict(m1=64.0, m2=35.0, z=0.7, snr=8.9, chi_eff=-0.04),
    "GW231005_021030": dict(m1=84.0, m2=50.0, z=0.93, snr=10.4, chi_eff=0.1),
    "GW231005_091549": dict(m1=28.8, m2=21.2, z=0.62, snr=11.0, chi_eff=-0.03),
    "GW231008_142521": dict(m1=45.0, m2=25.6, z=0.51, snr=9.3, chi_eff=-0.01),
    "GW231014_040532": dict(m1=20.6, m2=14.7, z=0.42, snr=9.0, chi_eff=0.18),
    "GW231018_233037": dict(m1=11.6, m2=7.3, z=0.29, snr=9.1, chi_eff=0.01),
    "GW231020_142947": dict(m1=12.0, m2=7.4, z=0.24, snr=12.0, chi_eff=0.14),
    "GW231028_153006": dict(m1=94.0, m2=59.0, z=0.68, snr=22.4, chi_eff=0.45),
    "GW231102_071736": dict(m1=61.0, m2=42.0, z=0.63, snr=15.6, chi_eff=0.06),
    "GW231104_133418": dict(m1=12.2, m2=8.6, z=0.28, snr=11.8, chi_eff=0.14),
    "GW231108_125142": dict(m1=23.2, m2=17.4, z=0.37, snr=12.6, chi_eff=-0.08),
    "GW231110_040320": dict(m1=19.4, m2=12.6, z=0.35, snr=11.5, chi_eff=0.17),
    "GW231113_122623": dict(m1=39.8, m2=26.4, z=0.56, snr=8.6, chi_eff=0.33),
    "GW231113_200417": dict(m1=11.6, m2=7.4, z=0.23, snr=10.5, chi_eff=0.13),
    "GW231114_043211": dict(m1=22.8, m2=8.2, z=0.26, snr=10.0, chi_eff=0.08),
    "GW231118_005626": dict(m1=20.0, m2=10.8, z=0.39, snr=10.7, chi_eff=0.38),
    "GW231118_071402": dict(m1=43.0, m2=29.0, z=0.69, snr=9.2, chi_eff=0.12),
    "GW231118_090602": dict(m1=12.9, m2=7.4, z=0.26, snr=11.0, chi_eff=0.08),
    "GW231119_075248": dict(m1=49.0, m2=33.0, z=0.99, snr=8.3, chi_eff=None),
    "GW231123_135430": dict(m1=137.0, m2=101.0, z=0.4, snr=21.8, chi_eff=0.32),
    "GW231127_165300": dict(m1=45.0, m2=28.0, z=0.71, snr=9.9, chi_eff=0.05),
    "GW231129_081745": dict(m1=45.0, m2=23.8, z=0.62, snr=9.4, chi_eff=0.03),
    "GW231206_233134": dict(m1=35.6, m2=28.2, z=0.54, snr=12.8, chi_eff=-0.08),
    "GW231206_233901": dict(m1=37.6, m2=28.5, z=0.28, snr=21.9, chi_eff=-0.05),
    "GW231213_111417": dict(m1=35.6, m2=27.2, z=0.65, snr=10.4, chi_eff=0.06),
    "GW231221_135041": dict(m1=47.0, m2=29.0, z=0.72, snr=10.0, chi_eff=0.01),
    "GW231223_032836": dict(m1=46.0, m2=31.0, z=0.67, snr=10.2, chi_eff=-0.16),
    "GW231223_075055": dict(m1=11.9, m2=6.8, z=0.19, snr=9.4, chi_eff=0.07),
    "GW231223_202619": dict(m1=11.1, m2=8.3, z=0.18, snr=10.0, chi_eff=0.1),
    "GW231224_024321": dict(m1=9.3, m2=7.31, z=0.19, snr=14.0, chi_eff=-0.01),
    "GW231226_101520": dict(m1=40.2, m2=35.1, z=0.23, snr=34.7, chi_eff=-0.08),
    "GW231230_170116": dict(m1=53.0, m2=35.0, z=0.87, snr=8.2, chi_eff=-0.18),
    "GW231231_154016": dict(m1=22.5, m2=17.2, z=0.21, snr=13.4, chi_eff=-0.03),
    "GW240104_164932": dict(m1=42.3, m2=32.2, z=0.35, snr=14.8, chi_eff=0.09),
    "GW240107_013215": dict(m1=59.0, m2=33.0, z=0.88, snr=9.6, chi_eff=0.32),
}


GENERIC_CENSUS = ((15.0, 2040.0),)


def settings_for(config: str = "generic", workers: int = 8, drop: tuple[str, ...] = ()) -> dict:
    """Per-component settings of a configuration (see the module docstring)."""
    from overtone.core import registry
    if config == "gw150914":
        footprint = {ifo: registry.get("calibration")().footprint(ifo).bands for ifo in ("H1", "L1")}
        return {"resonance": {"census": True, "workers": workers, "exclude": footprint},
                "mains": {"presence": None}, "calibration": {"presence_alpha": None},
                "signal": {"mass_grid": "auto"}}
    if config != "generic":
        raise ValueError(f"unknown configuration {config!r}")
    from overtone.models.calibration.model import catalogue
    from overtone.models.resonance.model import VIOLIN_REGIONS
    # comb teeth never fitted: the violin families, and +-10 mHz around every catalogue calibration line of any run
    comb_exclude = {ifo: tuple(VIOLIN_REGIONS) + tuple((f - 0.01, f + 0.01) for f in catalogue(ifo, None))
                    for ifo in ("H1", "L1")}
    return {"response": {"reference_lines": "census"},
            "comb": {"combs": {}, "search": {}, "exclude": comb_exclude},
            "calibration": {"frequencies": "auto"},
            "resonance": {"census": True, "workers": workers, "bands": {}, "census_regions": GENERIC_CENSUS,
                          "census_max_group": 0.6,
                          "exclude_from": tuple(n for n in ("mains", "calibration", "comb") if n not in drop)},
            "signal": {"mass_grid": "auto"}}


SIGNAL_CHOICES = ("auto", "lvk", "ours")


def signal_choice(name: str | None, config: str = "generic", signal: str = "auto") -> str:
    """The signal component of a run: ``"external_signal"`` (the LVK posterior sample, overtone.models.
    external_signal) or ``"signal"`` (our search, v1.3). ``signal`` "auto": generic configuration, the LVK sample for
    an event with a PE file in the registry (overtone.data.PE_FILES), else our search; gw150914 configuration, our
    search. "lvk" / "ours" force the choice."""
    from overtone.data import PE_FILES
    if signal not in SIGNAL_CHOICES:
        raise ValueError(f"signal must be one of {SIGNAL_CHOICES}, not {signal!r}")
    if signal == "lvk":
        if name not in PE_FILES:
            raise ValueError(f"{name}: no PE file registered (overtone.data.PE_FILES)")
        return "external_signal"
    if signal == "ours" or config != "generic":
        return "signal"
    return "external_signal" if name in PE_FILES else "signal"


def components(workers: int = 8, drop: tuple[str, ...] = (), config: str = "generic", name: str | None = None,
               signal: str = "auto"):
    """The six components in their configuration's settings; ``drop``: names left out (variant runs only). The
    signal slot holds :func:`signal_choice`'s component (the LVK sample needs the event ``name``)."""
    from overtone.core import registry
    settings = settings_for(config, workers, drop)
    out = []
    for n in NAMES:
        if n in drop:
            continue
        if n == "signal" and signal_choice(name, config, signal) == "external_signal":
            out.append(registry.get("external_signal")({"event": name}))
        else:
            out.append(registry.get(n)(settings.get(n)))
    return out


def signal_of(dec):
    """(signal component, its states) of a decomposition: the component of kind "signal" (``signal`` or
    ``external_signal``)."""
    comp = next(c for c in dec.components if c.kind == "signal")
    return comp, dec.states[comp.name]


def catalogue_chirp_mass(name: str) -> float | None:
    """Detector-frame chirp mass from the catalogue (PUBLISHED), or None for an unknown event."""
    from overtone.models.signal.model import chirp_mass
    pub = PUBLISHED.get(name)
    return None if pub is None else chirp_mass(pub["m1"], pub["m2"]) * (1 + pub["z"])


def protect_for(name: str, config: str = "generic") -> tuple[float, float]:
    """The protected window of ``name``: generic, scaled with the catalogue chirp mass (signal.protect_window);
    gw150914, the fixed -4 ... +1 s."""
    from overtone.models.signal.model import protect_window
    if config == "gw150914":
        return (-4.0, 1.0)
    mc = catalogue_chirp_mass(name)
    if mc is None:
        warnings.warn(f"{name}: no catalogue chirp mass; protected window for the lightest auto-search binary")
    return protect_window(mc)


def run(name: str, max_passes: int = 4, workers: int = 8, verbose: bool = True, drop: tuple[str, ...] = (),
        config: str = "generic", signal: str = "auto"):
    """Load ``name`` (cropping NaN gaps), refine, and return (decomposition, info dict with timings and warnings).
    ``signal``: see :func:`signal_choice`."""
    from overtone.core import refine
    from overtone.data import load_event

    t_start = time.perf_counter()
    protect = protect_for(name, config)
    try:
        event, cropped = load_event(name, protect=protect), False
    except ValueError as err:                       # NaNs inside the span: longest clean span around the merger
        if verbose:
            print(f"{name}: {err}; cropping")
        event, cropped = load_event(name, protect=protect, crop_nans=True), True
    t_load = time.perf_counter() - t_start
    comps = components(workers, drop, config, name, signal)
    for c in comps:                                 # the signal's data window covers the protected window
        if c.kind == "signal":
            w0, w1 = c.settings["window"]
            c.settings["window"] = (min(w0, protect[0] - 8.0), w1)
    fit_seconds = {c.name: [] for c in comps}
    for c in comps:
        def timed(ev, previous=None, context=None, _fit=c.fit_event, _name=c.name):
            t = time.perf_counter()
            out = _fit(ev, previous, context) if context is not None else _fit(ev, previous)
            fit_seconds[_name].append(time.perf_counter() - t)
            return out
        c.fit_event = timed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
        t = time.perf_counter()
        dec = refine(event, comps, max_passes=max_passes,
                     callback=(lambda r: print(f"pass {r.index}: {r.seconds:5.1f} s", flush=True)) if verbose else None)
        t_fit = time.perf_counter() - t
    seg = event.segments["H1"]
    info = {"event": name, "gps": event.gps, "t0": seg.t0, "duration": seg.duration, "cropped": cropped,
            "dropped": list(drop), "config": config,
            "signal_model": next((c.name for c in comps if c.kind == "signal"), None), "protect": list(protect), "load_seconds": t_load, "fit_seconds": t_fit, "passes": len(dec.history), "converged": bool(dec.converged),
            "component_seconds": {k: float(np.sum(v)) for k, v in fit_seconds.items()},
            "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught
                                if "swiglal" not in str(w.message)})}
    return dec, info


# ---------------------------------------------------------------- metrics (the notebooks' definitions)

def psd64(x, seg, gps, t_skip=30.0):
    """64 s Hann, half-overlap, median-averaged PSD leaving out +-t_skip around the merger (smart_filters 3c)."""
    from scipy.signal._spectral_py import _median_bias
    n = int(64 * seg.fs)
    w = np.hanning(n)
    norm = seg.fs * (w ** 2).sum()
    tm = gps - seg.t0
    P = [2 * np.abs(np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)) ** 2 / norm
         for s in range(0, seg.n - n + 1, n // 2)
         if not (s + n > (tm - t_skip) * seg.fs and s < (tm + t_skip) * seg.fs)]
    return np.fft.rfftfreq(n, 1 / seg.fs), np.median(P, axis=0) / _median_bias(len(P))


def bns_range(f, P, fmin=10.0, m1=1.4, m2=1.4):
    """BNS inspiral range [Mpc]: SNR 8, Newtonian, sky-averaged, no cosmology (smart_filters 3c)."""
    G, c, Ms, Mpc = 6.674e-11, 2.998e8, 1.989e30, 3.0857e22
    M, mc = (m1 + m2) * Ms, (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * Ms
    s = (f >= fmin) & (f <= c ** 3 / (6 ** 1.5 * np.pi * G * M))
    A = np.sqrt(5 / 24) * np.pi ** (-2 / 3) * (G * mc / c ** 3) ** (5 / 6) * c
    return float(np.sqrt(4 * (f[1] - f[0]) * np.sum(A ** 2 * f[s] ** (-7 / 3) / P[s])) / 8 / 2.2648 / Mpc)


def cells64(x, fs, t_c, seconds=64.0):
    """64 s x 1/64 Hz Hann cells over the 4 Hz time-independent reference (gallery, uniformity metric)."""
    from scipy.ndimage import median_filter
    n = int(seconds * fs)
    m = len(x) // n
    w = np.hanning(n)
    P = np.array([np.abs(np.fft.rfft(x[i * n:(i + 1) * n] * w)) ** 2 for i in range(m)]) * 2 / (fs * np.sum(w ** 2))
    t = (np.arange(m) + 0.5) * seconds
    good = (t + seconds / 2 < t_c - 30) | (t - seconds / 2 > t_c + 30)
    f = np.fft.rfftfreq(n, 1 / fs)
    S = median_filter(np.median(P[good], axis=0) / np.log(2), size=int(4.0 / (f[1] - f[0])) | 1, mode="nearest")
    return f, P[good] / np.where(S > 0, S, np.inf)


def coloured_noise(x, fs, seed=0, seconds=64.0):
    """Gaussian noise with x's smooth (4 Hz running-median) PSD (gallery, uniformity null)."""
    from scipy.ndimage import median_filter
    nn, n = int(seconds * fs), len(x)
    w = np.hanning(nn)
    P = np.array([np.abs(np.fft.rfft(x[i * nn:(i + 1) * nn] * w)) ** 2 for i in range(n // nn)]) * 2 / (fs * np.sum(w ** 2))
    f = np.fft.rfftfreq(nn, 1 / fs)
    S = median_filter(np.median(P, axis=0) / np.log(2), size=int(4.0 / (f[1] - f[0])) | 1, mode="nearest")
    fN = np.fft.rfftfreq(n, 1 / fs)
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal(len(fN)) + 1j * rng.standard_normal(len(fN))) * np.sqrt(np.interp(fN, f, S) * fs * n / 4)
    X[0] = 0
    return np.fft.irfft(X, n)


def uniformity(dec):
    """Per ifo, band and series (raw, residual, Gaussian null): hour-mean excess [Hz-eq], significant 1/64 Hz bins
    (hour mean z > 1.75) and the z > 10 cell rate over its Gaussian expectation e^-10."""
    event = dec.event
    rows = []
    for ifo, seg in event.segments.items():
        t_c = event.gps - seg.t0
        res = dec.residual(ifo)
        for label, x in (("raw", seg.data), ("residual", res), ("null", coloured_noise(res, seg.fs))):
            f, Z = cells64(x, seg.fs, t_c)
            df = f[1] - f[0]
            for lo, hi in BANDS:
                k = (f >= lo) & (f < hi)
                zm = Z[:, k].mean(axis=0)
                rows.append({"ifo": ifo, "band": f"{lo}-{hi}", "data": label,
                             "excess_hz_eq": float(np.sum(zm - 1) * df), "significant_bins": int(np.sum(zm > 1.75)),
                             "z10_ratio": float(np.mean(Z[:, k] > 10) / np.exp(-10))})
    return rows


def whitened(xs, fs, mask, band=(30, 350)):
    """Whiten every array in xs with the 4 s median-Welch ASD of xs[0] over mask, then band-pass (smart_filters 6)."""
    from scipy.signal import welch
    from overtone.dsp import bandlimit
    nper = int(4 * fs)
    f, p = welch(xs[0][mask], fs=fs, nperseg=nper, noverlap=nper // 2, average="median")
    n = len(xs[0])
    s = np.interp(np.fft.rfftfreq(n, 1 / fs), f, p)
    return [bandlimit(np.fft.irfft(np.fft.rfft(x) / np.sqrt(s * fs / 2), n), fs, *band) for x in xs]


def merger_checks(dec, window=(-0.3, 0.1)):
    """Residual at the merger: projection of the whitened residual on the whitened template over ``window`` (as a
    fraction of the template: 0 = all signal taken, -1 = none), and the H1-L1 coherence statistic and p-value of
    the strain with known noise removed and of the residual (smart_filters 7)."""
    from overtone.diagnostics import coherence
    event = dec.event
    out = {}
    for ifo, seg in event.segments.items():
        clean = seg.data - dec.known_noise(ifo)
        r, m = whitened([clean, dec.residual(ifo), dec.signal(ifo)], seg.fs, seg.fit_mask())[1:]
        t = seg.t0 + seg.times - event.gps
        k = (t >= window[0]) & (t <= window[1])
        out[f"projection_{ifo}"] = float(np.sum(r[k] * m[k]) / np.sum(m[k] ** 2))
    fs = event.segments["H1"].fs
    t_c = event.gps - event.segments["H1"].t0
    for label, xs in (("known_noise_removed", [event.segments[i].data - dec.known_noise(i) for i in ("H1", "L1")]),
                      ("residual", [dec.residual(i) for i in ("H1", "L1")])):
        c = coherence(*xs, fs, t_c)
        out[f"coherence_{label}"] = float(c["stat"])
        out[f"coherence_p_{label}"] = float(c["p_value"])
    return out


#: the leftover check's template family: chirp mass x factor of the fitted one, mass ratio, aligned spin (plus the
#: fitted point). Wide in q and chi because they are degenerate with each other (a mismatched fit sits elsewhere).
LEFTOVER_FAMILY = ((0.97, 1.0, 1.03), (1.0, 0.75, 0.55, 0.4, 0.25), (-0.2, 0.0, 0.2, 0.4, 0.6))


def _family_points(sig, family):
    from overtone.models.signal.model import _masses, chirp_mass
    ref = next(iter(sig.values()))
    m1, m2, chi = ref.m1, ref.m2, float(getattr(ref, "chi", 0.0))
    mc = chirp_mass(m1, m2)
    points = {(m1, m2, chi)}
    for fm in family[0]:
        for qq in family[1]:
            for cc in family[2]:
                points.add(_masses(mc * fm, qq) + (float(cc),))
    return sorted(points)


def _leftover_scan(dec, residuals=None, half=256.0, window=0.005, family=LEFTOVER_FAMILY, keep=False, keep_at=(),
                   psd_residuals=None):
    """The leftover check's scan (see :func:`leftover`). ``residuals``: {ifo: array} instead of dec.residual.
    ``keep``: also return, per template, the complex z of each detector on the on-source block +- 2 max_delay
    (the input of :func:`posterior_leftover`'s linear update). ``keep_at``: window indices whose blocks are kept
    the same way (``kept_at``: {window: [per template {ifo: z}]}; overtone.combine.injection_null).
    ``psd_residuals``: {ifo: array} to estimate the PSD from instead of the scanned residuals (e.g. the ungated
    residual when the scanned one is gated)."""
    from dataclasses import replace
    from pycbc.filter import sigma
    from overtone.models.signal.model import _condition, _series, chirp_mass, inband_duration
    from scipy.ndimage import maximum_filter1d
    event = dec.event
    comp, sig = signal_of(dec)
    ifos = list(event.segments)
    points = _family_points(sig, family)
    data, psds = {}, {}
    for ifo, seg in event.segments.items():
        r = dec.residual(ifo) if residuals is None else residuals[ifo]
        rseg = replace(seg, data=r)
        data[ifo] = _condition(_series(rseg, event.gps - half, event.gps + half))
        pseg = rseg if psd_residuals is None else replace(seg, data=psd_residuals[ifo])
        psds[ifo] = comp._psd(pseg, event.gps, data[ifo].delta_f, len(data[ifo]) // 2 + 1)
    starts = {float(d.start_time) for d in data.values()}
    lens = {len(d) for d in data.values()}
    if len(starts) > 1 or len(lens) > 1:
        raise ValueError("leftover: the detectors' residual spans differ")
    dt = float(data[ifos[0]].delta_t)
    hd = int(np.floor(comp.settings["max_delay"] / dt + 1e-9))
    nw = int(round(2 * window / dt))                    # samples per window
    t_on = float(np.mean([event.segments[i].t0 + sig[i].t_peak for i in ifos]))
    zmax = {ifo: None for ifo in ifos}
    netmax = None
    used, longest = [], 0.0
    t_first = None
    kept, sigmas = [], []
    kept_at = {int(w): [] for w in keep_at}
    for m_1, m_2, c in points:
        try:
            snrs = comp._snr(m_1, m_2, data, psds, c)
        except (RuntimeError, ValueError):
            continue
        used.append((m_1, m_2, c))
        longest = max(longest, inband_duration(chirp_mass(m_1, m_2), comp.settings["f_lower"]))
        a = {i: np.abs(z.numpy()) for i, (z, _) in snrs.items()}
        t0 = float(snrs[ifos[0]][0].start_time)
        if t_first is None:                             # window grid: one window centred on t_on
            t_first = t0
            k0 = int(round((t_on - t0) / dt)) - nw // 2
            k0 = k0 % nw
            nb = (len(a[ifos[0]]) - k0) // nw
            on = int(np.argmin(np.abs(t_first + (k0 + nw * (np.arange(nb) + 0.5)) * dt - t_on)))
            j0 = k0 + on * nw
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
        for w in kept_at:
            j = k0 + int(w) * nw
            kept_at[w].append({i: snrs[i][0].numpy()[j - 2 * hd:j + nw + 2 * hd].copy() for i in ifos})
        if keep or kept_at:
            if keep:
                kept.append({i: snrs[i][0].numpy()[sl].copy() for i in ifos})
            sigmas.append({i: float(sigma(snrs[i][1], psd=psds[i], low_frequency_cutoff=comp.settings["f_lower"]))
                           for i in ifos})
    if not used:
        raise ValueError("leftover: no template of the family could be generated")
    centres = t_first + (k0 + nw * (np.arange(nb) + 0.5)) * dt
    prot = [m for seg in event.segments.values() for m in seg.masks if m.purpose == "protected"]
    p0 = min(m.start for m in prot) if prot else event.gps - 4
    p1 = max(m.end for m in prot) if prot else event.gps + 1
    # a window at T uses data [T - template duration, T + 1 s]; keep the protected window and the wrapped
    # filter start (one template duration after the first valid sample) out of it
    clear = ((centres + window + 1.0 < p0) | (centres - window - longest - 1.0 > p1)) & \
            (centres - window - longest - 1.0 > t_first)
    null = np.flatnonzero(clear)
    scan = {"ifos": ifos, "netmax": netmax, "zmax": zmax, "on": on, "null": null, "used": used, "psds": psds,
            "dt": dt, "hd": hd, "nw": nw, "comp": comp, "centres": centres, "t_on": t_on, "longest": longest,
            "protected": (p0, p1)}
    if keep or kept_at:
        scan.update(kept=kept, sigmas=sigmas, t_slice0=t_first + (j0 - 2 * hd) * dt, kept_at=kept_at)
    return scan


def _pval(x, null):
    return float((1 + np.sum(null >= x)) / (1 + len(null)))


def leftover(dec, half=256.0, window=0.005, family=LEFTOVER_FAMILY, residuals=None):
    """Signal left in the residual at the merger: matched-filter each residual (+-``half`` s around the merger) with a
    template family about the fitted point, and compare with the same statistic at off-source times.

    Statistics, each maximised over the family and over a time window: per detector, max |z| within ``window`` +
    max_delay of the time; network, max over t of |z_ref(t)|^2 + max_{|dt| <= max_delay} |z_other(t + dt)|^2 within
    ``window`` (the signal model's joint statistic). On-source: the window about the fitted merger (mean of the
    detectors' fitted peaks). Null: the same statistic in every non-overlapping window whose template support stays
    clear of the protected window. p = (1 + #null >= observed) / (1 + n_null). The PSD is the residual's own
    (the signal model's ``_psd`` on the residual: 512 s before the protected window). ``residuals``: {ifo: array}
    to check instead of the run's residual (e.g. another signal template subtracted)."""
    s = _leftover_scan(dec, residuals, half, window, family)
    netmax, zmax, on, null = s["netmax"], s["zmax"], s["on"], s["null"]
    out = {"leftover_family": len(s["used"]), "leftover_null_n": int(len(null)),
           "leftover_rho2": float(netmax[on]),
           "leftover_p": _pval(netmax[on], netmax[null]),
           "leftover_rho2_null_q99": float(np.quantile(netmax[null], 0.99)),
           "leftover_rho2_null_median": float(np.median(netmax[null]))}
    for i in s["ifos"]:
        out[f"leftover_z_{i}"] = float(zmax[i][on])
        out[f"leftover_p_{i}"] = _pval(zmax[i][on], zmax[i][null])
        out[f"leftover_z_null_q99_{i}"] = float(np.quantile(zmax[i][null], 0.99))
    return out


def posterior_leftover(dec, n=100, seed=7, half=256.0, window=0.005, family=LEFTOVER_FAMILY, arrays=False):
    """The leftover check marginalised over the LVK posterior: for ``n`` random posterior draws k (seeded), the
    statistic of the residual with draw k's waveform h_k subtracted (as given, no amplitude refit: each draw carries
    its own distance) instead of the run's A h_maxL.

    Linearity shortcut: r_k = r_run + (A h_run - h_k), and h lives only inside the protected window, so the null
    (windows clear of it) is the run's and z_k(t) = z_run(t) + MF(A h_run - h_k)(t) on the on-source block. The
    second term is filtered on a short span (the protected window +- 3 s, >= 64 s) with the run's residual PSD
    interpolated to it and rescaled to the full-span template norm (it is a few SNR units, so the interpolation
    error is negligible; checked against a full :func:`leftover` per draw, ``residuals=``).

    Returns the distribution summary: per detector and network the median p, the 10/90 % quantiles and the fraction
    p < 0.05; ``rho2_mean`` (the posterior-averaged network rho^2) and its p against the run's null (the null of the
    averaged statistic: h_k is zero off-source), the null's median/IQR-sigma (standardisation for the cross-event
    combination, :func:`combine_leftover`); with ``arrays`` also the per-draw rows and the null rho^2 array."""
    from dataclasses import replace
    from pycbc.filter import matched_filter, sigma
    from pycbc.psd import interpolate
    from scipy.ndimage import maximum_filter1d
    from overtone.models.external_signal import pe
    from overtone.models.signal.model import _condition, _series
    comp, sig = signal_of(dec)
    if comp.name != "external_signal":
        raise ValueError("posterior_leftover: the run's signal is not the LVK template")
    event = dec.event
    scan = _leftover_scan(dec, None, half, window, family, keep=True)
    ifos, used, base, short = scan["ifos"], scan["used"], scan["kept"], scan["sigmas"]
    hd, nw, dt, on, null = scan["hd"], scan["nw"], scan["dt"], scan["on"], scan["null"]
    null_net = scan["netmax"][null]
    null_z = {i: scan["zmax"][i][null] for i in ifos}
    samples, meta = comp._samples(event)
    run_k = next(iter(sig.values())).sample
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(samples), min(n, len(samples)), replace=False)
    f_lower = comp.settings["f_lower"]

    def stat(zs):
        net_best, z_best = 0.0, {i: 0.0 for i in ifos}
        inner = slice(2 * hd, 2 * hd + nw)
        for k in range(len(used)):
            a = {i: np.abs(zs[i][k]) for i in ifos}
            net = a[ifos[0]] ** 2
            for i in ifos[1:]:
                net = net + maximum_filter1d(a[i] ** 2, 2 * hd + 1, mode="constant", cval=0.0)
            net_best = max(net_best, float(net[inner].max()))
            for i in ifos:
                z_best[i] = max(z_best[i], float(maximum_filter1d(a[i], 2 * hd + 1, mode="constant", cval=0.0)[inner].max()))
        return net_best, z_best

    run_rho2, run_z = stat({i: [b[i] for b in base] for i in ifos})
    rows, tpl_cache, psd_s = [], {}, {}
    for k in draws:
        p = samples[k]
        zs = {i: [] for i in ifos}
        for ifo, seg in event.segments.items():
            hk, _ = comp.strain(p, meta, seg)
            prot = [m for m in seg.masks if m.purpose == "protected"]
            a, b = min(m.start for m in prot), max(m.end for m in prot)
            dts = _condition(_series(replace(seg, data=dec.templates[comp.name][ifo] - hk), min(a - 3, b + 3 - 68),
                                     b + 3))
            if ifo not in psd_s:
                psd_s[ifo] = interpolate(scan["psds"][ifo], dts.delta_f, length=len(dts) // 2 + 1)
            off = int(round((scan["t_slice0"] - float(dts.start_time)) / dt))
            for j, (m1, m2, c) in enumerate(used):
                key = (m1, m2, c, len(dts))
                if key not in tpl_cache:
                    tpl_cache[key] = comp._template(m1, m2, dts, c)
                tpl = tpl_cache[key]
                if (key, ifo) not in tpl_cache:
                    tpl_cache[(key, ifo)] = float(sigma(tpl, psd=psd_s[ifo], low_frequency_cutoff=f_lower))
                s_short = tpl_cache[(key, ifo)]
                zd = matched_filter(tpl, dts, psd=psd_s[ifo], low_frequency_cutoff=f_lower).numpy()
                zd = zd * s_short / short[j][ifo]
                zs[ifo].append(base[j][ifo] + zd[off:off + len(base[j][ifo])])
        r2, z = stat(zs)
        rows.append({"sample": int(k), "rho2": r2, "p": _pval(r2, null_net),
                     **{f"z_{i}": z[i] for i in ifos}, **{f"p_{i}": _pval(z[i], null_z[i]) for i in ifos}})
    q25, q50, q75 = np.quantile(null_net, (0.25, 0.5, 0.75))
    rho2 = np.array([r["rho2"] for r in rows])
    out = {"n": len(rows), "seed": seed, "run_sample": int(run_k), "run_rho2": run_rho2,
           "run_p": _pval(run_rho2, null_net), "rho2_mean": float(rho2.mean()),
           "rho2_q10_q50_q90": [float(x) for x in np.quantile(rho2, (0.1, 0.5, 0.9))],
           "p_rho2_mean": _pval(float(rho2.mean()), null_net),
           "null_n": int(len(null)), "null_median": float(q50), "null_sigma_iqr": float((q75 - q25) / 1.349),
           "null_q99": float(np.quantile(null_net, 0.99))}
    for key in ["p"] + [f"p_{i}" for i in ifos]:
        v = np.array([r[key] for r in rows])
        name = "net" if key == "p" else key[2:]
        out[f"p_median_{name}"] = float(np.median(v))
        out[f"p_q10_q90_{name}"] = [float(x) for x in np.quantile(v, (0.1, 0.9))]
        out[f"p_frac_below_0.05_{name}"] = float(np.mean(v < 0.05))
    for i in ifos:
        out[f"run_z_{i}"] = run_z[i]
        out[f"z_median_{i}"] = float(np.median([r[f"z_{i}"] for r in rows]))
    if arrays:
        out["rows"] = rows
        out["null_rho2"] = null_net
    return out


def combine_leftover(events: dict, nmc=20000, seed=1):
    """Cross-event combination of the posterior-marginalised leftover. ``events``: {name: {"rho2_mean": x,
    "null_rho2": array}} (from :func:`posterior_leftover` with ``arrays``). Per event the posterior-averaged rho^2 is
    standardised by its off-source null (median, IQR-sigma). Stacked: the mean over events, against a Monte Carlo
    null drawing one off-source window per event (docs/research/lowbump/code/analyse.py's stacked()). Fisher:
    -2 sum ln p_e against chi^2 with 2 N_events dof (p_e: the averaged rho^2 against its null)."""
    from scipy.stats import chi2
    rng = np.random.default_rng(seed)
    on, null, ps = [], np.zeros(nmc), []
    per = {}
    for name, e in events.items():
        o = np.asarray(e["null_rho2"], dtype=float)
        med = np.median(o)
        sig = (np.percentile(o, 75) - np.percentile(o, 25)) / 1.349
        x = (e["rho2_mean"] - med) / sig
        on.append(x)
        null += (o[rng.integers(0, len(o), nmc)] - med) / sig
        p = _pval(e["rho2_mean"], o)
        ps.append(p)
        per[name] = {"z": float(x), "p": p}
    null /= len(events)
    obs = float(np.mean(on))
    return {"per_event": per, "stacked_z_mean": obs, "stacked_p": float((1 + np.sum(null >= obs)) / (1 + nmc)),
            "fisher_p": float(chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps))), "n_events": len(events)}


def _inner(seg, gps, window, psd, f_lower, d, h):
    """(Re<d,h>, |h|) over the signal's conditioned ``window`` (GPS offsets) of two segment-length arrays."""
    from dataclasses import replace
    from pycbc.filter import matched_filter, sigma
    from overtone.models.signal.model import _condition, _series
    ds = _condition(_series(replace(seg, data=d), gps + window[0], gps + window[1]))
    hs = _condition(_series(replace(seg, data=h), gps + window[0], gps + window[1]))
    s = float(sigma(hs, psd=psd, low_frequency_cutoff=f_lower))
    z0 = complex(matched_filter(hs, ds, psd=psd, low_frequency_cutoff=f_lower)[0])
    return z0.real * s, s


def template_comparison(dec, ours=None):
    """The LVK template (the run's external_signal) against our own search (signal v1.3, generic settings, the same
    data window) fitted to the same cleaned data (strain minus the run's noise templates). Per detector: the time-
    and phase-maximised match of the two templates and the SNR of their difference (on the run's signal PSD); and
    for each template the signal power removed, sum over detectors of 2<d,h> - <h,h> (rho^2 units): how much the
    residual's energy goes down. ``removed_gap`` = LVK - ours. ``ours``: precomputed states of our search."""
    from dataclasses import replace
    from pycbc.filter import match, sigma
    from overtone.core import registry
    from overtone.models.signal.model import _condition, _series
    comp, sig = signal_of(dec)
    if comp.name != "external_signal":
        raise ValueError("template_comparison: the run's signal is not the LVK template")
    event = dec.event
    w = comp.settings["window"]
    f_lower = comp.settings["f_lower"]
    clean = {ifo: seg.data - dec.known_noise(ifo) for ifo, seg in event.segments.items()}
    mine = registry.get("signal")({**settings_for("generic")["signal"], "window": w})
    if ours is None:
        ours = mine.fit_event(event.with_data(clean))
    first = ours["H1"]
    out = {"ours_m1": float(first.m1), "ours_m2": float(first.m2), "ours_chi": float(first.chi),
           "removed_lvk": 0.0, "removed_ours": 0.0}
    for ifo, seg in event.segments.items():
        psd = sig[ifo].psd
        h_l, h_o = dec.templates[comp.name][ifo], mine.template(ours[ifo], seg)
        for key, h in (("lvk", h_l), ("ours", h_o)):
            dh, s = _inner(seg, event.gps, w, psd, f_lower, clean[ifo], h)
            out[f"removed_{key}_{ifo}"] = 2 * dh - s ** 2
            out[f"removed_{key}"] += 2 * dh - s ** 2
        a, b = (_condition(_series(replace(seg, data=x), event.gps + w[0], event.gps + w[1])) for x in (h_o, h_l))
        out[f"match_{ifo}"] = float(match(a, b, psd=psd, low_frequency_cutoff=f_lower)[0])
        dd = _condition(_series(replace(seg, data=h_o - h_l), event.gps + w[0], event.gps + w[1]))
        out[f"diff_snr_{ifo}"] = float(sigma(dd, psd=psd, low_frequency_cutoff=f_lower))
        out[f"ours_snr_{ifo}"] = float(abs(ours[ifo].snr))
        out[f"ours_t_peak_{ifo}"] = float(seg.t0 + ours[ifo].t_peak)
    out["ours_network_snr"] = float(np.hypot(out["ours_snr_H1"], out["ours_snr_L1"]))
    out["removed_gap"] = out["removed_lvk"] - out["removed_ours"]
    return out


def components_found(dec):
    """What each component found, per ifo (compact, JSON-able)."""
    from overtone.diagnostics import response_summary
    from overtone.dsp import line_excess
    event = dec.event
    out = {}
    resp = response_summary(dec)
    for ifo, seg in event.segments.items():
        d = {}
        r = resp[resp.ifo == ifo].iloc[0]
        d["response"] = {"lines": [round(f, 3) for f in r["lines"]], "g_rms": float(r["g_rms"]),
                         "g_merger": float(r["g_merger"])}
        ms = dec.states["mains"][ifo] if "mains" in dec.states else None
        params = getattr(ms, "params", {}) or {}
        env = params.get("envelope", {}) or {}
        d["mains"] = {"harmonics": [int(n) for n in getattr(ms, "harmonics", ())],
                      "presence": params.get("presence"),
                      "extra_harmonics": sorted(int(h.n) for h in params.get("extra", [])),
                      "envelope": {str(n): sorted((v or {}).get("params", {}) or {}) for n, v in env.items()}}
        raw, res = seg.data, dec.residual(ifo)
        d["calibration"] = [{"f": round(l.frequency, 4), "amp": float(abs(l.amplitude)),
                             "present": bool(getattr(l, "present", True)),
                             "presence_z": float(getattr(l, "presence_z", float("nan"))),
                             "gated": bool(l.gate is not None and l.gate.passed),
                             "excess_raw": float(line_excess(raw, seg.fs, l.frequency)),
                             "excess_residual": float(line_excess(res, seg.fs, l.frequency))}
                            for l in dec.states["calibration"][ifo].lines]
        d["comb"] = [{"name": c.name, "present": bool(c.present), "teeth": int(len(c.k)),
                      "stack_z": float(c.stack_z) if c.stack_z is not None else None}
                     for c in dec.states["comb"][ifo].combs]
        st = dec.states["resonance"][ifo]
        T = st.n / st.fs
        d["resonance_fixed"] = [{"band": f"{b.lo:.2f}-{b.hi:.2f}",
                                 "modes": [round(float(b.j0 / T + v), 4) for v in b.fit.nu] if b.fit else [],
                                 "power_hz_eq": [round(float(p), 3) for p in b.fit.power] if b.fit else []}
                                for b in st.bands if b.source == "setting"]
        c = st.census
        cb = [b for b in st.bands if b.source == "census"]
        d["resonance_census"] = {"bands_found": len(c.bands) if c else 0, "bands_fitted": len(cb),
                                 "with_modes": sum(b.fit is not None for b in cb),
                                 "modes": sum(len(b.fit.nu) for b in cb if b.fit is not None)}
        out[ifo] = d
    return out


def summarise(dec, info=None, compare: bool = True, posterior: int = 0):
    """The per-event summary (JSON-able dict). With the LVK signal (external_signal): ``compare`` adds
    :func:`template_comparison` (our own search on the same cleaned data), ``posterior`` > 0 the posterior-
    marginalised leftover over that many draws (:func:`posterior_leftover`, its distribution summary under
    "leftover_posterior"; its rows and null array under "_posterior_arrays", for the caller to store and drop)."""
    from overtone.diagnostics import line_spectrum, report
    event = dec.event
    out = dict(info or {})
    out["event"] = event.name
    # sensitivity
    for ifo, seg in event.segments.items():
        f, P0 = psd64(seg.data, seg, event.gps)
        _, P1 = psd64(dec.residual(ifo), seg, event.gps)
        out[f"bns_raw_{ifo}"], out[f"bns_residual_{ifo}"] = bns_range(f, P0), bns_range(f, P1)
    # signal
    comp, sig = signal_of(dec)
    out["signal_model"] = comp.name
    for ifo, s in sig.items():
        out[f"snr_{ifo}"] = float(abs(s.snr))
        out[f"t_peak_{ifo}"] = float(event.segments[ifo].t0 + s.t_peak)
    out["m1_det"], out["m2_det"] = float(sig["H1"].m1), float(sig["H1"].m2)
    out["chi"] = float(getattr(sig["H1"], "chi", 0.0))
    out["network_snr"] = float(np.hypot(abs(sig["H1"].snr), abs(sig["L1"].snr)))
    out["dt_ms"] = float(1e3 * (sig["H1"].t_peak + event.segments["H1"].t0 - sig["L1"].t_peak - event.segments["L1"].t0))
    pub = PUBLISHED.get(event.name)
    if pub:
        out["published"] = {**pub, "m1_det": pub["m1"] * (1 + pub["z"]), "m2_det": pub["m2"] * (1 + pub["z"])}
    if comp.name == "external_signal":
        first = sig["H1"]
        out["signal_provenance"] = dict(first.provenance)
        out["signal_amplitude"] = float(first.amplitude)
        out["signal_removed"] = float(sum(s.removed for s in sig.values()))
        out["signal_lost"] = {ifo: float(s.lost) for ifo, s in sig.items()}
        if compare:
            out["template_comparison"] = template_comparison(dec)
    out.update(merger_checks(dec))
    out.update(leftover(dec))
    if posterior and comp.name == "external_signal":
        pl = posterior_leftover(dec, n=posterior, arrays=True)
        out["_posterior_arrays"] = {"rows": pl.pop("rows"), "null_rho2": pl.pop("null_rho2")}
        out["leftover_posterior"] = pl
    # lines and Gaussianity
    rep = report(dec)
    out["report"] = rep.replace({np.nan: None}).to_dict(orient="records")
    for ifo, seg in event.segments.items():
        spec = line_spectrum(dec.residual(ifo)[seg.fit_mask()], seg.fs, fftlength=16.0)
        spec = spec[(spec.f >= 20) & (spec.f <= 2000)]
        top = spec.loc[spec.ratio.idxmax()]
        out[f"top_line_{ifo}"] = {"f": float(top.f), "ratio": float(top.ratio)}
    out["uniformity"] = uniformity(dec)
    out["components"] = components_found(dec)
    return out


# ---------------------------------------------------------------- full-band whitened residual (stacking input)

def residual_psd(dec, ifo, seconds=4.0):
    """PSD of the residual itself: median Welch (``seconds`` Hann segments, half overlap) over the unprotected
    samples only (segments touching the protected window are dropped). Returns (f, psd)."""
    seg = dec.event.segments[ifo]
    return median_psd(dec.residual(ifo), seg.fit_mask(), seg.fs, seconds)


def median_psd(x, ok, fs, seconds=4.0):
    """Median Welch PSD of ``x`` (``seconds`` Hann segments, half overlap) over the segments lying wholly inside
    ``ok`` (bool per sample). Returns (f, psd)."""
    from scipy.signal._spectral_py import _median_bias
    n = int(seconds * fs)
    w = np.hanning(n)
    norm = fs * (w ** 2).sum()
    P = [2 * np.abs(np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)) ** 2 / norm
         for s in range(0, len(x) - n + 1, n // 2) if ok[s:s + n].all()]
    return np.fft.rfftfreq(n, 1 / fs), np.median(P, axis=0) / _median_bias(len(P))


def whiten_full(x, fs, f, psd):
    """Whiten ``x`` (whole segment, one FFT) by ``psd`` interpolated to its frequencies: 0 Hz to Nyquist, no band-pass.
    White noise of PSD ``psd`` comes out with unit variance per sample."""
    n = len(x)
    s = np.interp(np.fft.rfftfreq(n, 1 / fs), f, psd)
    X = np.fft.rfft(x) / np.sqrt(s * fs / 2)
    X[0] = 0.0
    return np.fft.irfft(X, n)


def whitened_residual(dec, half=32.0):
    """Full-band whitened residual, template and known-noise-removed strain, +-``half`` s around the merger, per
    ifo, all whitened by the residual's own PSD (protected window excluded). JSON-free dict of arrays."""
    event = dec.event
    out = {"gps": event.gps, "event": event.name}
    for ifo, seg in event.segments.items():
        f, P = residual_psd(dec, ifo)
        t = seg.t0 + seg.times - event.gps
        k = np.abs(t) <= half
        res = whiten_full(dec.residual(ifo), seg.fs, f, P)
        out[f"{ifo}_residual_full"] = res          # kept whole for the statistics below; cropped on save
        out[f"{ifo}_t"] = t
        out[f"{ifo}_k"] = k
        out[f"{ifo}_template"] = whiten_full(dec.signal(ifo), seg.fs, f, P)
        out[f"{ifo}_clean"] = whiten_full(seg.data - dec.known_noise(ifo), seg.fs, f, P)
        out[f"{ifo}_asd_f"], out[f"{ifo}_asd"] = f, np.sqrt(P)
        out["fs"] = seg.fs
    return out


FULL_BANDS = ((0, 15), (15, 60), (60, 300), (300, 1000), (1000, 1700), (1700, 2048))


def fullband_stats(dec, wr=None):
    """Flatness and Gaussianity of the whitened full-band residual per ifo. Off-source: the hour outside +-30 s of
    the merger and 8 s from the ends; on-source: -0.5 ... +0.2 s. Flatness: mean whitened PSD (4 s median Welch over
    the off-source hour, and 4 s mean Welch over +-32 s without the protected window) per band; 1 = white."""
    from scipy.signal import welch
    from scipy.stats import kurtosis
    wr = wr or whitened_residual(dec)
    fs = wr["fs"]
    out = {}
    for ifo, seg in dec.event.segments.items():
        x, t = wr[f"{ifo}_residual_full"], wr[f"{ifo}_t"]
        off = (np.abs(t) > 30) & (seg.times > 8) & (seg.times < seg.duration - 8)
        on = (t >= -0.5) & (t <= 0.2)
        near = (np.abs(t) <= 32) & seg.fit_mask()
        d = {"std_off": float(np.std(x[off])), "kurtosis_off": float(kurtosis(x[off])),
             "frac_5sigma_off": float(np.mean(np.abs(x[off]) > 5)), "expected_5sigma": 5.733e-7,
             "std_on": float(np.std(x[on])), "kurtosis_on": float(kurtosis(x[on])),
             "max_abs_on": float(np.max(np.abs(x[on]))), "std_near": float(np.std(x[near]))}
        nper = int(4 * fs)
        # off-source: contiguous runs, median Welch per 4 s segment of the masked series (segments with a gap skipped)
        segs = [x[s:s + nper] for s in range(0, len(x) - nper + 1, nper // 2) if off[s:s + nper].all()]
        w = np.hanning(nper)
        P = np.median([np.abs(np.fft.rfft(s * w)) ** 2 for s in segs], axis=0) * 2 / (fs * (w ** 2).sum()) / np.log(2) * (fs / 2)
        f = np.fft.rfftfreq(nper, 1 / fs)
        segs_n = [x[s:s + nper] for s in range(0, len(x) - nper + 1, nper // 2) if near[s:s + nper].all()]
        Pn = np.mean([np.abs(np.fft.rfft(s * w)) ** 2 for s in segs_n], axis=0) * 2 / (fs * (w ** 2).sum()) * (fs / 2)
        for lo, hi in FULL_BANDS:
            k = (f >= max(lo, 0.5)) & (f < hi)
            d[f"flat_off_{lo}-{hi}"] = float(np.mean(P[k]))
            d[f"flat_near_{lo}-{hi}"] = float(np.mean(Pn[k]))
        out[ifo] = d
    return out


def save_whitened(dec, path, wr=None):
    """Save the +-32 s whitened full-band residual (and template, known-noise-removed strain, ASD, fs) as npz."""
    wr = wr or whitened_residual(dec)
    arrays = {"gps": wr["gps"], "fs": wr["fs"], "event": wr["event"]}
    for ifo in dec.event.segments:
        k = wr[f"{ifo}_k"]
        arrays[f"{ifo}_t"] = wr[f"{ifo}_t"][k]
        arrays[f"{ifo}_residual"] = wr[f"{ifo}_residual_full"][k]
        arrays[f"{ifo}_template"] = wr[f"{ifo}_template"][k]
        arrays[f"{ifo}_clean"] = wr[f"{ifo}_clean"][k]
        arrays[f"{ifo}_asd_f"], arrays[f"{ifo}_asd"] = wr[f"{ifo}_asd_f"], wr[f"{ifo}_asd"]
    np.savez_compressed(path, **arrays)


# ---------------------------------------------------------------- compact full-span residual (cross-event analyses)

def save_residual(dec, path):
    """Save what a residual analysis needs, without the run pickle: per ifo, over the whole analysed span, the residual
    and the known-noise-removed strain (data - known noise) as float32, the signal template as float32 over its
    non-zero support only (``{ifo}_template_start``: its first sample), the fit mask (bit-packed) and the residual's
    own PSD (:func:`residual_psd`, float64); plus t0, fs, gps, event. :func:`load_residual` restores full arrays."""
    event = dec.event
    arrays = {"event": event.name, "gps": float(event.gps)}
    for ifo, seg in event.segments.items():
        sig = dec.signal(ifo)
        nz = np.flatnonzero(sig)
        i0, i1 = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 0)
        f, P = residual_psd(dec, ifo)
        arrays.update({f"{ifo}_t0": float(seg.t0), f"{ifo}_fs": float(seg.fs), f"{ifo}_n": int(seg.n),
                       f"{ifo}_residual": dec.residual(ifo).astype(np.float32),
                       f"{ifo}_clean": (seg.data - dec.known_noise(ifo)).astype(np.float32),
                       f"{ifo}_template": sig[i0:i1].astype(np.float32), f"{ifo}_template_start": i0,
                       f"{ifo}_fit_mask": np.packbits(seg.fit_mask()),
                       f"{ifo}_psd_f": f, f"{ifo}_psd": P})
    np.savez_compressed(path, **arrays)


def load_residual(path) -> dict:
    """Read a :func:`save_residual` file: {"event", "gps", "ifos", and per ifo a dict with t0, fs, residual, clean,
    template (full length), fit_mask (bool), psd_f, psd}. Arrays stay float32 (the strain is ~1e-21, well inside
    float32's range; relative precision 6e-8)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    ifos = sorted({k.split("_", 1)[0] for k in d if k.endswith("_residual")})
    out = {"event": str(d["event"]), "gps": float(d["gps"]), "ifos": ifos}
    for ifo in ifos:
        n = int(d[f"{ifo}_n"])
        tpl = np.zeros(n, dtype=np.float32)
        i0 = int(d[f"{ifo}_template_start"])
        tpl[i0:i0 + len(d[f"{ifo}_template"])] = d[f"{ifo}_template"]
        out[ifo] = {"t0": float(d[f"{ifo}_t0"]), "fs": float(d[f"{ifo}_fs"]), "residual": d[f"{ifo}_residual"],
                    "clean": d[f"{ifo}_clean"], "template": tpl,
                    "fit_mask": np.unpackbits(d[f"{ifo}_fit_mask"], count=n).astype(bool),
                    "psd_f": d[f"{ifo}_psd_f"], "psd": d[f"{ifo}_psd"]}
    return out
