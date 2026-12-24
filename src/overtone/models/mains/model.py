"""Power-mains lines (60/120/180 Hz): the witness-free Kalman phase tracker as a smart-filter component.

Harmonics n >= 4 are template-only: they are not tracked, their couplings are least-squared on the tracked
grid phase n*phi(t) (research note docs/research/2026-12-24-mains-harmonics.md)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment
from overtone.dsp import bandlimit, fade_gaps

from .envelope import envelope_template, fit_envelope
from .tracker import MainsTrack, coupling_basis, coupling_function, harmonic_bands, refit_coupling, track_mains
from .witness import F_NOM

# candidate coupling bases for the template-only harmonics: (Legendre order, knot spacing in s or None)
EXTRA_BASES = ((0, None), (2, None), (0, 1920.0), (0, 960.0), (0, 512.0), (0, 256.0), (0, 128.0), (0, 64.0))
NOISE_OFFSETS = (-4.5, -3.5, -2.5, 2.5, 3.5, 4.5)   # Hz, bands that measure the noise next to each harmonic


# The tracker ignores the first/last taper + 1/bandwidth s, so a 2 s end taper on the band-limit is enough. The
# default of overtone.dsp.bandlimit (tukey(n, 0.1): 192 s at each end of an hour) scaled the strain down to a few %
# near the ends: the tracker lost the phase there and the first/last minute kept up to 114 Hz-eq of H1 60 Hz.
BANDLIMIT_TAPER = 2.0   # s


@dataclass
class HarmonicFit:
    """A template-only harmonic: Re[a(t) exp(i n (phi(t) + 2 pi F_NOM t))], a(t) on (order, knot_spacing)."""
    n: int
    order: int
    knot_spacing: float | None
    span: tuple
    coeffs: np.ndarray
    p_value: float            # significance of the tracked-phase coupling (Legendre 0/2, Bonferroni x2)
    cv_gain: float            # blocked cross-validated gain of the chosen basis, noise units
    fixed_amp: float          # |amplitude| of the fixed 60n Hz nuisance sinusoid (e.g. a comb tooth), not subtracted


class MainsComponent(Component):
    name = "mains"
    version = "1.4.1"
    kind = "noise"

    @classmethod
    def default_settings(cls) -> dict:
        # per-detector wobble prior (notebook 5, commit 54e547a, 2-component wobble fit); the rest is shared
        return {
            "sigma": {"H1": 5.59e-3, "L1": 11.29e-3},                  # Hz
            "ell": {"H1": 20.04, "L1": 31.98},                         # s
            "slow": {"H1": (15.19e-3, 240.13), "L1": (8.53e-3, 253.39)},   # (Hz, s)
            "band": (50.0, 190.0),
            "bandwidth": 2.0,
            "knot_spacing": 64.0,
            "harmonics": (1, 2, 3),
            "fade": 0.5,     # s, raised-cosine fade of the usable samples next to the protected window
            # template-only harmonics: kept if significant (p < extra_alpha / len) and cross-validated gain > 0
            "extra_harmonics": tuple(range(4, 21)),
            "extra_alpha": 0.01,
            "cv_block": 16.0,    # s, block length of the 5-fold cross-validation that picks each basis
            # stochastic carrier envelope of the tracked harmonics (envelope.py): "auto" = presence gate + maximum
            # likelihood per harmonic and channel; "off" (or None) = v1.2 + edge fix, for analyses that need full
            # sensitivity near the mains lines; or per detector {ifo: "auto" | "off" | {n: {"am": {...}, "pm":
            # {...}}}} with fixed hyperparameters
            "envelope": "auto",
            "envelope_harmonics": (1, 2, 3),
            "envelope_gate": {"min_dlnl": 50.0, "min_gain": 0.05, "z": 2.0},
            # presence gate (v1.4): track only if the 60 Hz line is strong enough for the tracker to hold its phase.
            # rho^2 = (excess - 1) * 2 * half * ell: the line's power SNR over one prior correlation time ell (excess:
            # in-band power within 60 +- half Hz over the floor 1-3 Hz away, 16 s Welch of the faded data). Below
            # min_snr2 the phase error per ell exceeds ~1/sqrt(min_snr2) = 0.22 rad and the tracker follows noise:
            # the state is empty (zero template). None: always track (v1.3)
            "presence": {"min_snr2": 20.0, "half": 0.15},
        }

    def _ifo_settings(self, ifo: str) -> dict:
        out = {}
        for key, value in self.settings.items():
            if key in ("sigma", "ell", "slow"):
                if ifo not in value:
                    raise KeyError(f"mains: no '{key}' setting for detector {ifo!r}")
                value = value[ifo]
            elif key == "envelope" and isinstance(value, dict) and value and all(isinstance(k, str) for k in value):
                value = value.get(ifo)                       # per-detector form
            out[key] = value
        return out

    def footprint(self, ifo: str, fs: float | None = None) -> Footprint:
        # the maximum set (which extra harmonics are kept depends on the fit); with ``fs`` given, those at or above Nyquist are dropped
        ns = tuple(self.settings["harmonics"]) + tuple(self.settings.get("extra_harmonics", ()))
        return Footprint(bands=tuple((60.0 * n - 1.0, 60.0 * n + 1.0) for n in ns
                                     if fs is None or 60.0 * n + 1.0 < fs / 2))

    def _prepare(self, segment: Segment) -> tuple[np.ndarray, np.ndarray]:
        """The data the fit may see, and where it may be used. Protected samples are zeroed BEFORE any
        filtering: the sharp 2 Hz bands spread whatever sits in the protected window over many seconds
        (1/t tails). The usable samples next to it are faded to zero over ``fade`` s, because a hard edge
        on the (large, low-frequency) strain leaks into the line bands just the same; the faded samples
        are excluded from the fit too."""
        x, w = fade_gaps(segment.data, segment.fit_mask(), segment.fs, self.settings["fade"])
        return x, w == 1.0

    def _track(self, data: np.ndarray, fs: float, s: dict, exclude=None, iterations=4) -> MainsTrack:
        x = bandlimit(data, fs, *s["band"], taper=BANDLIMIT_TAPER)
        return track_mains(x, fs, harmonics=tuple(s["harmonics"]), sigma=s["sigma"], ell=s["ell"],
                           slow=s["slow"], bandwidth=s["bandwidth"], knot_spacing=s["knot_spacing"],
                           iterations=iterations, exclude=exclude)

    def presence(self, segment: Segment) -> dict:
        """The presence gate's statistic on the faded data (protected samples zeroed): see ``presence``."""
        x, _ = self._prepare(segment)
        return self._presence(x, segment.fs, self._ifo_settings(segment.ifo))

    @staticmethod
    def _presence(x, fs, s) -> dict:
        from overtone.dsp import line_excess
        p = s.get("presence")
        if not p:
            return {"present": True, "excess": None, "snr2": None, "min_snr2": None}
        excess = float(line_excess(x, fs, F_NOM, half=p["half"]))
        snr2 = (excess - 1.0) * 2 * p["half"] * float(s["ell"])
        return {"present": bool(snr2 >= p["min_snr2"]), "excess": excess, "snr2": float(snr2),
                "min_snr2": float(p["min_snr2"])}

    @staticmethod
    def _absent(segment: Segment, gate: dict) -> MainsTrack:
        """Empty state (no harmonic, zero template) for a detector whose mains line fails the presence gate."""
        z2 = np.zeros(2)
        return MainsTrack(t=np.array([0.0, segment.duration]), phi=z2, dfreq=z2, dfreq_rate=z2, phi_std=z2,
                          dfreq_std=z2, harmonics=(), coeffs=np.zeros((0, 1)), R=np.zeros(0),
                          Z=np.zeros((0, 2), complex), loglik=0.0, nis=np.zeros(0),
                          params={"coupling_order": 0, "knot_spacing": None, "extra": [], "envelope": {},
                                  "envelope_gate": {}, "presence": gate})

    def occupied(self, state: MainsTrack, ifo: str) -> tuple[tuple[float, float], ...]:
        """+-1 Hz around the tracked harmonics (carrier envelope sidebands reach 60 +- 0.22 Hz) and +-(0.1 + 0.02 n)
        Hz around the kept template-only ones (their wobble is n x 10-20 mHz); nothing for an absent mains."""
        out = [(F_NOM * n - 1.0, F_NOM * n + 1.0) for n in state.harmonics]
        out += [(F_NOM * h.n - (0.1 + 0.02 * h.n), F_NOM * h.n + (0.1 + 0.02 * h.n))
                for h in state.params.get("extra", [])]
        return tuple(sorted(out))

    def fit(self, segment: Segment, previous=None) -> MainsTrack:
        """Track the mains phase from scratch (``previous`` is ignored, so a refit from scratch equals the
        driver's result); protected samples are excluded. A detector failing the presence gate gets an empty state."""
        x, use = self._prepare(segment)
        s = self._ifo_settings(segment.ifo)
        gate = self._presence(x, segment.fs, s)
        if not gate["present"]:
            return self._absent(segment, gate)
        track = self._track(x, segment.fs, s, exclude=~use)
        # The band-limiting mask is far from flat over 50-190 Hz, so the couplings fitted on the filtered
        # data are not those of the raw strain. Refit them on the raw (faded) data with the phase held fixed,
        # so that the template can be subtracted from the strain itself.
        coeffs = np.array([refit_coupling(track, x, segment.fs, n)[0] for n in track.harmonics])
        extra = self._fit_extra(track, x, segment.fs, s)
        envelope, gates = self._fit_envelope(track, x, segment.fs, s, coeffs)
        return replace(track, coeffs=coeffs, params={**track.params, "extra": extra, "envelope": envelope,
                                                     "envelope_gate": gates, "presence": gate})

    def _fit_envelope(self, track, x, fs, s, coeffs):
        """Stochastic carrier envelope (amplitude/phase modulation) of the tracked harmonics. Reads only the samples
        the tracker uses (``track.params['use']``); the protected window is predicted by the smoother."""
        setting = s.get("envelope")
        if setting is None or setting == "off":
            setting = None                               # v1.2 + edge fix: no envelope term at all
        if setting == "auto":
            cand = {n: "auto" for n in s.get("envelope_harmonics", ()) if n in track.harmonics}
        elif isinstance(setting, dict):
            cand = {n: p for n, p in setting.items() if n in track.harmonics}
        else:
            cand = {}
        envelope, gates = {}, {}
        for n, p in cand.items():
            e = fit_envelope(track, x, fs, n, coeffs[track.harmonics.index(n)], p, gate=s.get("envelope_gate"))
            gates[n] = e.pop("gate")
            if e["params"]:
                envelope[n] = e
        return envelope, gates

    def _fit_extra(self, track: MainsTrack, x: np.ndarray, fs: float, s: dict) -> list[HarmonicFit]:
        """Couplings of the template-only harmonics, by least squares on the tracked phase n*phi.

        Per harmonic: the joint model z_n = a_n(t) e^{i n phi} + d (d: a fixed sinusoid at exactly 60n Hz,
        so that a comb tooth there is not absorbed; it is not part of the template). The harmonic is kept
        if its tracked-phase coupling is significant (chi2 of a Legendre-0 and -2 coupling, against the noise
        measured next to the band) and the best basis, chosen by blocked 5-fold cross-validation, predicts
        held-out samples (gain > 0). Uses the tracker's sample grid and exclusions (``track.params['use']``).
        """
        bw, taper = track.params["bandwidth"], track.params["taper"]
        ns = [n for n in s["extra_harmonics"] if n * F_NOM + bw / 2 + max(NOISE_OFFSETS) + 1 < fs / 2]
        if not ns:
            return []
        t, Z, noise = harmonic_bands(x, fs, ns, bw, taper, offsets=NOISE_OFFSETS)
        use, phi, span = track.params["use"], track.phi, (track.t[0], track.t[-1])
        if len(t) != len(track.t):
            raise ValueError("mains: extra harmonics need the tracker's sample grid")
        blocks = (t // s["cv_block"]).astype(int)
        folds = np.random.default_rng(0).permutation(blocks.max() + 1)[blocks] % 5
        # spline bases whose knot spacing exceeds T/2 collapse to the same span: keep one per knot count
        cands, seen = [], set()
        for o, ks in EXTRA_BASES:
            key = None if ks is None else max(1, int(round((span[1] - span[0]) / ks)))
            if (o, key) not in seen:
                seen.add((o, key)); cands.append((o, ks))
        bases = [coupling_basis(t, span, o, ks) for o, ks in cands]
        one = np.ones((len(t), 1))
        alpha = s["extra_alpha"] / len(ns)
        out = []
        for n, z, nb in zip(ns, Z, noise):
            R = np.median(np.abs(nb[:, use]) ** 2) / np.log(2)   # robust: a line in one side band does not count
            y = z * np.exp(-1j * n * phi)
            e = np.exp(-1j * n * phi)                             # the fixed sinusoid, in the demodulated frame

            def design(B):
                return np.c_[B, e[:, None] * one]

            # significance of the tracked-phase coupling, with the fixed sinusoid projected out
            p = 1.0
            for B, dof in ((bases[0], 2), (bases[1], 6)):
                A = design(B)[use]
                c, *_ = np.linalg.lstsq(A, y[use], rcond=None)
                c0, *_ = np.linalg.lstsq(A[:, -1:], y[use], rcond=None)
                d = (np.sum(np.abs(A @ c) ** 2) - np.sum(np.abs(A[:, -1:] @ c0) ** 2)) / (R / 2)
                p = min(p, 2 * chi2.sf(d, dof))
            if p >= alpha:
                continue
            def cv(A):   # held-out residual power removed by the model, summed over 5 folds (noise units)
                g = 0.0
                for k in range(5):
                    tr, te = use & (folds != k), use & (folds == k)
                    c, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
                    g += np.sum(np.abs(y[te]) ** 2) - np.sum(np.abs(y[te] - A[te] @ c) ** 2)
                return g / (R / 2)

            g0 = cv(e[:, None])                                   # the fixed sinusoid alone
            gains = [cv(design(B)) - g0 for B in bases]
            j = int(np.argmax(gains))
            if gains[j] <= 0:
                continue
            c, *_ = np.linalg.lstsq(design(bases[j])[use], y[use], rcond=None)
            o, ks = cands[j]
            out.append(HarmonicFit(n=n, order=o, knot_spacing=ks, span=span, coeffs=c[:-1], p_value=float(p),
                                   cv_gain=float(gains[j]), fixed_amp=float(np.abs(c[-1]))))
        return out

    @staticmethod
    def transfer(state: MainsTrack) -> dict:
        """Where the envelope term takes part of the data: {n: (frequency [Hz], gain)} per harmonic with an
        envelope, frequency = n * 60 Hz + offset over the channel band (+-1 Hz), gain = 1 - G = amplitude response
        of the residual to anything (e.g. a signal) at that frequency, averaged over the hour (1 = untouched; the
        carrier follows the grid wobble of +-10-20 mHz). Empty if no envelope (v1.2 state, "off", gate rejected)."""
        out = {}
        for n, env in state.params.get("envelope", {}).items():
            tr = env.get("transfer")
            if tr is not None:
                nu, g = tr
                out[n] = (n * F_NOM + np.asarray(nu), 1.0 - np.asarray(g))
        return out

    @staticmethod
    def envelope_part(state: MainsTrack, segment: Segment) -> np.ndarray:
        """The carrier-envelope term of the template alone (zero if no envelope was fitted, e.g. a v1.2 state)."""
        out = np.zeros(segment.n)
        for n, env in state.params.get("envelope", {}).items():
            out += envelope_template(state, n, state.coeffs[state.harmonics.index(n)], env, segment.times)
        return out

    def template(self, state: MainsTrack, segment: Segment) -> np.ndarray:
        times = segment.times
        out = state.template(times) + self.envelope_part(state, segment)
        extra = state.params.get("extra", [])
        chunk = 1 << 20
        for s0 in range(0, len(times) if extra else 0, chunk):
            t = times[s0:s0 + chunk]
            w = np.exp(1j * (state.phase_at(t) + 2 * np.pi * F_NOM * t))
            wn, n = np.ones_like(w), 0
            for h in sorted(extra, key=lambda h: h.n):     # e^{i n ph} by successive products (no exp per n)
                wn = wn * w ** (h.n - n); n = h.n
                a = coupling_function(h.coeffs, h.span, h.order, h.knot_spacing)(t)
                # MMSE shrinkage: the phase error is amplified n-fold, so inside a long protected window the
                # extrapolated line is scaled by E[exp(i n dphi)] = exp(-n^2 sigma_phi^2 / 2)
                shrink = np.exp(-0.5 * (h.n * np.interp(t, state.t, state.phi_std)) ** 2)
                out[s0:s0 + chunk] += np.real(a * wn) * shrink
        return out

    def calibrate(self, segments: list[Segment], maxiter: int = 200) -> dict:
        """Nelder-Mead on the summed tracker log-likelihood over log(sigma, ell, slow sigma, slow tau),
        started from the current settings. Returns the full settings with this detector's values replaced."""
        ifos = {seg.ifo for seg in segments}
        if len(ifos) != 1:
            raise ValueError(f"mains.calibrate needs segments of a single detector, got {sorted(ifos)}")
        ifo = ifos.pop()
        s0 = self._ifo_settings(ifo)
        prepared = [self._prepare(seg) + (seg.fs,) for seg in segments]   # as in fit()

        def unpack(p):
            sg, el, ss, ts = np.exp(p)
            return {**s0, "sigma": sg, "ell": el, "slow": (ss, ts)}

        def cost(p):
            s = unpack(p)
            return -sum(self._track(x, fs, s, exclude=~use, iterations=2).loglik for x, use, fs in prepared)

        p0 = np.log([s0["sigma"], s0["ell"], *s0["slow"]])
        res = minimize(cost, p0, method="Nelder-Mead", options={"maxiter": maxiter})
        new = unpack(res.x)
        out = dict(self.settings)
        for key in ("sigma", "ell", "slow"):
            out[key] = {**out[key], ifo: new[key]}
        return out


COMPONENT = MainsComponent
