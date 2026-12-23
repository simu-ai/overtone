# Contributing a model

Every noise source (and the signal) is one **model**: a self-contained folder under `src/overtone/models/`,
named after its source. The registry finds models by folder, so adding one never means editing a central
list. A contribution is one folder.

## Steps

1. **Copy the template.** Copy `src/overtone/models/_template` to `src/overtone/models/<source_name>`.
   Use the source's name in lower case (`violin`, `scattered_light`, ...). Never number it.
2. **Set the identity and the model card.** In `model.py`, set `name`, `kind` (`noise` or `signal`) and
   `version`. Fill in `MODEL.md`: its front matter (`name`, `stage`, `kind`, `version`) and the sections
   (source, model, parameters, fitting method, evidence, references). A new model starts at
   `stage: research`.
3. **Research in notebooks.** Research notebooks go in `research/<topic>.ipynb`, named by topic
   (for example `wobble_statistics.ipynb`), never numbered.
4. **Implement the component.** Subclass `overtone.core.Component` and implement:
   - `fit(segment, previous=None)`: fit the model to the partial residual of one segment and return a
     fitted state. Never use protected samples: use `segment.fit_mask()`. The signal component overrides
     `fit_event` instead, to fit all detectors of an event jointly.
   - Optionally, `requires = ("other_name",)` declares components whose fitted states you need; they must
     come earlier in the component list, and the driver then calls `fit(segment, previous, context=...)` with
     `context = {"other_name": state_for_this_detector}` (`fit_event` gets `{name: {ifo: state}}`). Set
     `requires_help` to add a hint to the driver's error when a requirement is missing. Components with
     empty `requires` never see `context`.
   - `template(state, segment)`: the real `float64` array (length `segment.n`) that this component
     contributes to the data. It is evaluated across the protected window too.
   - `footprint(ifo)`: the frequency bands (and times) the model touches (the maximum set). Mains and comb also
     accept `fs=None` and then drop what lies at or above Nyquist.
   - `default_settings()` for shared settings, and `calibrate(segments)` if they are fitted across
     segments.

   The package's `__init__.py` exports the component **class** as `COMPONENT`. Models stay
   self-contained: no imports from other models. Shared helpers belong in `overtone.dsp` or `overtone.core`.
5. **Add a fit test on simulated data.** In `tests/test_model.py`, simulate data with a known answer (with a
   loud disturbance inside a protected window), fit it, and check that the state is recovered and that the
   protected samples were not used. Tests must not need network access or the real data files.
6. **Move through the stages.** Update `stage:` in `MODEL.md` as the evidence grows:
   - `research`: the source is identified and a model is being looked for;
   - `fit`: the model fits well, i.e. the residual diagnostics (`overtone.diagnostics.report`,
     `footprint_check`) show no pattern left in its footprint;
   - `validated`: it passes the signal-preservation injection test. The injection harness is a later
     deliverable; until then, no model is `validated`.

   Record the evidence for the stage in the `Evidence` section of `MODEL.md`.
7. **Run the tests.** `uv run pytest` collects `tests/` and every model's `tests/` folder.

## Trying it on real data

`Notebooks/smart_filters.ipynb` runs all models through the iterative refit driver on GW150914. To try a
new model, add it to the component list there (noise components first, strongest first; the signal last)
and check its footprint in the `footprint_check` table.
