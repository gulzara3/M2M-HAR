## M2M-HAR v1.1.0: revision for Knowledge-Based Systems

Code, data and results behind the revised manuscript *What Is Harmonisation Metadata Worth? From Documentation to
Model via Signal-Verified LLM Extraction for Cross-Dataset Human Activity Recognition* (KNOSYS-D-26-28149).
The outputs of the submitted study (v1.0.0) are unchanged.

### What is new
- **Revision notebook** `notebooks/M2M_Revision_v9.ipynb`: fourteen experiments (X1–X14) requested by the
  reviewers, 75 training runs, resuming from the study notebook's cache.
- **Common labelled intervals (X1)**: every metadata condition is scored on the same 5-s intervals of the raw
  recordings, and effects are analysed per held-out dataset.
- **Pre-registered confirmatory test (X14)**: nine outer folds, margin ±3 points fixed in `prereg.json` before any
  run. Verified vs expert metadata: 31.3 % vs 29.0 %; TOST p = 0.36, so equivalence is **not** established; the
  t-interval (−6.7 to 2.0 points) extends past −3 on the side that favours verified metadata.
- **Physics-based gyroscope probe and review policy (X10)**: no false decisions on 254 trials with known units;
  routing heuristic conflicts to a person gives 100 % agreement on verifiable fields with no false corrections.
- **Mechanism experiments (X2–X4)**: correct target-side units and rates explain most of the gain (+13.6 points
  with generic channel text; +11.6 with probe-only normalisation, no LLM).
- **Label alignment downstream (X7, X8)**, **leak-free few-shot protocols (X9)**, **matched-context and parser
  baselines (X6)**, **probe stress tests (X11)** and **timings (X12)**.
- `m2m_tools`: `probe_gyroscope_unit_physics`, `reconcile_policy`, `stats.dataset_level`; 37 tests.
- `docs/REVISION_v1.1.md` maps each reviewer comment to its experiment, notebook section, result file and
  manuscript section.

### Corrections
- The submitted description of the E4 unit defect said it changed scale and unit text; the code changes the scale
  only (X3 now separates the two).
- The equivalence claim of the submitted manuscript is withdrawn.
- The sampling-rate consistency check now rounds to 1 Hz (was 10 Hz); no study dataset was affected.

### Not included
Model checkpoints, raw datasets, API tokens, and any second annotation: the human second annotation of the gold
records (X13) is still in progress and will be added in a later release.

See `CHANGELOG.md` for the full list.
