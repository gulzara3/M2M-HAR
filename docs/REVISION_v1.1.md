# Revision v1.1.0: map from reviewer comments to experiments and files

Manuscript KNOSYS-D-26-28149, major revision (reviews of 3 and 4 December 2026). Comment numbers follow the
response letter: Reviewer 1 comments 1.1–1.7b, Reviewer 2 weak aspects 2.W1–2.W5 and recommended changes
2.R1a–2.R5d. Notebook sections refer to `notebooks/M2M_Revision_v9.ipynb`; tables are in
`results/revision/tables/`; manuscript sections and tables refer to the revised manuscript.

## Experiments

| ID | What is varied or added | Comments | Notebook | Result tables | Manuscript |
|---|---|---|---|---|---|
| X1 | Every metadata condition scored on the same labelled 5-s intervals of the raw recordings | 1.1, 2.R3c | 9, 13.1 | `X1_*`, `E3R_*` | §5.3, §6.3, Table 9, Fig. 6 |
| — | Dataset-level re-analysis (seed-averaged per dataset, LODO, t-interval, exact sign-flip) | 1.3a, 2.R1a, 2.R1b | 13.0–13.7 | `SUB_E3_dataset_level`, `SUB_E4_dataset_level_costs`, `X1_dataset_level_comparisons` | §5.3, Table 10, Fig. 7 |
| X2 | Training-side × target-side records (5 × 5); single target-side field changes | 1.2a, 2.R3b | 13.2 | `X2_*` | §6.4, Table 12a–b |
| X3 | Accelerometer unit: numerical scale and unit text separated (training side) | 1.2b, 2.R3a | 13.3 | `X3_*` | §4.6, §6.4, Table 12c |
| X4 | Physical normalisation × channel text; probe-only normalisation | 1.6b, 2.R3e | 13.3 | `X4_*`, `X6_probe_only_*` | §6.4, Table 12d, Fig. 7 |
| X5 | Second extractor (Mistral-7B, retrieval) as the source of M2 and M3 | 1.6c, 2.W5 | 13.4 | `X5_*` | §5.2, §6.4, Table 12e |
| X6 | Matched context budget (1,320 words), reranked retrieval, regex parser, documentation audit | 1.6a, 1.6b, 1.7a | 5.1 | `extraction_variants/X6_*` | §4.2, §6.1, Tables 5–6 |
| X7 | Training with automatic label mappings; simulated review of the least confident 25 % | 1.5a, 2.R4b | 10, 13.5 | `X7_*` | §4.6, §6.6, Table 15 |
| X8 | Realistic label errors: transitions → postures, over-broad categories, nearest-class prototypes | 1.5b, 2.R3d | 10, 13.5 | `X8_*`, `X7_X8_*` | §4.6, §6.6, Table 15 |
| X9 | Few-shot without shared samples: random non-overlapping, blocked within user, subject-disjoint | 2.W2, 2.R2a–b | 13.6 | `X9_*` | §4.5, §6.7, Table 16, Appendix C, Fig. 9 |
| X10 | Physics-based gyroscope probe; 254 unit-flip trials; overwrite / review / physics policies | 1.4a–b, 2.R4c | 8.1, 8.2, 8.4 | `X10_*` | §4.3, §6.2, Table 8, Algorithm 1 |
| X11 | Probe stress tests: gravity removed, no rest, single activity, wrong grouping, timing faults | 2.R5c | 8.3 | `X11_*` | §6.2, Table 8c |
| X12 | Time per dataset; fields routed to a person | 1.6d, 2.R5a–b | 8.4, 8.5 | `X12_*` | §7.3, Table 17 |
| X13 | Independent second annotation of the gold records | 2.R4a | 8.6 | not released (see below) | §7.4 |
| X14 | **Pre-registered** leave-one-dataset-out test over nine datasets, margin ±3 points | 1.3b, 2.R1c | 11, 13.7 | `X14_*`, `prereg.json` | §6.3, Table 11 |

## Pre-registration (X14)

`results/revision/prereg.json` was written on 2026-12-18 21:38:25 with zero outer-fold runs finished. The 18
outer-fold runs are time-stamped in `results/revision/manifest.jsonl` (19 December 2026, all later), and
`tests/test_revision.py::test_preregistration_precedes_outer_fold_runs` checks the order. Outcome: M4 − M3 =
−2.3 points over nine datasets (t-interval −6.7 to 2.0), TOST at ±3 points p = 0.36, so equivalence is **not**
established; an exact sign-flip test finds no difference (p = 0.26). A secondary non-inferiority analysis at
3 points (p = 0.011) was not pre-registered and is reported as such.

## Corrections and fixes disclosed in the revision

| Issue | Where | Status |
|---|---|---|
| The submitted manuscript said the E4 unit defect changes both scale and unit text; the code changes the scale only | Manuscript §4.6 | Text corrected; X3 adds text-only and scale-plus-text arms |
| Placement and axis defect generators were seeded with Python's salted `hash()`, so exact channels cannot be regenerated | `scripts/m2m_pipeline.py` (submitted, unchanged) | Revision code uses `zlib.crc32`; disclosed in §4.6 |
| Rate consistency rounded measured rates to 10 Hz (would misflag 25 Hz or 15 Hz; no study dataset affected) | `src/m2m_tools/probes.py` | Fixed in v1.1.0 (rounding to 1 Hz); test added |
| Probe sampling limits (≤ 400 sessions; accelerometer ≤ 2,000 samples per session) were not stated | Manuscript §4.3 | Now stated; unchanged in code |
| HARTH's window cap was seed-dependent, so even M3 and M4 scored slightly different windows | Submitted E3 protocol | Replaced by common intervals (X1) |
| The activity-label set, like the layout fields, comes from the loader | Gold records | Reported as a consistency check only (§7.4) |

## Second annotation (X13)

The blank annotation pack is in `data/annotator2_template/`. An AI-generated pass over these files was used only
to prepare the adjudication; it is reported in red in the manuscript as AI-generated and is **not released** as an
annotation, and no X13 agreement table is included in this release. The independent human annotation will be
added in a later release.

## What is not released

Model checkpoints (`*.pt`), raw datasets, cached windows, the Hugging Face token, and any filled annotator files.
