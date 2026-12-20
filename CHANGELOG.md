# Changelog

## 1.1.0 (2026-12-20): revision for Knowledge-Based Systems (KNOSYS-D-26-28149)

Everything behind the revised manuscript. The submitted outputs (`results/notebook_outputs/`,
`results/paper_analysis/`) are unchanged. See [`docs/REVISION_v1.1.md`](docs/REVISION_v1.1.md) for the map from
each reviewer comment to experiments, files and manuscript sections.

### Added
- `notebooks/M2M_Revision_v9.ipynb` (and its read-only export `scripts/m2m_revision_v9.py`): experiments X1–X14,
  resuming from the study notebook's cache, with a pre-flight check and a pre-registration step.
- `results/revision/`: 75 training-run logs (57 for X1–X9, 18 pre-registered outer folds), per-interval predictions,
  the common labelled intervals, all revision tables, the extraction-variant records (matched context, reranking,
  parser), the E5 mappings, `prereg.json` and the run manifest.
- `m2m_tools.probes`: physics-based gyroscope probe (`gyro_physics_pairs`, `decide_gyro_physics`,
  `probe_gyroscope_unit_physics`) and reconciliation policies (`reconcile_policy`: overwrite / review / physics).
- `m2m_tools.stats.dataset_level`: dataset-level mean, positive count, LODO range, t-interval, exact sign-flip test,
  TOST and non-inferiority p-values.
- `analysis/revision_stats.py` and `make revision`: independent recomputation of the X1, X4 and X14 statistics.
- `docs/REVISION_v1.1.md` and `docs/RELEASE_NOTES_v1.1.0.md`.
- `tests/test_revision.py` (17 tests): fixed rate probe, physics probe on simulated rigid-body motion, policies,
  released revision artefacts, pre-registration order, and a guard that no AI-generated annotation is released.
- `results/revision/documentation_audit.csv`: hand check of the facts each documentation bundle states (Table 5).
- `data/annotator2_template/`: blank pack for an independent second annotation, with a fictional worked example.
- Revised Figs. 6–9; the submitted versions are kept in `figures/submitted_v1.0/`.

### Changed
- Title, README, `CITATION.cff` and package version updated to the revised manuscript.
- Default reconciliation of the revised pipeline: **review** (physical evidence overwrites; heuristic conflicts are
  routed to a person). The submitted overwrite rule remains available (`policy="overwrite"`).
- `probe_sampling_rate` rounds measured session rates to 1 Hz instead of 10 Hz (latent fault; no study dataset was
  affected).
- `analysis/collect_figures.py` writes the submitted Figs. 6–9 to `figures/submitted_v1.0/`.

### Corrected statements
- The E4 accelerometer-unit defect changes only the numerical scale (the submitted manuscript said it also changed
  the unit text).
- The equivalence claim of the submitted manuscript is withdrawn; the pre-registered nine-fold test did not
  establish equivalence (TOST p = 0.36).
- Automatic label mappings showed no measurable downstream cost; the submitted recommendation that experts must
  review them is withdrawn.

## 1.0.0 (2026-10-25): release accompanying the manuscript

- Full pipeline notebook (v7 of the experiment), with outputs cleared and no credentials.
- `m2m_tools` package: probes, schema, scoring, statistics, harmonisation helpers, with tests.
- Gold harmonisation records for nine datasets, plus a JSON schema.
- Raw outputs of the reported run: 90 extracted records with raw LLM generations, audits, all E3/E4 per-run results, run manifest.
- Analysis scripts that regenerate every statistic, table and figure in the paper; final numbered figures.

### Experiment history

- **v5 (first full run, 22–24 Oct 2026).** All extraction, E3, E4 and E5 runs.
- **v6/v7 (25 Oct 2026).**
  - *Fix:* in the M3 (verified) condition, sessions without timestamps now fall back to the verified record's documented sampling rate instead of 50 Hz. This previously affected DSADS (25 Hz) and USC-HAD (100 Hz). The three M3 runs were re-trained; the other 48 E3 rows and all E4/E5 results are unchanged. Mean M3 zero-shot accuracy moved from 33.2 % to 36.3 %.
  - Extraction extended to the gated models: Mistral-7B, Llama-3.1-8B, Gemma-2-9B.
  - Each trained encoder is now saved to `runs/<run>.pt`.
