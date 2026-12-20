# Notebooks

| Notebook | Purpose |
|---|---|
| `M2M_Metadata_to_Model.ipynb` | The submitted study (v1.0.0): E1–E5 |
| `M2M_Revision_v9.ipynb` | The revision (v1.1.0): experiments X1–X14 requested by the reviewers |

## M2M_Metadata_to_Model.ipynb

`M2M_Metadata_to_Model.ipynb` runs the whole study in one place.

| Section | Content |
|---|---|
| 0–1 | Configuration and environment |
| 2 | Dataset registry, download, one loader per dataset, unified session format |
| 3 | Harmonisation-record schema, canonical taxonomy, gold records |
| 4 | Documentation bundles, retrieval, LLM extraction, E1 scoring |
| 5 | Signal probes, verification, documentation–data audit (E2) |
| 6 | Record-driven harmonisation (units, resampling, windows, channel text) |
| 7 | Metadata-conditioned encoder |
| 8 | Experiments E3 (conditions), E4 (defect injection), E5 (label alignment) |
| 9–11 | Figures, summary, export of all outputs |

Run `MODE = "SMOKE"` first (CPU, minutes). For `MODE = "FULL"`, see `docs/reproducibility.md`. The outputs are
cleared, and `HF_TOKEN` is empty by design: add your token only at run time.

`scripts/m2m_pipeline.py` is a read-only export of this notebook for code review. Regenerate it with
`python scripts/export_notebook.py`.


## M2M_Revision_v9.ipynb

Run it after the study notebook, with the same `WORK_DIR`: it reuses the cached datasets, documentation and
records, keeps the submitted training code, and adds the revision experiments (see `docs/REVISION_v1.1.md`).

| Section | Content |
|---|---|
| 0–7 | Configuration, data, records, extraction (with X6 variants), probes, harmonisation, encoder |
| 8 | Probe validation and reconciliation policies (X10–X13) |
| 9–10 | Common labelled intervals, evaluation, label alignment (X7, X8) |
| 11 | Pre-registration of the confirmatory analysis (X14), written before any outer-fold run |
| 12 | Run plan with a pre-flight check (tier 1: E3, X3, X4, X7; tier 2: X5, X8; tier 3: X14) |
| 13–14 | Results and export (`M2M_revision_assets_<MODE>.zip`) |

`MODE = "SMOKE"` runs every experiment on synthetic data on a CPU in minutes. `HF_TOKEN` is empty by design.
`scripts/m2m_revision_v9.py` is a read-only export for code review.
