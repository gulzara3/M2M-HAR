# M2M-HAR: Metadata-to-Model

**What Is Harmonisation Metadata Worth? From Documentation to Model via Signal-Verified LLM Extraction for Cross-Dataset Human Activity Recognition**

[![tests](https://github.com/gulzara3/M2M-HAR/actions/workflows/tests.yml/badge.svg)](https://github.com/gulzara3/M2M-HAR/actions/workflows/tests.yml)
[![Open the study notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gulzara3/M2M-HAR/blob/main/notebooks/M2M_Metadata_to_Model.ipynb)
[![Release](https://img.shields.io/github/v/release/gulzara3/M2M-HAR)](https://github.com/gulzara3/M2M-HAR/releases)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/records%20%26%20results-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25449944.svg)](https://doi.org/10.5281/zenodo.25449944)

This repository holds the code, gold records, raw model outputs and every per-run result behind the paper
(under revision at *Knowledge-Based Systems*, manuscript KNOSYS-D-26-28149). **Version 1.1.0** adds everything
behind the revised manuscript: the revision notebook, the results of the fourteen controlled experiments
requested by the reviewers (X1–X14), a pre-registered confirmatory test, and a map from each reviewer comment to
the files that answer it ([`docs/REVISION_v1.1.md`](docs/REVISION_v1.1.md)). The outputs of the submitted study
(v1.0.0) are kept unchanged.

Cross-dataset HAR models depend on harmonisation metadata: sampling rate, units, sensor placement and label
meaning. Today that metadata is usually transcribed by hand from documentation, without checks against the
recorded signals. **M2M** does three things:

1. It extracts a schema-guided *harmonisation record* from each dataset's documentation with open-weight LLMs.
2. It **verifies** the record against the raw signals with deterministic probes, for example gravity at rest for the accelerometer unit, timestamps for the sampling rate and gravity-direction rotation for the gyroscope unit. Values backed by physical evidence are corrected; heuristic conflicts are routed to a person.
3. It measures what each field is worth to a metadata-conditioned encoder, scoring every condition on the same labelled intervals and analysing effects per held-out dataset.

![M2M framework](figures/Fig01_framework.png)

## Key results (revised manuscript, v1.1.0)

Nine public IMU datasets: five for training and four held out; the confirmatory test uses all nine as outer folds.
Effects are reported per held-out dataset; with four datasets they are exploratory.

| Finding | Value |
|---|---|
| LLM extraction, composite field accuracy (5 open LLMs, 4 families) | 0.55–0.71 |
| Accelerometer unit identified by LLMs, overall / where the documentation states it | 52.2 % / 80.0 % (4 of 9 documents never state it; `results/revision/documentation_audit.csv`) |
| Signal-verifiable fields: extraction only → overwrite (submitted) → review policy (v1.1.0) | 59.5 % → 95.0 % (10 false corrections) → 100 % (0 false corrections, 10 values routed to review) |
| Physics-based gyroscope probe on 254 trials with known units | 0 false decisions, 44.9 % coverage (heuristic: 11.8 % false) |
| Correct target-side units and rates, generic channel text, vs M1 | +13.6 points zero-shot accuracy (4/4 datasets) |
| Probe-only normalisation (no LLM), generic channel text, vs M1 | +11.6 points (4/4 datasets) |
| Verified vs expert metadata, common intervals (4 held-out datasets) | 33.7 % vs 34.5 % (M4 − M3 +0.8; datasets −3.9 to +5.5) |
| **Pre-registered test, 9 outer folds** (margin ±3 fixed in advance) | verified 31.3 % vs expert 29.0 %; M4 − M3 −2.3 (t-interval −6.7 to 2.0); TOST p = 0.36: equivalence **not** established |
| Training-side defects at 100 %: activity-label text / accelerometer scale | 27.6 / 23.1 points (4/4 datasets); unit text alone −0.1 |
| Training with automatic label mappings (embedding / constrained LLM vs expert) | 41.3 / 35.6 vs 34.5 % accuracy: no measurable cost |
| Few-shot, 10 % labelled, subject-disjoint (M4 vs M0) | 75.6 vs 72.7 % (expert ≥ verified > none in all six leak-free settings) |

Verified and expert records compile to identical physical inputs on 8 of 9 datasets (9 of 9 under the review policy).
`python analysis/revision_stats.py` recomputes the X1, X4 and X14 statistics above from per-row tables.

## Repository structure

```
M2M-HAR/
├── notebooks/
│   ├── M2M_Metadata_to_Model.ipynb   # submitted study (v1.0.0): download → extraction → verification → E1–E5
│   └── M2M_Revision_v9.ipynb         # revision (v1.1.0): experiments X1–X14, resumes from the study's cache
├── src/m2m_tools/                    # probes (incl. physics gyroscope probe), policies, schema, scoring, stats
├── analysis/
│   ├── make_paper_figures.py         # submitted statistics, tables and figures
│   ├── make_extra_figures.py
│   ├── collect_figures.py
│   ├── revision_stats.py             # independent recomputation of the revision's headline statistics
│   └── diagrams/                     # Fig. 1 and Fig. 2 sources
├── data/
│   ├── gold_records/                 # expert harmonisation records for the 9 datasets (JSON)
│   ├── schema/harmonisation_record.schema.json
│   ├── annotator2_template/          # blank pack for an independent second annotation (+ fictional example)
│   └── datasets.md
├── results/
│   ├── notebook_outputs/             # raw outputs of the submitted run (v1.0.0, unchanged)
│   ├── paper_analysis/               # statistics of the submitted manuscript (v1.0.0, unchanged)
│   └── revision/                     # v1.1.0: tables, per-interval predictions, run logs, pre-registration
├── figures/                          # figures of the revised manuscript; submitted Figs. 6–9 in submitted_v1.0/
├── examples/audit_your_dataset.py
├── scripts/                          # read-only .py exports of both notebooks
├── tests/                            # 37 tests: probes, policies, statistics, released artefacts
└── docs/                             # method, record schema, reproducibility, revision map
```

## Quick start

```bash
git clone https://github.com/gulzara3/M2M-HAR.git
cd M2M-HAR
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[analysis,dev]"

pytest -q            # 37 tests
make figures         # regenerate the submitted statistics and figures from results/notebook_outputs
make revision        # recompute the revision's headline statistics from results/revision
```

Without `make` (e.g. on Windows):

```bash
python analysis/make_paper_figures.py results/notebook_outputs results/paper_analysis
python analysis/make_extra_figures.py results/notebook_outputs results/paper_analysis results/paper_analysis/figs
python analysis/collect_figures.py
python analysis/revision_stats.py
```

## Reproducing the experiments

| Notebook | Mode | Hardware | What it does |
|---|---|---|---|
| `M2M_Metadata_to_Model.ipynb` | `SMOKE` | CPU, minutes | Synthetic datasets and a mock extractor; end-to-end check |
| `M2M_Metadata_to_Model.ipynb` | `FULL` | GPU ≥ 24 GB | The submitted study (E1–E5, 63 training runs) |
| `M2M_Revision_v9.ipynb` | `SMOKE` | CPU, minutes | Checks every revision experiment on synthetic data |
| `M2M_Revision_v9.ipynb` | `FULL` | GPU | X1–X14: 75 training runs (57 for tiers 1–2, 18 outer folds), 4.6–10.7 min each (median 6.1) |

The revision notebook reuses the cached datasets, documentation and records of the study notebook (`WORK_DIR`).
For gated models you need a Hugging Face token: paste it into `HF_TOKEN` at run time and **never commit it**.
Every stage caches and resumes. See [`docs/reproducibility.md`](docs/reproducibility.md).

## Reuse

**Verify your own dataset's documentation** with the probes, which need only NumPy, pandas and SciPy:

```python
from m2m_tools.probes import (probe_accelerometer_unit, probe_gyroscope_unit_physics,
                              rate_from_timestamps, reconcile_policy)

unit, g_rest = probe_accelerometer_unit(acc_sessions)       # list of [N, 3] arrays -> e.g. ("m/s^2", 9.81)
gyro_unit, ratio, pairs, rho = probe_gyroscope_unit_physics(
    zip(acc_sessions, gyro_sessions, rates))                # (acc, gyr, rate_hz) per session; unit None = abstain
rate = rate_from_timestamps(timestamps_in_seconds)          # Hz
reconcile_policy("deg/s", "rad/s", consistent=False, evidence="heuristic")   # -> ("deg/s", "review")
```

A complete worked example is in [`examples/audit_your_dataset.py`](examples/audit_your_dataset.py). You can also
reuse the record schema and gold records (`data/`), the extraction prompts (`m2m_tools.schema.build_prompt`), and
the raw LLM outputs of every model and context variant (`results/notebook_outputs/extracted/`,
`results/revision/extraction_variants/records/`).

## Datasets

The nine datasets are public and are **not redistributed** here. The notebooks download them from their original
sources, listed in [`data/datasets.md`](data/datasets.md). Each dataset remains under the terms of its original
repository; please cite the original papers when you use them.

## Citation

Until the paper is published, please cite:

```bibtex
@unpublished{alam2026m2m,
  title  = {What Is Harmonisation Metadata Worth? From Documentation to Model via Signal-Verified {LLM}
            Extraction for Cross-Dataset Human Activity Recognition},
  author = {Alam, Gulzar and McChesney, Ian and Nicholl, Peter and Rafferty, Joseph},
  note   = {Manuscript under revision at Knowledge-Based Systems},
  year   = {2026}
}
```

GitHub's *Cite this repository* button reads [`CITATION.cff`](CITATION.cff).

## Licence

Code: [MIT](LICENSE). Gold records, extracted records and results: [CC BY 4.0](LICENSE-DATA.md). The third-party
datasets keep their own licences.

## Contact

Gulzar Alam, School of Computing, Ulster University, Belfast, UK. Please open a GitHub issue for questions about
the code or data.
