# Revision results (v1.1.0)

Outputs of `notebooks/M2M_Revision_v9.ipynb` (`MODE = "FULL"`), behind the revised manuscript. See
[`../../docs/REVISION_v1.1.md`](../../docs/REVISION_v1.1.md) for which reviewer comment each experiment answers.

| Path | Content |
|---|---|
| `tables/` | Every revision table (CSV; many also as `.md` and `.tex`). File names start with the experiment ID: `X1_` … `X14_`, `E3R_` (reproduction of the submitted protocol), `SUB_` (dataset-level re-analysis of the submitted E3 and E4 runs). Rows files (`*_rows.csv`) hold one row per run and dataset; the rest are summaries computed from them. `STATUS.csv` lists the finished runs per experiment. |
| `runs/` | One JSON log per training run: configuration, record used, training time and per-dataset results. No checkpoints. |
| `evals/` | Per-interval predictions of every evaluated run (`pred`, `meta`), as NumPy `.npz`. |
| `common_intervals/` | The common labelled 5-s intervals of each held-out dataset (`sess`, `centre`, `pos`, `y`, `subj`, `fp`): every condition is scored on exactly these. |
| `extraction_variants/` | X6: records from the matched-context (1,320 words), reranked-retrieval and regex-parser variants (`records/`), their scores and the evidence-recall check. |
| `documentation_audit.csv` | Hand check of which physically verifiable facts each documentation bundle states (manuscript Table 5). `extraction_variants/X6_evidence_recall_rows.csv` is an automatic string match and differs for HAPT, whose unit the hand check found. |
| `E5_mappings.json` | The label mappings of E5, recomputed and saved, used for X7. |
| `prereg.json` | Pre-registration of X14 (margin ±3 points, conditions, seed, test), written 2026-12-18 21:38:25 before any outer-fold run. |
| `manifest.jsonl` | Order and time of every stage of the study and revision runs. |
| `revision_stats.json` | Written by `python analysis/revision_stats.py`. |

## Headline results

| Experiment | Result | File |
|---|---|---|
| X1 | M4 − M3 = +0.8 points on common intervals (datasets −3.9 to +5.5; 3/4 positive) | `tables/X1_dataset_level_comparisons.csv` |
| X4 | Correct target-side physical normalisation with generic text: +13.6 points vs M1 (4/4); probe-only: +11.6 (4/4) | `tables/X4_factorial_effects.csv` |
| X3 | Unit scale alone at 100 %: −23.0 points (4/4); unit text alone: −0.1 | `tables/X3_training_side_costs.csv` |
| X10 | Physics gyroscope probe: 0 false decisions on 254 trials, 44.9 % coverage; heuristic 11.8 % false | `tables/X10_gyro_coverage_false_corrections.csv` |
| X10 | Review policy: 100 % agreement on verifiable fields, 0 false corrections, 10 values routed to review | `tables/X10_reconciliation_policies.csv` |
| X14 | M4 − M3 = −2.3 points over nine outer folds (t-interval −6.7 to 2.0); TOST ±3 p = 0.36, equivalence not established; sign-flip p = 0.26 | `tables/X14_*` |

## Not included

- Checkpoints (`*.pt`): too large; the per-interval predictions in `evals/` replace them for every analysis.
- X13 (second annotation): no human second annotation exists yet. An AI-generated pass, used only to prepare the
  adjudication, is reported as such in the manuscript and is not released here.
- `REVISION_RESULTS.md`, the notebook's automatic summary: the tables above are the reference.
