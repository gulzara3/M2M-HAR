# Method overview

![Framework](../figures/Fig01_framework.png)

1. **Grounded knowledge acquisition.** The documentation bundle (landing page, README files, dataset paper) is split into 220-word chunks with 40-word overlap and embedded with all-mpnet-base-v2. For each of four field groups (acquisition; placement and units; activities; protocol), the top-6 chunks are retrieved and an open LLM fills a JSON object with the group's fields (`null` when the documentation is silent). The output is repaired (`json-repair`) and normalised.
2. **Signal verification.** Deterministic probes compute the sampling rate, accelerometer unit, gyroscope unit, participant count and label set from the raw files, and the reconciliation rule produces the verified record and an audit report (`docs/harmonisation_record.md`).
3. **Record compilation.** The record determines unit conversion (accelerometer → g; gyroscope → rad/s × 1/5), resampling to 30 Hz, 5-s windows, the text description of each channel, and the label prototypes.
4. **Metadata-conditioned encoder.** A shared convolutional stem turns each channel into 10 tokens. The projected text embedding of the channel description is added to every token, and a Transformer attends over all channels' tokens. The pooled embedding is compared by cosine similarity with text embeddings of activity labels, which gives zero-shot recognition on held-out datasets.

![Encoder](../figures/Fig02_encoder.png)

5. **Measuring value.**
   - **E3** trains and evaluates the same encoder under five metadata conditions: M0 none, M1 generic, M2 extracted, M3 verified, M4 gold.
   - **E4** injects one defect type into the training metadata at 25/50/100 % severity: placement, axis, unit, rate or label. The cost is the accuracy lost relative to gold.
   - **E5** compares three label-alignment methods.

**Submitted analysis (v1.0.0).** 12 paired (held-out dataset × seed) differences: bootstrap CI, sign-flip
permutation test, Holm correction within each family, and TOST for equivalence.

**Revised analysis (v1.1.0).** The 12 pairs are not independent: the three seeds of one dataset share its data.
The revision therefore treats the held-out dataset as the unit: seed-averaged per-dataset differences, the count
of datasets with a positive effect, the leave-one-dataset-out range, a t-interval (df = n − 1) and an exact
sign-flip test (with four datasets the smallest attainable p is 0.125, so these effects are exploratory). Every
condition is scored on the same labelled 5-s intervals of the raw recordings (X1). The confirmatory comparison of
verified and expert metadata (X14) uses nine outer folds, a TOST at ±3 points fixed in `results/revision/prereg.json`
before any outer-fold run, and reports the t-interval and sign-flip test beside it. See `m2m_tools.stats.dataset_level`.

**Reconciliation (v1.1.0).** The submitted rule overwrites every documented value that a probe contradicts. The
revised default (`policy="review"`) overwrites only on physical evidence (gravity at rest, timestamps, the physics
gyroscope probe) and routes heuristic disagreements to a person; heuristic gap fills are flagged.
