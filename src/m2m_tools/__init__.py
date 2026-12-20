"""m2m_tools: reusable components of the Metadata-to-Model (M2M) study.

Modules
-------
schema     Harmonisation-record fields, field groups, verifiability classes, taxonomy, prompt.
probes     Deterministic signal probes (sampling rate, accelerometer unit, gyroscope unit: heuristic and
           physics-based) and reconciliation (overwrite / review / physics policies).
harmonise  Unit conversion, resampling, windowing and channel descriptions.
scoring    Record normalisation and field-level scoring against gold records.
stats      Paired bootstrap, sign-flip permutation, Holm, TOST, effect size and dataset-level summaries.

The full experimental pipeline (data download, LLM extraction, training, all experiments)
lives in ``notebooks/M2M_Metadata_to_Model.ipynb`` (submitted study) and
``notebooks/M2M_Revision_v9.ipynb`` (revision experiments X1-X14); these modules mirror their logic.
"""
__version__ = "1.1.0"
