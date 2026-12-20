"""Copy the paper figures, numbered as in the manuscript, into figures/.

v1.1.0: Figs. 6-9 of the revised manuscript come from the revision experiments (common intervals,
dataset-level effects, E4 without significance marks, leak-free few-shot) and are produced by
notebooks/M2M_Revision_v9.ipynb. The submitted versions of Figs. 6-9, regenerated here from the v1.0.0
outputs, are written to figures/submitted_v1.0/ so that they never overwrite the revised figures.

Usage (from the repository root, after the two analysis scripts):
    python analysis/collect_figures.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results" / "paper_analysis" / "figs"
D = ROOT / "analysis" / "diagrams"
FIGS = [  # (manuscript number, short name, source stem)
    (1, "framework", D / "fig_framework"),
    (2, "encoder", D / "fig_encoder"),
    (3, "extraction", A / "Fig2_extraction"),
    (4, "probes", A / "FigP_probes"),
    (5, "verification", A / "FigV_verification"),
    (6, "conditions", A / "Fig4_conditions"),
    (7, "forest", A / "FigF_forest"),
    (8, "defects", A / "Fig5_defects"),
    (9, "fewshot", A / "Fig6_fewshot"),
    (10, "value_reliability", A / "FigQ_value_reliability"),
]
out = ROOT / "figures"
out.mkdir(exist_ok=True)
SUBMITTED_ONLY = {6, 7, 8, 9}
sub = out / "submitted_v1.0"
sub.mkdir(exist_ok=True)
for n, name, src in FIGS:
    dest = sub if n in SUBMITTED_ONLY else out
    for ext in ("png", "pdf"):
        f = Path(f"{src}.{ext}")
        if f.exists():
            shutil.copy(f, dest / f"Fig{n:02d}_{name}.{ext}")
            print(dest.relative_to(ROOT).as_posix() + "/" + f"Fig{n:02d}_{name}.{ext}")
