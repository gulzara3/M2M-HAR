"""Recompute the headline statistics of the revised manuscript (v1.1.0) from results/revision.

Usage (from the repository root):
    python analysis/revision_stats.py            # prints the summary and writes results/revision/revision_stats.json

Every value is recomputed from per-row tables, not copied from the notebook's summaries, so this script is an
independent check of the numbers in Sections 6.3-6.7 and Table 11 of the revised manuscript.
"""
import json
from pathlib import Path

import pandas as pd

from m2m_tools.stats import dataset_level

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "revision" / "tables"
DS4 = ["harth", "mhealth", "motionsense", "uschad"]
OUT = {}


def diff(rows, a, b, metric="acc", datasets=None):
    p = rows.groupby(["dataset", "config"])[metric].mean().unstack()
    d = p[a] - p[b]
    return d.loc[datasets] if datasets else d


def show(name, d, margin=None):
    s = dataset_level(d.values, margin)
    s["per_dataset"] = {k: round(float(v), 2) for k, v in d.items()}
    OUT[name] = s
    extra = f"; TOST(±{margin}) p = {s['tost_p']:.3f}" if margin else ""
    print(f"{name:<34} mean {s['mean']:+6.2f}  ({s['n_positive']}/{s['n']} > 0)  LODO {s['lodo_min']:+.2f}..{s['lodo_max']:+.2f}"
          f"  t {s['t_lo']:+.2f}..{s['t_hi']:+.2f}  sign-flip p = {s['p_signflip']:.3f}{extra}")


x1 = pd.read_csv(TAB / "X1_conditions_common_intervals_rows.csv")
print("X1  E3 on common labelled intervals (four held-out datasets, seed-averaged), accuracy points")
for a, b in (("M4_gold", "M3_verified"), ("M3_verified", "M2_extracted"), ("M3_verified", "M0_none"),
             ("M4_gold", "M0_none"), ("M1_generic", "M0_none")):
    show(f"{a} - {b}", diff(x1, a, b, datasets=DS4), 3.0 if a == "M4_gold" and b == "M3_verified" else None)

x4 = pd.read_csv(TAB / "X4_factorial_effects.csv")
print("\nX4  physical normalisation x channel text (dataset-level effects from the released table)")
for key in ("gold phys + generic text", "probe phys + generic text"):
    r = x4[(x4.metric == "acc") & x4.comparison.str.startswith(key)].iloc[0]
    print(f"{key + ' - M1':<34} mean {r['mean']:+6.2f}  ({int(r.n_positive)}/4 > 0)")
    OUT[key + " - M1"] = dict(mean=float(r["mean"]), n_positive=int(r.n_positive))

x14 = pd.read_csv(TAB / "X14_outer_fold_rows.csv")
print("\nX14 pre-registered leave-one-dataset-out test (nine datasets, seed 0), M4 - M3")
show("X14 accuracy (M4 - M3)", diff(x14, "M4_gold", "M3_verified"), 3.0)
show("X14 macro-F1 (M4 - M3)", diff(x14, "M4_gold", "M3_verified", "f1"), 3.0)
print(f"   non-inferiority at 3 points (secondary, not pre-registered): p = {OUT['X14 accuracy (M4 - M3)']['noninferiority_p']:.3f}")

(ROOT / "results" / "revision" / "revision_stats.json").write_text(json.dumps(OUT, indent=1))
print("\nwritten: results/revision/revision_stats.json")
