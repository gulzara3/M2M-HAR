"""Tests for the v1.1.0 revision: fixed rate probe, physics gyroscope probe, reconciliation policies,
dataset-level statistics and the released revision artefacts (pre-registration, X1, X4, X14)."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from m2m_tools.probes import (decide_gyro_physics, gyro_physics_pairs, probe_gyroscope_unit_physics,
                              probe_sampling_rate, rate_is_consistent, reconcile_policy)
from m2m_tools.stats import dataset_level

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "results" / "revision"
TAB = REV / "tables"
DS4 = ["harth", "mhealth", "motionsense", "uschad"]


# --------------------------------------------------------------------------- probes
def test_rate_probe_keeps_non_multiples_of_ten():
    med, rates = probe_sampling_rate([25.0, 25.1, 24.9])
    assert rates == [25]
    assert rate_is_consistent(25, med, rates)
    assert probe_sampling_rate([5.0, 5.0])[1] == [5]


def simulate_imu(n=6000, rate=50.0, seed=0, deg=False, acc_scale=1.0, lin=0.05):
    """Rigid-body rotation with known angular rate (the self-test of the revision notebook)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / rate
    w = np.stack([sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in
                      zip(rng.uniform(0.3, 1.2, 3), rng.uniform(0.2, 1.5, 3), rng.uniform(0, 6.28, 3)))
                  for _ in range(3)], 1)
    g = np.zeros((n, 3)); g[0] = [0, 0, 1.0]
    for i in range(1, n):
        gi = g[i - 1] - np.cross(w[i - 1], g[i - 1]) / rate
        g[i] = gi / np.linalg.norm(gi)
    acc = (g + lin * rng.standard_normal((n, 3))) * acc_scale
    gyr = (w + 0.02 * rng.standard_normal((n, 3))) * (180 / np.pi if deg else 1.0)
    return acc, gyr


@pytest.mark.parametrize("deg", [False, True])
@pytest.mark.parametrize("rate", [25.0, 50.0, 100.0])
def test_physics_probe_recovers_known_unit(deg, rate):
    acc, gyr = simulate_imu(rate=rate, deg=deg, acc_scale=9.81)
    unit, ratio, pairs, rho = probe_gyroscope_unit_physics([(acc, gyr, rate)])
    assert unit == ("deg/s" if deg else "rad/s") and pairs >= 200 and rho >= 0.3


def test_physics_probe_abstains_on_unrelated_gyroscope():
    acc, gyr = simulate_imu(seed=9)
    noise = np.random.default_rng(1).standard_normal(gyr.shape)
    assert decide_gyro_physics(*gyro_physics_pairs(acc, noise, 50.0))[0] is None


def test_reconciliation_policies():
    # physical evidence overwrites under every policy
    assert reconcile_policy("g", "m/s^2", False, "physical", "review") == ("m/s^2", "contradicted")
    # heuristic conflict: overwrite (submitted) vs review (v1.1.0 default)
    assert reconcile_policy("deg/s", "rad/s", False, "heuristic", "overwrite") == ("rad/s", "contradicted")
    assert reconcile_policy("deg/s", "rad/s", False, "heuristic", "review") == ("deg/s", "review")
    assert reconcile_policy(None, "rad/s", False, "heuristic", "review") == ("rad/s", "review")
    assert reconcile_policy("rad/s", "rad/s", True, "heuristic", "review") == ("rad/s", "confirmed")
    with pytest.raises(ValueError):
        reconcile_policy("g", "g", True, policy="other")


# --------------------------------------------------------------------------- statistics
def test_dataset_level_minimum_signflip_p():
    out = dataset_level([1.0, 2.0, 3.0, 4.0])
    assert out["p_signflip"] == pytest.approx(0.125)        # two of 16 sign patterns
    assert out["n_positive"] == 4 and out["lodo_min"] == pytest.approx(2.0)


# --------------------------------------------------------------------------- released artefacts
def _pivot(rows, metric, a, b):
    p = rows.groupby(["dataset", "config"])[metric].mean().unstack()
    return (p[a] - p[b])


def test_x1_m4_minus_m3_on_common_intervals():
    rows = pd.read_csv(TAB / "X1_conditions_common_intervals_rows.csv")
    d = _pivot(rows, "acc", "M4_gold", "M3_verified").loc[DS4].values
    out = dataset_level(d, margin=3.0)
    assert out["mean"] == pytest.approx(0.79, abs=0.01)
    assert out["tost_p"] > 0.05                               # equivalence not supported (paper, Section 6.3)
    assert rows.processable_pct.min() == 100.0                 # every interval processable by every condition


def test_x4_probe_only_normalisation_effect():
    eff = pd.read_csv(TAB / "X4_factorial_effects.csv")
    r = eff[(eff.metric == "acc") & eff.comparison.str.startswith("probe phys + generic text")].iloc[0]
    assert r["mean"] == pytest.approx(11.58, abs=0.01) and int(r.n_positive) == 4


def test_x14_preregistered_confirmatory_result():
    rows = pd.read_csv(TAB / "X14_outer_fold_rows.csv")
    assert rows.dataset.nunique() == 9 and set(rows.config) == {"M3_verified", "M4_gold"}
    d = _pivot(rows, "acc", "M4_gold", "M3_verified").values
    out = dataset_level(d, margin=3.0)
    assert out["mean"] == pytest.approx(-2.32, abs=0.01)
    assert out["tost_p"] == pytest.approx(0.363, abs=0.002)   # pre-registered TOST: equivalence not established
    assert out["p_signflip"] == pytest.approx(0.258, abs=0.002)
    assert out["noninferiority_p"] == pytest.approx(0.011, abs=0.001)   # secondary, not pre-registered
    eq = pd.read_csv(TAB / "X14_confirmatory_equivalence.csv").set_index("metric")
    assert eq.loc["acc", "tost_p_dataset_level"] == pytest.approx(out["tost_p"], abs=1e-3)


def test_preregistration_precedes_outer_fold_runs():
    pre = json.loads((REV / "prereg.json").read_text())
    assert pre["equivalence_margin_points"] == 3.0 and pre["outer_fold_runs_finished_at_writing"] == 0
    written = datetime.strptime(pre["written"], "%Y-%m-%d %H:%M:%S")
    lodo = [json.loads(line) for line in (REV / "manifest.jsonl").read_text().splitlines()
            if line.strip() and "LODO" in line]
    assert len(lodo) >= 18
    assert all(datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S") > written for r in lodo)


def test_no_ai_generated_annotation_is_released():
    assert not list(TAB.glob("X13_*")), "X13 tables come from an AI-generated pass and are not released"
    tpl = pd.read_csv(ROOT / "data" / "annotator2_template" / "annotator2_fields.csv")
    assert tpl["value"].isna().all(), "the annotator template must be blank"


def test_revised_figures_present():
    for f in ("Fig06_E3_common_intervals", "Fig07_dataset_level_effects", "Fig08_E4_defect_costs",
              "Fig09_fewshot_protocols"):
        assert (ROOT / "figures" / f"{f}.png").exists()


def test_documentation_audit_matches_manuscript():
    """Hand audit (Table 5): unit stated for 5 of 9 datasets; 80.0 % of 50 stated and 17.5 % of 40 unstated cases."""
    audit = pd.read_csv(REV / "documentation_audit.csv")
    stated = set(audit.loc[audit.accelerometer_unit_stated == True, "dataset"])
    assert len(stated) == 5 and int(audit.sampling_rate_stated.sum()) == 8
    s = pd.read_csv(REV / "extraction_variants" / "X6_extraction_scores_rows.csv")
    a = s[(s.field == "accelerometer_unit") & s.variant.isin(["zeroshot", "retrieval"]) & (s.model != "regex-parser")]
    inside, outside = a[a.dataset.isin(stated)], a[~a.dataset.isin(stated)]
    assert len(inside) == 50 and round(inside.score.mean() * 100, 1) == 80.0
    assert len(outside) == 40 and round(outside.score.mean() * 100, 1) == 17.5
