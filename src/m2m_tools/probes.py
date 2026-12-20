"""Deterministic signal probes and record reconciliation.

Array-based re-implementations of the probes in the experiment notebook
(``probe_rate``, ``probe_acc_unit``, ``probe_gyro_unit``, ``verify_record``). The logic,
thresholds and sampling limits are identical; only the input format differs
(lists of NumPy arrays instead of the notebook's session store), so the probes can be
applied to any inertial dataset.

Paper reference: Section 4.3, Eqs. (6)-(10), and the revision (v1.1.0): the physics-based gyroscope probe
and the reconciliation policies (overwrite / review / physics).
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as _spstats

#: Resting-gravity bands (native units) -> unit. Open intervals, as in the notebook.
ACC_BANDS = (("g", 0.6, 1.5), ("m/s^2", 6.0, 14.0), ("milli-g", 600.0, 1500.0))
#: 99th-percentile angular-rate threshold separating rad/s from deg/s.
GYRO_THRESHOLD = 20.0
#: Relative tolerance for confirming a documented sampling rate.
RATE_TOLERANCE = 0.10


# --------------------------------------------------------------------------- sampling rate
def rate_from_timestamps(t: Sequence[float]) -> Optional[float]:
    """Sampling rate (Hz) from timestamps in seconds: 1 / median positive inter-sample interval."""
    t = np.asarray(t, dtype=float)
    d = np.diff(t)
    d = d[(d > 0) & np.isfinite(d)]
    return float(1.0 / np.median(d)) if len(d) > 10 else None


def probe_sampling_rate(session_rates: Iterable[Optional[float]]) -> Tuple[Optional[float], Optional[List[int]]]:
    """Median session rate and the set of distinct session rates (rounded to 1 Hz). ``(None, None)`` if no timestamps.

    v1.1.0: rates were previously rounded to the nearest 10 Hz, which would have flagged a correctly documented
    25 Hz or 15 Hz dataset as contradicted (and mapped 5 Hz to 0). None of the nine study datasets triggered this.
    """
    rates = [r for r in session_rates if r]
    if not rates:
        return None, None
    return float(np.median(rates)), sorted(set(int(round(r)) for r in rates))


def rate_is_consistent(documented, measured_median: float, measured_set: Optional[List[int]] = None,
                       tol: float = RATE_TOLERANCE) -> bool:
    """True if every documented rate lies within ``tol`` of a measured rate (Eq. 6 consistency rule)."""
    docs = documented if isinstance(documented, list) else [documented]
    docs = [d for d in docs if isinstance(d, (int, float))]
    refs = measured_set or [measured_median]
    return bool(docs) and all(any(abs(d - r) / r <= tol for r in refs) for d in docs)


# --------------------------------------------------------------------------- accelerometer unit
def resting_gravity_magnitude(acc_xyz: np.ndarray, max_samples: int = 2000) -> Optional[float]:
    """Mean |a| inside the lowest-variance rolling window of one tri-axial accelerometer session."""
    v = np.asarray(acc_xyz, dtype=float)[:max_samples]
    n = len(v)
    if n == 0 or v.ndim != 2 or v.shape[1] != 3:
        return None
    norm = np.linalg.norm(v, axis=1)
    w = max(10, n // 20)
    stds = pd.Series(norm).rolling(w).std().values
    means = pd.Series(norm).rolling(w).mean().values
    ok = ~np.isnan(stds)
    return float(means[ok][np.argmin(stds[ok])]) if ok.sum() > 0 else None


def accelerometer_unit_from_magnitude(m: Optional[float]) -> Optional[str]:
    """Map a resting gravity magnitude to g, m/s^2 or milli-g (Eq. 8); ``None`` if outside every band."""
    if m is None:
        return None
    for unit, lo, hi in ACC_BANDS:
        if lo < m < hi:
            return unit
    return None


def probe_accelerometer_unit(sessions: Iterable[np.ndarray], max_sessions: int = 400) -> Tuple[Optional[str], Optional[float]]:
    """Unit and median resting magnitude over sessions.

    ``sessions`` yields ``[N, 3]`` arrays (one tri-axial accelerometer per array; pass one array per
    session *and* placement, as the notebook does).
    """
    mags = []
    for i, s in enumerate(sessions):
        if i >= max_sessions:
            break
        m = resting_gravity_magnitude(s)
        if m is not None:
            mags.append(m)
    if not mags:
        return None, None
    m = float(np.median(mags))
    return accelerometer_unit_from_magnitude(m), m


# --------------------------------------------------------------------------- gyroscope unit
def probe_gyroscope_unit(sessions: Iterable[np.ndarray], max_sessions: int = 400,
                         threshold: float = GYRO_THRESHOLD) -> Tuple[Optional[str], Optional[float]]:
    """deg/s if the median over sessions of the 99th percentile of |omega| (pooled over all gyroscope
    axes and channels of a session) exceeds ``threshold``, else rad/s (Eq. 9).

    This is a behavioural heuristic: it never abstains and was wrong in 11.8 % of 254 trials with known units
    (28.6 % on static activities). Under the review policy its conflicts are routed to a person; prefer
    :func:`probe_gyroscope_unit_physics` where accelerometer and gyroscope share a placement."""
    q = []
    for i, s in enumerate(sessions):
        if i >= max_sessions:
            break
        s = np.asarray(s, dtype=float)
        if s.size:
            q.append(np.percentile(np.abs(s), 99))
    if not q:
        return None, None
    p99 = float(np.median(q))
    return ("deg/s" if p99 > threshold else "rad/s"), p99


# --------------------------------------------------------------------------- reconciliation
def reconcile(documented, probed, consistent: bool):
    """Eq. (10): keep the documented value if the probe is undefined or agrees, otherwise adopt the probe.

    Returns ``(value, status)`` with status in {"unverifiable", "confirmed", "contradicted"}.
    A missing documented value counts as contradicted whenever the probe is defined.
    """
    if probed is None:
        return documented, "unverifiable"
    if consistent:
        return documented, "confirmed"
    return probed, "contradicted"


# --------------------------------------------------------------------------- gyroscope unit, physics-based (v1.1.0)
#: Ratio bands of median |omega x g_hat| / |d g_hat / dt|: ~1 for rad/s, ~57.3 for deg/s.
PHYS_RAD = (0.4, 2.5)
PHYS_DEG = (0.4 * 180 / np.pi, 2.5 * 180 / np.pi)
PHYS_MIN_PAIRS = 200
PHYS_MIN_RHO = 0.3


def _movavg(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0)
    return (c[k:] - c[:-k]) / k


def gyro_physics_pairs(acc: np.ndarray, gyr: np.ndarray, rate: float, max_samples: int = 6000):
    """Per-sample pairs (|d g_hat/dt| in rad/s, |omega x g_hat| in gyroscope units) on quasi-static samples.

    ``acc`` and ``gyr`` are ``[N, 3]`` arrays from the same placement; ``rate`` is the sampling rate in Hz.
    On quasi-static samples the gravity direction seen by the accelerometer turns with the sensor, so
    d g_hat / dt = -omega x g_hat. Returns ``None`` if the session is too short or not finite.
    """
    a = np.asarray(acc[:max_samples], float)
    w = np.asarray(gyr[:max_samples], float)
    k = max(3, int(round(0.25 * rate)))
    if len(a) < 4 * k or not (np.isfinite(a).all() and np.isfinite(w).all()):
        return None
    a, w = _movavg(a, k), _movavg(w, k)
    nrm = np.linalg.norm(a, axis=1)
    med = float(np.median(nrm))
    if not np.isfinite(med) or med <= 0:
        return None
    g = a / np.maximum(nrm, 1e-9)[:, None]
    dg = np.linalg.norm(g[2:] - g[:-2], axis=1) * rate / 2.0
    cr = np.linalg.norm(np.cross(w[1:-1], g[1:-1]), axis=1)
    quasi = np.abs(nrm / med - 1) < 0.10
    q = quasi[2:] & quasi[:-2] & quasi[1:-1]
    keep = q & (dg > 0.2) & (dg < 6.0) & np.isfinite(cr)
    return dg[keep], cr[keep]


def decide_gyro_physics(dg: np.ndarray, cr: np.ndarray):
    """``(unit or None, median ratio, pairs, Spearman rho)``; ``None`` means the probe abstains."""
    dg, cr = np.asarray(dg, float), np.asarray(cr, float)
    if len(dg) < PHYS_MIN_PAIRS:
        return None, None, int(len(dg)), None
    ratio = float(np.median(cr / dg))
    sub = np.arange(len(dg)) if len(dg) <= 20000 else np.random.default_rng(0).choice(len(dg), 20000, replace=False)
    rho = float(_spstats.spearmanr(dg[sub], cr[sub])[0])
    unit = None
    if np.isfinite(rho) and rho >= PHYS_MIN_RHO:
        if PHYS_RAD[0] <= ratio <= PHYS_RAD[1]:
            unit = "rad/s"
        elif PHYS_DEG[0] <= ratio <= PHYS_DEG[1]:
            unit = "deg/s"
    return unit, ratio, int(len(dg)), rho


def probe_gyroscope_unit_physics(sessions, max_sessions: int = 400):
    """Physics-based gyroscope unit over sessions of ``(acc [N,3], gyr [N,3], rate_hz)`` from one placement.

    Returns ``(unit or None, median ratio, pairs, rho)``. In the study it decided 44.9 % of 254 trials with
    known units and was never wrong; it abstained on MHEALTH (rho 0.04) and USC-HAD (ratio 13.5).
    """
    D, C = [], []
    for i, (acc, gyr, rate) in enumerate(sessions):
        if i >= max_sessions:
            break
        r = gyro_physics_pairs(acc, gyr, float(rate))
        if r is not None and len(r[0]):
            D.append(r[0]); C.append(r[1])
    if not D:
        return None, None, 0, None
    return decide_gyro_physics(np.concatenate(D), np.concatenate(C))


# --------------------------------------------------------------------------- reconciliation policies (v1.1.0)
POLICIES = ("overwrite", "review", "physics")


def reconcile_policy(documented, probed, consistent: bool, evidence: str = "physical", policy: str = "review"):
    """Reconciliation under the revision's policies. ``evidence`` is ``"physical"`` (timestamps, resting
    gravity, file contents, physics gyroscope probe) or ``"heuristic"`` (99th-percentile gyroscope rule).

    * ``overwrite``: Eq. (10) for every probe (the submitted rule).
    * ``review`` (default of v1.1.0): Eq. (10) for physical evidence; a heuristic contradiction keeps the
      documented value and returns status ``"review"``; a heuristic gap fill is kept but flagged ``"review"``.
    * ``physics``: as ``review``, with the heuristic replaced by the physics probe by the caller; an abstaining
      physics probe (``probed is None``) on a field that needs checking should be routed to review by the caller.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    value, status = reconcile(documented, probed, consistent)
    if policy == "overwrite" or evidence == "physical" or status != "contradicted":
        return value, status
    if documented is None:
        return probed, "review"
    return documented, "review"
