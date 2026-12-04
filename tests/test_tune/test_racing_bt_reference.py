"""
Regression tests for Bradley-Terry win/loss racing reference + direction (bug R-004).

``filter_parameters_bt`` had three compounding defects:

1. The Bradley-Terry *reference* config was chosen arbitrarily as the first
   config in appearance order (``reference_idx = 0``) instead of the best.
2. Elimination was therefore anchored to that arbitrary reference rather than
   the best config.
3. Wins were scored as ``perf_i > perf_j`` on the raw metric mean with no
   optimization-direction handling, so for *minimize* metrics (rmse, mae)
   "higher ability" meant *worse*, inverting elimination.

These tests pin two observable properties of the fixed function:

* **Offset invariance** — the ``pass`` decisions must not change when a large
  constant is added to every metric value (the statistical point: reference and
  direction are handled correctly, so a shared additive shift is a no-op).
* **Direction handling** — for a minimize metric (rmse) a clearly-worse config
  is eliminated and the best config is retained; for a maximize metric the
  reverse. The buggy version inverted the minimize case.

The function returns a DataFrame with columns ``.config``, ``mean``,
``ability`` and ``pass`` (one row per config).
"""

import numpy as np
import pandas as pd
import pytest

from py_tune import filter_parameters_bt, TuneResults


def _make_results(config_centers, metric="rmse", n_resamples=12, seed=0):
    """Build a TuneResults whose metrics frame has one row per (config, fold).

    Parameters
    ----------
    config_centers : dict[str, float]
        config id -> central metric value; each config gets ``n_resamples``
        noisy observations centred on its value.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cfg, center in config_centers.items():
        noise = rng.normal(0.0, 0.01, size=n_resamples)
        for i, eps in enumerate(noise):
            rows.append(
                {
                    ".config": cfg,
                    ".resample": f"Fold{i:02d}",
                    "metric": metric,
                    "value": float(center + eps),
                }
            )
    metrics_df = pd.DataFrame(rows)
    grid_df = pd.DataFrame({".config": list(config_centers.keys())})
    return TuneResults(
        metrics=metrics_df,
        predictions=pd.DataFrame(),
        workflow=None,
        resamples=None,
        grid=grid_df,
    )


def _passing(filtered):
    return set(filtered.loc[filtered["pass"], ".config"])


# ---------------------------------------------------------------------------
# Property 1: invariance to a constant offset (the statistical point)
# ---------------------------------------------------------------------------
def test_bt_pass_invariant_to_constant_offset():
    """Adding a large constant to all metric values must not change which
    configs pass.

    Catches the arbitrary-reference / no-direction defects: with the best
    config as reference and direction-signed wins, a shared additive shift
    leaves the pairwise comparisons (and therefore the abilities and pass
    decisions) unchanged.
    """
    centers = {"good": 1.0, "mid": 1.05, "bad": 5.0}
    res = _make_results(centers, metric="rmse", seed=1)
    base = _passing(filter_parameters_bt(res, alpha=0.05, metric_name="rmse"))

    shifted = _make_results(centers, metric="rmse", seed=1)
    shifted.metrics["value"] = shifted.metrics["value"] + 1000.0
    after = _passing(filter_parameters_bt(shifted, alpha=0.05, metric_name="rmse"))

    assert base == after, (
        "pass decisions changed under a constant offset; reference/direction "
        "is being chosen incorrectly."
    )


def test_bt_pass_invariant_to_config_order():
    """Pass decisions must not depend on first-appearance order of configs.

    The buggy version used ``configs[0]`` as the reference, so listing the
    worst config first could change the outcome.
    """
    centers = {"good": 1.0, "mid": 1.05, "bad": 5.0}
    res = _make_results(centers, metric="rmse", seed=2)
    reordered = {"bad": 5.0, "mid": 1.05, "good": 1.0}
    res_rev = _make_results(reordered, metric="rmse", seed=2)

    assert _passing(filter_parameters_bt(res, alpha=0.05, metric_name="rmse")) == _passing(
        filter_parameters_bt(res_rev, alpha=0.05, metric_name="rmse")
    )


# ---------------------------------------------------------------------------
# Property 2: direction handling for a minimize metric (rmse)
# ---------------------------------------------------------------------------
def test_bt_minimize_eliminates_worse_keeps_best():
    """For rmse, the high-rmse config is eliminated and the low-rmse retained.

    The buggy version scored higher raw means as wins, so for a minimize metric
    it would retain the worst config and eliminate the best.
    """
    centers = {"best": 1.0, "worst": 8.0}
    res = _make_results(centers, metric="rmse", seed=3)
    passing = _passing(filter_parameters_bt(res, alpha=0.05, metric_name="rmse"))

    assert "best" in passing, "Best (lowest-rmse) config must be retained."
    assert (
        "worst" not in passing
    ), "Worst (highest-rmse) config must be eliminated; direction inverted."


def test_bt_minimize_best_has_zero_ability():
    """The best (reference) minimize config has ability fixed at 0 and the
    worse config has a negative ability (worse than best)."""
    centers = {"best": 1.0, "worst": 8.0}
    res = _make_results(centers, metric="rmse", seed=33)
    filtered = filter_parameters_bt(res, alpha=0.05, metric_name="rmse")

    ability = dict(zip(filtered[".config"], filtered["ability"]))
    assert ability["best"] == pytest.approx(0.0, abs=1e-9)
    assert ability["worst"] < 0.0


def test_bt_minimize_offset_invariance_preserves_direction():
    """Combine both properties: shift a minimize race by a big offset and the
    same (best kept, worst dropped) decision must hold."""
    centers = {"best": 2.0, "worst": 9.0}
    res = _make_results(centers, metric="rmse", seed=4)
    res_shift = _make_results(centers, metric="rmse", seed=4)
    res_shift.metrics["value"] = res_shift.metrics["value"] + 500.0

    p = _passing(filter_parameters_bt(res, alpha=0.05, metric_name="rmse"))
    p_shift = _passing(filter_parameters_bt(res_shift, alpha=0.05, metric_name="rmse"))

    assert p == p_shift
    assert "best" in p and "worst" not in p


# ---------------------------------------------------------------------------
# Maximize-metric sanity (direction the other way)
# ---------------------------------------------------------------------------
def test_bt_maximize_eliminates_worse_keeps_best():
    """For a maximize metric (r_squared) the high config survives and the low
    config is eliminated."""
    centers = {"best": 0.95, "worst": 0.10}
    res = _make_results(centers, metric="r_squared", seed=5)
    passing = _passing(filter_parameters_bt(res, alpha=0.05, metric_name="r_squared"))

    assert "best" in passing
    assert "worst" not in passing


def test_bt_maximize_invariant_to_offset():
    centers = {"best": 0.9, "mid": 0.88, "worst": 0.2}
    res = _make_results(centers, metric="r_squared", seed=6)
    res_shift = _make_results(centers, metric="r_squared", seed=6)
    res_shift.metrics["value"] = res_shift.metrics["value"] + 100.0

    assert _passing(filter_parameters_bt(res, alpha=0.05, metric_name="r_squared")) == _passing(
        filter_parameters_bt(res_shift, alpha=0.05, metric_name="r_squared")
    )


# ---------------------------------------------------------------------------
# Shape / contract preservation
# ---------------------------------------------------------------------------
def test_bt_return_shape_unchanged():
    centers = {"a": 1.0, "b": 1.2, "c": 6.0}
    res = _make_results(centers, metric="rmse", seed=7)
    filtered = filter_parameters_bt(res, alpha=0.05, metric_name="rmse")

    assert set(filtered.columns) == {".config", "mean", "ability", "pass"}
    assert len(filtered) == 3
    assert set(filtered[".config"]) == set(centers)


def test_bt_best_always_passes_any_alpha():
    centers = {"best": 1.0, "a": 1.2, "b": 1.4, "c": 6.0}
    res = _make_results(centers, metric="rmse", seed=9)
    for alpha in (0.01, 0.05, 0.1):
        passing = _passing(filter_parameters_bt(res, alpha=alpha, metric_name="rmse"))
        assert "best" in passing


def test_bt_single_config_passes():
    res = _make_results({"only": 1.0}, metric="rmse", seed=8)
    filtered = filter_parameters_bt(res, alpha=0.05, metric_name="rmse")
    assert len(filtered) == 1
    assert bool(filtered["pass"].iloc[0]) is True
