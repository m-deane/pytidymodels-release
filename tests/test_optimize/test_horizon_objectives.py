"""Horizon reducers and risk-aware objective scores (spec ACs 13, 14, 15, 16, 44)."""

import pandas as pd
import pytest

from py_optimize.search import horizon_score, objective_score, risk_score


def test_horizon_score_reduce_sum_mean_last():
    """Reducers under maximize match the hand totals of the point path.

    Path ``[1, 2, 3]``: sum 6, mean 2, last 3. A frame's interval columns
    are not part of that total (sum of ``.pred`` is 6, not 306).
    Minimize and target wrap the reduced value: sum 6 against target 5 is -1.
    """
    path = [1.0, 2.0, 3.0]
    assert horizon_score(path, objective="maximize", reduce="sum") == pytest.approx(6.0)
    assert horizon_score(path, objective="maximize", reduce="mean") == pytest.approx(2.0)
    assert horizon_score(path, objective="maximize", reduce="last") == pytest.approx(3.0)

    frame = pd.DataFrame({".pred": path, ".pred_lower": [100.0, 100.0, 100.0]})
    assert horizon_score(frame, objective="maximize", reduce="sum") == pytest.approx(6.0)
    assert horizon_score(path, objective="minimize", reduce="sum") == pytest.approx(-6.0)
    assert horizon_score(path, objective="target", target=5.0, reduce="sum") == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        horizon_score(path, objective="maximize", reduce="nope")


def test_quantile_objective_requires_quantile_columns():
    """``objective='quantile'`` reads a matching column and never invents one."""
    frame = pd.DataFrame(
        {
            ".pred": [10.0, 12.0],
            ".pred_quantile_0.5": [9.0, 11.0],
            ".pred_lower": [1.0, 1.0],
        }
    )
    columns_before = list(frame.columns)
    with pytest.raises(ValueError, match="quantile"):
        risk_score(frame, objective="quantile", quantile=0.1)
    assert list(frame.columns) == columns_before

    bare = pd.DataFrame({".pred": [10.0, 12.0]})
    with pytest.raises(ValueError, match="quantile"):
        risk_score(bare, objective="quantile", quantile=0.1)

    matched = pd.DataFrame({".pred_quantile_0.1": [3.0, 5.0], ".pred": [10.0, 12.0]})
    # Hand total of the 0.1 column, not the point column: mean 4, sum 8, last 5.
    assert risk_score(matched, objective="quantile", quantile=0.1, reduce="mean") == pytest.approx(
        4.0
    )
    assert risk_score(matched, objective="quantile", quantile=0.1, reduce="sum") == pytest.approx(
        8.0
    )
    assert risk_score(matched, objective="quantile", quantile=0.1, reduce="last") == pytest.approx(
        5.0
    )
    percent = pd.DataFrame({".pred_q10": [3.0, 5.0]})
    assert risk_score(percent, objective="quantile", quantile=0.1) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        risk_score(matched, objective="nope", quantile=0.1)


def test_cvar_uses_distributional_intervals_or_quantiles():
    """Distributional CVaR (Helwyr55).

    Quantile path, alpha=0.2: columns at 0.1 and 0.2 contribute
    ``[3, 5]`` and ``[4, 6]``. Mean of ``[3, 5, 4, 6]`` is 4.5.
    The 0.5 column and any lower-bound column stay out of that mean.
    Intervals only: mean of ``.pred_lower`` ``[3, 5]`` is 4.0
    (and the same for ``.conf_lo``).
    """
    quantiles = pd.DataFrame(
        {
            ".pred_quantile_0.1": [3.0, 5.0],
            ".pred_quantile_0.2": [4.0, 6.0],
            ".pred_quantile_0.5": [9.0, 11.0],
            ".pred_lower": [100.0, 100.0],
            ".pred": [10.0, 12.0],
        }
    )
    assert risk_score(quantiles, objective="cvar", alpha=0.2) == pytest.approx(4.5)

    intervals = pd.DataFrame({".pred_lower": [3.0, 5.0], ".pred": [10.0, 12.0]})
    assert risk_score(intervals, objective="cvar", alpha=0.2) == pytest.approx(4.0)
    assert risk_score(intervals, objective="cvar", alpha=1.0) == pytest.approx(4.0)

    conf = pd.DataFrame({".conf_lo": [3.0, 5.0], ".conf_hi": [100.0, 100.0], ".pred": [10.0, 12.0]})
    assert risk_score(conf, objective="cvar", alpha=0.2) == pytest.approx(4.0)

    above_alpha = pd.DataFrame(
        {
            ".pred_quantile_0.5": [9.0, 11.0],
            ".pred_lower": [1.0, 1.0],
            ".pred": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="quantile"):
        risk_score(above_alpha, objective="cvar", alpha=0.2)

    upper_only = pd.DataFrame({".pred_upper": [9.0, 11.0], ".pred": [1.0, 2.0]})
    with pytest.raises(ValueError, match="lower"):
        risk_score(upper_only, objective="cvar", alpha=0.5)


def test_scalar_objective_score_unchanged():
    """Scalar maximize / minimize / target stay the pre-horizon numbers."""
    assert objective_score(10.0, "maximize", None) == pytest.approx(10.0)
    assert objective_score(10.0, "minimize", None) == pytest.approx(-10.0)
    assert objective_score(10.0, "target", 7.0) == pytest.approx(-3.0)
    with pytest.raises(ValueError, match="target"):
        objective_score(10.0, "target", None)
    with pytest.raises(ValueError, match="nope"):
        objective_score(10.0, "nope", None)
    # ``cvar`` / ``quantile`` without a path are not silently maximize.
    with pytest.raises(ValueError):
        objective_score(10.0, "cvar", None)
    with pytest.raises(ValueError):
        objective_score(10.0, "quantile", None)


def test_cvar_falls_back_to_point_path_tail_mean():
    """Point-path fallback when no interval or quantile columns are present.

    ``.pred = [1, 2, 10, 20]``, H=4, alpha=0.5, ``ceil(0.5 * 4) = 2``,
    mean of the lowest two point predictions ``[1, 2]`` is 1.5.
    Order on the path does not matter. ``ceil(0.3 * 4) = 2`` is the same
    tail. ``alpha=0.01`` still keeps ``max(1, ceil(...))`` one point,
    the lowest, which is 1.
    """
    frame = pd.DataFrame({".pred": [1.0, 2.0, 10.0, 20.0], "other": [100.0, 100.0, 100.0, 100.0]})
    assert risk_score(frame, objective="cvar", alpha=0.5) == pytest.approx(1.5)

    unsorted = pd.DataFrame({".pred": [20.0, 1.0, 10.0, 2.0]})
    assert risk_score(unsorted, objective="cvar", alpha=0.5) == pytest.approx(1.5)
    assert risk_score(unsorted, objective="cvar", alpha=0.3) == pytest.approx(1.5)
    assert risk_score(unsorted, objective="cvar", alpha=0.01) == pytest.approx(1.0)
    # alpha=1 uses every point: (1 + 2 + 10 + 20) / 4 = 8.25.
    assert risk_score(frame, objective="cvar", alpha=1.0) == pytest.approx(8.25)

    with pytest.raises(ValueError):
        risk_score(frame, objective="cvar")
    with pytest.raises(ValueError):
        risk_score(frame, objective="cvar", alpha=0.0)
    with pytest.raises(ValueError):
        risk_score(frame, objective="cvar", alpha=1.5)
