"""Golden tests for weighted_interval_score (metrics-postprocessing-05).

The reference is the scoringutils / Bracher weighted interval score
(``weigh=TRUE``, median counted once) and yardstick v1.4.0
``wis_one_quantile`` (``2 * mean(pinball)``). Both are computed by hand below
and are not copied from the implementation.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_tune import fit_resamples
from py_tune.racing import _is_maximize_metric
from py_tune.tune import _compute_fold_metrics
from py_workflows.workflow import workflow
from py_workflows.workflow_fit import WorkflowFit
from py_workflowsets.ranking import _is_lower_better
from py_yardstick import (
    get_metric_direction,
    metric_set,
    rmse,
    weighted_interval_score,
)

# Fixture ``wis_interval_10_90``: one 0.1/0.9 interval plus a point forecast.
# alpha = 0.2, K = 1, weight denominator = 1.5.
#   row y=5, m=4, [2, 8]: IS = 6,  WIS = (0.5*1 + 0.1*6) / 1.5 = 11/15
#   row y=0, m=4, [2, 8]: IS = 26, WIS = (0.5*4 + 0.1*26) / 1.5 = 46/15
#   row y=6, m=4, [2, 8]: IS = 6,  WIS = (0.5*2 + 0.1*6) / 1.5 = 16/15
# mean = 73/45.
GOLDEN_TRUTH = pd.Series([5.0, 0.0, 6.0])
GOLDEN_POINT = pd.Series([4.0, 4.0, 4.0])
GOLDEN_LOWER = pd.Series([2.0, 2.0, 2.0])
GOLDEN_UPPER = pd.Series([8.0, 8.0, 8.0])
GOLDEN_WIS = 73.0 / 45.0

# yardstick docs (v1.4.0): levels c(.2, .4, .6, .8), preds rbind(1:4, 8:11),
# truth c(3.3, 7.1). No median. Row scores 0.65 and 1.90; mean 1.275.
YARDSTICK_TRUTH = pd.Series([3.3, 7.1])
YARDSTICK_LEVELS = [0.2, 0.4, 0.6, 0.8]
YARDSTICK_FRAME = pd.DataFrame(
    {
        ".pred_q20": [1.0, 8.0],
        ".pred_q40": [2.0, 9.0],
        ".pred_q60": [3.0, 10.0],
        ".pred_q80": [4.0, 11.0],
    }
)
YARDSTICK_WIS = 1.275


def _hand_interval_wis(y, point, lower, upper, alpha):
    """One-row Bracher WIS for a single central interval plus the median."""
    width = upper - lower
    under = (2.0 / alpha) * (lower - y) if y < lower else 0.0
    over = (2.0 / alpha) * (y - upper) if y > upper else 0.0
    interval_score = width + under + over
    return (0.5 * abs(y - point) + (alpha / 2.0) * interval_score) / 1.5


def _hand_pinball_wis(y, level_value_pairs):
    """Yardstick row score: 2 * mean pinball across the supplied levels."""
    losses = []
    for level, value in level_value_pairs:
        diff = y - value
        losses.append(level * diff if diff >= 0.0 else (level - 1.0) * diff)
    return 2.0 * float(np.mean(losses))


def _value(frame: pd.DataFrame) -> float:
    assert list(frame.columns) == ["metric", "value"]
    assert frame["metric"].tolist() == ["weighted_interval_score"]
    assert len(frame) == 1
    return float(frame["value"].iloc[0])


def test_golden_interval_10_90_matches_hand_and_pinball():
    """Named fixture wis_interval_10_90: 0.1/0.9 bounds plus the point forecast."""
    hand_rows = [
        _hand_interval_wis(y, m, lo, hi, alpha=0.2)
        for y, m, lo, hi in zip(GOLDEN_TRUTH, GOLDEN_POINT, GOLDEN_LOWER, GOLDEN_UPPER)
    ]
    pinball_rows = [
        _hand_pinball_wis(y, [(0.1, lo), (0.5, m), (0.9, hi)])
        for y, m, lo, hi in zip(GOLDEN_TRUTH, GOLDEN_POINT, GOLDEN_LOWER, GOLDEN_UPPER)
    ]
    assert float(np.mean(hand_rows)) == pytest.approx(GOLDEN_WIS)
    assert float(np.mean(pinball_rows)) == pytest.approx(GOLDEN_WIS)

    result = weighted_interval_score(
        GOLDEN_TRUTH,
        GOLDEN_POINT,
        lower=GOLDEN_LOWER,
        upper=GOLDEN_UPPER,
        quantile_levels=(0.1, 0.9),
    )
    assert _value(result) == pytest.approx(GOLDEN_WIS)
    # Default levels are the same 0.1/0.9 interval.
    assert _value(
        weighted_interval_score(GOLDEN_TRUTH, GOLDEN_POINT, lower=GOLDEN_LOWER, upper=GOLDEN_UPPER)
    ) == pytest.approx(GOLDEN_WIS)


def test_golden_frame_with_point_column_matches():
    frame = pd.DataFrame(
        {
            ".pred_q10": GOLDEN_LOWER,
            ".pred": GOLDEN_POINT,
            ".pred_q90": GOLDEN_UPPER,
        }
    )
    assert _value(weighted_interval_score(GOLDEN_TRUTH, frame)) == pytest.approx(GOLDEN_WIS)
    bounds = pd.DataFrame(
        {".pred": GOLDEN_POINT, ".pred_lower": GOLDEN_LOWER, ".pred_upper": GOLDEN_UPPER}
    )
    assert _value(weighted_interval_score(GOLDEN_TRUTH, bounds)) == pytest.approx(GOLDEN_WIS)


def test_point_component_is_not_optional_on_the_golden_fixture():
    """Dropping the median term is a different number (mean of 0.6, 2.6, 0.6)."""
    scored = _value(
        weighted_interval_score(GOLDEN_TRUTH, GOLDEN_POINT, lower=GOLDEN_LOWER, upper=GOLDEN_UPPER)
    )
    without_point = float(np.mean([0.6, 2.6, 0.6]))
    assert scored == pytest.approx(GOLDEN_WIS)
    assert scored != pytest.approx(without_point)


def test_yardstick_doc_example_without_median():
    result = weighted_interval_score(
        YARDSTICK_TRUTH, YARDSTICK_FRAME, quantile_levels=YARDSTICK_LEVELS
    )
    assert _value(result) == pytest.approx(YARDSTICK_WIS)
    matrix = YARDSTICK_FRAME.to_numpy(dtype=float)
    assert _value(
        weighted_interval_score(YARDSTICK_TRUTH, matrix, quantile_levels=YARDSTICK_LEVELS)
    ) == pytest.approx(YARDSTICK_WIS)


def test_two_intervals_plus_median_match_both_definitions():
    """levels 0.1, 0.25, 0.5, 0.75, 0.9 and y=10, quantiles 1,2,3,4,5 → 154/25."""
    truth = pd.Series([10.0])
    frame = pd.DataFrame(
        {
            ".pred_q10": [1.0],
            ".pred_q25": [2.0],
            ".pred_q50": [3.0],
            ".pred_q75": [4.0],
            ".pred_q90": [5.0],
        }
    )
    expected = 154.0 / 25.0
    pinball = _hand_pinball_wis(
        10.0, [(0.1, 1.0), (0.25, 2.0), (0.5, 3.0), (0.75, 4.0), (0.9, 5.0)]
    )
    assert pinball == pytest.approx(expected)
    assert _value(weighted_interval_score(truth, frame)) == pytest.approx(expected)


def test_non_symmetric_levels_use_pinball_average():
    """0.3 has no complement, so the score is yardstick's pinball form (0.6)."""
    value = _value(
        weighted_interval_score(
            pd.Series([3.0]),
            np.array([[1.0, 2.0, 4.0]]),
            quantile_levels=[0.2, 0.3, 0.8],
        )
    )
    assert value == pytest.approx(0.6)


def test_quantile_levels_change_the_dispersion_weight():
    """Same bounds, tighter nominal interval: alpha/2 down-weights the width."""
    wide = _value(
        weighted_interval_score(
            pd.Series([0.0]),
            pd.Series([4.0]),
            lower=pd.Series([2.0]),
            upper=pd.Series([8.0]),
            quantile_levels=(0.1, 0.9),
        )
    )
    tight = _value(
        weighted_interval_score(
            pd.Series([0.0]),
            pd.Series([4.0]),
            lower=pd.Series([2.0]),
            upper=pd.Series([8.0]),
            quantile_levels=(0.05, 0.95),
        )
    )
    assert wide == pytest.approx(4.6 / 1.5)
    assert tight == pytest.approx(4.3 / 1.5)
    assert tight != pytest.approx(wide)


def test_direction_is_minimize():
    assert weighted_interval_score.direction == "minimize"
    assert get_metric_direction("weighted_interval_score") == "minimize"
    assert get_metric_direction("WEIGHTED_INTERVAL_SCORE") == "minimize"
    assert _is_lower_better("weighted_interval_score") is True
    assert _is_maximize_metric("weighted_interval_score") is False


def test_metric_set_routes_point_and_interval():
    metrics = metric_set(rmse, weighted_interval_score)
    result = metrics(
        GOLDEN_TRUTH,
        GOLDEN_POINT,
        lower=GOLDEN_LOWER,
        upper=GOLDEN_UPPER,
    )
    wis = float(result.loc[result["metric"] == "weighted_interval_score", "value"].iloc[0])
    assert wis == pytest.approx(GOLDEN_WIS)
    assert "rmse" in set(result["metric"])
    assert metrics.requires_interval is True

    folded = _compute_fold_metrics(
        metrics, GOLDEN_TRUTH, GOLDEN_POINT, lower=GOLDEN_LOWER, upper=GOLDEN_UPPER
    )
    folded_wis = float(folded.loc[folded["metric"] == "weighted_interval_score", "value"].iloc[0])
    assert folded_wis == pytest.approx(GOLDEN_WIS)

    direct = _compute_fold_metrics(
        weighted_interval_score,
        GOLDEN_TRUTH,
        GOLDEN_POINT,
        lower=GOLDEN_LOWER,
        upper=GOLDEN_UPPER,
    )
    assert _value(direct) == pytest.approx(GOLDEN_WIS)


def test_metric_set_skips_wis_without_bounds():
    metrics = metric_set(rmse, weighted_interval_score)
    with pytest.warns(RuntimeWarning, match="prediction-interval"):
        result = metrics(GOLDEN_TRUTH, GOLDEN_POINT)
    assert "rmse" in set(result["metric"])
    assert "weighted_interval_score" not in set(result["metric"])


def test_nan_rows_are_dropped_and_all_nan_is_nan():
    truth = pd.Series([5.0, np.nan, 6.0])
    point = pd.Series([4.0, 4.0, 4.0])
    lower = pd.Series([2.0, 2.0, 2.0])
    upper = pd.Series([8.0, 8.0, 8.0])
    with pytest.warns(UserWarning, match="dropped"):
        value = _value(weighted_interval_score(truth, point, lower=lower, upper=upper))
    kept = [
        _hand_interval_wis(5.0, 4.0, 2.0, 8.0, 0.2),
        _hand_interval_wis(6.0, 4.0, 2.0, 8.0, 0.2),
    ]
    assert value == pytest.approx(float(np.mean(kept)))

    with pytest.warns(UserWarning, match="dropped"):
        empty = weighted_interval_score(
            pd.Series([np.nan]),
            pd.Series([1.0]),
            lower=pd.Series([0.0]),
            upper=pd.Series([2.0]),
        )
    assert np.isnan(_value(empty))


def test_inverted_interval_is_excluded():
    truth = pd.Series([5.0, 5.0])
    point = pd.Series([4.0, 4.0])
    lower = pd.Series([2.0, 9.0])
    upper = pd.Series([8.0, 3.0])
    with pytest.warns(RuntimeWarning, match="lower quantile above"):
        value = _value(weighted_interval_score(truth, point, lower=lower, upper=upper))
    assert value == pytest.approx(_hand_interval_wis(5.0, 4.0, 2.0, 8.0, 0.2))


def test_rejects_non_central_and_mismatched_inputs():
    with pytest.raises(ValueError, match="symmetric"):
        weighted_interval_score(
            GOLDEN_TRUTH,
            GOLDEN_POINT,
            lower=GOLDEN_LOWER,
            upper=GOLDEN_UPPER,
            quantile_levels=(0.1, 0.8),
        )
    with pytest.raises(ValueError, match="length"):
        weighted_interval_score(
            GOLDEN_TRUTH,
            GOLDEN_POINT.iloc[:2],
            lower=GOLDEN_LOWER,
            upper=GOLDEN_UPPER,
        )
    with pytest.raises(ValueError, match="lower and upper"):
        weighted_interval_score(GOLDEN_TRUTH, GOLDEN_POINT, lower=GOLDEN_LOWER)
    with pytest.raises(ValueError, match="lower= and upper="):
        weighted_interval_score(GOLDEN_TRUTH, GOLDEN_POINT)


def _synthetic_interval_predict(original):
    def predict(self, new_data, type="numeric"):
        out = original(self, new_data, type=type)
        out = out.copy()
        out[".pred_lower"] = out[".pred"] - 1.0
        out[".pred_upper"] = out[".pred"] + 1.0
        return out

    return predict


def test_fit_resamples_scores_wis_from_prediction_intervals(monkeypatch):
    """fit_resamples threads .pred plus .pred_lower/.pred_upper into WIS.

    The synthetic bounds are the point forecast ± 1 and are scored as the
    default 0.1/0.9 interval. Each fold's metric must match a direct call on
    that fold's truth and saved prediction columns.
    """
    monkeypatch.setattr(WorkflowFit, "predict", _synthetic_interval_predict(WorkflowFit.predict))

    rng = np.random.default_rng(0)
    x1 = rng.standard_normal(80)
    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=80, freq="D"),
            "x1": x1,
            "y": 1.5 * x1 + rng.standard_normal(80) * 0.1,
        }
    )
    splits = time_series_cv(
        data, date_column="date", initial=50, assess=15, skip=15, cumulative=True
    )
    assert len(splits) >= 1
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    metrics = metric_set(rmse, weighted_interval_score)
    results = fit_resamples(wf, splits, metrics=metrics, control={"save_pred": True})

    collected = results.collect_metrics()
    wis_rows = collected[collected["metric"] == "weighted_interval_score"]
    assert not wis_rows.empty
    assert wis_rows["value"].notna().all()
    assert "rmse" in set(collected["metric"])

    preds = results.collect_predictions()
    assert {".pred", ".pred_lower", ".pred_upper", ".resample"}.issubset(preds.columns)
    for fold_idx, split in enumerate(splits):
        label = f"Fold{fold_idx + 1:02d}"
        part = preds[preds[".resample"] == label].reset_index(drop=True)
        truth = split.testing()["y"].reset_index(drop=True)
        assert len(part) == len(truth)
        direct = _value(
            weighted_interval_score(
                truth,
                part[".pred"],
                lower=part[".pred_lower"],
                upper=part[".pred_upper"],
            )
        )
        folded = float(wis_rows.loc[wis_rows[".resample"] == label, "value"].iloc[0])
        assert folded == pytest.approx(direct)
