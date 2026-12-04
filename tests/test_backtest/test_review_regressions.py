"""
Regression tests for confirmed review findings.

- PB-1: vintage selection must be positional, so a non-unique index does not
  duplicate rows in select_vintage() / VintageCV splits.
- PB-2: analyze_vintage_drift() uses the zero-baseline degradation handling
  instead of reporting 0% drift.
  A missing metric value gives NaN, not -inf.
- PB-3: analyze_coverage() ignores rows with missing actuals or bounds, and
  warns how many rows it dropped.
- PB-5: VintageCV rejects an outcome_col that is not in the data.
- first_release: the default future_predictors fallback warns (FutureWarning);
  "unavailable" uses no value published after vintage_date.
- HLN: test_model_significance docstring no longer claims autocorrelation
  correction.
"""

import numpy as np
import pandas as pd
import pytest

from py_backtest import BacktestResults, VintageCV
from py_backtest.vintage_utils import select_vintage


def _panel_vintages(groups=("a", "b"), n_dates=24):
    """Vintage data with two groups and two as-of revisions per date."""
    dates = pd.date_range("2021-01-01", periods=n_dates, freq="MS")
    frames = []
    for g in groups:
        rows = []
        for d in dates:
            for lag in (0, 7):
                rows.append(
                    {
                        "g": g,
                        "date": d,
                        "as_of_date": d + pd.Timedelta(days=lag),
                        "value": float(len(rows)),
                    }
                )
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames)  # deliberately NOT ignore_index: non-unique index


def test_select_vintage_non_unique_index_no_duplicate_rows():
    data = _panel_vintages()
    assert not data.index.is_unique

    result = select_vintage(
        data,
        "as_of_date",
        "date",
        pd.Timestamp("2023-06-30"),
        vintage_selection="latest",
        group_by="g",
    )

    assert len(result) == 2 * 24
    assert not result.duplicated(subset=["g", "date"]).any()
    # Same answer as the reset-index frame.
    expected = select_vintage(
        data.reset_index(drop=True),
        "as_of_date",
        "date",
        pd.Timestamp("2023-06-30"),
        vintage_selection="latest",
        group_by="g",
    )
    pd.testing.assert_frame_equal(
        result.sort_values(["g", "date"]).reset_index(drop=True),
        expected.sort_values(["g", "date"]).reset_index(drop=True),
    )


def test_vintage_cv_non_unique_index_matches_reset_index():
    dates = pd.date_range("2021-01-01", periods=120, freq="D")
    frames = []
    for g in ("a", "b"):
        frames.append(
            pd.DataFrame(
                {
                    "g": g,
                    "date": dates,
                    "as_of_date": dates + pd.Timedelta(days=1),
                    "value": np.arange(len(dates), dtype=float),
                }
            )
        )
    dup = pd.concat(frames)  # non-unique index
    clean = dup.reset_index(drop=True)

    kwargs = dict(
        as_of_col="as_of_date",
        date_column="date",
        initial="30 days",
        assess="10 days",
        skip=0,
        lag=0,
        group_by="g",
    )
    split_dup = list(VintageCV(data=dup, **kwargs))[0]
    split_ref = list(VintageCV(data=clean, **kwargs))[0]

    test_dup = split_dup.testing()
    test_ref = split_ref.testing()
    assert len(test_dup) == len(test_ref)
    assert not test_dup.duplicated(subset=["g", "date"]).any()

    train_dup = split_dup.training()
    train_ref = split_ref.training()
    assert len(train_dup) == len(train_ref)


def test_vintage_cv_rejects_missing_outcome_col():
    data = _panel_vintages()
    with pytest.raises(ValueError, match="outcome_col"):
        VintageCV(
            data=data.reset_index(drop=True),
            as_of_col="as_of_date",
            date_column="date",
            initial="365 days",
            assess="60 days",
            skip=0,
            lag=0,
            group_by="g",
            outcome_col="yy",
        )


def _results_with_metrics(metric_by_fold, predictions_by_fold=None):
    folds = []
    vintages = pd.date_range("2023-01-01", periods=len(metric_by_fold), freq="MS")
    for i, (vd, val) in enumerate(zip(vintages, metric_by_fold)):
        preds = (
            predictions_by_fold[i]
            if predictions_by_fold is not None
            else pd.DataFrame({"date": [vd], ".pred": [0.0], "actual": [0.0]})
        )
        folds.append(
            {
                "fold_idx": i,
                "vintage_info": {
                    "vintage_date": vd,
                    "training_start": vd - pd.Timedelta(days=30),
                    "training_end": vd,
                    "test_start": vd + pd.Timedelta(days=1),
                    "test_end": vd + pd.Timedelta(days=10),
                    "n_train_obs": 30,
                    "n_test_obs": 10,
                    "forecast_horizon": pd.Timedelta(days=1),
                },
                "predictions": preds,
                "metrics": pd.DataFrame({"metric": ["rmse"], "value": [val]}),
            }
        )
    return {"wf1": {"wflow_id": "wf1", "folds": folds}}


def test_analyze_vintage_drift_zero_baseline_is_not_reported_as_zero():
    res = BacktestResults(_results_with_metrics([0.0, 2.0, 3.0]))
    drift = res.analyze_vintage_drift("rmse").sort_values("vintage_date")

    # Zero baseline with a positive move is an unbounded relative change,
    # not 0%.
    assert drift["drift_pct"].iloc[1] > 0
    assert np.isinf(drift["drift_pct"].iloc[1])
    assert np.isinf(drift["drift_pct"].iloc[2])


def test_analyze_vintage_drift_nonzero_baseline_unchanged():
    res = BacktestResults(_results_with_metrics([2.0, 3.0]))
    drift = res.analyze_vintage_drift("rmse").sort_values("vintage_date")
    assert drift["drift_pct"].iloc[1] == pytest.approx(50.0)


def test_analyze_coverage_ignores_nan_actuals():
    # Two rows have missing actuals. Of the two scored rows, one is covered,
    # so coverage over scored rows is 0.5 (valid for alpha=0.5). Counting the
    # NaN rows as misses would give 1/4 and an invalid result.
    preds = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=4, freq="D"),
            ".pred": [1.0, 1.0, 1.0, 1.0],
            ".pred_lower": [0.0, 0.0, 0.0, 0.0],
            ".pred_upper": [2.0, 2.0, 2.0, 2.0],
            "actual": [np.nan, np.nan, 1.0, 5.0],
        }
    )
    res = BacktestResults(_results_with_metrics([1.0], [preds]))
    with pytest.warns(UserWarning, match="dropped 2 of 4"):
        cov = res.analyze_coverage(alpha=0.5)

    row = cov.iloc[0]
    assert row["actual_coverage"] == pytest.approx(0.5)
    assert row["n_predictions"] == 2
    assert bool(row["is_valid"]) is True


def test_analyze_vintage_drift_missing_value_is_nan_not_inf():
    res = BacktestResults(_results_with_metrics([0.0, np.nan]))
    drift = res.analyze_vintage_drift("rmse").sort_values("vintage_date")
    assert drift["drift_pct"].iloc[0] == 0.0
    assert np.isnan(drift["drift_pct"].iloc[1])


def test_analyze_coverage_all_nan_workflow_warns():
    preds = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=2, freq="D"),
            ".pred": [1.0, 1.0],
            ".pred_lower": [np.nan, 0.0],
            ".pred_upper": [2.0, np.nan],
            "actual": [1.0, 1.0],
        }
    )
    res = BacktestResults(_results_with_metrics([1.0], [preds]))
    with pytest.warns(UserWarning, match="dropped 2 of 2"):
        cov = res.analyze_coverage(alpha=0.5)
    assert cov.iloc[0]["n_predictions"] == 0


def _fp_data(n=40):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for k, lag in enumerate((0, 7, 14)):
            rows.append(
                {
                    "date": d,
                    "as_of_date": d + pd.Timedelta(days=lag),
                    "feature": 100.0 * (k + 1) + i,
                    "value": i + 0.1 * k,
                }
            )
    return pd.DataFrame(rows)


def _fp_split(policy):
    cv = VintageCV(
        _fp_data(),
        as_of_col="as_of_date",
        date_column="date",
        initial=20,
        assess=5,
        outcome_col="value",
        future_predictors=policy,
    )
    return next(iter(cv))


def test_first_release_fallback_emits_future_warning():
    split = _fp_split("first_release")
    with pytest.warns(FutureWarning, match="published after vintage_date"):
        split.testing()


def test_unavailable_uses_no_value_published_after_vintage_date():
    import warnings as _w

    data = _fp_data()
    split = _fp_split("unavailable")
    vdate = split._split.vintage_date
    with _w.catch_warnings():
        _w.simplefilter("error", FutureWarning)
        test = split.testing()
    published = data[data["as_of_date"] <= vdate]
    for _, row in test.dropna(subset=["feature"]).iterrows():
        match = published[
            (published["date"] == row["date"]) & (published["feature"] == row["feature"])
        ]
        assert len(match) >= 1, row.to_dict()


def test_model_significance_docstring_does_not_claim_autocorrelation_fix():
    doc = BacktestResults.test_model_significance.__doc__
    assert "accounts for autocorrelation" not in doc
    assert "does not correct for autocorrelation" in doc


def test_analyze_coverage_all_na_nullable_dtype_does_not_crash():
    # C2: with nullable Float64 columns and every row unscorable, the empty
    # boolean Series mean() is pd.NA and round(pd.NA, 4) raised TypeError.
    preds = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=2, freq="D"),
            ".pred": [1.0, 1.0],
            ".pred_lower": pd.array([0.0, 0.0], dtype="Float64"),
            ".pred_upper": pd.array([pd.NA, pd.NA], dtype="Float64"),
            "actual": pd.array([1.0, 1.0], dtype="Float64"),
        }
    )
    res = BacktestResults(_results_with_metrics([1.0], [preds]))
    with pytest.warns(UserWarning, match="dropped 2 of 2"):
        cov = res.analyze_coverage(alpha=0.5)
    row = cov.iloc[0]
    assert row["n_predictions"] == 0
    assert np.isnan(row["actual_coverage"])
    assert bool(row["is_valid"]) is False


def test_analyze_coverage_partial_na_nullable_dtype_is_float():
    preds = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=3, freq="D"),
            ".pred": [1.0, 1.0, 1.0],
            ".pred_lower": pd.array([0.0, 0.0, 0.0], dtype="Float64"),
            ".pred_upper": pd.array([pd.NA, 2.0, 2.0], dtype="Float64"),
            "actual": pd.array([1.0, 1.0, 5.0], dtype="Float64"),
        }
    )
    res = BacktestResults(_results_with_metrics([1.0], [preds]))
    with pytest.warns(UserWarning, match="dropped 1 of 3"):
        cov = res.analyze_coverage(alpha=0.5)
    row = cov.iloc[0]
    assert row["actual_coverage"] == pytest.approx(0.5)
    assert bool(row["is_valid"]) is True


def test_create_vintage_data_empty_final_data_raises_value_error():
    # C4: zero rows gave a raw pandas KeyError from the column reorder.
    from py_backtest.vintage_utils import create_vintage_data

    empty = pd.DataFrame({"date": pd.to_datetime([]), "y": pd.Series([], dtype=float)})
    with pytest.raises(ValueError, match="zero rows"):
        create_vintage_data(empty, date_column="date")
