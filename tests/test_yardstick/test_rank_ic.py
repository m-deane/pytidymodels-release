"""G7: rank-IC is a Spearman metric that metric_set and tune_* can run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from py_rsample import vfold_cv
from py_tune import fit_resamples, tune_grid
from py_tune.racing import _is_maximize_metric
from py_workflows import workflow
from py_yardstick import metric_set, rank_ic, rmse
from py_yardstick.directions import get_metric_direction


def test_rank_ic_perfect_and_reversed():
    truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    perfect = rank_ic(truth, pd.Series([10.0, 20.0, 30.0, 40.0, 50.0]))
    reversed_ = rank_ic(truth, pd.Series([5.0, 4.0, 3.0, 2.0, 1.0]))
    assert perfect.loc[0, "metric"] == "rank_ic"
    assert perfect.loc[0, "value"] == pytest.approx(1.0)
    assert reversed_.loc[0, "value"] == pytest.approx(-1.0)


def test_rank_ic_matches_scipy_and_pandas_spearman():
    rng = np.random.default_rng(5)
    truth = pd.Series(rng.normal(size=40))
    estimate = pd.Series(0.7 * truth.to_numpy() + rng.normal(scale=0.4, size=40))
    # Ties, which both scipy and pandas resolve with average ranks.
    estimate.iloc[3] = estimate.iloc[4]
    expected_scipy = float(stats.spearmanr(truth, estimate)[0])
    expected_pandas = float(truth.corr(estimate, method="spearman"))
    assert rank_ic(truth, estimate).loc[0, "value"] == pytest.approx(expected_scipy)
    assert rank_ic(truth, estimate).loc[0, "value"] == pytest.approx(expected_pandas)


def test_rank_ic_drops_nan_rows():
    truth = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
    estimate = pd.Series([1.0, 2.0, 9.0, 4.0, 5.0])
    with pytest.warns(UserWarning, match="rank_ic"):
        result = rank_ic(truth, estimate)
    assert result.loc[0, "value"] == pytest.approx(1.0)


def test_rank_ic_undefined_cases_are_nan():
    constant = pd.Series([1.0, 1.0, 1.0, 1.0])
    varying = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert np.isnan(rank_ic(constant, varying).loc[0, "value"])
    assert np.isnan(rank_ic(varying.iloc[:1], varying.iloc[:1]).loc[0, "value"])
    assert np.isnan(rank_ic(pd.Series(dtype=float), pd.Series(dtype=float)).loc[0, "value"])


def test_rank_ic_rejects_bad_shapes():
    truth = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="same length"):
        rank_ic(truth, pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match="min_obs"):
        rank_ic(truth, truth, min_obs=1)
    with pytest.raises(ValueError, match="group"):
        rank_ic(truth, truth, group=[1, 2])


def test_grouped_rank_ic_is_the_mean_of_within_group_spearman():
    truth = pd.Series([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    estimate = pd.Series([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])
    group = pd.Series(["a", "a", "a", "b", "b", "b"])
    # Group a is +1 and group b is -1, so the cross-sectional mean is 0.
    result = rank_ic(truth, estimate, group=group)
    assert result.loc[0, "value"] == pytest.approx(0.0)

    # min_obs=6 drops both groups (each has 3 rows).
    assert np.isnan(rank_ic(truth, estimate, group=group, min_obs=6).loc[0, "value"])


def test_grouped_rank_ic_skips_flat_groups():
    truth = pd.Series([1.0, 2.0, 3.0, 1.0, 1.0, 1.0])
    estimate = pd.Series([3.0, 1.0, 2.0, 4.0, 5.0, 6.0])
    group = ["keep", "keep", "keep", "flat", "flat", "flat"]
    expected = float(stats.spearmanr([1.0, 2.0, 3.0], [3.0, 1.0, 2.0])[0])
    assert rank_ic(truth, estimate, group=group).loc[0, "value"] == pytest.approx(expected)


def test_metric_set_includes_rank_ic():
    truth = pd.Series([1.0, 2.0, 3.0, 4.0])
    estimate = pd.Series([1.0, 2.0, 4.0, 3.0])
    frame = metric_set(rank_ic, rmse)(truth, estimate)
    assert set(frame["metric"]) == {"rank_ic", "rmse"}
    assert frame.loc[frame["metric"] == "rank_ic", "value"].iloc[0] == pytest.approx(
        float(stats.spearmanr(truth, estimate)[0])
    )


def test_rank_ic_direction_is_maximize():
    assert get_metric_direction("rank_ic") == "maximize"
    assert rank_ic.direction == "maximize"
    assert _is_maximize_metric("rank_ic") is True


def _signal_frame(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = np.linspace(0.0, 4.0 * np.pi, n)
    y = np.sin(x1) + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"x1": x1, "y": y})


def _fixed_workflow():
    from py_parsnip import linear_reg

    return workflow().add_formula("y ~ x1").add_model(linear_reg().set_engine("sklearn"))


def _tunable_workflow():
    from py_parsnip import decision_tree
    from py_tune import tune

    # A stump and a deeper tree rank a sine wave differently, so the two
    # configs do not tie and select_best has a real maximize choice.
    spec = decision_tree(tree_depth=tune(), min_n=5)
    return workflow().add_formula("y ~ x1").add_model(spec)


def test_fit_resamples_accepts_rank_ic_metric_set():
    data = _signal_frame()
    results = fit_resamples(
        _fixed_workflow(),
        vfold_cv(data, v=2),
        metrics=metric_set(rank_ic, rmse),
    )
    collected = results.collect_metrics()
    assert set(collected["metric"]) >= {"rank_ic", "rmse"}
    ic = collected.loc[collected["metric"] == "rank_ic", "value"]
    assert ic.notna().all()
    assert (ic.abs() <= 1.0).all()


def test_tune_grid_ranks_rank_ic_as_maximize():
    data = _signal_frame(n=100, seed=1)
    grid = pd.DataFrame({"tree_depth": [1, 8]})
    results = tune_grid(
        _tunable_workflow(),
        vfold_cv(data, v=2),
        grid=grid,
        metrics=metric_set(rank_ic),
    )
    means = (
        results.metrics.loc[results.metrics["metric"] == "rank_ic"]
        .groupby(".config")["value"]
        .mean()
    )
    assert means.notna().all()
    assert means.max() > means.min()
    best = results.show_best("rank_ic", n=1)
    assert best.iloc[0]["mean"] == pytest.approx(means.max())
    assert results.select_best("rank_ic")["tree_depth"] == best.iloc[0]["tree_depth"]
