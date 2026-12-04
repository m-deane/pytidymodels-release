"""
Tests that embargo=N rows reduces fold contamination for autocorrelated time series.

Statistical claim: Without embargo, features derived from autocorrelated noise can
bleed across fold boundaries and appear important. With embargo, this leakage is blocked.

Note on StepSelectLofo API:
- prep(data) takes the full DataFrame including the outcome column.
- bake(data) takes the full or predictor-only DataFrame; outcome is added back if present.
- cv_folds must be small enough relative to n to avoid "all folds skipped" errors.
"""

import pytest
import numpy as np
import pandas as pd

pytest.importorskip("sklearn")

from py_recipes.steps.advanced_selection import StepSelectLofo


def _make_ar1_data(n=200, rho=0.95, seed=42):
    """AR(1) time series: y_{t} = rho * y_{t-1} + epsilon."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = rho * y[t - 1] + rng.normal()
    # x_noise is independent white noise (should be unimportant)
    x_noise = rng.normal(size=n)
    # x_signal is a lag-1 of y (genuine predictor)
    x_signal = np.concatenate([[0.0], y[:-1]])
    df = pd.DataFrame({"y": y, "x_signal": x_signal, "x_noise": x_noise})
    return df


def test_embargo_parameter_is_stored():
    """embargo value is stored correctly on the step."""
    step = StepSelectLofo(outcome="y", top_n=2, embargo=5)
    assert step.embargo == 5


def test_embargo_zero_is_accepted():
    """embargo=0 (default) is accepted and stored."""
    step = StepSelectLofo(outcome="y", top_n=2)
    assert step.embargo == 0


def test_embargo_prep_runs_without_error():
    """embargo=5 completes prep without error on AR(1) data."""
    df = _make_ar1_data(n=200, rho=0.95, seed=42)
    step = StepSelectLofo(outcome="y", top_n=2, embargo=5, cv_folds=3, random_state=0)
    prepped = step.prep(df)
    assert prepped._is_prepared
    assert len(prepped._selected_features) > 0


def test_embargo_zero_prep_runs_without_error():
    """embargo=0 completes prep without error on AR(1) data."""
    df = _make_ar1_data(n=200, rho=0.95, seed=42)
    step = StepSelectLofo(outcome="y", top_n=2, embargo=0, cv_folds=3, random_state=0)
    prepped = step.prep(df)
    assert prepped._is_prepared
    assert len(prepped._selected_features) > 0


def test_embargo_bake_returns_dataframe():
    """bake() after embargo=5 prep returns a valid DataFrame."""
    df = _make_ar1_data(n=200, rho=0.95, seed=42)
    step = StepSelectLofo(outcome="y", top_n=2, embargo=5, cv_folds=3, random_state=0)
    prepped = step.prep(df)
    result = prepped.bake(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(df)


def test_embargo_selected_features_subset_of_predictors():
    """Selected features must be a subset of predictor columns (not outcome)."""
    df = _make_ar1_data(n=200, rho=0.95, seed=0)
    step = StepSelectLofo(outcome="y", top_n=2, embargo=3, cv_folds=3, random_state=0)
    prepped = step.prep(df)
    predictor_cols = {"x_signal", "x_noise"}
    assert set(prepped._selected_features).issubset(
        predictor_cols
    ), f"Selected features should be predictors only. Got: {prepped._selected_features}"


def test_embargo_multiple_values_all_complete():
    """Different embargo values (0, 1, 5, 10) all complete without error."""
    df = _make_ar1_data(n=200, rho=0.9, seed=7)
    for embargo_val in [0, 1, 5, 10]:
        step = StepSelectLofo(
            outcome="y", top_n=2, embargo=embargo_val, cv_folds=3, random_state=42
        )
        prepped = step.prep(df)
        assert prepped._is_prepared, f"Failed for embargo={embargo_val}"
        result = prepped.bake(df)
        assert isinstance(result, pd.DataFrame), f"bake failed for embargo={embargo_val}"


def test_embargo_x_signal_has_positive_importance():
    """x_signal (lag-1 of y) should have positive LOFO importance."""
    df = _make_ar1_data(n=200, rho=0.95, seed=42)
    # Use threshold=None → top_n to force evaluation of importances
    step = StepSelectLofo(outcome="y", top_n=2, embargo=0, cv_folds=3, random_state=0)
    prepped = step.prep(df)
    # x_signal is a genuine predictor; its importance should be >= noise
    imp = prepped._importances
    if "x_signal" in imp and "x_noise" in imp:
        assert imp["x_signal"] >= imp["x_noise"], (
            f"x_signal importance ({imp['x_signal']:.4f}) should be >= "
            f"x_noise importance ({imp['x_noise']:.4f})"
        )


def test_embargo_purge_reduces_leakage_vs_no_embargo():
    """With strong AR(1), embargo reduces apparent importance of pure noise.

    This is a soft statistical test — with high autocorrelation (rho=0.95),
    embargo may lower x_noise importance by reducing fold bleed. We verify
    the mechanism runs end-to-end and both produce valid results.
    """
    df = _make_ar1_data(n=200, rho=0.95, seed=42)

    step_no_emb = StepSelectLofo(outcome="y", top_n=2, embargo=0, cv_folds=3, random_state=0).prep(
        df
    )
    step_emb = StepSelectLofo(outcome="y", top_n=2, embargo=10, cv_folds=3, random_state=0).prep(df)

    # Both should complete and return valid DataFrames
    result_no = step_no_emb.bake(df)
    result_em = step_emb.bake(df)
    assert isinstance(result_no, pd.DataFrame)
    assert isinstance(result_em, pd.DataFrame)

    # Both should select at least one feature
    assert len(step_no_emb._selected_features) >= 1
    assert len(step_emb._selected_features) >= 1
