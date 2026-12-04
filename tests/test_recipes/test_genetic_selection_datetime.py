"""step_select_genetic_algorithm: honour ``columns=`` and keep datetime columns out of
the model inputs while passing them through ``bake`` unchanged."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from py_parsnip import linear_reg
from py_recipes import recipe

GA_BUDGET = dict(population_size=8, generations=3, top_n=2, random_state=0, cv_folds=2)


@pytest.fixture
def panel_with_date():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "x4": rng.normal(size=n),
            "z": rng.normal(size=n),  # numeric, NOT in columns=
        }
    )
    df["y"] = 3.0 * df["x1"] - 2.0 * df["x2"] + rng.normal(scale=0.1, size=n)
    return df


@pytest.mark.parametrize("use_raw", [True, False])
def test_columns_subset_with_datetime_runs_and_passes_through(panel_with_date, use_raw):
    df = panel_with_date
    prepped = (
        recipe(df, "y ~ .")
        .step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            columns=["x1", "x2", "x3", "x4"],
            use_raw_evaluator=use_raw,
            **GA_BUDGET,
        )
        .prep(df)
    )
    step = prepped.prepared_steps[-1]
    selected = step.get_selected_features()
    # Only candidates from columns= may be selected; the true signal is x1, x2.
    assert set(selected) <= {"x1", "x2", "x3", "x4"}
    assert set(selected) == {"x1", "x2"}

    baked = prepped.bake(df)
    # Outcome, datetime and the non-candidate numeric column pass through untouched.
    for col in ("y", "date", "z"):
        assert col in baked.columns
    pd.testing.assert_series_equal(baked["date"], df["date"])
    pd.testing.assert_series_equal(baked["z"], df["z"])
    assert "x3" not in baked.columns and "x4" not in baked.columns


def test_columns_order_is_respected_by_fitness(panel_with_date):
    """Chromosome bit i must map to columns[i], not to the data's column order."""
    df = panel_with_date
    prepped = (
        recipe(df, "y ~ .")
        .step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            columns=["x4", "x3", "x2", "x1"],
            use_raw_evaluator=False,
            **GA_BUDGET,
        )
        .prep(df)
    )
    assert set(prepped.prepared_steps[-1].get_selected_features()) == {"x1", "x2"}


def test_bare_sklearn_estimator_gets_clear_error(panel_with_date):
    df = panel_with_date
    with pytest.raises(TypeError, match="parsnip ModelSpec"):
        recipe(df, "y ~ .").step_select_genetic_algorithm(
            outcome="y", model=Ridge(), columns=["x1", "x2", "x3", "x4"], **GA_BUDGET
        ).prep(df)
