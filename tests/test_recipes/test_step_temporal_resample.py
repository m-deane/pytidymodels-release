"""step_temporal_resample bake behaviour.

The module under test is imported normally. A previous version loaded it through
a hand-rolled spec against a stubbed ``py_recipes.selectors``; that stub package
has no ``__path__``, so any module-scope ``py_recipes.*`` import added to
timeseries_resample.py turned this whole file into a collection ERROR. Three of
the tests below already import the real package, so the stub isolated nothing.
"""

import pandas as pd

from py_recipes.steps.timeseries_resample import StepTemporalResample


def test_step_temporal_resample_weekly_mean():
    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    df = pd.DataFrame({"date": dates, "x": range(14), "y": range(14)})
    prepared = StepTemporalResample(date_column="date", rule="7D", agg="mean", columns=["x"]).prep(
        df
    )
    baked = prepared.bake(df)
    assert len(baked) <= 3
    assert "x" in baked.columns
    assert "date" in baked.columns


def test_step_temporal_resample_group_by():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    frames = []
    for g, offset in (("A", 0), ("B", 100)):
        frames.append(pd.DataFrame({"date": dates, "x": range(offset, offset + 8), "g": g, "y": 1}))
    df = pd.concat(frames, ignore_index=True)
    prepared = StepTemporalResample(
        date_column="date", rule="4D", agg="sum", columns=["x"], group_by="g"
    ).prep(df)
    baked = prepared.bake(df)
    assert set(baked["g"]) == {"A", "B"}
    assert len(baked) >= 2


def test_step_temporal_resample_recipe_prep_accepts_training():
    """Recipe.prep() always passes training=; the step must accept it."""
    from py_recipes import recipe

    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    df = pd.DataFrame({"date": dates, "x": range(14), "y": range(14)})
    baked = (
        recipe("y ~ x", df)
        .step_temporal_resample(date_column="date", rule="7D", columns=["x", "y"])
        .prep(df)
        .bake(df)
    )
    assert "x" in baked.columns
    assert "date" in baked.columns
    assert "y" in baked.columns
    assert len(baked) <= 3


def test_default_resample_keeps_and_aggregates_the_outcome():
    """Studio default (no explicit columns) must not drop the formula target.

    bake() replaces the frame, so excluding the outcome via
    all_numeric_predictors left Workflow.fit with no y, and the nested
    unsupervised bake path rejoined the first N daily labels onto weekly rows.
    """
    from py_recipes import recipe

    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    sales = list(range(14))
    df = pd.DataFrame({"date": dates, "x": range(14), "sales": sales})
    baked = (
        recipe("sales ~ x", df)
        .step_temporal_resample(date_column="date", rule="7D")
        .prep(df)
        .bake(df)
    )
    assert "sales" in baked.columns
    assert "x" in baked.columns
    assert len(baked) <= 3
    # sales and x start as the same daily series; both must be aggregated.
    # If the outcome were dropped then rejoined by RangeIndex, sales would be
    # the first N daily labels (0, 1, 2) while x is the weekly means.
    assert baked["sales"].tolist() == baked["x"].tolist()
    assert baked["sales"].iloc[1] == 4.0


def test_temporal_resample_declares_supervised_so_nested_fits_keep_y():
    from py_recipes.steps.timeseries_resample import StepTemporalResample
    from py_workflows.workflow import _step_is_supervised

    assert _step_is_supervised(StepTemporalResample()) is True
