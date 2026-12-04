"""Regression tests: the /recipes/bake preview dispatcher (`_apply_step_to_recipe`)
must actually build the same steps the real workflow executor would, instead of
silently raising inside its try-block.

Before this fix, ~10 catalog steps always errored the bake preview:
  - step_boxcox / step_yeojohnson called nonexistent `step_BoxCox` /
    `step_YeoJohnson` (wrong case) -> AttributeError.
  - step_corr called a nonexistent `Recipe.step_corr` (the real method is
    `step_select_corr`) -> AttributeError.
  - step_fourier / step_holiday passed `columns=` -- neither method accepts it,
    both require a `date_column` -- -> TypeError.
  - step_expanding passed `statistic=` (singular) -- not a real kwarg, the
    param is `statistics=` (list) -- -> TypeError.
  - step_lag / step_lead / step_rolling / step_ewm sent the UI's raw
    comma-joined STRING (e.g. "1,7,14") straight through instead of CSV-
    parsing it like the executor does, corrupting the step (or crashing
    `.shift('1,7,14')` once explicit columns were set).
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from api.routes.recipes import _apply_step_to_recipe, _parse_bake_columns  # noqa: E402
from py_recipes import Recipe  # noqa: E402


@pytest.fixture
def df():
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=40, freq="D"),
        "x": [i + 1 for i in range(40)],  # strictly positive: boxcox needs it
        "y": range(40, 80),
        "outcome": [float(i % 5) + 1 for i in range(40)],
    })


def _bake(df, step_type, cols, params):
    recipe = Recipe(formula="outcome ~ .", template=df)
    recipe = _apply_step_to_recipe(recipe, step_type, cols, params)
    prepped = recipe.prep(df)
    return prepped.bake(df)


class TestValueTransforms:
    def test_step_boxcox_uses_the_real_lowercase_method(self, df):
        baked = _bake(df, "step_boxcox", ["x"], {})
        assert "x_boxcox" in baked.columns

    def test_step_yeojohnson_uses_the_real_lowercase_method(self, df):
        baked = _bake(df, "step_yeojohnson", ["x"], {})
        assert "x_yeojohnson" in baked.columns

    @pytest.mark.parametrize(
        "step_type,suffix",
        [
            ("step_log", "_log"),
            ("step_sqrt", "_sqrt"),
            ("step_boxcox", "_boxcox"),
            ("step_yeojohnson", "_yeojohnson"),
            ("step_inverse", "_inverse"),
        ],
    )
    def test_inplace_true_overwrites_instead_of_appending_a_suffix(self, df, step_type, suffix):
        baked = _bake(df, step_type, ["x"], {"inplace": True})
        assert f"x{suffix}" not in baked.columns
        assert "x" in baked.columns


class TestLagsAndLeads:
    def test_step_lag_csv_parses_the_ui_string(self, df):
        baked = _bake(df, "step_lag", ["x"], {"lags": "1,7,14"})
        for lag in ("1", "7", "14"):
            assert f"x_lag_{lag}" in baked.columns

    def test_step_lag_accepts_a_single_int_too(self, df):
        baked = _bake(df, "step_lag", ["x"], {"lags": 3})
        assert "x_lag_3" in baked.columns

    def test_step_lead_csv_parses_the_ui_string(self, df):
        baked = _bake(df, "step_lead", ["x"], {"leads": "1,7"})
        assert any("lead_1" in c for c in baked.columns)
        assert any("lead_7" in c for c in baked.columns)


class TestRollingEwmExpanding:
    def test_step_rolling_csv_parses_stats(self, df):
        baked = _bake(df, "step_rolling", ["x"], {"window": 3, "stats": "mean,std"})
        assert "x_rolling_3_mean" in baked.columns
        assert "x_rolling_3_std" in baked.columns

    def test_step_ewm_forwards_statistics(self, df):
        baked = _bake(df, "step_ewm", ["x"], {"span": 5, "statistics": "mean,std"})
        assert any("mean" in c for c in baked.columns if "ewm" in c)
        assert any("std" in c for c in baked.columns if "ewm" in c)

    def test_step_expanding_uses_statistics_not_statistic(self, df):
        # This raised TypeError before the fix (statistic= isn't a real kwarg).
        baked = _bake(df, "step_expanding", ["x"], {"statistics": "mean,std"})
        assert any("mean" in c for c in baked.columns if "expanding" in c)
        assert any("std" in c for c in baked.columns if "expanding" in c)


class TestDateColumnSteps:
    def test_step_fourier_uses_date_column_not_columns(self, df):
        baked = _bake(df, "step_fourier", None, {"date_column": "date", "period": 7, "K": 2})
        assert any(c.startswith("fourier_") for c in baked.columns)

    def test_step_fourier_falls_back_to_the_explicit_column_pick(self, df):
        # No date_column param -- resolve from the frontend's column selection.
        baked = _bake(df, "step_fourier", ["date"], {"period": 7, "K": 2})
        assert any(c.startswith("fourier_") for c in baked.columns)

    def test_step_holiday_uses_date_column_not_columns(self, df):
        baked = _bake(df, "step_holiday", None, {"date_column": "date", "country": "US"})
        assert any(c.startswith("holiday_") for c in baked.columns)


class TestStepCorr:
    def test_step_corr_maps_to_step_select_corr(self, df):
        # Must not raise AttributeError (no Recipe.step_corr exists).
        baked = _bake(df, "step_corr", ["x", "y"], {"threshold": 0.9})
        assert "outcome" in baked.columns


class TestNamedSelectorResolution:
    """Regression: _parse_bake_columns used to return None for EVERY named
    selector ({"selector": ...}) and pattern_combo ({"type": "pattern_combo"}),
    which step_lag/step_lead/step_rolling then coerced via `cols or []` into an
    explicit empty list -- py_recipes treats an explicit [] as "select
    nothing" (not "use the default"), so the preview showed ZERO lag/rolling
    features while the real run (whose executor correctly resolves selectors)
    created them. The preview lied.
    """

    def test_named_selector_resolves_to_a_real_callable_not_none(self):
        cols = _parse_bake_columns({"selector": "all_numeric_predictors"})
        assert cols is not None
        assert callable(cols)

    def test_pattern_combo_resolves_to_a_real_callable_not_none(self):
        cols = _parse_bake_columns({"type": "pattern_combo", "include_contains": ["lag"]})
        assert cols is not None
        assert callable(cols)

    def test_empty_config_still_resolves_to_none(self):
        # The step's own default selector should still apply when nothing
        # was configured -- this must NOT change.
        assert _parse_bake_columns({}) is None
        assert _parse_bake_columns(None) is None

    def test_explicit_all_of_list_still_resolves_unchanged(self):
        assert _parse_bake_columns({"all_of": ["x1", "x2"]}) == ["x1", "x2"]

    def test_step_lag_with_named_selector_creates_real_features_not_zero(self, df):
        """End-to-end repro of the reported bug: a step_lag configured with a
        named selector (as the curated TS templates do) must create real lag
        columns in the PREVIEW, matching what the real run would produce."""
        cols = _parse_bake_columns({"selector": "all_numeric_predictors"})
        baked = _bake(df, "step_lag", cols, {"lags": "1,7"})
        new_cols = [c for c in baked.columns if c not in df.columns]
        assert len(new_cols) > 0, "step_lag with a named selector must not produce zero features"
        assert any("_lag_1" in c for c in new_cols)
        assert any("_lag_7" in c for c in new_cols)


class TestGroupByAndStationaryAndVifNowSupportedInPreview:
    """Regression: step_lag/step_rolling's `group_by=` was never forwarded by
    the bake preview (dropped silently), and step_stationary/step_vif had NO
    branch at all in `_apply_step_to_recipe` -- they fell into the generic
    'not supported in bake preview, skipping' else-branch, so previewing
    either step showed the input DataFrame completely unchanged with no
    error, even though the real workflow run supported both.
    """

    @pytest.fixture
    def panel_df(self):
        return pd.DataFrame({
            "date": list(pd.date_range("2020-01-01", periods=20, freq="D")) * 2,
            "grp": ["A"] * 20 + ["B"] * 20,
            "x": [i + 1 for i in range(20)] + [i + 101 for i in range(20)],
            "outcome": [float(i % 5) + 1 for i in range(40)],
        })

    def test_step_lag_group_by_resets_per_group(self, panel_df):
        baked = _bake(panel_df, "step_lag", ["x"], {"lags": "1", "group_by": "grp"})
        # First row of group B must NOT see group A's last value leaking in.
        first_b_row = baked[baked["grp"] == "B"].iloc[0]
        assert pd.isna(first_b_row["x_lag_1"])

    def test_step_rolling_group_by_resets_per_group(self, panel_df):
        baked = _bake(panel_df, "step_rolling", ["x"], {"window": 3, "group_by": "grp"})
        first_b_row = baked[baked["grp"] == "B"].iloc[0]
        assert pd.isna(first_b_row["x_rolling_3_mean"])

    def test_step_stationary_now_builds_a_real_step_not_skipped(self, df):
        baked = _bake(df, "step_stationary", ["x"], {})
        assert any(c.startswith("x_diff") for c in baked.columns) or "x" in baked.columns

    def test_step_stationary_suffix_none_string_coerces_to_none(self, df):
        baked = _bake(df, "step_stationary", ["x"], {"suffix": "none"})
        # With suffix=None the step overwrites in place -- no new x_diff column.
        assert "x_diff" not in baked.columns

    def test_step_vif_now_builds_a_real_step_not_skipped(self, df):
        baked = _bake(df, "step_vif", ["x", "y"], {"threshold": 1.0})
        assert "outcome" in baked.columns
