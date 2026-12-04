"""Tests for py_recipes.auto_recipe (suggest_recipe)."""

import warnings
import numpy as np
import pandas as pd
import pytest

from py_recipes.auto_recipe import RecipeSuggestion, suggest_recipe
from py_recipes.profiling import DataProfile

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def numeric_data():
    """Numeric-only data with different scales."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame(
        {
            "y": np.random.randn(n) * 100,
            "x1": np.random.randn(n),
            "x2": np.random.randn(n) * 1000,
            "x3": np.random.randn(n) * 0.01,
            "x4": np.random.randn(n) * 50,
            "x5": np.random.randn(n) * 200,
        }
    )


@pytest.fixture
def mixed_data():
    """Data with numeric and categorical columns."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "y": np.random.randn(n),
            "num1": np.random.randn(n),
            "num2": np.random.randn(n) * 10,
            "cat1": np.random.choice(["a", "b", "c"], n),
            "cat2": np.random.choice(["x", "y"], n),
        }
    )


@pytest.fixture
def timeseries_data():
    """Time series data with datetime column."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "y": np.cumsum(np.random.randn(n)),
            "x1": np.random.randn(n),
        }
    )


@pytest.fixture
def high_missing_data():
    """Data with various levels of missing values."""
    np.random.seed(42)
    n = 200
    df = pd.DataFrame(
        {
            "y": np.random.randn(n),
            "low_miss": np.random.randn(n),
            "med_miss_num": np.random.randn(n),
            "high_miss": np.random.randn(n),
            "med_miss_cat": np.random.choice(["a", "b", "c"], n),
        }
    )
    # 2% missing - below threshold
    df.loc[df.sample(frac=0.02, random_state=1).index, "low_miss"] = np.nan
    # 15% missing - above 5% threshold
    df.loc[df.sample(frac=0.15, random_state=2).index, "med_miss_num"] = np.nan
    # 60% missing - above 50% threshold
    df.loc[df.sample(frac=0.60, random_state=3).index, "high_miss"] = np.nan
    # 10% missing categorical
    mask = df.sample(frac=0.10, random_state=4).index
    df.loc[mask, "med_miss_cat"] = np.nan
    return df


@pytest.fixture
def high_cardinality_data():
    """Data with a high-cardinality categorical."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame(
        {
            "y": np.random.randn(n),
            "x1": np.random.randn(n),
            "low_card": np.random.choice(["a", "b", "c"], n),
            "high_card": [f"level_{i % 50}" for i in range(n)],
        }
    )


@pytest.fixture
def many_numeric_data():
    """Data with >10 numeric predictors to trigger correlation filter."""
    np.random.seed(42)
    n = 200
    data = {"y": np.random.randn(n)}
    for i in range(12):
        data[f"x{i}"] = np.random.randn(n) * (10 ** (i % 3))
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Tests: basic functionality
# ---------------------------------------------------------------------------


class TestSuggestRecipeBasic:
    """Basic input/output tests."""

    def test_returns_recipe_suggestion(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y")
        assert isinstance(result, RecipeSuggestion)
        assert isinstance(result.recipe, object)
        assert isinstance(result.steps, list)
        assert isinstance(result.reasoning, dict)

    def test_invalid_data_type(self):
        with pytest.raises(TypeError, match="must be a pandas DataFrame"):
            suggest_recipe("not a dataframe", outcome="y")

    def test_missing_outcome(self, numeric_data):
        with pytest.raises(ValueError, match="not found in data columns"):
            suggest_recipe(numeric_data, outcome="nonexistent")

    def test_custom_formula(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y", formula="y ~ x1 + x2")
        assert result.recipe.formula == "y ~ x1 + x2"

    def test_default_formula(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y")
        assert result.recipe.formula == "y ~ ."


# ---------------------------------------------------------------------------
# Tests: numeric-only data
# ---------------------------------------------------------------------------


class TestNumericData:
    """Numeric data should trigger scaling and possibly interactions."""

    def test_scaling_suggested(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_normalize" in step_names
        assert "step_normalize" in result.reasoning

    def test_no_encoding_suggested(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_dummy" not in step_names

    def test_no_imputation_suggested(self, numeric_data):
        """No missing values means no imputation steps."""
        result = suggest_recipe(numeric_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_impute_median" not in step_names
        assert "step_impute_mode" not in step_names


# ---------------------------------------------------------------------------
# Tests: mixed data
# ---------------------------------------------------------------------------


class TestMixedData:
    """Mixed numeric + categorical data should trigger encoding."""

    def test_dummy_encoding_suggested(self, mixed_data):
        result = suggest_recipe(mixed_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_dummy" in step_names

    def test_encoding_columns(self, mixed_data):
        result = suggest_recipe(mixed_data, outcome="y")
        dummy_step = [s for s in result.steps if s["step"] == "step_dummy"][0]
        assert "cat1" in dummy_step["columns"]
        assert "cat2" in dummy_step["columns"]


# ---------------------------------------------------------------------------
# Tests: time series data
# ---------------------------------------------------------------------------


class TestTimeSeriesData:
    """Time series data should trigger lag, rolling, and date steps."""

    def test_lag_suggested(self, timeseries_data):
        result = suggest_recipe(timeseries_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_lag" in step_names
        assert "step_lag" in result.reasoning

    def test_rolling_suggested(self, timeseries_data):
        result = suggest_recipe(timeseries_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_rolling" in step_names

    def test_date_extraction_suggested(self, timeseries_data):
        result = suggest_recipe(timeseries_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_date" in step_names


# ---------------------------------------------------------------------------
# Tests: missing data
# ---------------------------------------------------------------------------


class TestHighMissingData:
    """Data with missing values should trigger imputation or removal."""

    def test_high_missing_removal(self, high_missing_data):
        result = suggest_recipe(high_missing_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_rm" in step_names
        rm_step = [s for s in result.steps if s["step"] == "step_rm"][0]
        assert "high_miss" in rm_step["columns"]

    def test_numeric_imputation(self, high_missing_data):
        result = suggest_recipe(high_missing_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_impute_median" in step_names
        imp_step = [s for s in result.steps if s["step"] == "step_impute_median"][0]
        assert "med_miss_num" in imp_step["columns"]

    def test_categorical_imputation(self, high_missing_data):
        result = suggest_recipe(high_missing_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_impute_mode" in step_names
        imp_step = [s for s in result.steps if s["step"] == "step_impute_mode"][0]
        assert "med_miss_cat" in imp_step["columns"]

    def test_low_missing_not_imputed(self, high_missing_data):
        """Columns with <5% missing should NOT be imputed."""
        result = suggest_recipe(high_missing_data, outcome="y")
        imp_step = [s for s in result.steps if s["step"] == "step_impute_median"]
        if imp_step:
            assert "low_miss" not in imp_step[0]["columns"]


# ---------------------------------------------------------------------------
# Tests: high cardinality
# ---------------------------------------------------------------------------


class TestHighCardinality:
    """High-cardinality categoricals should trigger step_other."""

    def test_step_other_suggested(self, high_cardinality_data):
        result = suggest_recipe(high_cardinality_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_other" in step_names

    def test_step_other_targets_high_card(self, high_cardinality_data):
        result = suggest_recipe(high_cardinality_data, outcome="y")
        other_step = [s for s in result.steps if s["step"] == "step_other"][0]
        assert "high_card" in other_step["columns"]
        assert "low_card" not in other_step["columns"]


# ---------------------------------------------------------------------------
# Tests: many numeric predictors
# ---------------------------------------------------------------------------


class TestManyNumericPredictors:
    """More than 10 numeric predictors should trigger correlation filter."""

    def test_corr_filter_suggested(self, many_numeric_data):
        result = suggest_recipe(many_numeric_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_select_corr" in step_names

    def test_interactions_suggested(self, many_numeric_data):
        """With numeric outcome and numeric predictors, interactions suggested."""
        result = suggest_recipe(many_numeric_data, outcome="y")
        step_names = [s["step"] for s in result.steps]
        assert "step_interact" in step_names


# ---------------------------------------------------------------------------
# Tests: RecipeSuggestion attributes
# ---------------------------------------------------------------------------


class TestRecipeSuggestionAttributes:
    """Verify RecipeSuggestion structure."""

    def test_steps_are_dicts(self, mixed_data):
        result = suggest_recipe(mixed_data, outcome="y")
        for step in result.steps:
            assert "step" in step
            assert "columns" in step
            assert "reason" in step

    def test_reasoning_keys_match_steps(self, high_missing_data):
        result = suggest_recipe(high_missing_data, outcome="y")
        step_names = set(s["step"] for s in result.steps)
        for key in result.reasoning:
            assert key in step_names


# ---------------------------------------------------------------------------
# Tests: prep/bake integration
# ---------------------------------------------------------------------------


class TestPrepBakeIntegration:
    """Suggested recipes should actually prep and bake without errors."""

    def test_numeric_recipe_works(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y")
        prepared = result.recipe.prep(numeric_data)
        baked = prepared.bake(numeric_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0

    def test_mixed_recipe_works(self, mixed_data):
        result = suggest_recipe(mixed_data, outcome="y")
        prepared = result.recipe.prep(mixed_data)
        baked = prepared.bake(mixed_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0

    def test_timeseries_recipe_works(self, timeseries_data):
        result = suggest_recipe(timeseries_data, outcome="y")
        prepared = result.recipe.prep(timeseries_data)
        baked = prepared.bake(timeseries_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0

    def test_apply_convenience(self, numeric_data):
        result = suggest_recipe(numeric_data, outcome="y")
        baked = result.apply(numeric_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0

    def test_missing_data_recipe_works(self, high_missing_data):
        result = suggest_recipe(high_missing_data, outcome="y")
        prepared = result.recipe.prep(high_missing_data)
        baked = prepared.bake(high_missing_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0

    def test_high_cardinality_recipe_works(self, high_cardinality_data):
        result = suggest_recipe(high_cardinality_data, outcome="y")
        prepared = result.recipe.prep(high_cardinality_data)
        baked = prepared.bake(high_cardinality_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0


# ---------------------------------------------------------------------------
# Tests: with DataProfile
# ---------------------------------------------------------------------------


class TestWithDataProfile:
    """Verify suggest_recipe works when a DataProfile is provided."""

    def test_profile_missing_detection(self, high_missing_data):
        profile = DataProfile(high_missing_data)
        result = suggest_recipe(high_missing_data, outcome="y", profile=profile)
        step_names = [s["step"] for s in result.steps]
        assert "step_rm" in step_names
        assert "step_impute_median" in step_names

    def test_profile_produces_same_steps(self, mixed_data):
        """Profile-based analysis should detect the same categoricals."""
        result_no_profile = suggest_recipe(mixed_data, outcome="y")
        profile = DataProfile(mixed_data)
        result_with_profile = suggest_recipe(mixed_data, outcome="y", profile=profile)
        names_no = set(s["step"] for s in result_no_profile.steps)
        names_with = set(s["step"] for s in result_with_profile.steps)
        assert names_no == names_with

    def test_object_dtype_date_string_column_not_dummied(self):
        """Regression: a profile-flagged datetime column that is still
        object-dtype (unparsed date-string) must not also be routed through
        step_dummy -- step_dummy drops the original column, which then makes
        the later step_date fail at bake time with a missing-column error.
        """
        np.random.seed(42)
        n = 40
        dates = pd.date_range("2020-01-01", periods=8, freq="D").astype(str)
        df = pd.DataFrame(
            {
                "date_str": (list(dates) * 5)[:n],
                "x1": np.random.randn(n),
                "y": np.random.randn(n).cumsum(),
            }
        )
        profile = DataProfile(df)
        assert profile.columns["date_str"].inferred_type == "datetime"
        # pandas 3 stores astype(str) as StringDtype; pandas 2 keeps object.
        assert pd.api.types.is_object_dtype(df["date_str"]) or pd.api.types.is_string_dtype(
            df["date_str"]
        )

        result = suggest_recipe(df, outcome="y", profile=profile)

        dummy_steps = [s for s in result.steps if s["step"] == "step_dummy"]
        for step in dummy_steps:
            assert "date_str" not in step["columns"]

        date_steps = [s for s in result.steps if s["step"] == "step_date"]
        assert any("date_str" in s["columns"] for s in date_steps)

        # Must actually prep/bake without raising.
        baked = result.apply(df)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) > 0


# ---------------------------------------------------------------------------
# Tests: stacked panel data (lag/rolling must stay within each series)
# ---------------------------------------------------------------------------

REFINERY_PATH = (
    __import__("pathlib").Path(__file__).resolve().parents[2]
    / "_md"
    / "__data"
    / "refinery_margins.csv"
)


class TestPanelLagNoLeak:
    """Regression: on a stacked panel (dates repeat, one row per series per
    date) the suggested lag/rolling steps used row order with no group_by,
    so "lag 1" was mostly the previous series' same-date value. On the
    refinery panel, where the outcome is one market number shared by every
    country in a month, lag_1 equalled the outcome on ~90% of rows."""

    @pytest.fixture
    def refinery(self):
        margins = pd.read_csv(REFINERY_PATH, parse_dates=["date"])
        cols = ["date", "country", "refinery_kbd", "brent", "dubai", "wti"]
        return margins[cols + ["brent_cracking_nw_europe"]]

    def test_refinery_lag_is_previous_period_within_series(self, refinery):
        outcome = "brent_cracking_nw_europe"
        result = suggest_recipe(refinery, outcome=outcome)

        baked = result.apply(refinery)
        assert len(baked) == len(refinery)
        y = baked[outcome].to_numpy()
        lag1 = baked[f"{outcome}_lag_1"].to_numpy()

        # Expected: previous month's outcome within the same country.
        expected = refinery.groupby("country", sort=False)[outcome].shift(1).to_numpy()
        np.testing.assert_array_equal(np.isnan(lag1), np.isnan(expected))
        ok = ~np.isnan(expected)
        np.testing.assert_allclose(lag1[ok], expected[ok])
        # The first month of every country has no lag (no cross-series carry).
        first_rows = ~refinery.duplicated("country", keep="first").to_numpy()
        assert np.isnan(lag1[first_rows]).all()

        # Lag never equals the same-row outcome beyond chance: compare with how
        # often the outcome repeats from one month to the next in one series.
        same_row = np.mean(lag1[ok] == y[ok])
        one_series = refinery[refinery["country"] == "Algeria"][outcome].to_numpy()
        chance = np.mean(one_series[1:] == one_series[:-1])
        assert same_row <= chance + 1e-12
        assert same_row < 0.05

        lag_steps = [s for s in result.steps if s["step"] == "step_lag"]
        assert lag_steps and lag_steps[0].get("group_by") == ["country"]

    def test_refinery_rolling_uses_only_past_values_within_series(self, refinery):
        outcome = "brent_cracking_nw_europe"
        result = suggest_recipe(refinery, outcome=outcome)
        baked = result.apply(refinery)
        roll = baked[f"{outcome}_rolling_7_mean"].to_numpy()
        expected = (
            refinery.groupby("country", sort=False)[outcome]
            .transform(lambda s: s.rolling(7).mean().shift(1))
            .to_numpy()
        )
        np.testing.assert_array_equal(np.isnan(roll), np.isnan(expected))
        ok = ~np.isnan(expected)
        np.testing.assert_allclose(roll[ok], expected[ok])

    def test_two_series_panel_no_cross_series_lag(self):
        dates = pd.date_range("2021-01-01", periods=4, freq="MS")
        df = pd.DataFrame(
            {
                "date": np.repeat(dates, 2),
                "store": ["a", "b"] * 4,
                "x": [0.5, 1.5, 0.7, 1.1, 0.2, 1.9, 0.4, 1.3],
                "y": [1.0, 100.0, 2.0, 200.0, 3.0, 300.0, 4.0, 400.0],
            }
        )
        result = suggest_recipe(df, outcome="y")
        baked = result.apply(df)
        lag1 = baked["y_lag_1"].tolist()
        # a: 1,2,3,4 -> nan,1,2,3 ; b: 100..400 -> nan,100,200,300 (interleaved)
        expected = [np.nan, np.nan, 1.0, 100.0, 2.0, 200.0, 3.0, 300.0]
        np.testing.assert_array_equal(np.array(lag1), np.array(expected))
        assert baked["y_lag_2"].tolist()[4:6] == [1.0, 100.0]

    def test_panel_out_of_order_within_series_gets_no_lag(self):
        dates = pd.date_range("2021-01-01", periods=3, freq="MS")
        df = pd.DataFrame(
            {
                "date": list(dates[::-1]) * 2,
                "store": ["a"] * 3 + ["b"] * 3,
                "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "y": [3.0, 2.0, 1.0, 30.0, 20.0, 10.0],
            }
        )
        with pytest.warns(UserWarning, match="not in increasing"):
            result = suggest_recipe(df, outcome="y")
        names = [s["step"] for s in result.steps]
        assert "step_lag" not in names and "step_rolling" not in names

    def test_panel_without_series_id_gets_no_lag(self):
        dates = pd.date_range("2021-01-01", periods=3, freq="MS")
        df = pd.DataFrame(
            {
                "date": np.repeat(dates, 2),
                "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "y": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
            }
        )
        with pytest.warns(UserWarning, match="no column"):
            result = suggest_recipe(df, outcome="y")
        names = [s["step"] for s in result.steps]
        assert "step_lag" not in names and "step_rolling" not in names

    def test_single_series_unchanged(self, timeseries_data):
        result = suggest_recipe(timeseries_data, outcome="y")
        lag = [s for s in result.steps if s["step"] == "step_lag"][0]
        assert "group_by" not in lag
        baked = result.apply(timeseries_data)
        np.testing.assert_allclose(
            baked["y_lag_1"].to_numpy()[1:], timeseries_data["y"].to_numpy()[:-1]
        )


class TestPanelSeriesIdDetection:
    """Regression: ``_detect_panel_ids`` took any integer predictor that was
    unique within each date as the series id, so an integer measure (or a
    within-date row counter) could become ``group_by`` and the "per-series"
    lags ran over meaningless groups. Categorical ids are now preferred, an
    integer is accepted only when its values recur across most dates, an
    integer choice warns, and ``group_by=`` bypasses detection."""

    OUTCOME = "brent_cracking_nw_europe"

    @pytest.fixture
    def refinery(self):
        margins = pd.read_csv(REFINERY_PATH, parse_dates=["date"])
        cols = ["date", "country", "refinery_kbd", "brent", "dubai", "wti"]
        df = margins[cols + [self.OUTCOME]].copy()
        # Integer measure: refinery intake in tenths of kbd. Unique within
        # every date on this panel, so it "identifies" rows with the date.
        df["kbd_tenths"] = (df["refinery_kbd"] * 10).round().astype("int64")
        assert not df.duplicated(["date", "kbd_tenths"]).any()
        return df

    @staticmethod
    def _lag_group_by(result):
        lags = [s for s in result.steps if s["step"] == "step_lag"]
        return lags[0].get("group_by") if lags else "no-lag"

    def test_refinery_still_picks_country(self, refinery):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = suggest_recipe(refinery, outcome=self.OUTCOME)
        assert self._lag_group_by(result) == ["country"]

    def test_integer_measure_unique_per_date_is_not_the_id(self, refinery):
        df = refinery.drop(columns="country")
        with pytest.warns(UserWarning, match="no column"):
            result = suggest_recipe(df, outcome=self.OUTCOME)
        assert self._lag_group_by(result) == "no-lag"

    def test_explicit_group_by_is_honoured(self, refinery):
        df = refinery.drop(columns="kbd_tenths")
        df["country_code"] = pd.factorize(df["country"])[0].astype("int64")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = suggest_recipe(df, outcome=self.OUTCOME, group_by="country_code")
        assert self._lag_group_by(result) == ["country_code"]
        baked = result.apply(df)
        expected = df.groupby("country_code", sort=False)[self.OUTCOME].shift(1).to_numpy()
        np.testing.assert_array_equal(
            np.isnan(baked[f"{self.OUTCOME}_lag_1"].to_numpy()), np.isnan(expected)
        )
        with pytest.raises(ValueError, match="not found"):
            suggest_recipe(df, outcome=self.OUTCOME, group_by="no_such_col")

    def test_integer_id_is_used_with_a_warning(self, refinery):
        df = refinery.drop(columns=["country", "kbd_tenths"])
        df["country_code"] = pd.factorize(refinery["country"])[0].astype("int64")
        with pytest.warns(UserWarning, match=r"integer column\(s\) \['country_code'\]"):
            result = suggest_recipe(df, outcome=self.OUTCOME)
        assert self._lag_group_by(result) == ["country_code"]
        baked = result.apply(df)
        expected = df.groupby("country_code", sort=False)[self.OUTCOME].shift(1).to_numpy()
        lag1 = baked[f"{self.OUTCOME}_lag_1"].to_numpy()
        np.testing.assert_array_equal(np.isnan(lag1), np.isnan(expected))
        ok = ~np.isnan(expected)
        np.testing.assert_allclose(lag1[ok], expected[ok])
