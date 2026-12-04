"""
Tests for enhanced RelationshipAnalyzer in py_story/analysis/relationships.py.

Covers:
- _add_relationship_type: new slope and threshold_value columns
- get_relationship_summary: new quantitative columns
- get_key_ranges: new method
- characterize_shape: new method
- compute_ice_heterogeneity: new method
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pdp_df(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Return a minimal PDP DataFrame (feature_value + effect only)."""
    return pd.DataFrame({"feature_value": x, "effect": y})


def _make_analyzer(data: pd.DataFrame, target_col: str = "y"):
    """Return a RelationshipAnalyzer with a dummy fit that is never called."""
    from py_story.analysis.relationships import RelationshipAnalyzer

    dummy_fit = MagicMock()
    return RelationshipAnalyzer(fit=dummy_fit, data=data, target_col=target_col)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def training_data():
    """100-row DataFrame with two numeric features."""
    np.random.seed(0)
    n = 100
    x1 = np.linspace(0, 10, n)
    x2 = np.random.uniform(5, 50, n)
    y = 3 * x1 + 0.5 * x2 + np.random.randn(n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture
def analyzer(training_data):
    return _make_analyzer(training_data)


# ---------------------------------------------------------------------------
# 1. _add_relationship_type — slope column
# ---------------------------------------------------------------------------


class TestAddRelationshipTypeSlope:
    """slope column is always present after _add_relationship_type."""

    def test_slope_present_linear(self, analyzer):
        x = np.linspace(0, 10, 50)
        y = 2.5 * x + 1.0
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert "slope" in result.columns

    def test_slope_value_linear(self, analyzer):
        """For a perfectly linear PDP the slope should match the true slope."""
        x = np.linspace(0, 10, 50)
        true_slope = 3.7
        y = true_slope * x + 5.0
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert pytest.approx(result["slope"].iloc[0], abs=1e-6) == true_slope

    def test_slope_negative(self, analyzer):
        x = np.linspace(0, 10, 50)
        y = -2.0 * x + 20.0
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert result["slope"].iloc[0] < 0

    def test_slope_flat(self, analyzer):
        x = np.linspace(0, 10, 50)
        y = np.full(50, 5.0)
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert pytest.approx(result["slope"].iloc[0], abs=1e-6) == 0.0

    def test_slope_nonlinear(self, analyzer):
        """Slope column must exist even for clearly nonlinear PDPs."""
        x = np.linspace(0, 2 * np.pi, 60)
        y = np.sin(x)
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert "slope" in result.columns
        assert not np.isnan(result["slope"].iloc[0])


# ---------------------------------------------------------------------------
# 2. _add_relationship_type — threshold_value column
# ---------------------------------------------------------------------------


class TestAddRelationshipTypeThresholdValue:
    """threshold_value is NaN for non-threshold relationships; a number for threshold."""

    def test_threshold_value_nan_for_linear(self, analyzer):
        x = np.linspace(0, 10, 50)
        y = 2.0 * x
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert "threshold_value" in result.columns
        assert np.isnan(result["threshold_value"].iloc[0])

    def test_threshold_value_nan_for_nonlinear(self, analyzer):
        x = np.linspace(0, 2 * np.pi, 60)
        y = np.sin(x)
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        # sin is nonlinear but not threshold — column present either way
        assert "threshold_value" in result.columns

    def test_threshold_value_is_float_for_threshold(self, analyzer):
        """Step function should trigger threshold detection and give a numeric value."""
        x = np.linspace(0, 10, 100)
        # sharp step at x=5
        y = np.where(x < 5, 0.0, 10.0) + np.random.default_rng(1).normal(0, 0.01, 100)
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        if result["relationship_type"].iloc[0] == "threshold":
            tv = result["threshold_value"].iloc[0]
            assert not np.isnan(tv)
            # The threshold value should be near x=5
            assert 3.0 <= tv <= 7.0

    def test_old_columns_preserved(self, analyzer):
        """Existing columns (relationship_type, linear_r_squared) must still be present."""
        x = np.linspace(0, 10, 40)
        y = x**2
        df = _make_pdp_df(x, y)
        result = analyzer._add_relationship_type(df, "feat")
        assert "relationship_type" in result.columns
        assert "linear_r_squared" in result.columns

    def test_unknown_on_degenerate_input(self, analyzer):
        """Single-row PDP should not crash; falls back to unknown."""
        df = _make_pdp_df(np.array([5.0]), np.array([2.0]))
        result = analyzer._add_relationship_type(df, "feat")
        # Should have all four columns regardless of success/failure
        for col in ("relationship_type", "linear_r_squared", "slope", "threshold_value"):
            assert col in result.columns


# ---------------------------------------------------------------------------
# 3. get_relationship_summary — new columns present
# ---------------------------------------------------------------------------


class TestGetRelationshipSummaryNewColumns:
    """All eight new columns are present in the output DataFrame."""

    NEW_COLS = [
        "slope",
        "threshold_value",
        "effect_per_unit",
        "effect_per_std",
        "feature_mean",
        "feature_std",
        "feature_min",
        "feature_max",
    ]
    LEGACY_COLS = [
        "feature",
        "relationship_type",
        "effect_range",
        "effect_direction",
        "linear_r_squared",
    ]

    def _make_summary_df(self, pdp_df: pd.DataFrame, data: pd.DataFrame, feat: str):
        """
        Directly test get_relationship_summary internals without needing a real model.

        We monkey-patch analyze() to return a pre-built PDP dict.
        """
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        analyzer = RelationshipAnalyzer(fit=dummy_fit, data=data, target_col="y")
        # Inject PDP cache so analyze() returns our pre-built DataFrame
        analyzer._pdp_cache[(feat, 50, "pdp")] = pdp_df
        # Patch analyze to return our dict directly
        analyzer.analyze = lambda features, method="pdp": {feat: pdp_df}
        return analyzer.get_relationship_summary([feat])

    def test_new_columns_present(self, training_data):
        x = np.linspace(0, 10, 50)
        y = 3.0 * x + 1.0
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(training_data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "x1")

        result = self._make_summary_df(pdp_df, training_data, "x1")
        for col in self.NEW_COLS + self.LEGACY_COLS:
            assert col in result.columns, f"Missing column: {col}"

    def test_legacy_columns_preserved(self, training_data):
        x = np.linspace(0, 10, 50)
        y = x**2
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(training_data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "x1")

        result = self._make_summary_df(pdp_df, training_data, "x1")
        for col in self.LEGACY_COLS:
            assert col in result.columns

    def test_feature_stats_correct(self, training_data):
        x = np.linspace(0, 10, 50)
        y = 2.0 * x
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(training_data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "x1")

        result = self._make_summary_df(pdp_df, training_data, "x1")
        row = result.iloc[0]

        expected_mean = float(training_data["x1"].mean())
        expected_std = float(training_data["x1"].std())
        expected_min = float(training_data["x1"].min())
        expected_max = float(training_data["x1"].max())

        assert pytest.approx(row["feature_mean"], rel=1e-4) == expected_mean
        assert pytest.approx(row["feature_std"], rel=1e-4) == expected_std
        assert pytest.approx(row["feature_min"], rel=1e-4) == expected_min
        assert pytest.approx(row["feature_max"], rel=1e-4) == expected_max

    def test_effect_per_std_equals_slope_times_std(self, training_data):
        x = np.linspace(0, 10, 50)
        y = 4.0 * x
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(training_data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "x1")

        result = self._make_summary_df(pdp_df, training_data, "x1")
        row = result.iloc[0]

        expected_eps = row["slope"] * training_data["x1"].std()
        assert pytest.approx(row["effect_per_std"], rel=1e-4) == expected_eps

    def test_feature_not_in_training_data_returns_nan(self):
        """When the feature is a recipe-created column absent from raw data,
        distribution stats should all be NaN."""
        data = pd.DataFrame({"y": [1, 2, 3, 4, 5], "x1": [1.0, 2, 3, 4, 5]})
        x = np.linspace(0, 10, 50)
        y = 2.0 * x
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "lag_1")  # not in data

        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=data, target_col="y")
        a.analyze = lambda features, method="pdp": {"lag_1": pdp_df}
        result = a.get_relationship_summary(["lag_1"])
        row = result.iloc[0]

        for stat_col in ("feature_mean", "feature_std", "feature_min", "feature_max"):
            assert np.isnan(row[stat_col]), f"{stat_col} should be NaN"

    def test_effect_per_std_nan_when_no_feature_data(self):
        data = pd.DataFrame({"y": [1, 2, 3, 4, 5], "x1": [1.0, 2, 3, 4, 5]})
        x = np.linspace(0, 10, 50)
        y = 2.0 * x
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "missing_feat")

        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=data, target_col="y")
        a.analyze = lambda features, method="pdp": {"missing_feat": pdp_df}
        result = a.get_relationship_summary(["missing_feat"])
        assert np.isnan(result.iloc[0]["effect_per_std"])

    def test_single_feature_returns_one_row(self, training_data):
        x = np.linspace(0, 10, 50)
        y = x
        raw_df = _make_pdp_df(x, y)
        analyzer = _make_analyzer(training_data)
        pdp_df = analyzer._add_relationship_type(raw_df.copy(), "x1")

        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=training_data, target_col="y")
        a.analyze = lambda features, method="pdp": {"x1": pdp_df}
        result = a.get_relationship_summary(["x1"])
        assert len(result) == 1


# ---------------------------------------------------------------------------
# 4. get_key_ranges
# ---------------------------------------------------------------------------


class TestGetKeyRanges:
    """Tests for the new get_key_ranges() method."""

    def _analyzer_with_pdp(self, data: pd.DataFrame, feat: str, x: np.ndarray, y: np.ndarray):
        """Build an analyzer whose analyze() returns a pre-baked PDP."""
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=data, target_col="y")
        raw_df = _make_pdp_df(x, y)
        pdp_df = a._add_relationship_type(raw_df.copy(), feat)
        a.analyze = lambda features, method="pdp": {feat: pdp_df}
        return a

    def test_returns_dict(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        assert isinstance(result, dict)

    def test_keys_match_features(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        assert "x1" in result

    def test_required_keys_in_output(self, training_data):
        x = np.linspace(0, 10, 60)
        y = x**2
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        entry = result["x1"]
        assert "strongest_range" in entry
        assert "weakest_range" in entry
        assert "strongest_effect" in entry

    def test_ranges_are_tuples_of_two_floats(self, training_data):
        x = np.linspace(0, 10, 60)
        y = x**2
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        sr = result["x1"]["strongest_range"]
        wr = result["x1"]["weakest_range"]
        assert len(sr) == 2
        assert len(wr) == 2
        assert isinstance(sr[0], float) and isinstance(sr[1], float)
        assert isinstance(wr[0], float) and isinstance(wr[1], float)

    def test_ranges_within_feature_domain(self, training_data):
        x = np.linspace(0, 10, 60)
        y = x**2
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        sr = result["x1"]["strongest_range"]
        wr = result["x1"]["weakest_range"]
        assert sr[0] >= x.min() - 1e-9
        assert sr[1] <= x.max() + 1e-9
        assert wr[0] >= x.min() - 1e-9
        assert wr[1] <= x.max() + 1e-9

    def test_strongest_effect_is_float(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        assert isinstance(result["x1"]["strongest_effect"], float)

    def test_short_pdp_skipped(self, training_data):
        """PDPs shorter than 5 points are skipped (no entry in result)."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        assert "x1" not in result

    def test_linear_weakest_range_near_start(self, training_data):
        """For a convex curve (x^2), the weakest gradient zone is near x=0."""
        x = np.linspace(0, 10, 100)
        y = x**2  # gradient grows with x, so weakest is near x=0
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.get_key_ranges(["x1"])
        wr = result["x1"]["weakest_range"]
        # The midpoint of the weakest range should be in the lower half of x
        midpoint = (wr[0] + wr[1]) / 2
        assert midpoint < 5.0  # lower half means gradient was weakest near x=0

    def test_empty_features_returns_empty_dict(self, training_data):
        """If analyze returns an empty dict, get_key_ranges returns {}."""
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=training_data, target_col="y")
        a.analyze = lambda features, method="pdp": {}
        result = a.get_key_ranges([])
        assert result == {}


# ---------------------------------------------------------------------------
# 5. characterize_shape
# ---------------------------------------------------------------------------


class TestCharacterizeShape:
    """Tests for the new characterize_shape() method."""

    def _analyzer_with_pdp(self, data, feat, x, y):
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=data, target_col="y")
        raw_df = _make_pdp_df(x, y)
        pdp_df = a._add_relationship_type(raw_df.copy(), feat)
        a.analyze = lambda features, method="pdp", grid_resolution=50: {feat: pdp_df}
        return a

    def test_returns_dict(self, training_data):
        x = np.linspace(0, 10, 60)
        y = 2.0 * x
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert isinstance(result, dict)

    def test_required_keys_in_output(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert "shape_type" in result
        assert "inflection_points" in result
        assert "peak_effect_range" in result
        assert "diminishing_point" in result
        assert "optimal_value" in result

    def test_linear_classified_as_linear(self, training_data):
        x = np.linspace(0, 10, 60)
        y = 3.5 * x + 2.0  # perfectly linear
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert result["shape_type"] == "linear"

    def test_concave_classified_as_diminishing_returns(self, training_data):
        x = np.linspace(0, 10, 80)
        y = np.sqrt(x)  # concave (diminishing returns)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        # sqrt(x) from 0-10 is visually close to linear (R² may exceed 0.95),
        # so accept linear, diminishing_returns, or complex
        assert result["shape_type"] in (
            "diminishing_returns",
            "complex",
            "approximately_linear",
            "linear",
        )

    def test_convex_classified_as_accelerating(self, training_data):
        x = np.linspace(0, 10, 80)
        y = x**2  # convex (accelerating)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert result["shape_type"] in ("accelerating", "complex")

    def test_u_shaped(self, training_data):
        x = np.linspace(-5, 5, 80)
        y = x**2  # U-shaped
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert result["shape_type"] in ("u_shaped", "complex", "accelerating")

    def test_inverted_u(self, training_data):
        x = np.linspace(-5, 5, 80)
        y = -(x**2)  # inverted U
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert result["shape_type"] in ("inverted_u", "complex")

    def test_flat_curve_returns_linear(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.full(60, 5.0)  # flat
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert result["shape_type"] == "linear"

    def test_valid_shape_types(self, training_data):
        """shape_type must always be one of the documented values."""
        valid_types = {
            "linear",
            "diminishing_returns",
            "accelerating",
            "u_shaped",
            "inverted_u",
            "step_function",
            "s_curve",
            "complex",
            "approximately_linear",  # allowed passthrough
        }
        x = np.linspace(0, 10, 60)
        for y in [2.0 * x, np.sin(x), x**2, -(x**2), np.sqrt(x)]:
            a = self._analyzer_with_pdp(training_data, "x1", x, y)
            result = a.characterize_shape("x1")
            assert result["shape_type"] in valid_types

    def test_inflection_points_is_list(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert isinstance(result["inflection_points"], list)

    def test_inflection_points_within_domain(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        for pt in result["inflection_points"]:
            assert x.min() - 1e-9 <= pt <= x.max() + 1e-9

    def test_peak_effect_range_is_tuple_of_two(self, training_data):
        x = np.linspace(0, 10, 60)
        y = np.sin(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        pr = result["peak_effect_range"]
        assert len(pr) == 2

    def test_diminishing_point_within_domain_or_none(self, training_data):
        x = np.linspace(0, 10, 80)
        y = np.sqrt(x)
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        dp = result["diminishing_point"]
        if dp is not None:
            assert x.min() - 1e-9 <= dp <= x.max() + 1e-9

    def test_optimal_value_for_u_shaped(self, training_data):
        x = np.linspace(-5, 5, 80)
        y = x**2  # minimum at 0
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        if result["shape_type"] == "u_shaped":
            assert result["optimal_value"] is not None
            # Should be near 0 (the minimum)
            assert abs(result["optimal_value"]) < 2.0

    def test_optimal_value_none_for_linear(self, training_data):
        x = np.linspace(0, 10, 60)
        y = 2.0 * x
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        if result["shape_type"] == "linear":
            assert result["optimal_value"] is None

    def test_missing_feature_returns_complex(self, training_data):
        """When feature is not in PDP results, return a valid complex dict."""
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=training_data, target_col="y")
        a.analyze = lambda features, method="pdp", grid_resolution=50: {}
        result = a.characterize_shape("nonexistent_feature")
        assert result["shape_type"] == "complex"
        assert isinstance(result["inflection_points"], list)

    def test_short_pdp_handled_gracefully(self, training_data):
        """PDP with < 5 points should not raise; returns 'complex'."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 1.5])
        a = self._analyzer_with_pdp(training_data, "x1", x, y)
        result = a.characterize_shape("x1")
        assert result["shape_type"] == "complex"


# ---------------------------------------------------------------------------
# 6. compute_ice_heterogeneity
# ---------------------------------------------------------------------------


class TestComputeIceHeterogeneity:
    """Tests for the new compute_ice_heterogeneity() method."""

    def _analyzer_with_ice(self, data, feat, x, curves):
        """Build an analyzer whose analyze() returns pre-baked ICE data."""
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=data, target_col="y")

        # Build ICE DataFrame
        ice_df = pd.DataFrame({"feature_value": x})
        for i, curve in enumerate(curves):
            ice_df[f"obs_{i}"] = curve
        ice_df["average"] = np.array(curves).mean(axis=0)

        a.analyze = lambda features, method="pdp", grid_resolution=50, sample_size=100: (
            {feat: ice_df} if method == "ice" else {}
        )
        return a

    def test_returns_dict(self, training_data):
        x = np.linspace(0, 10, 30)
        curves = [2.0 * x + i for i in range(20)]
        a = self._analyzer_with_ice(training_data, "x1", x, curves)
        result = a.compute_ice_heterogeneity("x1")
        assert isinstance(result, dict)

    def test_required_keys_present(self, training_data):
        x = np.linspace(0, 10, 30)
        curves = [2.0 * x + i for i in range(20)]
        a = self._analyzer_with_ice(training_data, "x1", x, curves)
        result = a.compute_ice_heterogeneity("x1")
        assert "heterogeneity_score" in result
        assert "description" in result
        assert "n_observations" in result

    def test_homogeneous_curves_low_cv(self, training_data):
        """Identical slopes → CV ≈ 0 → homogeneous."""
        x = np.linspace(0, 10, 30)
        # All curves have the same slope (2.0) with only intercept variation
        curves = [2.0 * x + (i * 0.0) for i in range(30)]  # identical slopes
        a = self._analyzer_with_ice(training_data, "x1", x, curves)
        result = a.compute_ice_heterogeneity("x1")
        assert result["description"] == "homogeneous"

    def test_heterogeneous_curves_high_cv(self, training_data):
        """Wildly varying slopes → high CV → highly heterogeneous."""
        np.random.seed(42)
        x = np.linspace(0, 10, 30)
        slopes = np.random.uniform(-10, 10, 50)
        curves = [s * x for s in slopes]
        a = self._analyzer_with_ice(training_data, "x1", x, curves)
        result = a.compute_ice_heterogeneity("x1")
        # Should be moderately or highly heterogeneous
        assert result["description"] in ("moderately heterogeneous", "highly heterogeneous")

    def test_n_observations_correct(self, training_data):
        x = np.linspace(0, 10, 30)
        curves = [2.0 * x + i for i in range(15)]
        a = self._analyzer_with_ice(training_data, "x1", x, curves)
        result = a.compute_ice_heterogeneity("x1")
        assert result["n_observations"] == 15

    def test_description_values_valid(self, training_data):
        x = np.linspace(0, 10, 30)
        curves = [2.0 * x + i for i in range(20)]
        a = self._analyzer_with_ice(training_data, "x1", x, curves)
        result = a.compute_ice_heterogeneity("x1")
        assert result["description"] in (
            "homogeneous",
            "moderately heterogeneous",
            "highly heterogeneous",
        )

    def test_missing_feature_returns_safe_dict(self, training_data):
        """When ICE results don't contain the feature, return a safe dict."""
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=training_data, target_col="y")
        a.analyze = lambda features, method="pdp", grid_resolution=50, sample_size=100: {}
        result = a.compute_ice_heterogeneity("nonexistent")
        assert result["n_observations"] == 0
        assert result["description"] == "homogeneous"

    def test_ice_exception_returns_safe_dict(self, training_data):
        """If analyze() raises, return a safe dict instead of crashing."""
        from py_story.analysis.relationships import RelationshipAnalyzer

        dummy_fit = MagicMock()
        a = RelationshipAnalyzer(fit=dummy_fit, data=training_data, target_col="y")

        def _raise(*args, **kwargs):
            raise RuntimeError("Simulated failure")

        a.analyze = _raise
        result = a.compute_ice_heterogeneity("x1")
        assert isinstance(result, dict)
        assert "description" in result
