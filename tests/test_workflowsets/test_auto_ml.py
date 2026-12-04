"""
Tests for auto_ml() algorithm selection.
"""

import pytest

pytestmark = pytest.mark.slow
import pandas as pd
import numpy as np

from py_workflowsets import WorkflowSet, auto_ml, AutoMLResults
from py_workflowsets.workflowset import WorkflowSetResults
from py_yardstick import metric_set, rmse, mae, r_squared
from py_rsample import vfold_cv

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Simple numeric regression data (200 rows, 5 predictors)."""
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 5))
    y = 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.standard_normal(n) * 0.3
    df = pd.DataFrame(X, columns=[f"x{i+1}" for i in range(5)])
    df["y"] = y
    return df


@pytest.fixture
def small_data():
    """Small dataset (<1000 rows) for auto-detection test."""
    rng = np.random.default_rng(99)
    n = 80
    df = pd.DataFrame(
        {
            "x1": rng.standard_normal(n),
            "x2": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    return df


@pytest.fixture
def ts_data():
    """Time series data with a datetime column."""
    rng = np.random.default_rng(7)
    n = 200
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "x1": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    return df


@pytest.fixture
def high_dim_data():
    """High-dimensional dataset (>50 features)."""
    rng = np.random.default_rng(123)
    n = 1200
    n_features = 60
    X = rng.standard_normal((n, n_features))
    y = X[:, 0] + rng.standard_normal(n) * 0.1
    df = pd.DataFrame(X, columns=[f"f{i+1}" for i in range(n_features)])
    df["y"] = y
    return df


@pytest.fixture
def categorical_data():
    """Data with both numeric and categorical predictors."""
    rng = np.random.default_rng(55)
    n = 300
    df = pd.DataFrame(
        {
            "x1": rng.standard_normal(n),
            "x2": rng.standard_normal(n),
            "cat1": rng.choice(["a", "b", "c"], size=n),
            "y": rng.standard_normal(n),
        }
    )
    return df


# ---------------------------------------------------------------------------
# Preset tests (structure only -- no fitting)
# ---------------------------------------------------------------------------


class TestPresetQuick:
    def test_returns_auto_ml_results(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert isinstance(result, AutoMLResults)

    def test_quick_workflows_created(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        wf_set = result.workflow_set
        assert isinstance(wf_set, WorkflowSet)
        # quick: 3 models x (1 formula + 1 basic recipe) = 6
        assert len(wf_set) == 6

    def test_quick_model_types(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        info = result.workflow_set.info
        model_types = set(info["model"].unique())
        assert "linear_reg" in model_types
        assert "rand_forest" in model_types
        assert "boost_tree" in model_types


class TestPresetInterpretable:
    def test_interpretable_model_count(self, regression_data):
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="interpretable",
            verbose=False,
            suppress_warnings=True,
        )
        wf_set = result.workflow_set
        # interpretable: 6 models x (1 formula + 1 basic recipe) = 12
        assert len(wf_set) == 12

    def test_interpretable_model_types(self, regression_data):
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="interpretable",
            verbose=False,
            suppress_warnings=True,
        )
        info = result.workflow_set.info
        model_types = set(info["model"].unique())
        assert "linear_reg" in model_types
        assert "decision_tree" in model_types
        assert "nearest_neighbor" in model_types
        assert "gen_additive_mod" in model_types


class TestPresetFull:
    def test_full_model_count(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="full", verbose=False, suppress_warnings=True
        )
        wf_set = result.workflow_set
        # full: 12 models x (1 formula + 1 basic recipe) = 24
        assert len(wf_set) == 24

    def test_full_model_types(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="full", verbose=False, suppress_warnings=True
        )
        info = result.workflow_set.info
        model_types = set(info["model"].unique())
        assert "linear_reg" in model_types
        assert "boost_tree" in model_types
        assert "rand_forest" in model_types
        assert "extra_trees" in model_types
        assert "pls" in model_types

    def test_full_with_categorical_adds_dummy_recipe(self, categorical_data):
        result = auto_ml(
            categorical_data, outcome="y", preset="full", verbose=False, suppress_warnings=True
        )
        wf_set = result.workflow_set
        # 12 models x (1 formula + 1 basic + 1 dummy) = 36
        assert len(wf_set) == 36

    def test_full_with_high_dim_adds_pca(self, high_dim_data):
        result = auto_ml(
            high_dim_data, outcome="y", preset="full", verbose=False, suppress_warnings=True
        )
        wf_set = result.workflow_set
        # 12 models x (1 formula + 1 basic + 1 pca) = 36
        assert len(wf_set) == 36


class TestPresetTimeSeries:
    def test_time_series_model_count(self, ts_data):
        result = auto_ml(
            ts_data, outcome="y", preset="time_series", verbose=False, suppress_warnings=True
        )
        wf_set = result.workflow_set
        # time_series: 7 models x 1 formula (no recipes) = 7
        assert len(wf_set) == 7

    def test_time_series_model_types(self, ts_data):
        result = auto_ml(
            ts_data, outcome="y", preset="time_series", verbose=False, suppress_warnings=True
        )
        info = result.workflow_set.info
        model_types = set(info["model"].unique())
        assert "linear_reg" in model_types
        assert "boost_tree" in model_types


class TestPresetBoosting:
    def test_boosting_model_count(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="boosting", verbose=False, suppress_warnings=True
        )
        wf_set = result.workflow_set
        # boosting: 3 models x (1 formula + 1 basic recipe) = 6
        assert len(wf_set) == 6

    def test_boosting_all_boost_tree(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="boosting", verbose=False, suppress_warnings=True
        )
        info = result.workflow_set.info
        assert (info["model"] == "boost_tree").all()


# ---------------------------------------------------------------------------
# Auto-detection tests
# ---------------------------------------------------------------------------


class TestAutoDetection:
    def test_datetime_dtype_detected(self, ts_data):
        result = auto_ml(
            ts_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert result.data_info["has_datetime"] is True
        assert result.data_info["detected_date_column"] == "date"
        assert result.data_info["suggested_preset"] == "time_series"

    def test_date_name_pattern_detected(self):
        """Column named 'timestamp' without datetime dtype is still detected."""
        rng = np.random.default_rng(11)
        n = 200
        df = pd.DataFrame(
            {
                "timestamp": rng.standard_normal(n),
                "x1": rng.standard_normal(n),
                "y": rng.standard_normal(n),
            }
        )
        result = auto_ml(df, outcome="y", preset="quick", verbose=False, suppress_warnings=True)
        assert result.data_info["detected_date_column"] == "timestamp"

    def test_small_data_suggests_quick(self, small_data):
        result = auto_ml(
            small_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert result.data_info["is_small"] is True
        assert result.data_info["suggested_preset"] == "quick"

    def test_large_numeric_suggests_full(self):
        """A dataset with >=1000 rows and no datetime suggests 'full'."""
        rng = np.random.default_rng(77)
        n = 1200
        df = pd.DataFrame(
            {
                "x1": rng.standard_normal(n),
                "x2": rng.standard_normal(n),
                "y": rng.standard_normal(n),
            }
        )
        result = auto_ml(df, outcome="y", preset="quick", verbose=False, suppress_warnings=True)
        assert result.data_info["suggested_preset"] == "full"

    def test_high_dim_detected(self, high_dim_data):
        result = auto_ml(
            high_dim_data, outcome="y", preset="full", verbose=False, suppress_warnings=True
        )
        assert result.data_info["is_high_dim"] is True
        assert result.data_info["n_cols"] == 60

    def test_categorical_detected(self, categorical_data):
        result = auto_ml(
            categorical_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert result.data_info["n_categorical"] == 1
        assert result.data_info["n_numeric"] == 2

    def test_explicit_date_column_overrides_detection(self, regression_data):
        """If date_column is explicitly passed, it is used as-is."""
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="quick",
            date_column="x1",  # not datetime but explicit
            verbose=False,
            suppress_warnings=True,
        )
        assert result.data_info["detected_date_column"] == "x1"
        assert result.data_info["has_datetime"] is True


# ---------------------------------------------------------------------------
# AutoMLResults property and convenience tests
# ---------------------------------------------------------------------------


class TestAutoMLResults:
    def test_preset_info_string(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        info = result.preset_info
        assert isinstance(info, str)
        assert "quick" in info
        assert "200 rows" in info

    def test_preset_info_mismatch_note(self, small_data):
        """When explicit preset differs from suggestion, a note is shown."""
        result = auto_ml(
            small_data, outcome="y", preset="full", verbose=False, suppress_warnings=True
        )
        info = result.preset_info
        assert "suggested 'quick'" in info

    def test_preset_property(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="boosting", verbose=False, suppress_warnings=True
        )
        assert result.preset == "boosting"

    def test_data_info_property(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        info = result.data_info
        assert isinstance(info, dict)
        assert "n_rows" in info
        assert info["n_rows"] == 200

    def test_repr(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        r = repr(result)
        assert "AutoMLResults" in r
        assert "quick" in r

    def test_len(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert len(result) == len(result.workflow_set)

    def test_workflow_set_is_workflow_set(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert isinstance(result.workflow_set, WorkflowSet)

    def test_results_is_workflow_set_results(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        assert isinstance(result.results, WorkflowSetResults)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestValidation:
    def test_invalid_outcome(self, regression_data):
        with pytest.raises(ValueError, match="not found in data"):
            auto_ml(regression_data, outcome="nonexistent", preset="quick")

    def test_invalid_preset(self, regression_data):
        with pytest.raises(ValueError, match="Invalid preset"):
            auto_ml(regression_data, outcome="y", preset="magical")

    def test_custom_formula(self, regression_data):
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="quick",
            formula="y ~ x1 + x2",
            verbose=False,
            suppress_warnings=True,
        )
        assert len(result.workflow_set) > 0

    def test_custom_cv(self, regression_data):
        """Custom CV object is respected (no auto-CV)."""
        folds = vfold_cv(regression_data, v=3)
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="quick",
            cv=folds,
            verbose=False,
            suppress_warnings=True,
        )
        assert isinstance(result, AutoMLResults)

    def test_custom_metrics(self, regression_data):
        """Custom metric_set is respected."""
        m = metric_set(mae)
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="quick",
            metrics=m,
            verbose=False,
            suppress_warnings=True,
        )
        metrics_df = result.results.collect_metrics(summarize=True)
        assert "mae" in metrics_df["metric"].values


# ---------------------------------------------------------------------------
# Leaderboard, best_model, predict, rank_results
# ---------------------------------------------------------------------------


class TestLeaderboardAndBestModel:
    def test_leaderboard_returns_dataframe(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        lb = result.leaderboard()
        assert isinstance(lb, pd.DataFrame)
        assert len(lb) > 0
        assert "rank" in lb.columns

    def test_leaderboard_custom_metric(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        lb = result.leaderboard(metric="mae")
        assert isinstance(lb, pd.DataFrame)
        assert "mae_mean" in lb.columns

    def test_best_workflow_returns_workflow(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        wf = result.best_workflow()
        # Should be an unfitted workflow
        assert hasattr(wf, "fit")
        assert hasattr(wf, "add_model")

    def test_best_model_returns_fitted(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        fitted = result.best_model()
        assert hasattr(fitted, "predict")

    def test_best_model_cached(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        fitted1 = result.best_model()
        fitted2 = result.best_model()
        assert fitted1 is fitted2

    def test_predict_returns_dataframe(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        preds = result.predict(regression_data)
        assert isinstance(preds, pd.DataFrame)
        assert len(preds) == len(regression_data)

    def test_rank_results_default(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        ranked = result.rank_results()
        assert isinstance(ranked, pd.DataFrame)
        assert "rank" in ranked.columns

    def test_rank_results_with_external_results(self, regression_data):
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        # Re-run with different CV and pass results explicitly
        folds = vfold_cv(regression_data, v=3)
        new_ws_results = result.fit_resamples(
            folds,
            metric_set(rmse),
            suppress_warnings=True,
        )
        ranked = result.rank_results(results=new_ws_results, metric="rmse")
        assert isinstance(ranked, pd.DataFrame)


# ---------------------------------------------------------------------------
# Auto-CV tests
# ---------------------------------------------------------------------------


class TestAutoCV:
    def test_auto_cv_vfold_for_cross_sectional(self, regression_data):
        """Non-TS preset should auto-create vfold_cv."""
        result = auto_ml(
            regression_data, outcome="y", preset="quick", verbose=False, suppress_warnings=True
        )
        # Should succeed (vfold_cv was used internally)
        assert isinstance(result, AutoMLResults)

    def test_auto_cv_time_series(self, ts_data):
        """time_series preset with date column auto-creates time_series_cv."""
        result = auto_ml(
            ts_data, outcome="y", preset="time_series", verbose=False, suppress_warnings=True
        )
        assert isinstance(result, AutoMLResults)


# ---------------------------------------------------------------------------
# Group column (reserved for future)
# ---------------------------------------------------------------------------


class TestGroupColumn:
    def test_group_column_accepted(self, regression_data):
        """group_column param is accepted without error."""
        result = auto_ml(
            regression_data,
            outcome="y",
            preset="quick",
            group_column="x1",
            verbose=False,
            suppress_warnings=True,
        )
        assert isinstance(result, AutoMLResults)
