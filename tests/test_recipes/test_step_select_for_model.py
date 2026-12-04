"""
Tests for StepSelectForModel (py_recipes/steps/model_coupling.py).

Covers:
- Tree path: rand_forest → RF importance, _strategy='tree'
- Linear path: linear_reg → VIF removal, _strategy='linear'
- Time-series path: arima_reg → ADF filter, _strategy='timeseries'
- Neural path: mlp → F-regression top-N, _strategy='neural'
- Fallback path: unknown_model → pass-through + warning, _strategy='passthrough'
- _selected_features populated after prep
- bake contract (outcome retained, dropped cols absent)
- NotFittedError before prep
- _selection_info dict populated
- top_n respected for tree path
- _strategy is a string after prep
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

# Import directly from the module to avoid triggering optional heavy deps
# (e.g. powershap/shap) that live in py_recipes/__init__.py and are known
# to have NumPy 2.0 incompatibilities in this environment.
import importlib.util, sys, pathlib

_mod_path = str(pathlib.Path(__file__).parents[2] / "py_recipes" / "steps" / "model_coupling.py")
_spec = importlib.util.spec_from_file_location("model_coupling", _mod_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
StepSelectForModel = _mod.StepSelectForModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_RNG = np.random.default_rng(42)
_N = 40  # small but sufficient for all paths


def _make_base_df(n: int = _N, seed: int = 42) -> pd.DataFrame:
    """20 rows × 5 independent numeric features + outcome."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    x4 = rng.normal(0, 1, n)
    x5 = rng.normal(0, 1, n)
    y = 2.0 * x1 - 1.5 * x2 + rng.normal(0, 0.2, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "y": y})


def _make_collinear_df(n: int = _N, seed: int = 42) -> pd.DataFrame:
    """
    DataFrame with 3 highly correlated features + 2 independent ones + outcome.
    The correlated trio (a, b, c) should trigger VIF removal for the linear path.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    a = base + rng.normal(0, 0.01, n)  # near-collinear with base
    b = base + rng.normal(0, 0.01, n)  # near-collinear with base
    c = base + rng.normal(0, 0.01, n)  # near-collinear with base
    d = rng.normal(0, 1, n)  # independent
    e = rng.normal(0, 1, n)  # independent
    y = 3.0 * base + rng.normal(0, 0.5, n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e, "y": y})


def _make_stationary_df(n: int = _N, seed: int = 42) -> pd.DataFrame:
    """
    DataFrame with 2 stationary features + 1 random-walk (non-stationary) + outcome.
    """
    rng = np.random.default_rng(seed)
    stat1 = rng.normal(0, 1, n)  # stationary
    stat2 = rng.normal(0, 1, n)  # stationary
    rw = np.cumsum(rng.normal(0, 1, n))  # random walk (non-stationary)
    y = 2.0 * stat1 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"stat1": stat1, "stat2": stat2, "rw": rw, "y": y})


@pytest.fixture
def base_df():
    return _make_base_df()


@pytest.fixture
def collinear_df():
    return _make_collinear_df()


@pytest.fixture
def stationary_df():
    return _make_stationary_df()


# ---------------------------------------------------------------------------
# TestTreePath
# ---------------------------------------------------------------------------


class TestTreePath:
    """rand_forest → RF importance, _strategy='tree'."""

    def test_strategy_is_tree(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=3)
        fitted = step.prep(base_df)
        assert fitted._strategy == "tree"

    def test_selects_at_most_top_n(self, base_df):
        top_n = 3
        step = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=top_n)
        fitted = step.prep(base_df)
        assert len(fitted._selected_features) <= top_n

    def test_selects_at_least_one(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=5)
        fitted = step.prep(base_df)
        assert len(fitted._selected_features) >= 1

    def test_other_tree_model_types_route_to_tree(self, base_df):
        for mt in ("boost_tree", "decision_tree", "bag_tree", "extra_trees"):
            fitted = StepSelectForModel(outcome="y", model_type=mt, top_n=5).prep(base_df)
            assert fitted._strategy == "tree", f"Expected 'tree' for {mt}"


# ---------------------------------------------------------------------------
# TestLinearPath
# ---------------------------------------------------------------------------


class TestLinearPath:
    """linear_reg → VIF removal, _strategy='linear'."""

    def test_strategy_is_linear(self, collinear_df):
        step = StepSelectForModel(outcome="y", model_type="linear_reg", vif_threshold=5.0)
        fitted = step.prep(collinear_df)
        assert fitted._strategy == "linear"

    def test_vif_removal_reduces_features(self, collinear_df):
        n_original = len(collinear_df.columns) - 1  # exclude outcome
        step = StepSelectForModel(outcome="y", model_type="linear_reg", vif_threshold=5.0)
        fitted = step.prep(collinear_df)
        assert len(fitted._selected_features) < n_original

    def test_selection_info_has_vif_removed(self, collinear_df):
        step = StepSelectForModel(outcome="y", model_type="linear_reg", vif_threshold=5.0)
        fitted = step.prep(collinear_df)
        assert "vif_removed" in fitted._selection_info

    def test_at_least_one_feature_kept(self, base_df):
        """Even with a low threshold, at least 1 feature is kept."""
        step = StepSelectForModel(outcome="y", model_type="linear_reg", vif_threshold=5.0)
        fitted = step.prep(base_df)
        assert len(fitted._selected_features) >= 1


# ---------------------------------------------------------------------------
# TestTsPath
# ---------------------------------------------------------------------------


class TestTsPath:
    """arima_reg → ADF filter, _strategy='timeseries'."""

    def test_strategy_is_timeseries(self, stationary_df):
        step = StepSelectForModel(outcome="y", model_type="arima_reg", adf_p_threshold=0.05)
        fitted = step.prep(stationary_df)
        assert fitted._strategy == "timeseries"

    def test_selection_info_has_adf_pvalues(self, stationary_df):
        step = StepSelectForModel(outcome="y", model_type="arima_reg")
        fitted = step.prep(stationary_df)
        assert "adf_pvalues" in fitted._selection_info

    def test_adf_pvalues_keyed_by_feature(self, stationary_df):
        step = StepSelectForModel(outcome="y", model_type="arima_reg")
        fitted = step.prep(stationary_df)
        feature_cols = [c for c in stationary_df.columns if c != "y"]
        for col in feature_cols:
            assert col in fitted._selection_info["adf_pvalues"]

    def test_fallback_keeps_all_when_all_nonstationary(self):
        """When every feature is a random walk, fallback should keep all with warning."""
        rng = np.random.default_rng(99)
        n = 60
        rw1 = np.cumsum(rng.normal(0, 1, n))
        rw2 = np.cumsum(rng.normal(0, 1, n))
        y = rng.normal(0, 1, n)
        df = pd.DataFrame({"rw1": rw1, "rw2": rw2, "y": y})
        step = StepSelectForModel(outcome="y", model_type="arima_reg", adf_p_threshold=1e-10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = step.prep(df)
        assert fitted._strategy == "timeseries"
        # Fallback: all features kept
        assert len(fitted._selected_features) == 2
        assert any("no features passed" in str(w.message).lower() for w in caught)


# ---------------------------------------------------------------------------
# TestNeuralPath
# ---------------------------------------------------------------------------


class TestNeuralPath:
    """mlp → F-regression top-N, _strategy='neural'."""

    def test_strategy_is_neural(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="mlp", top_n=3)
        fitted = step.prep(base_df)
        assert fitted._strategy == "neural"

    def test_selects_at_most_top_n(self, base_df):
        top_n = 2
        step = StepSelectForModel(outcome="y", model_type="mlp", top_n=top_n)
        fitted = step.prep(base_df)
        assert len(fitted._selected_features) <= top_n

    def test_selection_info_has_f_scores(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="mlp", top_n=5)
        fitted = step.prep(base_df)
        assert "f_scores" in fitted._selection_info

    def test_other_neural_model_types(self, base_df):
        for mt in ("svm_rbf", "svm_linear", "nearest_neighbor"):
            fitted = StepSelectForModel(outcome="y", model_type=mt, top_n=5).prep(base_df)
            assert fitted._strategy == "neural", f"Expected 'neural' for {mt}"


# ---------------------------------------------------------------------------
# TestFallbackPath
# ---------------------------------------------------------------------------


class TestFallbackPath:
    """unknown_model → passthrough + warning, _strategy='passthrough'."""

    def test_strategy_is_passthrough(self, base_df):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            step = StepSelectForModel(outcome="y", model_type="unknown_model")
            fitted = step.prep(base_df)
        assert fitted._strategy == "passthrough"

    def test_all_features_kept(self, base_df):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            step = StepSelectForModel(outcome="y", model_type="unknown_model")
            fitted = step.prep(base_df)
        feature_cols = [c for c in base_df.columns if c != "y"]
        assert set(fitted._selected_features) == set(feature_cols)

    def test_warning_emitted(self, base_df):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            step = StepSelectForModel(outcome="y", model_type="unknown_model")
            step.prep(base_df)
        assert any("unknown_model" in str(w.message).lower() for w in caught)


# ---------------------------------------------------------------------------
# TestSelectedFeaturesPopulated
# ---------------------------------------------------------------------------


class TestSelectedFeaturesPopulated:
    """_selected_features is non-empty after prep."""

    @pytest.mark.parametrize(
        "model_type",
        ["rand_forest", "linear_reg", "arima_reg", "mlp"],
    )
    def test_nonempty_after_prep(self, model_type, base_df):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fitted = StepSelectForModel(outcome="y", model_type=model_type, top_n=5).prep(base_df)
        assert len(fitted._selected_features) > 0


# ---------------------------------------------------------------------------
# TestBakeContract
# ---------------------------------------------------------------------------


class TestBakeContract:
    """bake keeps outcome, drops non-selected feature columns."""

    def test_outcome_retained_after_bake(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=3)
        fitted = step.prep(base_df)
        result = fitted.bake(base_df)
        assert "y" in result.columns

    def test_non_selected_cols_dropped(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=2)
        fitted = step.prep(base_df)
        result = fitted.bake(base_df)
        # Only selected + outcome should remain
        expected_cols = set(fitted._selected_features) | {"y"}
        assert set(result.columns) == expected_cols

    def test_bake_returns_dataframe(self, base_df):
        fitted = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=3).prep(base_df)
        result = fitted.bake(base_df)
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# TestNotFittedError
# ---------------------------------------------------------------------------


class TestNotFittedError:
    """bake before prep raises NotFittedError."""

    def test_raises_before_prep(self, base_df):
        step = StepSelectForModel(outcome="y", model_type="rand_forest")
        with pytest.raises(NotFittedError):
            step.bake(base_df)


# ---------------------------------------------------------------------------
# TestSelectionInfoPopulated
# ---------------------------------------------------------------------------


class TestSelectionInfoPopulated:
    """_selection_info dict is populated after prep."""

    def test_tree_has_importances(self, base_df):
        fitted = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=5).prep(base_df)
        assert isinstance(fitted._selection_info, dict)
        assert "importances" in fitted._selection_info
        assert len(fitted._selection_info["importances"]) > 0

    def test_linear_has_vif_removed(self, base_df):
        fitted = StepSelectForModel(outcome="y", model_type="linear_reg", vif_threshold=5.0).prep(
            base_df
        )
        assert "vif_removed" in fitted._selection_info

    def test_timeseries_has_adf_pvalues(self, base_df):
        fitted = StepSelectForModel(outcome="y", model_type="arima_reg").prep(base_df)
        assert "adf_pvalues" in fitted._selection_info

    def test_neural_has_f_scores(self, base_df):
        fitted = StepSelectForModel(outcome="y", model_type="mlp", top_n=5).prep(base_df)
        assert "f_scores" in fitted._selection_info


# ---------------------------------------------------------------------------
# TestTopNRespected
# ---------------------------------------------------------------------------


class TestTopNRespected:
    """Tree path never returns > top_n features."""

    @pytest.mark.parametrize("top_n", [1, 2, 3, 5])
    def test_tree_path_respects_top_n(self, base_df, top_n):
        fitted = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=top_n).prep(
            base_df
        )
        assert len(fitted._selected_features) <= top_n

    @pytest.mark.parametrize("top_n", [1, 2, 3])
    def test_neural_path_respects_top_n(self, base_df, top_n):
        fitted = StepSelectForModel(outcome="y", model_type="mlp", top_n=top_n).prep(base_df)
        assert len(fitted._selected_features) <= top_n


# ---------------------------------------------------------------------------
# TestStrategyAttribute
# ---------------------------------------------------------------------------


class TestStrategyAttribute:
    """_strategy is a non-empty string after prep."""

    @pytest.mark.parametrize(
        "model_type,expected",
        [
            ("rand_forest", "tree"),
            ("boost_tree", "tree"),
            ("linear_reg", "linear"),
            ("poisson_reg", "linear"),
            ("arima_reg", "timeseries"),
            ("prophet_reg", "timeseries"),
            ("mlp", "neural"),
            ("svm_rbf", "neural"),
            ("unknown_xyz", "passthrough"),
        ],
    )
    def test_strategy_string_correct(self, base_df, model_type, expected):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fitted = StepSelectForModel(outcome="y", model_type=model_type, top_n=5).prep(base_df)
        assert isinstance(fitted._strategy, str)
        assert fitted._strategy == expected
