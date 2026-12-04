"""
Tests for the extra_trees model (QW-6).

Covers:
- Regression fit and predict
- Classification fit and predict (class and prob)
- Feature importance in coefficients DataFrame
- Mode detection (regression vs classification)
- extract_outputs() three-DataFrame pattern
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Synthetic regression dataset."""
    rng = np.random.default_rng(42)
    n = 150
    X = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
        }
    )
    y = 3.0 * X["x1"] - 2.0 * X["x2"] + rng.normal(scale=0.5, size=n)
    return pd.concat([pd.DataFrame({"y": y}), X], axis=1)


@pytest.fixture
def classification_data():
    """Synthetic binary classification dataset."""
    X_arr, y_arr = make_classification(
        n_samples=200,
        n_features=4,
        n_informative=3,
        n_redundant=1,
        random_state=42,
    )
    X = pd.DataFrame(X_arr, columns=[f"x{i+1}" for i in range(X_arr.shape[1])])
    y = pd.Series(y_arr, name="class")
    return pd.concat([y, X], axis=1)


@pytest.fixture
def multiclass_data():
    """Synthetic multiclass (3 classes) dataset."""
    X_arr, y_arr = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )
    df = pd.DataFrame(X_arr, columns=[f"x{i+1}" for i in range(X_arr.shape[1])])
    df["label"] = y_arr
    return df


# ---------------------------------------------------------------------------
# QW-6: extra_trees import and spec
# ---------------------------------------------------------------------------


def test_extra_trees_import():
    """extra_trees is importable from py_parsnip."""
    from py_parsnip import extra_trees

    assert callable(extra_trees)


def test_extra_trees_default_spec():
    """extra_trees() returns a ModelSpec with correct defaults."""
    from py_parsnip import extra_trees

    spec = extra_trees()
    assert spec.model_type == "extra_trees"
    assert spec.engine == "sklearn"
    assert spec.mode == "regression"
    # No default values stored at spec level — engine applies its own defaults
    assert "trees" not in spec.args
    assert "min_n" not in spec.args
    assert "mtry" not in spec.args


def test_extra_trees_custom_params():
    """Custom parameters are stored correctly."""
    from py_parsnip import extra_trees

    spec = extra_trees(trees=200, min_n=5, mtry=3)
    assert spec.args["trees"] == 200
    assert spec.args["min_n"] == 5
    assert spec.args["mtry"] == 3


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_extra_trees_regression_fit(regression_data):
    """Extra Trees fits on regression data without error."""
    from py_parsnip import extra_trees

    spec = extra_trees(trees=50).set_mode("regression")
    fit = spec.fit(regression_data, formula="y ~ x1 + x2 + x3")
    assert fit is not None


def test_extra_trees_regression_predict_numeric(regression_data):
    """Predict returns .pred column for regression."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("regression")
        .fit(regression_data, formula="y ~ x1 + x2 + x3")
    )
    preds = fit.predict(regression_data, type="numeric")
    assert isinstance(preds, pd.DataFrame)
    assert ".pred" in preds.columns
    assert len(preds) == len(regression_data)
    assert preds[".pred"].notna().all()


def test_extra_trees_regression_predict_wrong_type(regression_data):
    """Regression mode raises on type='class'."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("regression")
        .fit(regression_data, formula="y ~ x1 + x2 + x3")
    )
    with pytest.raises(ValueError, match="numeric"):
        fit.predict(regression_data, type="class")


def test_extra_trees_regression_extract_outputs(regression_data):
    """extract_outputs() returns three DataFrames for regression."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("regression")
        .fit(regression_data, formula="y ~ x1 + x2 + x3")
    )
    outputs, coefs, stats = fit.extract_outputs()

    # outputs
    assert isinstance(outputs, pd.DataFrame)
    assert not outputs.empty
    for col in ("actuals", "fitted", "forecast", "split"):
        assert col in outputs.columns

    # coefficients — feature importances
    assert isinstance(coefs, pd.DataFrame)
    assert not coefs.empty
    assert "variable" in coefs.columns
    assert "coefficient" in coefs.columns
    assert len(coefs) == 3  # x1, x2, x3

    # stats
    assert isinstance(stats, pd.DataFrame)
    assert not stats.empty


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------


def test_extra_trees_feature_importance_values(regression_data):
    """Feature importances are non-negative and sum to ~1."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=100)
        .set_mode("regression")
        .fit(regression_data, formula="y ~ x1 + x2 + x3")
    )
    _, coefs, _ = fit.extract_outputs()
    importances = coefs["coefficient"].values
    assert (importances >= 0).all(), "Feature importances must be non-negative"
    assert abs(importances.sum() - 1.0) < 1e-6, "Feature importances must sum to 1"


def test_extra_trees_feature_importance_variable_names(regression_data):
    """variable column in coefficients matches the formula predictors."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("regression")
        .fit(regression_data, formula="y ~ x1 + x2 + x3")
    )
    _, coefs, _ = fit.extract_outputs()
    assert set(coefs["variable"].tolist()) == {"x1", "x2", "x3"}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_extra_trees_classification_fit(classification_data):
    """Extra Trees fits on binary classification data."""
    from py_parsnip import extra_trees

    spec = extra_trees(trees=50).set_mode("classification")
    fit = spec.fit(classification_data, formula="class ~ x1 + x2 + x3 + x4")
    assert fit is not None


def test_extra_trees_classification_predict_class(classification_data):
    """type='class' returns .pred_class column."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("classification")
        .fit(classification_data, formula="class ~ x1 + x2 + x3 + x4")
    )
    preds = fit.predict(classification_data, type="class")
    assert isinstance(preds, pd.DataFrame)
    assert ".pred_class" in preds.columns
    assert len(preds) == len(classification_data)


def test_extra_trees_classification_predict_prob(classification_data):
    """type='prob' returns per-class probability columns."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("classification")
        .fit(classification_data, formula="class ~ x1 + x2 + x3 + x4")
    )
    probs = fit.predict(classification_data, type="prob")
    assert isinstance(probs, pd.DataFrame)
    # Binary → two columns
    assert probs.shape[1] == 2
    # Column names start with ".pred_"
    assert all(c.startswith(".pred_") for c in probs.columns)
    # Probabilities sum to 1 per row
    row_sums = probs.sum(axis=1)
    assert (row_sums - 1.0).abs().max() < 1e-6


def test_extra_trees_multiclass_predict_prob(multiclass_data):
    """type='prob' returns one column per class for multiclass."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("classification")
        .fit(multiclass_data, formula="label ~ x1 + x2 + x3 + x4 + x5 + x6")
    )
    probs = fit.predict(multiclass_data, type="prob")
    assert probs.shape[1] == 3  # 3 classes
    row_sums = probs.sum(axis=1)
    assert (row_sums - 1.0).abs().max() < 1e-6


def test_extra_trees_classification_extract_outputs(classification_data):
    """extract_outputs() works for classification mode."""
    from py_parsnip import extra_trees

    fit = (
        extra_trees(trees=50)
        .set_mode("classification")
        .fit(classification_data, formula="class ~ x1 + x2 + x3 + x4")
    )
    outputs, coefs, stats = fit.extract_outputs()
    assert isinstance(outputs, pd.DataFrame)
    assert isinstance(coefs, pd.DataFrame)
    assert isinstance(stats, pd.DataFrame)
    assert "variable" in coefs.columns
    assert "coefficient" in coefs.columns


# ---------------------------------------------------------------------------
# Mode detection
# ---------------------------------------------------------------------------


def test_extra_trees_unknown_mode_raises():
    """set_mode rejects a mode outside regression, classification, and censored."""
    from py_parsnip import extra_trees

    with pytest.raises(ValueError, match="mode"):
        extra_trees().set_mode("invalid_mode")


def test_extra_trees_set_mode_regression():
    """set_mode('regression') changes mode correctly."""
    from py_parsnip import extra_trees

    spec = extra_trees().set_mode("regression")
    assert spec.mode == "regression"


def test_extra_trees_set_mode_classification():
    """set_mode('classification') changes mode correctly."""
    from py_parsnip import extra_trees

    spec = extra_trees().set_mode("classification")
    assert spec.mode == "classification"


# ---------------------------------------------------------------------------
# Overfit-safe defaults (frequency-adaptive resolver) — extra_trees
# ---------------------------------------------------------------------------

import py_parsnip.model_spec as _ms


def _central_resolution_active() -> bool:
    """True when the central frequency-adaptive resolver is wired into ModelSpec.fit()."""
    return hasattr(_ms, "_resolve_spec_for_fit")


def _et_ts_frame(n, freq, n_extra_feats=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n, freq=freq)
    cols = {"date": dates}
    feats = []
    for j in range(n_extra_feats):
        c = f"x{j+1}"
        cols[c] = rng.normal(size=n)
        feats.append(cols[c])
    cols["y"] = 1.0 + 0.5 * feats[0] - 0.3 * feats[1] + rng.normal(scale=0.1, size=n)
    return pd.DataFrame(cols), [f"x{j+1}" for j in range(n_extra_feats)]


class TestExtraTreesOverfitSafeDefaults:
    """extra_trees engine consumes resolved overfit-safe params (trees/mtry/min_n)."""

    def test_engine_consumes_resolved_conservative_args(self):
        from py_parsnip import extra_trees

        df, feats = _et_ts_frame(60, "D", n_extra_feats=6)
        formula = "y ~ " + " + ".join(feats)
        spec = extra_trees().set_mode("regression").set_args(trees=300, min_n=5, mtry=3)
        fit = spec.fit(df, formula)
        model = fit.fit_data["model"]
        assert model.n_estimators == 300
        assert model.n_estimators != 100
        assert model.min_samples_split == 5
        assert model.min_samples_split != 2
        assert model.max_features == 3

    def test_mtry_clamped_to_actual_feature_count(self):
        from py_parsnip import extra_trees

        df, feats = _et_ts_frame(60, "D", n_extra_feats=2)
        formula = "y ~ " + " + ".join(feats)
        spec = extra_trees().set_mode("regression").set_args(mtry=99)
        fit = spec.fit(df, formula)
        model = fit.fit_data["model"]
        assert 1 <= model.max_features <= model.n_features_in_

    def test_explicit_values_override(self):
        from py_parsnip import extra_trees

        df, feats = _et_ts_frame(60, "D", n_extra_feats=6)
        formula = "y ~ " + " + ".join(feats)
        spec = extra_trees(trees=42, min_n=9, mtry=2).set_mode("regression")
        fit = spec.fit(df, formula)
        model = fit.fit_data["model"]
        assert model.n_estimators == 42
        assert model.min_samples_split == 9
        assert model.max_features == 2

    def test_fit_never_crashes_tiny_series(self):
        from py_parsnip import extra_trees

        df, feats = _et_ts_frame(8, "D", n_extra_feats=2)
        formula = "y ~ " + " + ".join(feats)
        fit = extra_trees().set_mode("regression").fit(df, formula)
        preds = fit.predict(df)
        assert ".pred" in preds.columns

    @pytest.mark.skipif(
        not _central_resolution_active(),
        reason="central frequency-adaptive resolver not wired into ModelSpec.fit()",
    )
    def test_end_to_end_defaults_conservative(self):
        from py_parsnip import extra_trees

        df, feats = _et_ts_frame(800, "D", n_extra_feats=6)
        formula = "y ~ " + " + ".join(feats)
        fit = extra_trees().set_mode("regression").fit(df, formula)
        model = fit.fit_data["model"]
        assert model.n_estimators == 300
        assert model.min_samples_split == 5
        assert model.min_samples_split != 2
        assert 1 <= model.max_features <= model.n_features_in_
