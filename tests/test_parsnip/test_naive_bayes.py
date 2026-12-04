"""
Tests for the naive_bayes model (QW-7).

Covers:
- Import and spec creation
- Fit on binary and multiclass data
- predict(type='class') and predict(type='prob')
- Regression mode raises ValueError
- extract_outputs() three-DataFrame pattern
- Coefficients contain class log-prior probabilities
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def binary_data():
    """Synthetic binary classification dataset."""
    X_arr, y_arr = make_classification(
        n_samples=200,
        n_features=4,
        n_informative=3,
        n_redundant=1,
        random_state=7,
    )
    X = pd.DataFrame(X_arr, columns=[f"x{i+1}" for i in range(X_arr.shape[1])])
    X["class"] = y_arr
    return X


@pytest.fixture
def multiclass_data():
    """Synthetic 3-class dataset."""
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
# Import and spec
# ---------------------------------------------------------------------------


def test_naive_bayes_import():
    """naive_bayes is importable from py_parsnip."""
    from py_parsnip import naive_bayes

    assert callable(naive_bayes)


def test_naive_bayes_default_spec():
    """naive_bayes() returns correct ModelSpec defaults.

    smoothness defaults to None (not a hard 1.0) so that the sklearn engine's
    own var_smoothing default (1e-9) applies unless the user overrides it --
    see test_naive_bayes_default_matches_sklearn_var_smoothing below.
    """
    from py_parsnip import naive_bayes

    spec = naive_bayes()
    assert spec.model_type == "naive_bayes"
    assert spec.engine == "sklearn"
    assert spec.mode == "classification"
    assert "smoothness" not in spec.args


def test_naive_bayes_custom_smoothing():
    """Custom smoothness is stored correctly."""
    from py_parsnip import naive_bayes

    spec = naive_bayes(smoothness=0.5)
    assert spec.args["smoothness"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def test_naive_bayes_fit_binary(binary_data):
    """naive_bayes fits on binary classification data without error."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    assert fit is not None


def test_naive_bayes_fit_multiclass(multiclass_data):
    """naive_bayes fits on 3-class data without error."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(multiclass_data, formula="label ~ x1 + x2 + x3 + x4 + x5 + x6")
    assert fit is not None


def test_naive_bayes_default_matches_sklearn_var_smoothing(binary_data):
    """Regression test: naive_bayes() with no args must match GaussianNB()'s
    own var_smoothing default (1e-9), not an arbitrary hard-coded 1.0.

    Previously smoothness=1.0 was an unconditional non-None default that flowed
    straight into GaussianNB(var_smoothing=1.0) -- 9 orders of magnitude larger
    than sklearn's own default -- silently over-smoothing feature variances and
    degrading accuracy for anyone calling naive_bayes() with no arguments.
    """
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    assert fit.fit_data["model"].var_smoothing == pytest.approx(1e-9)


def test_naive_bayes_explicit_smoothness_still_overrides(binary_data):
    """Passing smoothness= explicitly still routes to var_smoothing verbatim."""
    from py_parsnip import naive_bayes

    fit = naive_bayes(smoothness=0.01).fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    assert fit.fit_data["model"].var_smoothing == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# predict type='class'
# ---------------------------------------------------------------------------


def test_naive_bayes_predict_class_columns(binary_data):
    """type='class' returns a DataFrame with .pred_class column."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    preds = fit.predict(binary_data, type="class")
    assert isinstance(preds, pd.DataFrame)
    assert ".pred_class" in preds.columns
    assert len(preds) == len(binary_data)


def test_naive_bayes_predict_class_values_binary(binary_data):
    """Predicted classes are in the training label set."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    preds = fit.predict(binary_data, type="class")
    unique_preds = set(preds[".pred_class"].unique())
    assert unique_preds.issubset({0, 1})


def test_naive_bayes_predict_class_multiclass(multiclass_data):
    """type='class' works for 3-class problem."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(multiclass_data, formula="label ~ x1 + x2 + x3 + x4 + x5 + x6")
    preds = fit.predict(multiclass_data, type="class")
    assert ".pred_class" in preds.columns
    assert set(preds[".pred_class"].unique()).issubset({0, 1, 2})


# ---------------------------------------------------------------------------
# predict type='prob'
# ---------------------------------------------------------------------------


def test_naive_bayes_predict_prob_binary(binary_data):
    """type='prob' returns two columns for binary classification."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    probs = fit.predict(binary_data, type="prob")
    assert isinstance(probs, pd.DataFrame)
    assert probs.shape[1] == 2
    assert all(c.startswith(".pred_") for c in probs.columns)


def test_naive_bayes_predict_prob_sum_to_one(binary_data):
    """Probabilities sum to 1 for each row."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    probs = fit.predict(binary_data, type="prob")
    row_sums = probs.sum(axis=1)
    assert (row_sums - 1.0).abs().max() < 1e-6


def test_naive_bayes_predict_prob_multiclass(multiclass_data):
    """type='prob' returns one column per class for multiclass."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(multiclass_data, formula="label ~ x1 + x2 + x3 + x4 + x5 + x6")
    probs = fit.predict(multiclass_data, type="prob")
    assert probs.shape[1] == 3
    row_sums = probs.sum(axis=1)
    assert (row_sums - 1.0).abs().max() < 1e-6


def test_naive_bayes_predict_prob_non_negative(binary_data):
    """All probability values are in [0, 1]."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    probs = fit.predict(binary_data, type="prob")
    assert (probs.values >= 0).all()
    assert (probs.values <= 1).all()


# ---------------------------------------------------------------------------
# Unsupported predict types
# ---------------------------------------------------------------------------


def test_naive_bayes_predict_numeric_raises(binary_data):
    """type='numeric' is not supported for naive_bayes."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    with pytest.raises(ValueError):
        fit.predict(binary_data, type="numeric")


def test_naive_bayes_predict_conf_int_raises(binary_data):
    """type='conf_int' is not supported for naive_bayes."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    with pytest.raises(ValueError):
        fit.predict(binary_data, type="conf_int")


# ---------------------------------------------------------------------------
# Regression mode raises
# ---------------------------------------------------------------------------


def test_naive_bayes_regression_mode_raises():
    """Fitting with mode='regression' raises ValueError."""
    from py_parsnip import naive_bayes

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": rng.normal(size=50), "x": rng.normal(size=50)})
    spec = naive_bayes()
    # Force regression mode directly on the spec
    spec_reg = spec.set_mode("regression")
    with pytest.raises(ValueError, match="classification"):
        spec_reg.fit(df, formula="y ~ x")


# ---------------------------------------------------------------------------
# extract_outputs three-DataFrame pattern
# ---------------------------------------------------------------------------


def test_naive_bayes_extract_outputs_returns_three_dfs(binary_data):
    """extract_outputs() returns a tuple of three DataFrames."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    result = fit.extract_outputs()
    assert isinstance(result, tuple)
    assert len(result) == 3
    outputs, coefs, stats = result
    assert isinstance(outputs, pd.DataFrame)
    assert isinstance(coefs, pd.DataFrame)
    assert isinstance(stats, pd.DataFrame)


def test_naive_bayes_extract_outputs_not_empty(binary_data):
    """All three DataFrames are non-empty after fitting."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    outputs, coefs, stats = fit.extract_outputs()
    assert not outputs.empty
    assert not coefs.empty
    assert not stats.empty


def test_naive_bayes_outputs_columns(binary_data):
    """outputs DataFrame has standard observation-level columns."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    outputs, _, _ = fit.extract_outputs()
    for col in ("actuals", "fitted", "split"):
        assert col in outputs.columns, f"Missing column: {col}"


def test_naive_bayes_outputs_train_split(binary_data):
    """outputs split column contains 'train' rows after in-sample fit."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    outputs, _, _ = fit.extract_outputs()
    assert "train" in outputs["split"].values


# ---------------------------------------------------------------------------
# Coefficients — class log-prior probabilities
# ---------------------------------------------------------------------------


def test_naive_bayes_coefs_variable_column(binary_data):
    """coefficients DataFrame has 'variable' column with class names."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    _, coefs, _ = fit.extract_outputs()
    assert "variable" in coefs.columns
    assert "coefficient" in coefs.columns
    # Binary: two classes
    assert len(coefs) == 2


def test_naive_bayes_coefs_log_priors_negative(binary_data):
    """Log-prior probabilities are <= 0 (since log(p) <= 0 for p in (0,1])."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(binary_data, formula="class ~ x1 + x2 + x3 + x4")
    _, coefs, _ = fit.extract_outputs()
    assert (coefs["coefficient"].values <= 0).all(), "Log-prior probabilities should be <= 0"


def test_naive_bayes_coefs_multiclass_rows(multiclass_data):
    """coefficients DataFrame has one row per class for multiclass."""
    from py_parsnip import naive_bayes

    fit = naive_bayes().fit(multiclass_data, formula="label ~ x1 + x2 + x3 + x4 + x5 + x6")
    _, coefs, _ = fit.extract_outputs()
    assert len(coefs) == 3
