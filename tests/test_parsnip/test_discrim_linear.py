"""
Tests for the discrim_linear model (Linear Discriminant Analysis).

Covers:
- Import and spec creation
- Engine registration
- Fit via formula on real data (iris, wine)
- predict(type='class') and predict(type='prob')
- extract_outputs() three-DataFrame pattern with classification stats
- Parameter mapping to sklearn's LinearDiscriminantAnalysis
"""

import pytest
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Fixtures (real data, not synthetic)
# ---------------------------------------------------------------------------


@pytest.fixture
def iris_data():
    """Fisher's iris dataset with python-safe column names."""
    from sklearn.datasets import load_iris

    df = load_iris(as_frame=True).frame
    df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in df.columns]
    df["species"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df.drop(columns=["target"])


@pytest.fixture
def iris_formula():
    return "species ~ sepal_length + sepal_width + petal_length + petal_width"


@pytest.fixture
def wine_data():
    """UCI wine dataset (13 predictors, 3 cultivars)."""
    from sklearn.datasets import load_wine

    df = load_wine(as_frame=True).frame
    df.columns = [c.replace("/", "_").replace(" ", "_") for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Import and spec
# ---------------------------------------------------------------------------


def test_discrim_linear_import():
    """discrim_linear is importable from py_parsnip."""
    from py_parsnip import discrim_linear

    assert callable(discrim_linear)


def test_discrim_linear_in_all():
    """discrim_linear is exported in py_parsnip.__all__."""
    import py_parsnip

    assert "discrim_linear" in py_parsnip.__all__


def test_discrim_linear_default_spec():
    """discrim_linear() returns a classification ModelSpec with empty args."""
    from py_parsnip import discrim_linear

    spec = discrim_linear()
    assert spec.model_type == "discrim_linear"
    assert spec.engine == "sklearn"
    assert spec.mode == "classification"
    assert spec.args == {}


def test_discrim_linear_stores_penalty():
    """penalty is stored on the spec only when supplied."""
    from py_parsnip import discrim_linear

    assert discrim_linear(penalty=0.4).args["penalty"] == pytest.approx(0.4)
    assert "penalty" not in discrim_linear().args


def test_discrim_linear_stores_regularization_method():
    """regularization_method is stored on the spec only when supplied."""
    from py_parsnip import discrim_linear

    spec = discrim_linear(regularization_method="shrink_cov")
    assert spec.args["regularization_method"] == "shrink_cov"


def test_discrim_linear_spec_is_immutable():
    """ModelSpec is a frozen dataclass and cannot be mutated."""
    from py_parsnip import discrim_linear

    spec = discrim_linear()
    with pytest.raises(Exception):
        spec.mode = "regression"


# ---------------------------------------------------------------------------
# Engine registration
# ---------------------------------------------------------------------------


def test_discrim_linear_engine_registered():
    """('discrim_linear', 'sklearn') is present in the engine registry."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY
    import py_parsnip.engines  # noqa: F401  (populates the registry)

    assert ("discrim_linear", "sklearn") in ENGINE_REGISTRY


def test_discrim_linear_engine_class_name():
    """The registered engine is the LDA engine class."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY
    import py_parsnip.engines  # noqa: F401

    engine_cls = ENGINE_REGISTRY[("discrim_linear", "sklearn")]
    assert engine_cls.__name__ == "SklearnDiscrimLinearEngine"


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def test_discrim_linear_fit_iris(iris_data, iris_formula):
    """discrim_linear fits on iris via a formula."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    assert fit is not None
    assert fit.fit_data["model_class"] == "LinearDiscriminantAnalysis"
    assert fit.fit_data["n_features"] == 4
    assert fit.fit_data["n_obs"] == len(iris_data)


def test_discrim_linear_fit_uses_sklearn_lda(iris_data, iris_formula):
    """The fitted object is a real sklearn LinearDiscriminantAnalysis."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    assert isinstance(fit.fit_data["model"], LinearDiscriminantAnalysis)


def test_discrim_linear_class_names(iris_data, iris_formula):
    """Class names round-trip from the training outcome."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    assert set(fit.fit_data["class_names"]) == {
        "setosa",
        "versicolor",
        "virginica",
    }


def test_discrim_linear_fit_wine(wine_data):
    """discrim_linear fits the 13-predictor wine dataset."""
    from py_parsnip import discrim_linear

    predictors = [c for c in wine_data.columns if c != "target"]
    formula = "target ~ " + " + ".join(predictors)
    fit = discrim_linear().fit(wine_data, formula=formula)
    assert fit.fit_data["n_features"] == len(predictors)


def test_discrim_linear_no_intercept_column(iris_data, iris_formula):
    """The formula Intercept column is dropped before fitting."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    assert "Intercept" not in fit.fit_data["feature_names"]


def test_discrim_linear_regression_mode_raises(iris_data, iris_formula):
    """Setting mode='regression' is rejected at fit time."""
    from py_parsnip import discrim_linear

    spec = discrim_linear().set_mode("regression")
    with pytest.raises(ValueError, match="classification"):
        spec.fit(iris_data, formula=iris_formula)


# ---------------------------------------------------------------------------
# Parameter mapping to sklearn
# ---------------------------------------------------------------------------


def test_discrim_linear_default_is_svd_no_shrinkage(iris_data, iris_formula):
    """No args -> sklearn's own defaults (svd solver, no shrinkage)."""
    from py_parsnip import discrim_linear

    model = discrim_linear().fit(iris_data, formula=iris_formula).fit_data["model"]
    assert model.solver == "svd"
    assert model.shrinkage is None


def test_discrim_linear_penalty_maps_to_shrinkage(iris_data, iris_formula):
    """penalty= routes verbatim to sklearn's shrinkage."""
    from py_parsnip import discrim_linear

    model = discrim_linear(penalty=0.35).fit(iris_data, formula=iris_formula).fit_data["model"]
    assert model.shrinkage == pytest.approx(0.35)


def test_discrim_linear_penalty_switches_solver(iris_data, iris_formula):
    """svd cannot apply shrinkage, so penalty= forces the lsqr solver."""
    from py_parsnip import discrim_linear

    model = discrim_linear(penalty=0.35).fit(iris_data, formula=iris_formula).fit_data["model"]
    assert model.solver == "lsqr"


def test_discrim_linear_explicit_solver_respected(iris_data, iris_formula):
    """An explicit solver passed via set_args wins over the lsqr fallback."""
    from py_parsnip import discrim_linear

    spec = discrim_linear(penalty=0.2).set_args(solver="eigen")
    model = spec.fit(iris_data, formula=iris_formula).fit_data["model"]
    assert model.solver == "eigen"
    assert model.shrinkage == pytest.approx(0.2)


def test_discrim_linear_shrink_cov_maps_to_auto(iris_data, iris_formula):
    """regularization_method='shrink_cov' -> Ledoit-Wolf shrinkage='auto'."""
    from py_parsnip import discrim_linear

    model = (
        discrim_linear(regularization_method="shrink_cov")
        .fit(iris_data, formula=iris_formula)
        .fit_data["model"]
    )
    assert model.shrinkage == "auto"
    assert model.solver == "lsqr"


def test_discrim_linear_shrink_cov_with_penalty(iris_data, iris_formula):
    """An explicit penalty wins over shrink_cov's 'auto' default."""
    from py_parsnip import discrim_linear

    model = (
        discrim_linear(penalty=0.5, regularization_method="shrink_cov")
        .fit(iris_data, formula=iris_formula)
        .fit_data["model"]
    )
    assert model.shrinkage == pytest.approx(0.5)


def test_discrim_linear_unsupported_regularization_method(iris_data, iris_formula):
    """R-only regularization methods raise a clear ValueError."""
    from py_parsnip import discrim_linear

    spec = discrim_linear(regularization_method="min_distance")
    with pytest.raises(ValueError, match="regularization_method"):
        spec.fit(iris_data, formula=iris_formula)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------


def test_discrim_linear_predict_class(iris_data, iris_formula):
    """type='class' returns a .pred_class column of training labels."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    preds = fit.predict(iris_data, type="class")
    assert isinstance(preds, pd.DataFrame)
    assert ".pred_class" in preds.columns
    assert len(preds) == len(iris_data)
    assert set(preds[".pred_class"]).issubset({"setosa", "versicolor", "virginica"})


def test_discrim_linear_predict_is_accurate(iris_data, iris_formula):
    """LDA separates iris well; in-sample accuracy should exceed 0.9."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    preds = fit.predict(iris_data, type="class")
    accuracy = (preds[".pred_class"].values == iris_data["species"].values).mean()
    assert accuracy > 0.9


def test_discrim_linear_predict_prob(iris_data, iris_formula):
    """type='prob' returns one .pred_<class> column per class, summing to 1."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    probs = fit.predict(iris_data, type="prob")
    assert probs.shape == (len(iris_data), 3)
    assert set(probs.columns) == {
        ".pred_setosa",
        ".pred_versicolor",
        ".pred_virginica",
    }
    assert (probs.sum(axis=1) - 1.0).abs().max() < 1e-6
    assert (probs.values >= 0).all() and (probs.values <= 1).all()


def test_discrim_linear_predict_numeric_raises(iris_data, iris_formula):
    """type='numeric' is not meaningful for a classifier."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    with pytest.raises(ValueError, match="numeric"):
        fit.predict(iris_data, type="numeric")


# ---------------------------------------------------------------------------
# extract_outputs
# ---------------------------------------------------------------------------


def test_discrim_linear_extract_outputs_returns_three_frames(iris_data, iris_formula):
    """extract_outputs() returns a 3-tuple of DataFrames."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    result = fit.extract_outputs()
    assert isinstance(result, tuple) and len(result) == 3
    assert all(isinstance(df, pd.DataFrame) for df in result)


def test_discrim_linear_outputs_frame(iris_data, iris_formula):
    """The outputs frame is observation-level with the canonical columns."""
    from py_parsnip import discrim_linear

    outputs, _, _ = discrim_linear().fit(iris_data, formula=iris_formula).extract_outputs()
    for col in ["actuals", "fitted", "forecast", "split", "model", "group"]:
        assert col in outputs.columns
    assert len(outputs) == len(iris_data)
    assert set(outputs["split"]) == {"train"}


def test_discrim_linear_coefficients_are_log_priors(iris_data, iris_formula):
    """Coefficients carry one log-prior row per class."""
    from py_parsnip import discrim_linear

    fit = discrim_linear().fit(iris_data, formula=iris_formula)
    _, coefficients, _ = fit.extract_outputs()
    assert len(coefficients) == 3
    assert set(coefficients["variable"]) == {
        "setosa",
        "versicolor",
        "virginica",
    }
    priors = np.exp(coefficients["coefficient"].values)
    assert priors.sum() == pytest.approx(1.0)


def test_discrim_linear_stats_have_classification_metrics(iris_data, iris_formula):
    """Stats carry accuracy/precision/recall/f1 on the train split."""
    from py_parsnip import discrim_linear

    _, _, stats = discrim_linear().fit(iris_data, formula=iris_formula).extract_outputs()
    metrics = set(stats["metric"])
    for name in [
        "accuracy_train",
        "precision_train",
        "recall_train",
        "f1_score_train",
    ]:
        assert name in metrics
    accuracy = stats.loc[stats["metric"] == "accuracy_train", "value"].iloc[0]
    assert 0.9 < float(accuracy) <= 1.0


def test_discrim_linear_stats_descriptive_rows(iris_data, iris_formula):
    """Stats carry mode / n_classes / n_features descriptive rows."""
    from py_parsnip import discrim_linear

    _, _, stats = discrim_linear().fit(iris_data, formula=iris_formula).extract_outputs()
    lookup = dict(zip(stats["metric"], stats["value"]))
    assert lookup["mode"] == "classification"
    assert lookup["model_type"] == "discrim_linear"
    assert lookup["n_classes"] == 3
    assert lookup["n_features"] == 4
    assert lookup["solver"] == "svd"


def test_discrim_linear_stats_include_test_split(iris_data, iris_formula):
    """After evaluate(), test-split classification metrics appear in stats."""
    from py_parsnip import discrim_linear

    train = iris_data.sample(frac=0.7, random_state=3)
    test = iris_data.drop(index=train.index)

    fit = discrim_linear().fit(train, formula=iris_formula)
    fit = fit.evaluate(test, outcome_col="species")
    outputs, _, stats = fit.extract_outputs()

    assert set(outputs["split"]) == {"train", "test"}
    assert "accuracy_test" in set(stats["metric"])
    accuracy = stats.loc[stats["metric"] == "accuracy_test", "value"].iloc[0]
    assert 0.0 <= float(accuracy) <= 1.0
