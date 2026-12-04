"""
Tests for the discrim_quad model (Quadratic Discriminant Analysis).

Covers:
- Import and spec creation
- Engine registration
- Fit via formula on real data (iris, wine)
- predict(type='class') and predict(type='prob')
- extract_outputs() three-DataFrame pattern with classification stats
- Parameter mapping to sklearn's QuadraticDiscriminantAnalysis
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


def test_discrim_quad_import():
    """discrim_quad is importable from py_parsnip."""
    from py_parsnip import discrim_quad

    assert callable(discrim_quad)


def test_discrim_quad_in_all():
    """discrim_quad is exported in py_parsnip.__all__."""
    import py_parsnip

    assert "discrim_quad" in py_parsnip.__all__


def test_discrim_quad_default_spec():
    """discrim_quad() returns a classification ModelSpec with empty args."""
    from py_parsnip import discrim_quad

    spec = discrim_quad()
    assert spec.model_type == "discrim_quad"
    assert spec.engine == "sklearn"
    assert spec.mode == "classification"
    assert spec.args == {}


def test_discrim_quad_stores_regularization():
    """regularization is stored on the spec only when supplied."""
    from py_parsnip import discrim_quad

    assert discrim_quad(regularization=0.2).args["regularization"] == pytest.approx(0.2)
    assert "regularization" not in discrim_quad().args


def test_discrim_quad_spec_is_immutable():
    """ModelSpec is a frozen dataclass and cannot be mutated."""
    from py_parsnip import discrim_quad

    spec = discrim_quad()
    with pytest.raises(Exception):
        spec.mode = "regression"


# ---------------------------------------------------------------------------
# Engine registration
# ---------------------------------------------------------------------------


def test_discrim_quad_engine_registered():
    """('discrim_quad', 'sklearn') is present in the engine registry."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY
    import py_parsnip.engines  # noqa: F401

    assert ("discrim_quad", "sklearn") in ENGINE_REGISTRY


def test_discrim_quad_engine_class_name():
    """The registered engine is the QDA engine class."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY
    import py_parsnip.engines  # noqa: F401

    engine_cls = ENGINE_REGISTRY[("discrim_quad", "sklearn")]
    assert engine_cls.__name__ == "SklearnDiscrimQuadEngine"


def test_discrim_engines_share_one_module():
    """Both discriminant engines live in py_parsnip.engines.sklearn_discrim."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY
    import py_parsnip.engines  # noqa: F401

    linear = ENGINE_REGISTRY[("discrim_linear", "sklearn")]
    quad = ENGINE_REGISTRY[("discrim_quad", "sklearn")]
    assert linear.__module__ == quad.__module__
    assert linear.__module__.endswith("sklearn_discrim")


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def test_discrim_quad_fit_iris(iris_data, iris_formula):
    """discrim_quad fits on iris via a formula."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    assert fit is not None
    assert fit.fit_data["model_class"] == "QuadraticDiscriminantAnalysis"
    assert fit.fit_data["n_features"] == 4
    assert fit.fit_data["n_obs"] == len(iris_data)


def test_discrim_quad_fit_uses_sklearn_qda(iris_data, iris_formula):
    """The fitted object is a real sklearn QuadraticDiscriminantAnalysis."""
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    assert isinstance(fit.fit_data["model"], QuadraticDiscriminantAnalysis)


def test_discrim_quad_fit_wine(wine_data):
    """discrim_quad fits the 13-predictor wine dataset."""
    from py_parsnip import discrim_quad

    predictors = [c for c in wine_data.columns if c != "target"]
    formula = "target ~ " + " + ".join(predictors)
    fit = discrim_quad().fit(wine_data, formula=formula)
    assert fit.fit_data["n_features"] == len(predictors)


def test_discrim_quad_no_intercept_column(iris_data, iris_formula):
    """The formula Intercept column is dropped before fitting."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    assert "Intercept" not in fit.fit_data["feature_names"]


def test_discrim_quad_regression_mode_raises(iris_data, iris_formula):
    """Setting mode='regression' is rejected at fit time."""
    from py_parsnip import discrim_quad

    spec = discrim_quad().set_mode("regression")
    with pytest.raises(ValueError, match="classification"):
        spec.fit(iris_data, formula=iris_formula)


# ---------------------------------------------------------------------------
# Parameter mapping to sklearn
# ---------------------------------------------------------------------------


def test_discrim_quad_default_reg_param(iris_data, iris_formula):
    """No args -> sklearn's own reg_param default of 0.0."""
    from py_parsnip import discrim_quad

    model = discrim_quad().fit(iris_data, formula=iris_formula).fit_data["model"]
    assert model.reg_param == pytest.approx(0.0)


def test_discrim_quad_regularization_maps_to_reg_param(iris_data, iris_formula):
    """regularization= routes verbatim to sklearn's reg_param."""
    from py_parsnip import discrim_quad

    model = discrim_quad(regularization=0.25).fit(iris_data, formula=iris_formula).fit_data["model"]
    assert model.reg_param == pytest.approx(0.25)


def test_discrim_quad_regularization_changes_predictions(wine_data):
    """Heavy regularization shrinks covariances and alters the fit."""
    from py_parsnip import discrim_quad

    predictors = [c for c in wine_data.columns if c != "target"]
    formula = "target ~ " + " + ".join(predictors)

    plain = discrim_quad().fit(wine_data, formula=formula)
    regularized = discrim_quad(regularization=0.9).fit(wine_data, formula=formula)

    p_plain = plain.predict(wine_data, type="prob").values
    p_reg = regularized.predict(wine_data, type="prob").values
    assert not np.allclose(p_plain, p_reg)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------


def test_discrim_quad_predict_class(iris_data, iris_formula):
    """type='class' returns a .pred_class column of training labels."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    preds = fit.predict(iris_data, type="class")
    assert isinstance(preds, pd.DataFrame)
    assert ".pred_class" in preds.columns
    assert len(preds) == len(iris_data)
    assert set(preds[".pred_class"]).issubset({"setosa", "versicolor", "virginica"})


def test_discrim_quad_predict_is_accurate(iris_data, iris_formula):
    """QDA separates iris well; in-sample accuracy should exceed 0.9."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    preds = fit.predict(iris_data, type="class")
    accuracy = (preds[".pred_class"].values == iris_data["species"].values).mean()
    assert accuracy > 0.9


def test_discrim_quad_predict_prob(iris_data, iris_formula):
    """type='prob' returns one .pred_<class> column per class, summing to 1."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    probs = fit.predict(iris_data, type="prob")
    assert probs.shape == (len(iris_data), 3)
    assert set(probs.columns) == {
        ".pred_setosa",
        ".pred_versicolor",
        ".pred_virginica",
    }
    assert (probs.sum(axis=1) - 1.0).abs().max() < 1e-6
    assert (probs.values >= 0).all() and (probs.values <= 1).all()


def test_discrim_quad_predict_conf_int_raises(iris_data, iris_formula):
    """type='conf_int' is not supported for a classifier."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    with pytest.raises(ValueError, match="conf_int"):
        fit.predict(iris_data, type="conf_int")


# ---------------------------------------------------------------------------
# extract_outputs
# ---------------------------------------------------------------------------


def test_discrim_quad_extract_outputs_returns_three_frames(iris_data, iris_formula):
    """extract_outputs() returns a 3-tuple of DataFrames."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    result = fit.extract_outputs()
    assert isinstance(result, tuple) and len(result) == 3
    assert all(isinstance(df, pd.DataFrame) for df in result)


def test_discrim_quad_outputs_frame(iris_data, iris_formula):
    """The outputs frame is observation-level with the canonical columns."""
    from py_parsnip import discrim_quad

    outputs, _, _ = discrim_quad().fit(iris_data, formula=iris_formula).extract_outputs()
    for col in ["actuals", "fitted", "forecast", "split", "model", "group"]:
        assert col in outputs.columns
    assert len(outputs) == len(iris_data)


def test_discrim_quad_coefficients_are_log_priors(iris_data, iris_formula):
    """Coefficients carry one log-prior row per class."""
    from py_parsnip import discrim_quad

    fit = discrim_quad().fit(iris_data, formula=iris_formula)
    _, coefficients, _ = fit.extract_outputs()
    assert len(coefficients) == 3
    priors = np.exp(coefficients["coefficient"].values)
    assert priors.sum() == pytest.approx(1.0)
    for col in ["variable", "coefficient", "std_error", "p_value", "model", "group"]:
        assert col in coefficients.columns


def test_discrim_quad_stats_have_classification_metrics(iris_data, iris_formula):
    """Stats carry accuracy/precision/recall/f1 on the train split."""
    from py_parsnip import discrim_quad

    _, _, stats = discrim_quad().fit(iris_data, formula=iris_formula).extract_outputs()
    metrics = set(stats["metric"])
    for name in [
        "accuracy_train",
        "precision_train",
        "recall_train",
        "f1_score_train",
    ]:
        assert name in metrics


def test_discrim_quad_stats_descriptive_rows(iris_data, iris_formula):
    """Stats carry mode / n_classes / n_features / reg_param rows."""
    from py_parsnip import discrim_quad

    _, _, stats = (
        discrim_quad(regularization=0.1).fit(iris_data, formula=iris_formula).extract_outputs()
    )
    lookup = dict(zip(stats["metric"], stats["value"]))
    assert lookup["mode"] == "classification"
    assert lookup["model_type"] == "discrim_quad"
    assert lookup["n_classes"] == 3
    assert lookup["n_features"] == 4
    assert lookup["reg_param"] == pytest.approx(0.1)


def test_discrim_quad_stats_include_test_split(iris_data, iris_formula):
    """After evaluate(), test-split classification metrics appear in stats."""
    from py_parsnip import discrim_quad

    train = iris_data.sample(frac=0.7, random_state=11)
    test = iris_data.drop(index=train.index)

    fit = discrim_quad().fit(train, formula=iris_formula)
    fit = fit.evaluate(test, outcome_col="species")
    outputs, _, stats = fit.extract_outputs()

    assert set(outputs["split"]) == {"train", "test"}
    assert "accuracy_test" in set(stats["metric"])


# ---------------------------------------------------------------------------
# MCP metadata registration
# ---------------------------------------------------------------------------


def test_discrim_models_in_mcp_constants():
    """Both models are registered in the MCP model catalog."""
    from py_mcp.tools._model_constants import MODEL_CATEGORIES, MODEL_DESCRIPTIONS

    assert MODEL_CATEGORIES["discriminant"] == ["discrim_linear", "discrim_quad"]
    assert "discrim_linear" in MODEL_DESCRIPTIONS
    assert "discrim_quad" in MODEL_DESCRIPTIONS
