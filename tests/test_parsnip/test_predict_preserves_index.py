"""predict() keeps the ORIGINAL index labels of the rows it returns.

forge() drops rows with NaN predictors (and warns). The surviving predictions
must carry those rows' original labels (not 0..n-1) so that
``df["p"] = fit.predict(df)[".pred"]`` aligns by label. The same holds for a
non-RangeIndex input with no NaN, and for recipe workflows whose bake drops
rows (step_naomit).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, logistic_reg, rand_forest
from py_recipes import recipe
from py_workflows import workflow

LABELS = [10, 11, 12, 13]
SURVIVORS = [10, 12, 13]


@pytest.fixture
def train():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=60), "x2": rng.normal(size=60)})
    df["y"] = 2.0 * df["x1"] - df["x2"] + rng.normal(scale=0.1, size=60)
    return df


@pytest.fixture
def test_nan():
    return pd.DataFrame(
        {"x1": [1.0, np.nan, 3.0, 4.0], "x2": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0]},
        index=LABELS,
    )


@pytest.fixture
def test_clean(test_nan):
    out = test_nan.copy()
    out.loc[11, "x1"] = 2.0
    return out


def _predict_quiet(obj, data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return obj.predict(data, **kw)


def test_nan_row_dropped_keeps_surviving_labels(train, test_nan):
    fit = linear_reg().fit(train, "y ~ x1 + x2")
    with pytest.warns(UserWarning, match="forge\\(\\) dropped 1 row"):
        preds = fit.predict(test_nan)
    assert preds.index.tolist() == SURVIVORS


def test_assignment_back_to_frame_aligns(train, test_nan):
    fit = linear_reg().fit(train, "y ~ x1 + x2")
    preds = _predict_quiet(fit, test_nan)
    df = test_nan.copy()
    df["p"] = preds[".pred"]
    assert np.isnan(df.loc[11, "p"])
    expected = _predict_quiet(fit, test_nan.loc[[12]])[".pred"].iloc[0]
    assert df.loc[12, "p"] == pytest.approx(expected)


def test_non_range_index_without_nan_keeps_labels(train, test_clean):
    fit = linear_reg().fit(train, "y ~ x1 + x2")
    preds = fit.predict(test_clean)
    assert preds.index.tolist() == LABELS


def test_range_index_input_unchanged(train, test_clean):
    fit = linear_reg().fit(train, "y ~ x1 + x2")
    preds = fit.predict(test_clean.reset_index(drop=True))
    assert isinstance(preds.index, pd.RangeIndex)
    assert preds.index.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "spec, ptype, cols",
    [
        (linear_reg().set_engine("statsmodels"), "conf_int", [".pred_lower", ".pred_upper"]),
        (rand_forest(trees=20).set_mode("regression"), "pred_int", [".pred_lower"]),
    ],
)
def test_interval_types_keep_labels(train, test_nan, spec, ptype, cols):
    fit = spec.fit(train, "y ~ x1 + x2")
    preds = _predict_quiet(fit, test_nan, type=ptype)
    assert preds.index.tolist() == SURVIVORS
    for c in cols:
        assert c in preds.columns


@pytest.mark.parametrize("ptype", ["class", "prob"])
@pytest.mark.parametrize(
    "make_spec",
    [logistic_reg, lambda: rand_forest(trees=20).set_mode("classification")],
    ids=["logistic_reg", "rand_forest"],
)
def test_classification_types_keep_labels(train, test_nan, ptype, make_spec):
    tr = train.copy()
    tr["y"] = pd.Categorical(np.where(tr["x1"] > 0, "hi", "lo"))
    te = test_nan.copy()
    te["y"] = pd.Categorical(["hi", "lo", "hi", "hi"], categories=["hi", "lo"])
    fit = make_spec().fit(tr, "y ~ x1 + x2")
    preds = _predict_quiet(fit, te, type=ptype)
    assert preds.index.tolist() == SURVIVORS


def test_formula_workflow_keeps_labels(train, test_nan):
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    preds = _predict_quiet(wf, test_nan)
    assert preds.index.tolist() == SURVIVORS


def test_recipe_step_naomit_keeps_labels(train, test_nan):
    rec = recipe(train, "y ~ .").step_naomit()
    wf = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    preds = _predict_quiet(wf, test_nan)
    assert preds.index.tolist() == SURVIVORS
    df = test_nan.copy()
    df["p"] = preds[".pred"]
    assert np.isnan(df.loc[11, "p"]) and df["p"].notna().sum() == 3


def test_recipe_workflow_non_range_index_keeps_labels(train, test_clean):
    rec = recipe(train, "y ~ .").step_normalize()
    wf = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    preds = wf.predict(test_clean)
    assert preds.index.tolist() == LABELS


def test_evaluate_still_aligns_after_nan_drop(train, test_nan):
    fit = linear_reg().fit(train, "y ~ x1 + x2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit.evaluate(test_nan)
        outputs, _, _ = fit.extract_outputs()
    test_out = outputs[outputs["split"] == "test"]
    assert len(test_out) == 3
    np.testing.assert_allclose(test_out["actuals"].to_numpy(), [1.0, 3.0, 4.0])
    np.testing.assert_allclose(
        (test_out["actuals"] - test_out["fitted"]).to_numpy(), test_out["residuals"].to_numpy()
    )
    assert test_out["fitted"].notna().all()
