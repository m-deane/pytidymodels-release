"""Partial residuals from a fitted workflow, plus the Dash frame contract."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_hardhat import forge
from py_parsnip import decision_tree, linear_reg
from py_recipes import recipe
from py_visualize.partial_residuals import (
    NoAdditiveTermsError,
    partial_residuals,
    partial_residuals_from_frames,
)
from py_workflows import workflow


def _sales_frame(seed=0, n=48):
    rng = np.random.default_rng(seed)
    price = np.linspace(1.0, 10.0, n)
    promo = rng.normal(size=n)
    temp = np.linspace(15.0, 30.0, n)
    sales = 3.0 * price + 0.4 * promo - 0.1 * temp + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"price": price, "promo": promo, "temp": temp, "sales": sales})


def _fit_linear(frame):
    return workflow().add_formula("sales ~ price + promo + temp").add_model(linear_reg()).fit(frame)


def test_partial_residuals_match_residual_plus_component():
    frame = _sales_frame()
    fit = _fit_linear(frame)
    tidy = partial_residuals(fit, frame, term="price", split="train")

    assert list(tidy.columns[:4]) == ["term", "x", "partial_residual", "component"]
    assert set(tidy["term"]) == {"price"}
    assert set(tidy["split"]) == {"train"}
    assert len(tidy) == len(frame)

    molded = forge(frame, fit.fit.blueprint, outcomes=True)
    x = molded.predictors["price"].to_numpy(dtype=float)
    y = molded.outcomes["sales"].to_numpy(dtype=float)
    predictors = molded.predictors.drop(
        columns=[c for c in molded.predictors.columns if c in ("Intercept", "const", "intercept")],
        errors="ignore",
    )
    yhat = np.asarray(fit.fit.fit_data["model"].predict(predictors)).reshape(-1)
    coefs = fit.extract_outputs()[1]
    beta = float(coefs.loc[coefs["variable"] == "price", "coefficient"].iloc[0])
    expected_component = beta * x
    expected_partial = (y - yhat) + expected_component

    np.testing.assert_allclose(tidy["x"].to_numpy(), x)
    np.testing.assert_allclose(tidy["component"].to_numpy(), expected_component)
    np.testing.assert_allclose(tidy["partial_residual"].to_numpy(), expected_partial)


def test_recipe_partial_residuals_use_the_baked_column():
    frame = _sales_frame(seed=1)
    rec = recipe("sales ~ price + promo + temp", frame).step_normalize(["price"])
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(frame)
    tidy = partial_residuals(fit, frame, term="price", split="train")
    baked = fit.pre.bake(frame)

    np.testing.assert_allclose(tidy["x"].to_numpy(), baked["price"].to_numpy(dtype=float))
    assert abs(float(tidy["x"].mean()) - float(frame["price"].mean())) > 1.0


def test_model_without_additive_terms_raises():
    frame = _sales_frame(seed=2, n=40)
    fit = (
        workflow()
        .add_formula("sales ~ price + promo + temp")
        .add_model(decision_tree(tree_depth=3))
        .fit(frame)
    )
    with pytest.raises(NoAdditiveTermsError, match="additive"):
        partial_residuals(fit, frame, term="price", split="train")


def test_unknown_term_names_the_additive_terms():
    frame = _sales_frame(seed=3, n=30)
    fit = _fit_linear(frame)
    with pytest.raises(ValueError, match="price"):
        partial_residuals(fit, frame, term="not_a_column", split="train")


def test_frame_helper_keeps_the_dash_contract():
    """The Dash plot still receives residual + coefficient * x under the old columns."""
    outputs = pd.DataFrame(
        {
            "residuals": [1.0, -1.0, 0.5],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "split": ["train", "train", "test"],
        }
    )
    coefficients = pd.DataFrame({"variable": ["price"], "coefficient": [2.0]})
    processed = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "price": [10.0, 11.0, 12.0],
        }
    )
    result = partial_residuals_from_frames(outputs, coefficients, processed, "price")
    assert "partial_residual" in result.columns
    assert "price" in result.columns
    expected = result["residuals"] + 2.0 * result["price"]
    np.testing.assert_allclose(result["partial_residual"].to_numpy(), expected.to_numpy())

    from py_visualize.dash.utils.data_processing import calculate_partial_residuals

    wrapped = calculate_partial_residuals(outputs, coefficients, processed, "price")
    pd.testing.assert_frame_equal(wrapped.reset_index(drop=True), result.reset_index(drop=True))


def test_dash_callback_calls_the_shared_helper():
    source = Path("py_visualize/dash/callbacks/model_comparison_cb.py").read_text(encoding="utf-8")
    assert "partial_residuals_from_frames" in source
    assert "calculate_partial_residuals(" not in source
