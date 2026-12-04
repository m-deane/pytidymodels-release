"""A relationship curve says what is predicted, where the data is and when
the feature moves with another input.

The PDP route returned only the curve: nothing named the outcome for the
y-axis, nothing showed which feature values the rows hold, and a PDP of a
feature that moves with another input carried no warning. These tests fit a
real workflow and read the route's response.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import api.routes.results as results_mod
from api.routes.results import get_pdp_data
from py_parsnip import linear_reg
from py_workflows import workflow
from services.relationship_context import (
    MAX_OBSERVED_VALUES,
    curve_caveats,
    observed_values,
    outcome_name,
)


def _rows(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    price = rng.uniform(10, 50, size=n)
    return pd.DataFrame(
        {
            "price": price,
            # Moves with price: the pair a PDP of either one must warn about.
            "cost": price * 0.8 + rng.normal(0, 0.5, size=n),
            "promo": rng.uniform(0, 1, size=n),
            "sales": 100 - 1.5 * price + 20 * rng.uniform(0, 1, size=n),
        }
    )


@pytest.fixture(scope="module")
def fitted():
    data = _rows()
    train, test = data.iloc[:160], data.iloc[160:].reset_index(drop=True)
    wf_fit = (
        workflow().add_formula("sales ~ price + cost + promo").add_model(linear_reg()).fit(train)
    )
    return wf_fit, test


def _curve(monkeypatch, fitted, variable, plot_type="PDP"):
    wf_fit, test = fitted
    monkeypatch.setattr(results_mod, "_load_results", lambda job_id: {"outputs": []})
    monkeypatch.setattr(results_mod, "_load_fitted_workflows", lambda job_id: {"wf1": wf_fit})
    monkeypatch.setattr(results_mod, "_load_test_data", lambda job_id: test)
    return get_pdp_data(job_id="j", model_id="wf1", variable=variable, plot_type=plot_type)


def test_curve_names_the_outcome_and_carries_the_observed_values(monkeypatch, fitted):
    resp = _curve(monkeypatch, fitted, "promo")
    _, test = fitted
    assert resp.method == "model_pdp"
    assert resp.outcome == "sales"
    assert resp.observed_values == sorted(float(v) for v in test["promo"])


def test_pdp_of_a_correlated_feature_carries_the_library_caveat(monkeypatch, fitted):
    resp = _curve(monkeypatch, fitted, "price")
    caveat = next(c for c in resp.caveats if c["code"] == "correlated_features")
    assert [r["feature"] for r in caveat["related"]] == ["cost"]
    assert caveat["related"][0]["correlation"] >= 0.8
    assert "price moves closely with cost" in caveat["message"]
    assert "ALE" in caveat["message"]


def test_ice_carries_the_same_caveat(monkeypatch, fitted):
    resp = _curve(monkeypatch, fitted, "cost", plot_type="ICE")
    assert resp.ice_lines
    assert any(c["code"] == "correlated_features" for c in resp.caveats)


def test_no_correlation_caveat_for_an_independent_feature_or_for_ale(monkeypatch, fitted):
    independent = _curve(monkeypatch, fitted, "promo")
    assert not any(c["code"] == "correlated_features" for c in independent.caveats)
    ale = _curve(monkeypatch, fitted, "price", plot_type="ALE")
    assert ale.method == "model_ale"
    assert not any(c["code"] == "correlated_features" for c in ale.caveats)
    assert ale.observed_values and ale.outcome == "sales"


def test_small_sample_caveat_comes_from_the_library(fitted):
    wf_fit, test = fitted
    codes = [c["code"] for c in curve_caveats(wf_fit, test, "promo", "PDP")]
    assert codes == ["small_sample"]  # 80 test rows, below the library's 100


def test_rug_is_bounded_and_skips_missing_values():
    rows = pd.DataFrame({"x": [1.0, np.nan, np.inf, 3.0, 2.0], "label": list("abcde")})
    assert observed_values(rows, "x", sample_size=200) == [1.0, 2.0, 3.0]
    assert observed_values(rows, "label", sample_size=200) == []
    big = pd.DataFrame({"x": np.arange(5000, dtype=float)})
    assert len(observed_values(big, "x", sample_size=10_000)) == MAX_OBSERVED_VALUES


def test_a_transformed_outcome_is_not_named():
    class _Fit:
        formula = "np.log(sales) ~ price"

    assert outcome_name(_Fit()) is None
