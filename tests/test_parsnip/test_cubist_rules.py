"""Tests for cubist_rules (Cubist rule-based model trees)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cubist")

import py_parsnip.engines.cubist_rules_engine  # noqa: F401,E402  (registers engine)
from py_parsnip.models.cubist_rules import cubist_rules  # noqa: E402


def _piecewise(n, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-3, 3, n)
    x2 = rng.uniform(0, 2, n)
    y = np.where(x1 < 0, 2.0 * x1 + 1.0, -3.0 * x1 + 4.0 * x2 + 1.0) + rng.normal(0, 0.2, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture(scope="module")
def data():
    return _piecewise(500, 1), _piecewise(200, 2)


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def test_spec_defaults_and_validation():
    spec = cubist_rules()
    assert spec.model_type == "cubist_rules"
    assert spec.engine == "cubist"
    assert spec.mode == "regression"
    assert spec.args == {"committees": 1, "neighbors": 0}
    assert cubist_rules(max_rules=5).args["max_rules"] == 5
    with pytest.raises(ValueError):
        cubist_rules(committees=0)
    with pytest.raises(ValueError):
        cubist_rules(neighbors=10)


def test_beats_mean_baseline_on_piecewise_linear(data):
    train, test = data
    fit = cubist_rules().fit(train, "y ~ x1 + x2")
    pred = fit.predict(test)
    assert list(pred.columns) == [".pred"]
    assert len(pred) == len(test)
    rmse = _rmse(test["y"], pred[".pred"])
    baseline = _rmse(test["y"], np.full(len(test), train["y"].mean()))
    assert rmse < 0.2 * baseline
    assert rmse < 0.6  # noise sd is 0.2


def test_committees_change_predictions(data):
    train, test = data
    p1 = cubist_rules(committees=1).fit(train, "y ~ x1 + x2").predict(test)[".pred"]
    p5 = cubist_rules(committees=5).fit(train, "y ~ x1 + x2").predict(test)[".pred"]
    assert not np.allclose(p1.values, p5.values)
    assert _rmse(test["y"], p5) < 0.6


def test_neighbors_change_predictions(data):
    train, test = data
    p0 = cubist_rules(neighbors=0).fit(train, "y ~ x1 + x2").predict(test)[".pred"]
    p5 = cubist_rules(neighbors=5).fit(train, "y ~ x1 + x2").predict(test)[".pred"]
    assert not np.allclose(p0.values, p5.values)
    assert _rmse(test["y"], p5) < 0.6


def test_max_rules_limits_rule_count(data):
    train, _ = data
    fit = cubist_rules(max_rules=1).fit(train, "y ~ x1 + x2")
    rules = fit.fit_data["rules"]
    assert len(rules) == 1
    assert rules["rule"].iloc[0] == "TRUE"


def test_rule_table_and_extract_outputs(data):
    train, test = data
    fit = cubist_rules(committees=2).fit(train, "y ~ x1 + x2")
    rules = fit.fit_data["rules"]
    for col in ["committee", "rule_id", "rule", "model", "n"]:
        assert col in rules.columns
    assert set(rules["committee"]) == {1, 2}
    assert len(rules) >= 2  # the kink at x1 = 0 needs at least two rules
    # Rule conditions are evaluable against the training frame
    for cond in rules["rule"]:
        if cond != "TRUE":
            mask = train.eval(cond)
            assert mask.dtype == bool

    fit = fit.evaluate(test)
    outputs, coefs, stats = fit.extract_outputs()
    assert set(outputs["split"]) == {"train", "test"}
    for col in ["actuals", "fitted", "forecast", "residuals", "split"]:
        assert col in outputs.columns
    np.testing.assert_allclose(
        outputs.loc[outputs.split == "train", "residuals"].values,
        (
            outputs.loc[outputs.split == "train", "actuals"]
            - outputs.loc[outputs.split == "train", "fitted"]
        ).values,
    )
    for col in ["committee", "rule_id", "rule", "variable", "coefficient"]:
        assert col in coefs.columns
    assert "(Intercept)" in set(coefs["variable"])
    assert {"x1"} <= set(coefs["variable"])
    rmse_rows = stats[(stats.metric == "rmse")]
    assert set(rmse_rows["split"]) == {"train", "test"}
    assert stats.loc[stats.metric == "n_rules", "value"].iloc[0] == len(rules)


def test_categorical_predictor_and_dummy_names():
    rng = np.random.default_rng(3)
    n = 400
    g = rng.choice(["a", "b"], n)
    x = rng.uniform(0, 1, n)
    y = np.where(g == "a", 5 * x, -5 * x + 3) + rng.normal(0, 0.1, n)
    df = pd.DataFrame({"g": g, "x": x, "y": y})
    fit = cubist_rules().fit(df, "y ~ g + x")
    pred = fit.predict(df)[".pred"]
    assert _rmse(df["y"], pred) < 0.5
    assert not fit.fit_data["rules"].empty
