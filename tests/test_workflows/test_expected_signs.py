"""R11: expected coefficient signs constrain boosters and flag linear fits."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.linear_reg import linear_reg
from py_workflows import Workflow
from py_workflows.economic_constraints import check_sign_consistency


def _frame(n=120, seed=0, coef=3.0):
    rng = np.random.default_rng(seed)
    x1 = np.linspace(-2, 2, n)
    x2 = rng.normal(size=n)
    y = coef * x1 + 0.1 * x2 + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _monotone_nondecreasing(values, tol=1e-6):
    diffs = np.diff(np.asarray(values, dtype=float))
    return bool(np.all(diffs >= -tol))


@pytest.mark.parametrize(
    "engine,module_name",
    [
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("catboost", "catboost"),
    ],
)
def test_expected_sign_makes_boosting_monotone(engine, module_name):
    pytest.importorskip(module_name)
    train = _frame()
    fit = (
        Workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(boost_tree(trees=40, tree_depth=2, learn_rate=0.2).set_engine(engine))
        .add_expected_signs({"x1": 1})
        .fit(train)
    )
    assert fit.expected_signs == {"x1": 1}
    grid = pd.DataFrame({"x1": np.linspace(-2, 2, 12), "x2": np.zeros(12)})
    preds = fit.predict(grid)[".pred"]
    assert _monotone_nondecreasing(preds)


def test_xgboost_receives_constraints_in_column_order():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(1)
    n = 80
    price = np.linspace(0, 10, n)
    income = rng.normal(size=n)
    y = -2.0 * price + 1.5 * income + rng.normal(scale=0.05, size=n)
    train = pd.DataFrame({"price": price, "income": income, "y": y})
    fit = (
        Workflow()
        .add_formula("y ~ price + income")
        .add_model(boost_tree(trees=30, tree_depth=2, learn_rate=0.3).set_engine("xgboost"))
        .add_expected_signs({"price": -1, "income": 1})
        .fit(train)
    )
    assert fit.expected_signs == {"price": -1, "income": 1}
    constraints = fit.fit.fit_data["model"].get_params()["monotone_constraints"]
    assert tuple(constraints) == (-1, 1)
    grid = pd.DataFrame({"price": np.linspace(0, 10, 8), "income": np.full(8, 0.0)})
    preds = fit.predict(grid)[".pred"].to_numpy()
    assert np.all(np.diff(preds) <= 1e-6)


def test_check_sign_consistency_flags_wrong_linear_sign():
    train = _frame(coef=2.0)
    fit = (
        Workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg())
        .add_expected_signs({"x1": -1})
        .fit(train)
    )
    report = check_sign_consistency(fit)
    row = report.loc[report["variable"] == "x1"].iloc[0]
    assert row["expected_sign"] == -1
    assert row["estimate"] > 0
    assert bool(row["consistent"]) is False
    _outputs, coefficients, _stats = fit.extract_outputs()
    assert "expected_sign" in coefficients.columns
    assert "sign_consistent" in coefficients.columns


def test_unset_expected_signs_are_empty():
    train = _frame(n=40)
    fit = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    assert fit.expected_signs == {}
    _outputs, coefficients, _stats = fit.extract_outputs()
    assert "expected_sign" not in coefficients.columns


def test_dummy_column_is_unconstrained(recwarn):
    from py_workflows.economic_constraints import resolve_monotone_map

    mapping = resolve_monotone_map({"city": 1}, ["city_east", "income"])
    assert mapping["city_east"] == 0
    assert mapping["income"] == 0
    assert any("city_east" in str(w.message) for w in recwarn)


def test_invalid_sign_raises():
    with pytest.raises(ValueError, match="must be -1, 0, or 1"):
        Workflow().add_expected_signs({"price": 2})
