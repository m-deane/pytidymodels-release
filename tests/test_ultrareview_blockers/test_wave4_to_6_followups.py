"""Wave 4–6 ultrareview follow-ups: packaging metadata, docs contracts, architecture."""

from __future__ import annotations

import pandas as pd
import pytest


def test_sensitivity_version_aligned():
    import py_sensitivity

    assert py_sensitivity.__version__ == "1.1.0"
    assert "pfi" in py_sensitivity.SUPPORTED_METHODS


def test_mcp_step_catalog_covers_new_steps():
    from py_mcp.tools._model_constants import STEP_CATEGORIES
    from py_recipes import Recipe

    listed = {name for steps in STEP_CATEGORIES.values() for name, _ in steps}
    recipe_steps = {m for m in dir(Recipe) if m.startswith("step_")}
    missing = sorted(recipe_steps - listed)
    assert not missing, f"STEP_CATEGORIES missing: {missing}"
    for name in ("step_impute_locf", "step_cumcount_sign", "step_hampel"):
        assert name in listed


def test_resolve_step_columns_is_public():
    from py_recipes import resolve_step_columns, all_numeric_predictors

    df = pd.DataFrame({"sales": [1.0, 2.0], "x1": [3.0, 4.0]})
    df._recipe_outcome = "sales"  # noqa: SLF001 — recipe context attribute
    cols = resolve_step_columns(all_numeric_predictors(), df)
    assert cols == ["x1"]


def test_all_nominal_predictors_warns_without_outcome():
    from py_recipes import all_nominal_predictors

    df = pd.DataFrame({"cat": ["a", "b"], "sales": [1, 2]})
    sel = all_nominal_predictors()
    with pytest.warns(UserWarning, match="without a known outcome"):
        cols = sel(df)
    assert "cat" in cols


def test_parsnip_docstring_has_no_phantom_logistic_reg():
    import py_parsnip

    assert "logistic_reg" not in (py_parsnip.__doc__ or "")
    assert "logistic_bayes" in (py_parsnip.__doc__ or "")


def test_lazy_bayes_registration_via_get_engine():
    from py_parsnip.engine_registry import ENGINE_REGISTRY, get_engine

    key = ("linear_reg", "pymc")
    try:
        engine = get_engine("linear_reg", "pymc")
        assert engine is not None
        assert key in ENGINE_REGISTRY
    except ValueError as exc:
        # py_bayes / pymc may be absent in minimal envs
        assert "pymc" in str(exc).lower() or "linear_reg" in str(exc)
    except ImportError:
        pytest.skip("py_bayes/pymc not installed")


def test_second_evaluate_warns():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    train = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    test_a = pd.DataFrame({"y": [5.0, 6.0], "x": [5.0, 6.0]})
    test_b = pd.DataFrame({"y": [7.0, 8.0], "x": [7.0, 8.0]})
    wf_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
    wf_fit.evaluate(test_a)
    with pytest.warns(UserWarning, match="evaluate\\(\\) called again"):
        wf_fit.evaluate(test_b)
