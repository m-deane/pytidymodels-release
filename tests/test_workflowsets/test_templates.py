"""R15: in-memory Core tabular and Hybrid TS workflow templates."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_workflowsets.templates import (
    core_tabular_workflowset,
    hybrid_ts_workflowset,
    list_templates,
)


def _tabular(n=80, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x1 - 0.5 * x2 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _series(n=60, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x = rng.normal(size=n)
    y = np.cumsum(rng.normal(scale=0.3, size=n)) + 0.4 * x
    return pd.DataFrame({"date": dates, "x": x, "y": y})


def test_list_templates_names_both_setups():
    ids = [item["id"] for item in list_templates()]
    assert ids == ["core_tabular", "hybrid_ts"]


def test_core_tabular_fits_linear_member():
    frame = _tabular()
    wset = core_tabular_workflowset("y ~ .", trees=15, tree_depth=2)
    ids = list(wset.workflows)
    assert any(wf_id.endswith("linear_reg") for wf_id in ids)
    linear = next(wf for wf_id, wf in wset.workflows.items() if wf_id.endswith("linear_reg"))
    fit = linear.fit(frame.iloc[:60])
    preds = fit.predict(frame.iloc[60:])
    assert ".pred" in preds.columns
    assert len(preds) == 20
    assert np.isfinite(preds[".pred"]).all()


def test_core_tabular_recipe_excludes_outcome_from_normalize():
    wset = core_tabular_workflowset("y ~ x1 + x2")
    wf = next(iter(wset.workflows.values()))
    step = wf.preprocessor.steps[0]
    assert step.__class__.__name__ == "StepNormalize"
    assert step.columns is None


def test_core_tabular_skips_missing_engine(monkeypatch):
    import py_workflowsets.templates as templates

    real = templates._dependency_available

    def _fake(name):
        if name == "catboost":
            return False
        return real(name)

    monkeypatch.setattr(templates, "_dependency_available", _fake)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wset = core_tabular_workflowset("y ~ .", trees=10)
    assert not any("catboost" == wf.spec.engine for wf in wset.workflows.values())
    assert any("catboost" in str(w.message) for w in caught)


def test_hybrid_ts_fits_lm_boost_when_xgboost_present():
    pytest.importorskip("xgboost")
    frame = _series()
    wset = hybrid_ts_workflowset("y ~ .", date_col="date", trees=12, tree_depth=2, lags=[1])
    assert any(wf.spec.model_type == "lm_boost" for wf in wset.workflows.values())
    lm = next(wf for wf in wset.workflows.values() if wf.spec.model_type == "lm_boost")
    assert lm.spec.date_col == "date"
    fit = lm.fit(frame.iloc[:45])
    preds = fit.predict(frame.iloc[45:])
    assert ".pred" in preds.columns
    assert len(preds) == 15


def test_hybrid_ts_requires_date_col():
    with pytest.raises(ValueError, match="date_col"):
        hybrid_ts_workflowset("y ~ .", date_col="")


def test_unknown_template_id():
    from py_workflowsets.templates import workflowset_from_template

    with pytest.raises(ValueError, match="Unknown template_id"):
        workflowset_from_template("not_a_template", "y ~ .")
