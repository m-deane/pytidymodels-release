"""A fitted PyMC model must survive pickle / joblib.

Every PyMC engine keeps its ``pm.Model`` under ``fit_data["model"]``. Plain
pickle refuses a PyMC Model (``'functools.partial' object has no attribute
'__name__'``), so a fitted PyMC model could not be saved at all: the dashboard
writes every fit of a run to one joblib file, and one dynamic_reg model lost the
saved fits of every model in the run (SHAP, PDP, Forecast and What-If all went
missing). ``ModelFit`` now stores PyMC objects with cloudpickle.
"""

import copy
import io
import pickle

import joblib
import numpy as np
import pandas as pd
import pytest

pm = pytest.importorskip("pymc")

import py_bayes  # noqa: E402,F401  (registers the pymc linear_reg engine)
from py_parsnip import dynamic_reg, linear_reg  # noqa: E402
from py_parsnip.fit import ModelFit  # noqa: E402
from py_workflows import workflow  # noqa: E402


def _roundtrip(obj):
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    buf.seek(0)
    return joblib.load(buf)


def test_model_fit_holding_a_pymc_model_pickles():
    with pm.Model() as model:
        a = pm.Normal("a", 0, 1)
        pm.Normal("y", a, 1, observed=np.zeros(5))
    fit = ModelFit(
        spec=linear_reg().set_engine("pymc"),
        fit_data={"model": model, "y_train": np.arange(3.0)},
        blueprint=None,
    )

    restored = pickle.loads(pickle.dumps(fit))

    assert isinstance(restored.fit_data["model"], pm.Model)
    assert sorted(v.name for v in restored.fit_data["model"].free_RVs) == ["a"]
    np.testing.assert_array_equal(restored.fit_data["y_train"], np.arange(3.0))
    # The live fit is untouched by pickling.
    assert fit.fit_data["model"] is model
    # A shallow copy (WorkflowFit.evaluate(inplace=False)) still shares fit_data.
    shallow = copy.copy(fit)
    assert shallow.fit_data is fit.fit_data
    assert shallow.fit_data["model"] is model


def test_pymc_linear_reg_fit_survives_joblib_and_predicts_the_same():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=40)})
    d["y"] = 2 * d["x"] + rng.normal(size=40)
    fit = (
        linear_reg()
        .set_engine("pymc")
        .set_args(draws=60, tune=60, chains=1, random_seed=1)
        .fit(d, "y ~ x")
    )

    restored = _roundtrip({"lr": fit})["lr"]

    pd.testing.assert_frame_equal(restored.predict(d), fit.predict(d))


def test_dynamic_reg_workflow_fit_survives_joblib():
    n = 40
    rng = np.random.default_rng(3)
    d = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x": rng.normal(size=n),
        }
    )
    d["y"] = 1.5 * d["x"] + rng.normal(scale=0.3, size=n)
    spec = dynamic_reg().set_args(draws=60, tune=60, chains=1, random_seed=2)
    wf_fit = workflow().add_formula("y ~ x").add_model(spec).fit(d)

    restored = _roundtrip({"dyn": wf_fit})["dyn"]

    assert isinstance(restored.fit.fit_data["model"], pm.Model)
    pd.testing.assert_frame_equal(restored.predict(d), wf_fit.predict(d))
