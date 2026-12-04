"""
Regression: dynamic_reg (the time-varying-coefficient Bayesian DLM engine
added to py_parsnip) must be registered in the dashboard backend's model
catalog (api/routes/models.py) and factory registry (workflow_executor.py
MODEL_FACTORIES), matching the pattern already used for arima_reg/
poisson_bayes/logistic_bayes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.routes.models import MODEL_DEFINITIONS  # noqa: E402
from services.workflow_executor import MODEL_FACTORIES  # noqa: E402


def test_dynamic_reg_in_model_definitions():
    assert "dynamic_reg" in MODEL_DEFINITIONS
    definition = MODEL_DEFINITIONS["dynamic_reg"]
    assert definition.category == "Time Series"
    assert definition.default_engine == "pymc"
    assert "pymc" in definition.engines
    assert not definition.deprecated


def test_dynamic_reg_exposes_mcmc_control_params():
    definition = MODEL_DEFINITIONS["dynamic_reg"]
    param_names = {p.name for p in definition.params}
    assert {"draws", "chains", "tune", "target_accept"}.issubset(param_names)
    assert {"prior_coef_drift", "prior_sigma"}.issubset(param_names)


def test_dynamic_reg_in_model_factories():
    assert "dynamic_reg" in MODEL_FACTORIES
    from py_parsnip.models.dynamic_reg import dynamic_reg

    assert MODEL_FACTORIES["dynamic_reg"] is dynamic_reg


def test_dynamic_reg_factory_builds_a_pymc_spec():
    factory = MODEL_FACTORIES["dynamic_reg"]
    spec = factory().set_engine("pymc", draws=500, chains=2)
    assert spec.model_type == "dynamic_reg"
    assert spec.engine == "pymc"
    assert spec.args["draws"] == 500
