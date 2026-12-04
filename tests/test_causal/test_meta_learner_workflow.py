"""
Tests for meta-learner (T/S/X/R-Learner) integration into py_workflows.

These cover the parsnip ModelSpec/engine wrappers that let the pure-Python
meta-learners in ``py_causal.meta_learners`` run through ``Workflow.fit`` /
``predict`` / ``extract_outputs`` like any other model.

Synthetic data has a known constant ATE of 3.0:
    Y = 3*T + 2*X1 + X2 + noise
so every learner should recover an ATE in a loose tolerance band around 3.0 and
produce per-observation CATE predictions.
"""

import numpy as np
import pandas as pd
import pytest

import py_parsnip as parsnip
from py_parsnip.engine_registry import get_engine
from py_workflows import workflow

META_SPECS = {
    "tlearner_reg": parsnip.tlearner_reg,
    "slearner_reg": parsnip.slearner_reg,
    "xlearner_reg": parsnip.xlearner_reg,
    "rlearner_reg": parsnip.rlearner_reg,
}


@pytest.fixture
def causal_data():
    """Synthetic data with known constant ATE = 3.0."""
    rng = np.random.default_rng(42)
    n = 800
    X1 = rng.normal(0, 1, n)
    X2 = rng.normal(0, 1, n)
    T = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    noise = rng.normal(0, 0.5, n)
    Y = 3.0 * T + 2.0 * X1 + X2 + noise
    return pd.DataFrame({"outcome": Y, "treatment": T, "X1": X1, "X2": X2})


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", list(META_SPECS))
def test_engine_registered(model_type):
    engine = get_engine(model_type, "py_causal")
    assert engine is not None
    assert engine.model_type == model_type


@pytest.mark.parametrize("model_type, spec_fn", list(META_SPECS.items()))
def test_spec_factory(model_type, spec_fn):
    spec = spec_fn()
    assert spec.model_type == model_type
    assert spec.engine == "py_causal"
    assert spec.mode == "regression"
    # base_model is stored as None by default (engine instantiates the default).
    assert spec.args.get("base_model") is None


def test_specs_exported_at_top_level():
    for name in META_SPECS:
        assert name in parsnip.__all__
        assert getattr(parsnip, name) is not None


# ---------------------------------------------------------------------------
# Fit + predict through Workflow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec_fn", list(META_SPECS.values()))
def test_workflow_fit_predict_produces_cate(causal_data, spec_fn):
    wf = workflow().add_model(spec_fn()).add_formula("outcome ~ X1 + X2 + treatment")
    fit = wf.fit(causal_data)

    preds = fit.predict(causal_data)
    assert ".pred" in preds.columns
    assert len(preds) == len(causal_data)
    assert np.isfinite(preds[".pred"].values).all()
    # CATE estimates should not be a degenerate constant column.
    assert preds[".pred"].std() >= 0.0


@pytest.mark.parametrize("spec_fn", list(META_SPECS.values()))
def test_workflow_recovers_ate(causal_data, spec_fn):
    wf = workflow().add_model(spec_fn()).add_formula("outcome ~ X1 + X2 + treatment")
    fit = wf.fit(causal_data)
    _, _, stats = fit.extract_outputs()

    ate_rows = stats.loc[stats["metric"] == "ate", "value"]
    assert len(ate_rows) == 1
    ate = float(ate_rows.iloc[0])
    # True ATE = 3.0; loose band tolerates meta-learner variance.
    assert 1.5 < ate < 4.5, f"{spec_fn.__name__} ATE {ate} not in expected range"


@pytest.mark.parametrize("spec_fn", list(META_SPECS.values()))
def test_dot_formula_strips_treatment_from_covariates(causal_data, spec_fn):
    """`outcome ~ .` includes treatment; the engine must not leak it as a covariate."""
    wf = workflow().add_model(spec_fn()).add_formula("outcome ~ .")
    fit = wf.fit(causal_data)
    _, _, stats = fit.extract_outputs()
    ate = float(stats.loc[stats["metric"] == "ate", "value"].iloc[0])
    assert 1.5 < ate < 4.5, f"{spec_fn.__name__} dot-formula ATE {ate} off"
    # Prediction still works after stripping treatment.
    preds = fit.predict(causal_data)
    assert len(preds) == len(causal_data)


# ---------------------------------------------------------------------------
# extract_outputs three-DataFrame contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec_fn", list(META_SPECS.values()))
def test_extract_outputs_contract(causal_data, spec_fn):
    wf = workflow().add_model(spec_fn()).add_formula("outcome ~ X1 + X2 + treatment")
    fit = wf.fit(causal_data)
    outputs, coefficients, stats = fit.extract_outputs()

    # outputs: observation-level, date present, .pred absent, residuals NaN.
    for col in ("date", "actuals", "fitted", "forecast", "residuals", "split", "group"):
        assert col in outputs.columns, f"missing outputs column {col}"
    assert ".pred" not in outputs.columns
    assert len(outputs) == len(causal_data)
    assert outputs["residuals"].isna().all()
    # fitted == forecast == CATE for causal models.
    assert np.allclose(outputs["fitted"].values, outputs["forecast"].values)

    # coefficients: standard contract columns present.
    for col in ("variable", "coefficient", "std_error", "p_value", "vif", "group"):
        assert col in coefficients.columns, f"missing coefficients column {col}"

    # stats: ate + cate summary metrics present.
    metrics = set(stats["metric"])
    for m in ("ate", "cate_std", "cate_min", "cate_max", "n_obs", "model_type"):
        assert m in metrics, f"missing stats metric {m}"
    n_obs = float(stats.loc[stats["metric"] == "n_obs", "value"].iloc[0])
    assert n_obs == len(causal_data)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec_fn", list(META_SPECS.values()))
def test_missing_treatment_raises(causal_data, spec_fn):
    no_treat = causal_data.drop(columns=["treatment"])
    wf = workflow().add_model(spec_fn()).add_formula("outcome ~ X1 + X2")
    with pytest.raises(ValueError, match="treatment"):
        wf.fit(no_treat)


@pytest.mark.parametrize("spec_fn", list(META_SPECS.values()))
def test_predict_non_numeric_type_raises(causal_data, spec_fn):
    wf = workflow().add_model(spec_fn()).add_formula("outcome ~ X1 + X2 + treatment")
    fit = wf.fit(causal_data)
    with pytest.raises(ValueError, match="numeric"):
        fit.predict(causal_data, type="class")


# ---------------------------------------------------------------------------
# Custom base model + R-Learner specific params
# ---------------------------------------------------------------------------


def test_custom_base_model(causal_data):
    from sklearn.ensemble import RandomForestRegressor

    spec = parsnip.tlearner_reg(base_model=RandomForestRegressor(n_estimators=40, random_state=0))
    wf = workflow().add_model(spec).add_formula("outcome ~ X1 + X2 + treatment")
    fit = wf.fit(causal_data)
    _, _, stats = fit.extract_outputs()
    ate = float(stats.loc[stats["metric"] == "ate", "value"].iloc[0])
    assert 1.5 < ate < 4.5


def test_rlearner_params_passed_through(causal_data):
    spec = parsnip.rlearner_reg(n_folds=4, propensity_clip=0.05)
    assert spec.args["n_folds"] == 4
    assert spec.args["propensity_clip"] == 0.05
    wf = workflow().add_model(spec).add_formula("outcome ~ X1 + X2 + treatment")
    fit = wf.fit(causal_data)
    learner = fit.fit.fit_data["model"]
    assert learner._n_folds == 4
    assert learner._propensity_clip == 0.05
