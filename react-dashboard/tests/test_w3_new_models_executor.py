"""End-to-end dashboard runs for the Wave-3 models (real fits, no mocks).

Each case drives the real ``WorkflowExecutor.execute()`` (the code path behind
``POST /api/workflow/run``) with the config shape the frontend sends, then
checks the run completed without workflow errors and produced finite,
non-constant fitted values and finite metrics.

Covered: cubist_rules, C5_rules (classification-only override; model
construction + real fit), arfima_reg,
garch_multivariate_reg (multivariate ``y1 + y2 ~ date`` outcome), stoch_vol_reg
and the new pymc engine on arima_reg (MCMC knobs routed via ENGINE_EXTRA_ARGS).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _frame(n: int = 160, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    # GARCH(1,1)-style returns for the volatility models.
    r1 = np.zeros(n)
    r2 = np.zeros(n)
    h = 1.0
    for t in range(1, n):
        h = 0.1 + 0.1 * r1[t - 1] ** 2 + 0.8 * h
        z = rng.normal(size=2)
        r1[t] = np.sqrt(h) * z[0]
        r2[t] = np.sqrt(h) * (0.5 * z[0] + np.sqrt(0.75) * z[1])
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.6 * ar[t - 1] + rng.normal()
    return pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=n, freq="D"),
            "x1": x1,
            "x2": x2,
            "y": 3.0 * (x1 > 0) + 1.5 * x2 + rng.normal(0, 0.3, n),
            "cls": np.where(x1 + 0.2 * rng.normal(size=n) > 0, "hi", "lo"),
            "r1": r1,
            "r2": r2,
            "ar": ar + 10.0,
        }
    )


def _run(tmp_path, target, formula, model, mode="regression", predictors=("x1", "x2")):
    path = tmp_path / "d.csv"
    _frame().to_csv(path, index=False)
    config = {
        "column_roles": {"target": target, "date": "date", "predictors": list(predictors)},
        "split_config": {"prop": 0.8},
        "recipes": [{"name": "formula", "formula": formula, "steps": []}],
        "models": [{"name": "m", **model}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
        "mode": mode,
    }
    results = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path).execute()
    assert results.get("status") == "completed", results.get("workflow_errors")
    assert not results.get("workflow_errors"), results.get("workflow_errors")
    outputs = pd.DataFrame(results.get("outputs") or [])
    assert len(outputs) > 0
    return results, outputs


def _assert_real_fit(outputs: pd.DataFrame, column: str = "fitted") -> None:
    values = pd.to_numeric(outputs[column], errors="coerce").dropna()
    assert len(values) > 0
    assert np.isfinite(values).all()
    assert values.nunique() > 1, "constant fitted series"


def _assert_finite_metric(results, metric: str = "rmse") -> None:
    stats = pd.DataFrame(results.get("stats") or [])
    rows = stats[stats["metric"] == metric]
    assert len(rows) > 0, f"no {metric} rows in stats"
    vals = pd.to_numeric(rows["value"], errors="coerce").dropna()
    assert len(vals) > 0 and np.isfinite(vals).all()


@pytest.mark.skipif(importlib.util.find_spec("cubist") is None, reason="cubist extra")
def test_cubist_rules_dashboard_run(tmp_path):
    results, outputs = _run(
        tmp_path,
        "y",
        "y ~ x1 + x2",
        {"model_type": "cubist_rules", "engine": "cubist", "params": {"committees": 3}},
    )
    _assert_real_fit(outputs)
    _assert_finite_metric(results)
    assert results.get("coefficients")


def test_c5_rules_dashboard_model_forces_classification(tmp_path):
    """Executor model construction for C5_rules, then a real fit.

    The request says mode "regression": C5_rules is in the executor's
    classification-only set, so ``_create_model`` must override the mode.
    The full ``execute()`` path is not used here: its standard fit branch
    predicts with the default ``type="numeric"``, which every class/prob-only
    engine (C5_rules, discrim_linear, discrim_quad, naive_bayes) rejects —
    a pre-existing dashboard gap recorded in integration_w3.md.
    """
    from py_workflows import workflow

    path = tmp_path / "d.csv"
    df = _frame()
    df.to_csv(path, index=False)
    ex = WorkflowExecutor(
        data_path=str(path), config={"column_roles": {"target": "cls"}}, results_dir=tmp_path
    )
    spec = ex._create_model(
        {
            "model_type": "C5_rules",
            "engine": "c5",
            "mode": "regression",
            "params": {"trees": 3, "min_n": 2},
        }
    )
    assert spec.model_type == "C5_rules" and spec.mode == "classification"
    fit = workflow().add_formula("cls ~ x1 + x2").add_model(spec).fit(df.iloc[:120])
    preds = fit.predict(df.iloc[120:], type="class")[".pred_class"].astype(str)
    assert set(preds) <= {"hi", "lo"} and preds.nunique() == 2
    accuracy = (preds.values == df["cls"].iloc[120:].values).mean()
    assert accuracy > 0.7


def test_arfima_reg_dashboard_run(tmp_path):
    results, outputs = _run(
        tmp_path,
        "ar",
        "ar ~ date",
        {
            "model_type": "arfima_reg",
            "engine": "mle",
            "params": {"non_seasonal_ar": 1, "non_seasonal_ma": 0, "method": "whittle"},
        },
        predictors=(),
    )
    _assert_real_fit(outputs)
    _assert_finite_metric(results)


@pytest.mark.skipif(importlib.util.find_spec("arch") is None, reason="garch extra")
def test_garch_multivariate_reg_dashboard_run(tmp_path):
    results, outputs = _run(
        tmp_path,
        "r1",
        "r1 + r2 ~ date",
        {
            "model_type": "garch_multivariate_reg",
            "engine": "mgarch",
            "params": {"type": "dcc", "p": 1, "q": 1, "distribution": "normal"},
        },
        predictors=(),
    )
    _assert_real_fit(outputs)
    assert results.get("coefficients")


@pytest.mark.skipif(importlib.util.find_spec("pymc") is None, reason="bayes extra")
def test_stoch_vol_reg_dashboard_run(tmp_path):
    results, outputs = _run(
        tmp_path,
        "r1",
        "r1 ~ date",
        {
            "model_type": "stoch_vol_reg",
            "engine": "pymc",
            "params": {"draws": 200, "tune": 200, "chains": 1, "target_accept": 0.9},
        },
        predictors=(),
    )
    _assert_real_fit(outputs)
    assert results.get("coefficients")


@pytest.mark.skipif(importlib.util.find_spec("pymc") is None, reason="bayes extra")
def test_arima_reg_pymc_engine_dashboard_run(tmp_path):
    results, outputs = _run(
        tmp_path,
        "ar",
        "ar ~ date",
        {
            "model_type": "arima_reg",
            "engine": "pymc",
            "params": {
                "non_seasonal_ar": 1,
                "non_seasonal_differences": 0,
                "non_seasonal_ma": 0,
                "draws": 200,
                "tune": 200,
                "chains": 1,
                "target_accept": 0.9,
            },
        },
        predictors=(),
    )
    _assert_real_fit(outputs)
    _assert_finite_metric(results)
