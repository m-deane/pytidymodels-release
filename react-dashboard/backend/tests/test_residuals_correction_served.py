"""
Regression: POST /api/residuals/fit must actually change what Forecast and
What-If serve for the affected groups, not just report an improved RMSE.

NestedWorkflowFit.fit_residuals() fits a real stage-2 model on each group's
training residuals but -- per its own docstring -- does not combine stage
predictions; combining is left to the caller. The dashboard endpoint used to
re-persist the UNCHANGED stage-1 `group_fits` into `{job}_fitted.pkl`, so
every downstream consumer that only reads that pickle (Forecast, What-If)
kept serving byte-identical predictions to before the "Fit residuals" call,
even though a real, reported improvement had been computed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from api.routes.residuals import (  # noqa: E402
    FitResidualsRequest,
    ResidualModelSpec,
    fit_residuals,
)
from config import settings  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_workflows import Workflow  # noqa: E402


def _make_panel_data(n_per_group: int = 60) -> pd.DataFrame:
    """Two-group panel where y has a real x1**2 term the base "y ~ x1"
    formula misses -- so the training residuals carry a genuine, learnable
    pattern (correlated with x1_sq, present in the raw data but not used by
    the base model) for the residual-stage model to pick up.
    """
    rng = np.random.default_rng(0)
    frames = []
    for group in ("A", "B"):
        x1 = rng.uniform(-3, 3, size=n_per_group)
        x1_sq = x1**2
        y = 2.0 + 3.0 * x1 + 4.0 * x1_sq
        dates = pd.date_range("2024-01-01", periods=n_per_group, freq="D")
        frames.append(
            pd.DataFrame(
                {"date": dates, "group": group, "x1": x1, "x1_sq": x1_sq, "y": y}
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def nested_job(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)

    data = _make_panel_data()
    wf = Workflow().add_formula("y ~ x1").add_model(linear_reg().set_engine("sklearn"))
    nested_fit = wf.fit_nested(data, group_col="group", n_jobs=1)

    job_id = "residtest"
    model_id = "wf_1"
    joblib.dump({model_id: nested_fit}, tmp_path / f"{job_id}_nested.pkl")

    fitted = {f"{model_id}__{g}": f for g, f in nested_fit.group_fits.items()}
    fitted[model_id] = next(iter(nested_fit.group_fits.values()))
    joblib.dump(fitted, tmp_path / f"{job_id}_fitted.pkl")

    return {
        "tmp_path": tmp_path,
        "job_id": job_id,
        "model_id": model_id,
        "nested_fit": nested_fit,
        "data": data,
    }


def _fit_residuals_request(job_id: str, model_id: str) -> FitResidualsRequest:
    return FitResidualsRequest(
        workflow_id=job_id,
        model_id=model_id,
        residual_model=ResidualModelSpec(model_type="linear_reg", engine="sklearn"),
    )


def test_fit_residuals_reports_a_real_improvement(nested_job):
    """Sanity check on the fixture: fit_residuals() must actually find signal
    in the residuals (otherwise the "served predictions differ" assertions
    below would be trivially/vacuously true for the wrong reason)."""
    response = fit_residuals(_fit_residuals_request(nested_job["job_id"], nested_job["model_id"]))
    assert response.n_groups == 2
    for group_summary in response.groups:
        assert group_summary.residual_rmse is not None
        assert group_summary.residual_rmse < 1.0  # near-perfect fit on x1_sq signal


def test_fit_residuals_correction_is_served_via_predict(nested_job):
    job_id = nested_job["job_id"]
    model_id = nested_job["model_id"]
    nested_fit = nested_job["nested_fit"]
    tmp_path = nested_job["tmp_path"]
    data = nested_job["data"]

    group_name = next(iter(nested_fit.group_fits))
    base_fit = nested_fit.group_fits[group_name]
    probe = (
        data[data["group"] == group_name][["date", "x1", "x1_sq"]]
        .iloc[:5]
        .reset_index(drop=True)
    )
    base_pred_before = base_fit.predict(probe)[".pred"].to_numpy()

    fit_residuals(_fit_residuals_request(job_id, model_id))

    fitted_wfs = joblib.load(tmp_path / f"{job_id}_fitted.pkl")
    served_fit = fitted_wfs[f"{model_id}__{group_name}"]
    served_pred = served_fit.predict(probe)[".pred"].to_numpy()

    # Core bug: `served_pred` used to be byte-identical to the unchanged
    # stage-1 prediction despite a real, reported RMSE improvement.
    assert not np.allclose(served_pred, base_pred_before)

    # The served prediction must equal the documented "sum every stage"
    # combination exactly -- not merely *some* different number.
    nested_fits = joblib.load(tmp_path / f"{job_id}_nested.pkl")
    stage_fits = nested_fits[model_id].residual_stage_fits[group_name]
    manual = base_pred_before.copy()
    for stage_fit in stage_fits:
        manual = manual + stage_fit.predict(probe)[".pred"].to_numpy()
    np.testing.assert_allclose(served_pred, manual)


def test_fit_residuals_correction_is_served_via_forecast(nested_job):
    job_id = nested_job["job_id"]
    model_id = nested_job["model_id"]
    nested_fit = nested_job["nested_fit"]
    tmp_path = nested_job["tmp_path"]

    group_name = next(iter(nested_fit.group_fits))
    base_fit = nested_fit.group_fits[group_name]
    future = pd.DataFrame(
        {
            "date": pd.date_range("2024-04-01", periods=3, freq="D"),
            "x1": [0.5, 1.5, -1.0],
            "x1_sq": [0.25, 2.25, 1.0],
        }
    )
    forecast_before = base_fit.forecast(horizon=3, new_data=future)[".pred"].to_numpy()

    fit_residuals(_fit_residuals_request(job_id, model_id))

    fitted_wfs = joblib.load(tmp_path / f"{job_id}_fitted.pkl")
    served_fit = fitted_wfs[f"{model_id}__{group_name}"]
    served_forecast = served_fit.forecast(horizon=3, new_data=future)[".pred"].to_numpy()

    # forecast() delegates to predict() internally -- this is what
    # /api/forecast/generate ultimately calls on the persisted object.
    assert not np.allclose(served_forecast, forecast_before)


def test_fit_residuals_correction_survives_pickling(nested_job):
    """The corrected fit is joblib-dumped inside fit_residuals() itself, but
    guard against a future refactor that dumps a non-picklable closure by
    round-tripping it again explicitly."""
    job_id = nested_job["job_id"]
    model_id = nested_job["model_id"]
    tmp_path = nested_job["tmp_path"]

    fit_residuals(_fit_residuals_request(job_id, model_id))

    fitted_path = tmp_path / f"{job_id}_fitted.pkl"
    fitted_wfs = joblib.load(fitted_path)
    reloaded_path = tmp_path / "roundtrip.pkl"
    joblib.dump(fitted_wfs, reloaded_path)
    reloaded = joblib.load(reloaded_path)
    assert set(reloaded.keys()) == set(fitted_wfs.keys())
