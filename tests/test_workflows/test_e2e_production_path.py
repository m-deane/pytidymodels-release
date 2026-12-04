"""Smoke for the fit -> phrase forecast -> clip -> sqlite production path.

The notebook and ``notebooks/e2e_fit_forecast_postprocess_sql.py`` share one
script. This file lives outside ``tests/test_notebooks`` so the core
ignore-list gate still runs it. The smoke uses ``linear_reg`` plus
``step_normalize``. The exporter also scores the wider step and engine set.
"""

import importlib.util
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[2] / "notebooks" / "e2e_fit_forecast_postprocess_sql.py"


def _load():
    spec = importlib.util.spec_from_file_location("e2e_fit_forecast_postprocess_sql", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_e2e_fit_forecast_clip_sqlite_matches_predict():
    module = _load()
    result = module.run_production_path()
    pred = result["predicted"][".pred"].to_numpy(dtype=float)
    forecast = result["forecast"]

    assert result["post"]["clip"] == (0.0, None)
    assert result["horizon_steps"] > 150
    assert len(forecast) == result["horizon_steps"]
    assert forecast[".pred"].notna().all()
    assert float(np.min(pred)) > 0.0
    assert "sales" not in result["sql"].lower()
    assert 'AS ".pred"' in result["sql"]
    np.testing.assert_allclose(result["sqlite_pred"], pred, rtol=1e-8, atol=1e-8)


def test_e2e_script_is_what_the_notebook_runs():
    notebook = _SCRIPT.with_suffix(".ipynb").read_text(encoding="utf-8")
    assert _SCRIPT.name in notebook
    assert "6 months" in _SCRIPT.read_text(encoding="utf-8")
