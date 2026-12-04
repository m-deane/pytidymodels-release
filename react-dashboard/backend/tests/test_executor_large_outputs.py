"""Large-output executor runs: a 300,000-row nested fit and a 120,000-row
single-series fit go through the real ``WorkflowExecutor.execute()`` and
``save_results()``.

Both tests fit real models on synthetic frames from
``numpy.random.default_rng(0)``; nothing is mocked. They are marked slow.
The CSV builders are module-level so the sprint's phase-timing script can
reuse the same frames.
"""

import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.workflow_executor import WorkflowExecutor  # noqa: E402

PANEL_GROUPS = 150
PANEL_ROWS_PER_GROUP = 2_000
PANEL_PREDICTORS = 8
SERIES_ROWS = 120_000
SERIES_PREDICTORS = 12


def _scratch_dir() -> Path:
    base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    out = base / "executor_large_outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_panel_csv(path: Path = None, seed: int = 0) -> Path:
    """150 groups x 2,000 daily rows, 8 numeric predictors, linear target.

    Rows are ordered by date then group, so the date column is monotonic
    across the whole frame and each group has one row per day.
    """
    path = Path(path) if path is not None else _scratch_dir() / "panel_300k.csv"
    rng = np.random.default_rng(seed)
    n = PANEL_GROUPS * PANEL_ROWS_PER_GROUP
    dates = pd.date_range("2015-01-01", periods=PANEL_ROWS_PER_GROUP, freq="D")
    groups = np.array([f"g{i:03d}" for i in range(PANEL_GROUPS)])
    frame = pd.DataFrame(
        {
            "date": np.repeat(dates.values, PANEL_GROUPS),
            "group": np.tile(groups, PANEL_ROWS_PER_GROUP),
        }
    )
    x = rng.normal(size=(n, PANEL_PREDICTORS))
    beta = rng.normal(size=PANEL_PREDICTORS)
    group_shift = np.tile(rng.normal(scale=2.0, size=PANEL_GROUPS), PANEL_ROWS_PER_GROUP)
    for j in range(PANEL_PREDICTORS):
        frame[f"x{j + 1}"] = x[:, j]
    frame["y"] = x @ beta + group_shift + rng.normal(scale=0.5, size=n)
    frame.to_csv(path, index=False)
    return path


def write_series_csv(path: Path = None, seed: int = 0) -> Path:
    """One hourly series of 120,000 rows with 12 numeric predictors."""
    path = Path(path) if path is not None else _scratch_dir() / "series_120k.csv"
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"date": pd.date_range("2010-01-01", periods=SERIES_ROWS, freq="h")})
    x = rng.normal(size=(SERIES_ROWS, SERIES_PREDICTORS))
    beta = rng.normal(size=SERIES_PREDICTORS)
    for j in range(SERIES_PREDICTORS):
        frame[f"x{j + 1}"] = x[:, j]
    frame["y"] = x @ beta + rng.normal(scale=0.5, size=SERIES_ROWS)
    frame.to_csv(path, index=False)
    return path


def _all_numeric_predictors() -> Dict[str, str]:
    return {"selector": "all_numeric_predictors"}


def panel_nested_config() -> Dict[str, Any]:
    """Nested rand_forest(trees=40) + step_normalize, per_group_prep default."""
    return {
        "id": "large_panel_nested_rf",
        "column_roles": {
            "target": "y",
            "date": "date",
            "predictors": [f"x{j + 1}" for j in range(PANEL_PREDICTORS)],
            "group": "group",
        },
        "split_config": {"prop": 0.8},
        "recipes": [
            {
                "name": "norm",
                "formula": "y ~ .",
                "steps": [
                    {
                        "type": "step_normalize",
                        "params": {},
                        "columns": _all_numeric_predictors(),
                    }
                ],
            }
        ],
        "models": [
            {
                "name": "rf",
                "model_type": "rand_forest",
                "engine": "sklearn",
                "params": {"trees": 40},
            }
        ],
        # per_group_prep is deliberately omitted so the executor default applies.
        "workflow_set": {"mode": "cross", "fit_mode": "nested"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
    }


def series_pca_config() -> Dict[str, Any]:
    """Single-series linear_reg + step_normalize + step_pca(num_comp=4)."""
    return {
        "id": "large_series_lm_pca",
        "column_roles": {
            "target": "y",
            "date": "date",
            "predictors": [f"x{j + 1}" for j in range(SERIES_PREDICTORS)],
        },
        "split_config": {"prop": 0.8},
        "recipes": [
            {
                "name": "pca",
                "formula": "y ~ .",
                "steps": [
                    {
                        "type": "step_normalize",
                        "params": {},
                        "columns": _all_numeric_predictors(),
                    },
                    {
                        "type": "step_pca",
                        "params": {"num_comp": 4},
                        "columns": _all_numeric_predictors(),
                    },
                ],
            }
        ],
        "models": [{"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {
            "n_jobs": 1,
            "generate_shap": False,
            "conformal_intervals": False,
            "strict_recipe_steps": True,
        },
    }


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@pytest.mark.slow
def test_nested_300k_rows_outputs_cover_every_fitted_row(tmp_path):
    data_path = write_panel_csv(tmp_path / "panel_300k.csv")
    executor = WorkflowExecutor(
        data_path=str(data_path),
        config=panel_nested_config(),
        results_dir=tmp_path,
    )
    assert len(executor.data) == PANEL_GROUPS * PANEL_ROWS_PER_GROUP
    results = executor.execute()

    outputs = results["outputs"]
    assert outputs, "nested run produced no output rows"

    # Every group fit contributes one row per fitted observation.
    fitted_rows = 0
    for nested_fit in executor._nested_fits.values():
        for group_fit in nested_fit.group_fits.values():
            group_out, _, _ = group_fit.extract_outputs()
            fitted_rows += int(group_out["fitted"].notna().sum())
    assert fitted_rows > 0
    assert len(outputs) == fitted_rows

    fitted = [row["fitted"] for row in outputs]
    assert all(_is_finite(v) for v in fitted)
    assert {row["group"] for row in outputs} == {f"g{i:03d}" for i in range(PANEL_GROUPS)}


@pytest.mark.slow
def test_save_results_round_trips_with_identical_keys(tmp_path):
    data_path = write_series_csv(tmp_path / "series_120k.csv")
    executor = WorkflowExecutor(
        data_path=str(data_path),
        config=series_pca_config(),
        results_dir=tmp_path,
    )
    results = executor.execute()
    assert len(results["outputs"]) == SERIES_ROWS

    saved_path = executor.save_results(results, "large_series")
    with open(saved_path) as f:
        loaded = json.load(f)

    assert set(loaded) == set(results)
    for section in ("outputs", "coefficients", "stats"):
        in_memory = results[section]
        on_disk = loaded[section]
        assert len(on_disk) == len(in_memory)
        assert [list(row) for row in on_disk] == [list(row) for row in in_memory]

    # Same row order and values: fitted floats survive the round trip.
    mem_fitted = np.array([row["fitted"] for row in results["outputs"]], dtype=float)
    disk_fitted = np.array(
        [np.nan if row["fitted"] is None else row["fitted"] for row in loaded["outputs"]],
        dtype=float,
    )
    np.testing.assert_allclose(disk_fitted, mem_fitted, rtol=0, atol=1e-8, equal_nan=True)
