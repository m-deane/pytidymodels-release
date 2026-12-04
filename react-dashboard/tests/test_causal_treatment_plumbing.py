"""Ultra-review 04-H4: treatment-column plumbing for causal models.

The causal engines (econml causal_forest + the 4 py_causal meta-learners)
require a binary column literally named ``treatment`` in the training data.
Before this fix the dashboard had no plumbing at all: the UI's
``treatment_col`` param crashed the factory with TypeError, and the models
only worked if the uploaded CSV happened to contain a column named exactly
``treatment``.

Covered here:
- ``_apply_treatment_column``: rename, binary validation, role conflicts,
  predictors-allowlist update, no-op without causal models.
- ``coerce_model_params`` strips treatment_col (factory never sees it).
- End-to-end: an s-learner fit through the real executor with a treatment
  column NOT named `treatment` (skipped if py_causal meta-learners are
  unavailable).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import (  # noqa: E402
    HAS_META_LEARNERS,
    WorkflowExecutor,
    coerce_model_params,
)


def _write_csv(tmp_path, n=120, treatment_name="W", treatment_values=None, name="data.csv"):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.uniform(0, 5, size=n),
        }
    )
    t = treatment_values if treatment_values is not None else rng.integers(0, 2, size=n)
    df[treatment_name] = t
    df["y"] = 2.0 + df["x1"] + 0.5 * df[treatment_name].astype(float) + rng.normal(
        scale=0.1, size=n
    )
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def _causal_config(treatment_col="W", model_type="slearner_reg", predictors=None):
    params = {}
    if treatment_col is not None:
        params["treatment_col"] = {"type": "fixed", "value": treatment_col}
    return {
        "column_roles": {
            "target": "y",
            "date": "date",
            "predictors": predictors if predictors is not None else ["x1", "x2"],
        },
        "recipes": [{"name": "formula", "formula": "", "steps": []}],
        "models": [
            {
                "name": "causal",
                "model_type": model_type,
                "engine": "py_causal" if model_type != "causal_forest" else "econml",
                "params": params,
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }


# ---------------------------------------------------------------------------
# Unit level: _apply_treatment_column (runs inside __init__)
# ---------------------------------------------------------------------------

class TestApplyTreatmentColumn:
    def test_renames_configured_column_to_treatment(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        ex = WorkflowExecutor(
            data_path=str(path), config=_causal_config("W"), results_dir=tmp_path
        )
        assert "treatment" in ex.data.columns
        assert "W" not in ex.data.columns
        assert set(pd.unique(ex.data["treatment"])) <= {0, 1}
        assert ex.data["treatment"].dtype.kind in "iu"

    def test_predictor_allowlist_updated(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        config = _causal_config("W", predictors=["x1", "x2", "W"])
        ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
        predictors = ex.config["column_roles"]["predictors"]
        assert "treatment" in predictors
        assert "W" not in predictors

    def test_treatment_added_to_declared_predictors_when_absent(self, tmp_path):
        # If the user declared predictors but not the treatment column, it must
        # still survive the allowlist restriction (the engine reads it from the
        # training frame and drops it from the covariates itself).
        path = _write_csv(tmp_path, treatment_name="W")
        ex = WorkflowExecutor(
            data_path=str(path), config=_causal_config("W"), results_dir=tmp_path
        )
        assert "treatment" in ex.config["column_roles"]["predictors"]

    def test_column_already_named_treatment_passes_through(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="treatment")
        ex = WorkflowExecutor(
            data_path=str(path),
            config=_causal_config("treatment"),
            results_dir=tmp_path,
        )
        assert "treatment" in ex.data.columns

    def test_legacy_csv_with_treatment_column_and_no_param(self, tmp_path):
        # Back-compat: no treatment_col configured but the data has `treatment`.
        path = _write_csv(tmp_path, treatment_name="treatment")
        ex = WorkflowExecutor(
            data_path=str(path), config=_causal_config(None), results_dir=tmp_path
        )
        assert "treatment" in ex.data.columns

    def test_missing_treatment_config_raises_clear_error(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        with pytest.raises(ValueError, match="treatment column"):
            WorkflowExecutor(
                data_path=str(path), config=_causal_config(None), results_dir=tmp_path
            )

    def test_unknown_column_raises(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        with pytest.raises(ValueError, match="not found"):
            WorkflowExecutor(
                data_path=str(path),
                config=_causal_config("nope"),
                results_dir=tmp_path,
            )

    def test_non_binary_treatment_raises(self, tmp_path):
        path = _write_csv(
            tmp_path, treatment_name="W", treatment_values=np.arange(120) % 3
        )
        with pytest.raises(ValueError, match="binary"):
            WorkflowExecutor(
                data_path=str(path), config=_causal_config("W"), results_dir=tmp_path
            )

    def test_conflicting_existing_treatment_column_raises(self, tmp_path):
        rng = np.random.default_rng(1)
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=60, freq="D"),
                "x1": rng.normal(size=60),
                "W": rng.integers(0, 2, size=60),
                "treatment": rng.normal(size=60),  # unrelated column
                "y": rng.normal(size=60),
            }
        )
        path = tmp_path / "conflict.csv"
        df.to_csv(path, index=False)
        with pytest.raises(ValueError, match="already contains"):
            WorkflowExecutor(
                data_path=str(path),
                config=_causal_config("W", predictors=["x1"]),
                results_dir=tmp_path,
            )

    def test_treatment_equal_to_target_raises(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        with pytest.raises(ValueError, match="target"):
            WorkflowExecutor(
                data_path=str(path), config=_causal_config("y"), results_dir=tmp_path
            )

    def test_conflicting_treatment_cols_across_models_raises(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        config = _causal_config("W")
        config["models"].append(
            {
                "name": "causal2",
                "model_type": "tlearner_reg",
                "engine": "py_causal",
                "params": {"treatment_col": {"type": "fixed", "value": "x1"}},
            }
        )
        with pytest.raises(ValueError, match="Conflicting"):
            WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)

    def test_noop_without_causal_models(self, tmp_path):
        path = _write_csv(tmp_path, treatment_name="W")
        config = _causal_config("W")
        config["models"] = [
            {
                "name": "lr",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {},
            }
        ]
        ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
        assert "W" in ex.data.columns
        assert "treatment" not in ex.data.columns


# ---------------------------------------------------------------------------
# coerce layer: treatment_col never reaches the factory
# ---------------------------------------------------------------------------

def test_causal_forest_factory_params_exclude_treatment_col():
    _, params, extra = coerce_model_params(
        "causal_forest",
        {"treatment_col": "W", "n_estimators": 50, "min_samples_leaf": 5},
    )
    assert "treatment_col" not in params
    assert params["n_estimators"] == 50
    assert extra == {}


# ---------------------------------------------------------------------------
# End-to-end: real executor fit with a renamed treatment column
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_META_LEARNERS, reason="py_causal meta-learners unavailable")
def test_slearner_end_to_end_with_custom_treatment_column(tmp_path):
    path = _write_csv(tmp_path, n=150, treatment_name="promo_flag")
    config = _causal_config("promo_flag", model_type="slearner_reg")
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    results = ex.execute()
    assert results.get("status") in ("completed", "completed_with_errors"), results.get(
        "workflow_errors"
    )
    assert results.get("status") == "completed", results.get("workflow_errors")
    outputs = results.get("outputs") or []
    assert outputs, "expected observation-level outputs from the s-learner fit"
