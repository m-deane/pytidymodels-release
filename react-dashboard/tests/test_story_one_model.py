"""A story describes one model of a run, names only real input columns as
drivers, and reads the outcome and model type from the stored result.

Before: ``create-from-job`` took no model, so the coefficient rows of every
model of the run were ranked together (an ARIMA ``sigma2`` came out as the top
"driver" and each shared predictor appeared twice); the outcome was read only
from the in-memory job store, so a reopened run was described as
"This Unknown Model model predicts target".
"""

import asyncio
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import api.routes.story as story_mod
from api.routes.story import (
    StoryFromJobRequest,
    _is_parameter_term,
    _scope_results_to_model,
    create_story_from_job,
    get_feature_importance,
    get_model_mechanism,
    get_story_summary,
)
from config import settings

FORMULA = "refinery_kbd ~ brent + dubai"


def _coef(model_id, model, variable, value, group="global"):
    return {
        "variable": variable,
        "coefficient": value,
        "p_value": 0.01,
        "model": model,
        "group": group,
        "wflow_id": model_id,
        "model_id": model_id,
    }


def _stat(model_id, model, metric, value, split=""):
    return {
        "split": split,
        "metric": metric,
        "value": value,
        "model": model,
        "group": "global",
        "wflow_id": model_id,
        "model_id": model_id,
    }


def _two_model_results(data_file, with_identity=True):
    coefficients = [
        _coef("f1_linear_reg", "linear_reg", "Intercept", 629.6),
        _coef("f1_linear_reg", "linear_reg", "brent", -3.0),
        _coef("f1_linear_reg", "linear_reg", "dubai", 1.5),
        _coef("f1_arima_reg", "arima_reg", "intercept", 480.0),
        _coef("f1_arima_reg", "arima_reg", "brent", -0.2),
        _coef("f1_arima_reg", "arima_reg", "dubai", 0.9),
        _coef("f1_arima_reg", "arima_reg", "ar.L1", 0.7),
        _coef("f1_arima_reg", "arima_reg", "ma.S.L12", 0.1),
        _coef("f1_arima_reg", "arima_reg", "sigma2", 9000.0),
    ]
    stats = []
    for model_id, model in (("f1_linear_reg", "linear_reg"), ("f1_arima_reg", "arima_reg")):
        row = _stat(model_id, model, "rmse", 10.0, split="train")
        if not with_identity:
            row["model"] = None
        stats.append(row)
        if with_identity:
            stats.append(_stat(model_id, model, "formula", FORMULA))
            stats.append(_stat(model_id, model, "model_type", model))
    if not with_identity:
        for row in coefficients:
            row["model"] = None
    return {
        "status": "completed",
        "outputs": [],
        "coefficients": coefficients,
        "stats": stats,
        "model_stats": None,
        "metadata": {"data_file": data_file, "group_column": None},
    }


@pytest.fixture
def stored_run(tmp_path, monkeypatch):
    """Write a result file and its dataset; return ``make(with_identity) -> job_id``."""
    results_dir = tmp_path / "results"
    upload_dir = tmp_path / "uploads"
    results_dir.mkdir()
    upload_dir.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(story_mod, "_stories", {})

    def make(with_identity=True):
        file_id = str(uuid.uuid4())
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(
            {
                "refinery_kbd": rng.normal(500, 50, 60),
                "brent": rng.normal(70, 10, 60),
                "dubai": rng.normal(68, 10, 60),
            }
        )
        frame.to_csv(upload_dir / f"{file_id}.csv", index=False)
        job_id = str(uuid.uuid4())
        (results_dir / f"{job_id}.json").write_text(
            json.dumps(_two_model_results(f"{file_id}.csv", with_identity))
        )
        return job_id

    return make


def _story(job_id, **kwargs):
    result = create_story_from_job(StoryFromJobRequest(job_id=job_id, **kwargs))
    summary = asyncio.run(get_story_summary(result.story_id))
    features = asyncio.run(get_feature_importance(result.story_id, 10))
    return result.story_id, summary, [f.feature for f in features]


@pytest.mark.parametrize(
    "term",
    [
        "Intercept",
        "(Intercept)",
        "intercept",
        "const",
        "drift",
        "sigma2",
        "ar.L1",
        "ma.L2",
        "ar.S.L12",
        "ma.S.L12",
        "smoothing_level",
        "damping_trend",
        "initial_level",
        "alpha[1]",
        "omega",
        "hyperparam_seasonal_period",
    ],
)
def test_parameter_terms_are_recognised(term):
    assert _is_parameter_term(term)


@pytest.mark.parametrize(
    "column", ["brent", "brent_cracking_nw_europe", "ar_spread", "sigma_index", "margin", "alpha"]
)
def test_input_columns_are_not_parameter_terms(column):
    assert not _is_parameter_term(column)


def test_story_uses_only_the_requested_models_rows(stored_run):
    job_id = stored_run()
    _, summary, features = _story(job_id, model_id="f1_arima_reg")

    assert summary.model_id == "f1_arima_reg"
    assert summary.model_type == "arima_reg"
    # Each predictor once (not once per model), and no model parameter.
    assert sorted(features) == ["brent", "dubai"]
    assert sorted(summary.key_drivers) == ["brent", "dubai"]
    # The ARIMA model's own ranking: dubai (0.9) ahead of brent (-0.2).
    assert summary.key_drivers[0] == "dubai"

    _, linear, linear_features = _story(job_id, model_id="f1_linear_reg")
    assert linear.model_type == "linear_reg"
    assert linear.key_drivers[0] == "brent"
    assert sorted(linear_features) == ["brent", "dubai"]


def test_story_without_a_model_describes_the_first_model_only(stored_run):
    _, summary, features = _story(stored_run())
    assert summary.model_id == "f1_linear_reg"
    assert sorted(features) == ["brent", "dubai"]


def test_outcome_and_model_type_come_from_the_stored_result(stored_run):
    # No entry in the in-memory job store: the run was reopened after a restart.
    story_id, summary, _ = _story(stored_run(), model_id="f1_arima_reg")
    assert summary.target == "refinery_kbd"
    assert summary.notices == []
    assert "arima_reg model predicts refinery_kbd" in summary.executive_summary
    assert "Unknown Model" not in summary.executive_summary
    mechanism = asyncio.run(get_model_mechanism(story_id))
    assert "Unknown Model" not in mechanism["mechanism"]
    assert "predicts refinery_kbd" in mechanism["mechanism"]


def test_unresolved_outcome_and_model_type_become_notices(stored_run):
    story_id, summary, _ = _story(stored_run(with_identity=False), model_id="f1_arima_reg")
    assert summary.target is None
    assert summary.model_type is None
    assert len(summary.notices) == 2
    assert "outcome column" in summary.notices[0]
    text = summary.executive_summary + asyncio.run(get_model_mechanism(story_id))["mechanism"]
    assert "Unknown Model" not in text
    assert "predicts target" not in text
    assert "This model predicts the outcome" in text


def test_unknown_model_is_refused(stored_run):
    with pytest.raises(HTTPException) as excinfo:
        create_story_from_job(StoryFromJobRequest(job_id=stored_run(), model_id="nope"))
    assert excinfo.value.status_code == 404


def test_group_scope_prefers_the_groups_own_rows_then_the_pooled_rows():
    rows = [
        _coef("m", "linear_reg", "x", 1.0, group="A"),
        _coef("m", "linear_reg", "x", 2.0, group="B"),
        _coef("other", "linear_reg", "x", 9.0, group="A"),
    ]
    scoped, model_id = _scope_results_to_model({"coefficients": rows}, "m", "B")
    assert model_id == "m"
    assert [r["coefficient"] for r in scoped["coefficients"]] == [2.0]

    pooled = [_coef("m", "linear_reg", "x", 3.0, group="global")]
    scoped, _ = _scope_results_to_model({"coefficients": pooled}, "m", "B")
    assert [r["coefficient"] for r in scoped["coefficients"]] == [3.0]


def test_model_ids_are_listed_once_in_stored_order():
    from api.routes.story import _result_model_ids

    rows = [{"model_id": f"m{i % 3}"} for i in range(9)] + [{"wflow_id": "w"}]
    assert _result_model_ids({"stats": rows}) == ["m0", "m1", "m2", "w"]
