"""Per-column scores of the Feature Selection results.

Each method's result carries the numbers its prepared step publishes for the
input columns (importances, coefficients, p-values, ranks, selection
frequencies, votes), with what they measure and how to read them. Real
``py_recipes`` steps on real numbers; a score is read, never made up.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402
from py_recipes import Recipe  # noqa: E402
from services import feature_selection_service as svc  # noqa: E402

FILE_ID = "fs_scores_fixture"
OUTCOME = "y"
CANDIDATES = ["x1", "x2", "x3", "noise_1", "noise_2", "x4_collinear"]

#: Steps read through the general attribute list: step -> (label, direction).
GENERAL = {
    "step_vif": ("vif", "lower"),
    "step_select_variance_threshold": ("variance", "higher"),
    "step_filter_anova": ("score", "higher"),
    "step_filter_rf_importance": ("score", "higher"),
    "step_filter_mutual_info": ("score", "higher"),
    "step_select_shap": ("score", "higher"),
    "step_select_permutation": ("score", "higher"),
}

#: Every step expected to return a score: step -> (label, direction).
EXPECTED = {
    **GENERAL,
    **{step: (label, direction) for step, (_, label, direction) in svc._STEP_SCORES.items()},
}

#: Parameters that keep the slow searches short; results stay real.
PARAMS = {
    "step_select_permutation": {"n_repeats": 3, "cv_folds": 3},
    "step_select_stability": {"n_bootstrap": 20},
    "step_select_consensus_boruta": {"n_runs": 3},
    "step_select_causal_impact": {"intervention_index": 120},
}

#: Steps whose own fallback (nothing selected, or the solver failed) publishes
#: NaN for every column.
FALLS_BACK = {"step_select_hsic_lasso"}

#: Steps that publish no single number per input column: step -> its sentence.
NO_SCORE = {
    "step_select_stepwise": svc._NO_SCORE_NOTE,
    "step_select_two_stage": svc._NO_SCORE_NOTE,
    "step_select_corr": svc._NO_SCORE_NOTE,
    "step_zv": svc._NO_SCORE_NOTE,
    "step_select_corr_cluster": "This step records each column's cluster, not a score.",
    "step_h_stat": "This step scores pairs of columns (interaction strength), not single columns.",
    "step_splitwise": "This step records a split decision per column, not a score.",
    "step_select_genetic_algorithm": (
        "This step searches over subsets; it publishes the chosen subset, not a column score."
    ),
}


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261115)
    n = 240
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "noise_1": rng.normal(size=n),
            "noise_2": rng.normal(size=n),
            "x4_collinear": x1 + rng.normal(0.0, 0.05, size=n),
            OUTCOME: 2.0 * x1 - 1.5 * x2 + 0.8 * x3 + rng.normal(0.0, 0.5, size=n),
        }
    )


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    upload_dir = tmp_path_factory.mktemp("uploads")
    previous = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = upload_dir
    data_routes._data_cache[FILE_ID] = _frame()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.pop(FILE_ID, None)
        settings.UPLOAD_DIR = previous


def _run(client, steps):
    """Results of ``steps``, run 20 per request (the route takes at most 25)."""
    results = {}
    for start in range(0, len(steps), 20):
        chunk = steps[start : start + 20]
        body = {
            "file_id": FILE_ID,
            "outcome": OUTCOME,
            "date_column": "date",
            "methods": [{"step": s, "params": PARAMS.get(s, {})} for s in chunk],
            "n_jobs": 4,
        }
        response = client.post("/api/feature-selection/run", json=body)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["candidate_columns"] == CANDIDATES
        results.update({r["step"]: r for r in payload["results"]})
    return results


RUNNABLE = {row["step"] for row in svc.list_feature_selection_steps() if row["runnable"]}
SCORED_HERE = sorted(step for step in EXPECTED if step in RUNNABLE)
MISSING_PACKAGE = sorted(step for step in EXPECTED if step not in RUNNABLE)
NO_SCORE_HERE = sorted(step for step in NO_SCORE if step in RUNNABLE)


@pytest.fixture(scope="module")
def scored(client):
    return _run(client, SCORED_HERE)


@pytest.fixture(scope="module")
def unscored(client):
    return _run(client, NO_SCORE_HERE)


def test_the_steps_left_out_here_only_lack_an_optional_package():
    for step in MISSING_PACKAGE:
        reason = svc._not_runnable_reason(step)
        assert reason and "optional package" in reason, (step, reason)


@pytest.mark.parametrize("step", SCORED_HERE)
def test_a_scored_method_returns_finite_scores_for_the_predictors(scored, step):
    result = scored[step]
    assert result["status"] == "ok", result["error"]
    scores = result["scores"]
    if step in FALLS_BACK and not scores:
        # The step itself fell back to keeping every column and published NaN
        # for each; the result says so instead of showing a number.
        assert any("fallback" in w or "keeping all" in w for w in result["warnings"])
        assert result["score_note"] == (
            "This step published no finite per-column {0} on this data.".format(EXPECTED[step][0])
        )
        assert result["score_label"] is None and sorted(result["kept"]) == sorted(CANDIDATES)
        return
    assert scores, "no score came back"
    assert set(scores) <= set(CANDIDATES)
    for column, value in scores.items():
        assert isinstance(value, float) and math.isfinite(value), (column, value)
    label, direction = EXPECTED[step]
    assert result["score_label"] == label
    assert result["score_direction"] == direction
    assert result["score_direction"] in ("higher", "lower", "magnitude", None)
    assert result["score_note"] is None
    # Every scored column is a candidate the method kept or dropped.
    assert set(scores) <= set(result["kept"]) | set(result["dropped"])


@pytest.mark.parametrize("step", [s for s in sorted(GENERAL) if s in RUNNABLE and "filter" in s])
def test_a_filter_keeps_its_rank_table_next_to_the_scores(scored, step):
    result = scored[step]
    table = result["score_table"]
    assert [row["variable"] for row in table] and {row["variable"] for row in table} == set(
        CANDIDATES
    )
    assert {row["variable"]: row["score"] for row in table} == result["scores"]
    assert {row["variable"] for row in table if row["selected"]} == set(result["kept"])


def _prepared(build):
    work = _frame()[CANDIDATES + [OUTCOME]]
    rec = build(Recipe(formula="{0} ~ .".format(OUTCOME), template=work))
    return rec.prep(work).prepared_steps[-1]


def _rounded(mapping):
    # Scores keep 6 significant figures (svc._score_number), not 6 decimals.
    return {str(k): float("{0:.6g}".format(float(v))) for k, v in mapping.items()}


def test_scores_equal_what_the_step_itself_publishes(scored):
    """Direct py_recipes calls on the same columns give the same numbers."""
    ridge = _prepared(lambda r: r.step_select_ridge(outcome=OUTCOME))
    assert scored["step_select_ridge"]["scores"] == _rounded(ridge._coefficients)

    granger = _prepared(lambda r: r.step_select_granger(outcome=OUTCOME))
    assert scored["step_select_granger"]["scores"] == _rounded(granger._pvalues)

    univariate = _prepared(lambda r: r.step_select_univariate(outcome=OUTCOME))
    assert scored["step_select_univariate"]["scores"] == _rounded(univariate._scores)

    monotonic = _prepared(lambda r: r.step_select_monotonic(outcome=OUTCOME))
    assert scored["step_select_monotonic"]["scores"] == _rounded(monotonic._monotonicity_scores)

    lasso = _prepared(lambda r: r.step_select_lasso(outcome=OUTCOME))
    expected = _rounded(dict(zip(lasso._candidate_columns, lasso._fitted_model.coef_)))
    assert scored["step_select_lasso"]["scores"] == expected
    # The lasso keeps the columns with the largest coefficients by size.
    kept = scored["step_select_lasso"]["kept"]
    dropped = scored["step_select_lasso"]["dropped"]
    assert kept and dropped
    assert min(abs(expected[c]) for c in kept) > max(abs(expected[c]) for c in dropped)

    pvalue = _prepared(lambda r: r.step_pvalue(outcome=OUTCOME))
    assert scored["step_pvalue"]["scores"] == _rounded(pvalue._adjusted_pvalues)


def test_scores_read_the_way_their_direction_says(scored):
    def strongest(step):
        result = scored[step]
        scores = result["scores"]
        direction = result["score_direction"]
        if direction == "lower":
            return min(scores, key=scores.get)
        if direction == "magnitude":
            return max(scores, key=lambda c: abs(scores[c]))
        return max(scores, key=scores.get)

    # The column each of these rates strongest is one it kept.
    for step in (
        "step_boruta",
        "step_rfe",
        "step_vip",
        "step_select_lasso",
        "step_select_granger",
        "step_select_stability",
        "step_select_probe",
        "step_select_elastic_net",
    ):
        assert strongest(step) in scored[step]["kept"], step
    # Ranks start at 1 and frequencies are shares of runs.
    assert min(scored["step_boruta"]["scores"].values()) == 1.0
    assert min(scored["step_rfe"]["scores"].values()) == 1.0
    assert all(0.0 <= v <= 1.0 for v in scored["step_select_stability"]["scores"].values())
    assert all(0.0 <= v <= 1.0 for v in scored["step_select_granger"]["scores"].values())


@pytest.mark.parametrize("step", NO_SCORE_HERE)
def test_a_method_without_a_score_says_so_in_one_sentence(unscored, step):
    result = unscored[step]
    assert result["status"] == "ok", result["error"]
    assert result["scores"] == {}
    assert result["score_label"] is None and result["score_direction"] is None
    assert result["score_table"] is None
    note = result["score_note"]
    assert note == NO_SCORE[step]
    assert note.endswith(".") and note.count(".") == 1


def test_a_failed_method_has_neither_scores_nor_a_note(client):
    result = _run(client, ["step_select_for_model"])["step_select_for_model"]
    assert result["status"] == "error"
    assert result["scores"] == {} and result["score_note"] is None


class _Prepped:
    def __init__(self, step):
        self.prepared_steps = [step]


class _Published:
    """Stands in for a prepared step: only the attributes it is given."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


def test_a_number_the_step_did_not_publish_is_never_filled_in():
    prepped = _Prepped(
        _Published(_importances={"x1": 0.4, "x2": float("nan"), "x3": float("inf"), "other": 1.0})
    )
    scores, label, direction = svc._extract_scores(prepped, CANDIDATES, "step_select_lofo")
    # NaN, inf and columns that are not candidates are left out, not replaced.
    assert scores == {"x1": 0.4}
    assert (label, direction) == ("LOFO importance", "higher")


def test_a_step_that_published_nothing_finite_gets_an_accurate_sentence():
    prepped = _Prepped(_Published(_hsic_scores={"x1": float("nan"), "x2": float("nan")}))
    scores, label, direction = svc._extract_scores(prepped, CANDIDATES, "step_select_hsic_lasso")
    assert (scores, label, direction) == ({}, None, None)
    assert svc._score_note("step_select_hsic_lasso", False) == (
        "This step published no finite per-column HSIC score on this data."
    )
    assert svc._score_note("step_select_hsic_lasso", True) is None


def test_readers_refuse_a_shape_they_cannot_align():
    # Coefficients that do not line up with the fitted columns are not guessed.
    model = _Published(coef_=np.array([1.0, 2.0]))
    step = _Published(_fitted_model=model, _candidate_columns=["x1", "x2", "x3"])
    assert svc._read_lasso(step) is None
    assert svc._read_sgl(_Published(coef_=np.array([]), _all_candidate_columns=[])) is None
    assert svc._read_desirability(_Published(desirability_=pd.DataFrame({"a": [1]}))) is None
    assert svc._extract_scores(_Prepped(step), CANDIDATES, "step_select_lasso") == ({}, None, None)


def test_every_scored_step_is_in_the_catalogue_and_has_a_plain_label():
    catalogue = {row["step"] for row in svc.list_feature_selection_steps()}
    for step, (attr, label, direction) in svc._STEP_SCORES.items():
        assert step in catalogue, step
        assert label and label == label.strip()
        assert direction in ("higher", "lower", "magnitude", None)
        assert not attr.startswith("@") or attr in svc._SCORE_READERS
    assert not set(svc._STEP_SCORES) & set(svc._SCORE_NOTES)
