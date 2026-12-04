"""Behavioural tests for iterative_search: running best, expansion, SE reporting, resume fingerprint."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflowsets import WorkflowSet, iterative_search
from py_yardstick import metric_set, rmse


@pytest.fixture
def tiny_reg():
    rng = np.random.default_rng(0)
    n = 40
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1.5 * x1 - 0.8 * x2 + 0.2 * x3 + rng.standard_normal(n) * 0.15
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def _model():
    return linear_reg().set_engine("sklearn").set_mode("regression")


def test_iterative_search_max_rounds_reason_is_exact(tiny_reg):
    """Two rounds < default patience, so the only stop is the round cap.

    convergence_threshold=0.0 disables the "tiny improvement" stop: a round
    would need a relative improvement in [0, 0) to count as converged, which
    is empty, so it never converges on improvement.
    """
    result = iterative_search(
        tiny_reg,
        formulas=["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"],
        models=[_model()],
        resamples=vfold_cv(tiny_reg, v=2),
        metrics=metric_set(rmse),
        max_rounds=2,
        convergence_threshold=0.0,
        candidate_policy="pool_only",
        max_new_formulas=1,
        n_jobs=1,
    )
    assert result.convergence_reason == "max_rounds"
    assert len(result.round_metrics) == 2
    assert result.state.current_round == 2


def test_iterative_search_candidate_fn_records_real_formulas(tiny_reg):
    def candidate_fn(state, round_idx):
        if round_idx > 1:
            return None
        return WorkflowSet.from_cross(formulas=["y ~ x1", "y ~ x1 + x2"], models=[_model()])

    result = iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[_model()],
        resamples=vfold_cv(tiny_reg, v=2),
        metrics=metric_set(rmse),
        max_rounds=2,
        candidate_fn=candidate_fn,
        n_jobs=1,
    )
    assert "formula" not in result.state.formulas_tried
    assert set(result.state.formulas_tried) == {"y ~ x1", "y ~ x1 + x2"}
    assert sorted(result.formulas_by_round[0]) == ["y ~ x1", "y ~ x1 + x2"]
    assert result.best_formula in {"y ~ x1", "y ~ x1 + x2"}
    assert result.best_wflow_id.startswith("r1_")


_REFINERY_CSV = Path(__file__).resolve().parents[2] / "_md" / "__data" / "refinery_margins.csv"
_TARGET = "urals_cracking_med"
_PREDICTORS = [
    "brent",
    "dubai",
    "wti",
    "refinery_kbd",
    "brent_cracking_nw_europe",
    "es_sider_cracking_med",
    "dubai_cracking_singapore",
    "tapis_hydroskimming_singapore",
    "x50_50_hls_lls_cracking_usgc",
    "bakken_coking_usmc",
]


def _algeria():
    if not _REFINERY_CSV.exists():
        pytest.skip("refinery_margins.csv not available")
    df = pd.read_csv(_REFINERY_CSV)
    return df[df["country"] == "Algeria"][[_TARGET] + _PREDICTORS].reset_index(drop=True)


@pytest.fixture(scope="module")
def refinery_search():
    df = _algeria()
    assert len(df) == 192 and not df.isna().any().any()
    return iterative_search(
        df,
        formulas=[f"{_TARGET} ~ {p}" for p in ("brent", "wti", "refinery_kbd", "dubai")],
        models=[_model()],
        resamples=vfold_cv(df, v=5, seed=42),
        metrics=metric_set(rmse),
        primary_metric="rmse",
        max_rounds=3,
        max_new_formulas=6,
        candidate_policy="shortlist_expand",
        n_jobs=1,
    )


def _terms(formula):
    return set(t.strip() for t in formula.split("~", 1)[1].split("+"))


def test_real_data_returned_score_is_min_of_round_history(refinery_search):
    history = refinery_search.state.best_metric_history
    assert len(history) == 3
    assert refinery_search.state.best_metric() == pytest.approx(min(history))
    assert refinery_search.best_score == pytest.approx(min(history))


def test_real_data_formulas_tried_has_no_placeholder(refinery_search):
    assert "formula" not in refinery_search.state.formulas_tried
    assert all("~" in f for f in refinery_search.state.formulas_tried)
    for batch in refinery_search.formulas_by_round:
        assert "formula" not in batch


def test_real_data_best_formula_is_best_across_all_rounds(refinery_search):
    allm = pd.concat(refinery_search.round_metrics, ignore_index=True)
    scores = allm[allm["metric"] == "rmse"].groupby("formula")["mean"].mean()
    assert refinery_search.best_formula == scores.idxmin()
    assert refinery_search.best_score == pytest.approx(scores.min())
    assert refinery_search.best_wflow_id.startswith(f"r{refinery_search.best_round}_")


def test_real_data_round3_expands_from_round2_best(refinery_search):
    assert len(refinery_search.formulas_by_round) == 3
    first_two = pd.concat(refinery_search.round_metrics[:2], ignore_index=True)
    first_two = first_two[first_two["metric"] == "rmse"]
    best2 = first_two.groupby("formula")["mean"].mean().idxmin()
    base = _terms(best2)
    for cand in refinery_search.formulas_by_round[2]:
        terms = _terms(cand)
        assert (len(terms - base), len(base - terms)) in {(1, 0), (0, 1)}, (best2, cand)


def test_real_data_results_report_best_se_and_score_table(refinery_search):
    result = refinery_search
    table = result.score_table
    assert {"wflow_id", "formula", "round", "mean", "std_err", "n"} <= set(table.columns)
    assert len(table) == sum(
        m.loc[m["metric"] == "rmse", "wflow_id"].nunique() for m in result.round_metrics
    )
    best_row = table.loc[table["wflow_id"] == result.best_wflow_id].iloc[0]
    assert result.best_se == pytest.approx(best_row["std_err"])
    assert result.best_se > 0
    within = table[
        (table["mean"] <= result.best_score + result.best_se)
        & (table["wflow_id"] != result.best_wflow_id)
    ]
    assert result.n_near_ties == len(within)


def _resume_pair(df, folds1, folds2, state_path, df2=None, **kw):
    common = dict(
        formulas=["y ~ x1", "y ~ x2"],
        models=[_model()],
        metrics=metric_set(rmse),
        max_rounds=1,
        state_path=state_path,
        n_jobs=1,
    )
    iterative_search(df, resamples=folds1, **common)
    return iterative_search(df if df2 is None else df2, resamples=folds2, **common, **kw)


def test_resume_same_data_and_folds_does_not_warn(tiny_reg, tmp_path):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _resume_pair(
            tiny_reg,
            vfold_cv(tiny_reg, v=3, seed=1),
            vfold_cv(tiny_reg, v=3, seed=1),
            str(tmp_path / "s.json"),
        )
    assert not [w for w in rec if "fingerprint" in str(w.message)]


def test_resume_with_different_fold_seed_warns(tiny_reg, tmp_path):
    with pytest.warns(UserWarning, match="fingerprint"):
        _resume_pair(
            tiny_reg,
            vfold_cv(tiny_reg, v=3, seed=1),
            vfold_cv(tiny_reg, v=3, seed=2),
            str(tmp_path / "s.json"),
        )


def test_resume_with_changed_data_can_raise(tiny_reg, tmp_path):
    changed = tiny_reg.iloc[:30].reset_index(drop=True)
    with pytest.raises(ValueError, match="n_rows"):
        _resume_pair(
            tiny_reg,
            vfold_cv(tiny_reg, v=3, seed=1),
            vfold_cv(changed, v=3, seed=1),
            str(tmp_path / "s.json"),
            df2=changed,
            on_fingerprint_mismatch="raise",
        )


def test_fingerprint_is_saved_in_state_file(tiny_reg, tmp_path):
    path = str(tmp_path / "s.json")
    iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[_model()],
        resamples=vfold_cv(tiny_reg, v=3, seed=1),
        metrics=metric_set(rmse),
        max_rounds=1,
        state_path=path,
        n_jobs=1,
    )
    with open(path, encoding="utf-8") as fh:
        fp = json.load(fh)["fingerprint"]
    assert fp["n_rows"] == len(tiny_reg)
    assert fp["n_splits"] == 3
    assert fp["data_hash"] and fp["resample_hash"]


def test_invalid_on_fingerprint_mismatch_rejected(tiny_reg):
    with pytest.raises(ValueError, match="on_fingerprint_mismatch"):
        iterative_search(
            tiny_reg,
            formulas=["y ~ x1"],
            models=[_model()],
            resamples=vfold_cv(tiny_reg, v=3, seed=1),
            on_fingerprint_mismatch="sometimes",
        )


def test_real_data_resume_on_changed_data_warns(tmp_path):
    df = _algeria()
    small = df.iloc[:156].reset_index(drop=True)
    common = dict(
        formulas=[f"{_TARGET} ~ {p}" for p in ("brent", "wti", "refinery_kbd", "dubai")],
        models=[_model()],
        metrics=metric_set(rmse),
        max_new_formulas=6,
        n_jobs=1,
        state_path=str(tmp_path / "s.json"),
    )
    iterative_search(small, resamples=vfold_cv(small, v=5, seed=42), max_rounds=2, **common)
    with pytest.warns(UserWarning, match=r"fingerprint.*n_rows"):
        iterative_search(df, resamples=vfold_cv(df, v=5, seed=42), max_rounds=1, **common)
