"""Integration tests for py_workflowsets.iterative_search (FEAT-ITER)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflows import IterationState
from py_workflowsets import IterativeSearchResults, WorkflowSet, iterative_search
from py_yardstick import mae, metric_set, rmse


@pytest.fixture
def tiny_reg():
    rng = np.random.default_rng(0)
    n = 40
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 1.5 * x1 - 0.8 * x2 + 0.2 * x3 + rng.standard_normal(n) * 0.15
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def test_iterative_search_multi_round(tiny_reg, tmp_path):
    folds = vfold_cv(tiny_reg, v=2)
    models = [linear_reg().set_engine("sklearn").set_mode("regression")]
    formulas = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"]
    state_path = str(tmp_path / "search.json")

    result = iterative_search(
        tiny_reg,
        formulas=formulas,
        models=models,
        resamples=folds,
        metrics=metric_set(rmse, mae),
        primary_metric="rmse",
        minimize=True,
        max_rounds=2,
        top_n=3,
        # threshold 0.0 disables the "tiny improvement" stop: a round must
        # improve by a *negative* relative amount to count as converged, which
        # cannot happen, so the only remaining stops are patience / max_rounds.
        convergence_threshold=0.0,
        state_path=state_path,
        candidate_policy="pool_only",
        max_new_formulas=2,
        n_jobs=1,
    )

    assert isinstance(result, IterativeSearchResults)
    assert result.state.current_round >= 1
    assert result.best_wflow_id is not None
    assert len(result.round_metrics) >= 1
    # 2 rounds < default patience (2 consecutive non-improving rounds needed),
    # and pool_only has a candidate left for round 2, so the loop must run to
    # the round cap.
    assert result.convergence_reason == "max_rounds"
    assert len(result.round_metrics) == 2
    assert result.state.current_round == 2
    assert IterationState.load(state_path).current_round == result.state.current_round


def test_iterative_search_resume_skips_tried(tiny_reg, tmp_path):
    folds = vfold_cv(tiny_reg, v=2)
    models = [linear_reg().set_engine("sklearn").set_mode("regression")]
    formulas = ["y ~ x1", "y ~ x1 + x2", "y ~ x2 + x3"]
    state_path = str(tmp_path / "resume.json")

    first = iterative_search(
        tiny_reg,
        formulas=formulas[:1],
        models=models,
        resamples=folds,
        metrics=metric_set(rmse),
        max_rounds=1,
        state_path=state_path,
        candidate_policy="pool_only",
        max_new_formulas=1,
        n_jobs=1,
    )
    tried_after_first = set(first.state.formulas_tried)
    assert "y ~ x1" in tried_after_first or any("x1" in f for f in tried_after_first)

    second = iterative_search(
        tiny_reg,
        formulas=formulas,
        models=models,
        resamples=folds,
        metrics=metric_set(rmse),
        max_rounds=1,
        state_path=state_path,
        candidate_policy="pool_only",
        max_new_formulas=2,
        n_jobs=1,
    )
    # New round should not re-list only the already-tried pool member as sole formula
    # when unused formulas remain.
    assert second.state.current_round >= first.state.current_round
    for batch in second.formulas_by_round:
        assert "y ~ x1" not in batch or len(batch) > 1 or set(batch) - tried_after_first


def test_iterative_search_candidate_fn_hook(tiny_reg):
    folds = vfold_cv(tiny_reg, v=2)
    model = linear_reg().set_engine("sklearn").set_mode("regression")
    calls = []

    def candidate_fn(state, round_idx):
        calls.append(round_idx)
        if round_idx > 1:
            return None
        return WorkflowSet.from_cross(formulas=["y ~ x1"], models=[model])

    result = iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[model],
        resamples=folds,
        metrics=metric_set(rmse),
        max_rounds=3,
        candidate_fn=candidate_fn,
        n_jobs=1,
    )
    assert calls[0] == 1
    assert result.convergence_reason == "no_candidates"
    assert result.best_wflow_id is not None


def test_iterative_search_all_fail_raises(tiny_reg):
    folds = vfold_cv(tiny_reg, v=2)
    model = linear_reg().set_engine("sklearn").set_mode("regression")

    def bad_ws(_state, round_idx):
        if round_idx > 1:
            return None
        return WorkflowSet.from_cross(
            formulas=["y ~ definitely_missing_col"],
            models=[model],
        )

    with pytest.raises(RuntimeError, match="every round failed|empty"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iterative_search(
                tiny_reg,
                formulas=["y ~ definitely_missing_col"],
                models=[model],
                resamples=folds,
                metrics=metric_set(rmse),
                max_rounds=1,
                candidate_fn=bad_ws,
                n_jobs=1,
            )


def test_iterative_search_cancel_before_work_returns_cancelled(tiny_reg):
    folds = vfold_cv(tiny_reg, v=2)
    model = linear_reg().set_engine("sklearn").set_mode("regression")
    result = iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[model],
        resamples=folds,
        metrics=metric_set(rmse),
        max_rounds=3,
        cancel_check=lambda: True,
        n_jobs=1,
    )
    assert result.convergence_reason == "cancelled"
    assert result.round_metrics == []
    assert result.best_wflow_id is None


def test_iterative_search_shortlist_expand_produces_candidates(tiny_reg):
    folds = vfold_cv(tiny_reg, v=2)
    model = linear_reg().set_engine("sklearn").set_mode("regression")
    result = iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[model],
        resamples=folds,
        metrics=metric_set(rmse),
        max_rounds=2,
        candidate_policy="shortlist_expand",
        max_new_formulas=4,
        convergence_threshold=0.0,
        n_jobs=1,
    )
    assert result.state.current_round >= 1
    assert result.best_wflow_id is not None


def test_iterative_search_candidate_fn_records_real_formulas(tiny_reg):
    folds = vfold_cv(tiny_reg, v=2)
    model = linear_reg().set_engine("sklearn").set_mode("regression")

    def candidate_fn(state, round_idx):
        if round_idx > 1:
            return None
        return WorkflowSet.from_cross(formulas=["y ~ x1", "y ~ x1 + x2"], models=[model])

    result = iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[model],
        resamples=folds,
        metrics=metric_set(rmse),
        max_rounds=2,
        candidate_fn=candidate_fn,
        n_jobs=1,
    )
    assert "formula" not in result.state.formulas_tried
    assert set(result.state.formulas_tried) == {"y ~ x1", "y ~ x1 + x2"}
    assert sorted(result.formulas_by_round[0]) == ["y ~ x1", "y ~ x1 + x2"]
    assert result.best_formula in {"y ~ x1", "y ~ x1 + x2"}
    # ids carry the round so they are unambiguous across rounds
    assert result.best_wflow_id.startswith("r1_")


# ---------------------------------------------------------------------------
# Real-data behavioural tests (F-14 / F-15 / F-16)
# ---------------------------------------------------------------------------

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


@pytest.fixture(scope="module")
def refinery_search():
    """Run the real-data search once: Algeria slice, seed 42, 3 rounds."""
    if not _REFINERY_CSV.exists():
        pytest.skip("refinery_margins.csv not available")
    df = pd.read_csv(_REFINERY_CSV)
    df = df[df["country"] == "Algeria"][[_TARGET] + _PREDICTORS].reset_index(drop=True)
    assert len(df) == 192 and not df.isna().any().any()
    folds = vfold_cv(df, v=5, seed=42)
    model = linear_reg().set_engine("sklearn").set_mode("regression")
    result = iterative_search(
        df,
        formulas=[f"{_TARGET} ~ {p}" for p in ("brent", "wti", "refinery_kbd", "dubai")],
        models=[model],
        resamples=folds,
        metrics=metric_set(rmse),
        primary_metric="rmse",
        max_rounds=3,
        max_new_formulas=6,
        candidate_policy="shortlist_expand",
        n_jobs=1,
    )
    return result


def _formula_scores(result):
    allm = pd.concat(result.round_metrics, ignore_index=True)
    allm = allm[allm["metric"] == "rmse"]
    return allm.groupby("formula")["mean"].mean()


def _terms(formula):
    return set(t.strip() for t in formula.split("~", 1)[1].split("+"))


def test_real_data_returned_score_is_min_of_round_history(refinery_search):
    result = refinery_search
    history = result.state.best_metric_history
    assert len(history) == 3
    assert result.state.best_metric() == pytest.approx(min(history))
    assert result.best_score == pytest.approx(min(history))
    assert result.convergence_reason != "converged" or len(history) < 3


def test_real_data_formulas_tried_has_no_placeholder(refinery_search):
    assert "formula" not in refinery_search.state.formulas_tried
    assert all("~" in f for f in refinery_search.state.formulas_tried)
    for batch in refinery_search.formulas_by_round:
        assert "formula" not in batch


def test_real_data_best_formula_is_best_across_all_rounds(refinery_search):
    result = refinery_search
    scores = _formula_scores(result)
    assert result.best_formula == scores.idxmin()
    assert result.best_score == pytest.approx(scores.min())
    # the id is traceable: its round prefix equals best_round
    assert result.best_wflow_id.startswith(f"r{result.best_round}_")


def test_real_data_round3_expands_from_round2_best(refinery_search):
    result = refinery_search
    assert len(result.formulas_by_round) == 3
    # best formula as of the end of round 2
    first_two = pd.concat(result.round_metrics[:2], ignore_index=True)
    first_two = first_two[first_two["metric"] == "rmse"]
    best2 = first_two.groupby("formula")["mean"].mean().idxmin()
    base = _terms(best2)
    for cand in result.formulas_by_round[2]:
        terms = _terms(cand)
        added = terms - base
        dropped = base - terms
        assert (len(added), len(dropped)) in {(1, 0), (0, 1)}, (best2, cand)


# ---------------------------------------------------------------------------
# SE reporting on results (SE spike, 2026-10-02: reporting only, no one-SE select)
# ---------------------------------------------------------------------------


def test_real_data_results_report_best_se_and_score_table(refinery_search):
    result = refinery_search
    table = result.score_table
    assert isinstance(table, pd.DataFrame)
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


# ---------------------------------------------------------------------------
# Resume fingerprint (resume spike, 2026-10-02)
# ---------------------------------------------------------------------------


def _resume_pair(df, folds1, folds2, state_path, **kw):
    model = linear_reg().set_engine("sklearn").set_mode("regression")
    common = dict(
        formulas=["y ~ x1", "y ~ x2"],
        models=[model],
        metrics=metric_set(rmse),
        max_rounds=1,
        state_path=state_path,
        n_jobs=1,
    )
    iterative_search(df, resamples=folds1, **common)
    return iterative_search(
        df if "df2" not in kw else kw.pop("df2"), resamples=folds2, **common, **kw
    )


def test_resume_same_data_and_folds_does_not_warn(tiny_reg, tmp_path):
    path = str(tmp_path / "s.json")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _resume_pair(
            tiny_reg, vfold_cv(tiny_reg, v=3, seed=1), vfold_cv(tiny_reg, v=3, seed=1), path
        )
    assert not [w for w in rec if "fingerprint" in str(w.message)]


def test_resume_with_different_fold_seed_warns(tiny_reg, tmp_path):
    path = str(tmp_path / "s.json")
    with pytest.warns(UserWarning, match="fingerprint"):
        _resume_pair(
            tiny_reg, vfold_cv(tiny_reg, v=3, seed=1), vfold_cv(tiny_reg, v=3, seed=2), path
        )


def test_resume_with_changed_data_can_raise(tiny_reg, tmp_path):
    path = str(tmp_path / "s.json")
    changed = tiny_reg.iloc[:30].reset_index(drop=True)
    with pytest.raises(ValueError, match="n_rows"):
        _resume_pair(
            tiny_reg,
            vfold_cv(tiny_reg, v=3, seed=1),
            vfold_cv(changed, v=3, seed=1),
            path,
            df2=changed,
            on_fingerprint_mismatch="raise",
        )


def test_fingerprint_is_saved_in_state_file(tiny_reg, tmp_path):
    import json

    path = str(tmp_path / "s.json")
    iterative_search(
        tiny_reg,
        formulas=["y ~ x1"],
        models=[linear_reg().set_engine("sklearn").set_mode("regression")],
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
            models=[linear_reg().set_engine("sklearn").set_mode("regression")],
            resamples=vfold_cv(tiny_reg, v=3, seed=1),
            on_fingerprint_mismatch="sometimes",
        )


def test_real_data_resume_on_changed_data_warns(tmp_path):
    """Spike repro: state saved on the first 156 Algeria months, resumed on all 192.

    Without the fingerprint the resumed search silently stopped with
    ``no_improvement`` and returned a 2-term round-2 formula, because the stored
    best score came from different folds over different rows.
    """
    if not _REFINERY_CSV.exists():
        pytest.skip("refinery_margins.csv not available")
    df = pd.read_csv(_REFINERY_CSV)
    df = df[df["country"] == "Algeria"][[_TARGET] + _PREDICTORS].reset_index(drop=True)
    small = df.iloc[:156].reset_index(drop=True)
    model = linear_reg().set_engine("sklearn").set_mode("regression")
    common = dict(
        formulas=[f"{_TARGET} ~ {p}" for p in ("brent", "wti", "refinery_kbd", "dubai")],
        models=[model],
        metrics=metric_set(rmse),
        max_new_formulas=6,
        n_jobs=1,
        state_path=str(tmp_path / "s.json"),
    )
    iterative_search(small, resamples=vfold_cv(small, v=5, seed=42), max_rounds=2, **common)
    with pytest.warns(UserWarning, match=r"fingerprint.*n_rows"):
        iterative_search(df, resamples=vfold_cv(df, v=5, seed=42), max_rounds=1, **common)
