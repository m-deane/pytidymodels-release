"""Gap 9: ``SelectionRule`` gains ``pct_loss`` and ``desirability``.

R references:
* ``tune::select_by_pct_loss()`` -- the simplest candidate (by the user's
  ordering) whose percent loss against the best mean stays under ``limit``
  (default 2), never one more complex than the best.
* ``nestedtune::selection_rule("desirability", ...)`` /
  ``desirability2::select_best_desirability()`` -- per-candidate
  desirability over several metrics (and tuned parameters): each goal is a
  ``minimize``/``maximize`` ramp between ``low`` and ``high`` (a missing
  bound is set from the run being scored), raised to ``scale``; the overall
  desirability is the geometric mean, and the highest wins.

All tuning runs below are real ``tune_grid`` fits on small data.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import nested_resamples, vfold_cv
from py_tune import SelectionRule, nested_tune_grid, tune, tune_grid
from py_tune.selection import DesirabilityGoal, select_by_desirability
from py_workflows import workflow
from py_yardstick import mae, metric_set, r_squared, rmse

METRICS = metric_set(rmse, mae, r_squared)
GRID = pd.DataFrame(
    {
        "penalty": [0.001, 0.01, 0.1, 0.5, 1.0, 2.0],
        "mixture": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    }
)


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.5, size=n)
    return df


def _wf():
    return (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
    )


@pytest.fixture(scope="module")
def tuned(xy):
    folds = vfold_cv(xy, v=4, seed=3)
    return tune_grid(_wf(), folds, grid=GRID, metrics=METRICS)


def _summary(res):
    """Per-candidate means, wide by metric, joined to the grid (reference)."""
    m = res.metrics
    wide = m.groupby([".config", "metric"])["value"].mean().unstack("metric").reset_index()
    return res.grid.merge(wide, on=".config")


def _params(row):
    return {"penalty": row["penalty"], "mixture": row["mixture"]}


# ---------------------------------------------------------------------------
# select_by_pct_loss
# ---------------------------------------------------------------------------


def _ref_pct_loss(res, metric, maximize, order_by, desc, limit):
    s = _summary(res)
    best = s[metric].max() if maximize else s[metric].min()
    s["loss"] = (s[metric] - best).abs() / abs(best) * 100
    s = s.sort_values(order_by, ascending=[not d for d in desc], kind="mergesort")
    s = s.reset_index(drop=True)
    best_pos = int(np.flatnonzero(s["loss"].to_numpy() == 0)[0])
    s = s.iloc[: best_pos + 1]
    s = s[s["loss"] < limit]
    return _params(s.iloc[0])


@pytest.mark.parametrize("limit", [0.5, 2, 10, 50])
def test_pct_loss_matches_reference(tuned, limit):
    got = tuned.select_by_pct_loss("rmse", order_by=["penalty"], desc=[True], limit=limit)
    assert got == _ref_pct_loss(tuned, "rmse", False, ["penalty"], [True], limit)


def test_pct_loss_default_limit_is_two(tuned):
    assert tuned.select_by_pct_loss("rmse", order_by="penalty", desc=True) == (
        tuned.select_by_pct_loss("rmse", order_by="penalty", desc=True, limit=2)
    )


def test_pct_loss_larger_limit_is_simpler(tuned):
    """A larger penalty is simpler here; a looser limit never picks a smaller one."""
    picks = [
        tuned.select_by_pct_loss("rmse", order_by="penalty", desc=True, limit=lim)["penalty"]
        for lim in (0.1, 2, 20, 1000)
    ]
    assert picks == sorted(picks)
    assert picks[-1] == GRID["penalty"].max()
    best = tuned.select_best("rmse")
    # A tiny limit leaves only the best itself.
    assert tuned.select_by_pct_loss("rmse", order_by="penalty", desc=True, limit=1e-9) == best


def test_pct_loss_never_more_complex_than_best(tuned):
    """Ordering ascending (small penalty simpler): best sits first, so it is chosen."""
    s = _summary(tuned)
    got = tuned.select_by_pct_loss("rmse", order_by="penalty", desc=False, limit=1000)
    assert got["penalty"] <= s.loc[s["rmse"].idxmin(), "penalty"]


def test_pct_loss_maximize_metric(tuned):
    got = tuned.select_by_pct_loss("r_squared", order_by=["penalty"], desc=[True], limit=5)
    assert got == _ref_pct_loss(tuned, "r_squared", True, ["penalty"], [True], 5)


def test_pct_loss_validation(tuned):
    with pytest.raises(ValueError, match="order_by"):
        tuned.select_by_pct_loss("rmse", order_by=None)
    with pytest.raises(ValueError, match="not found"):
        tuned.select_by_pct_loss("rmse", order_by="nope")
    with pytest.raises(ValueError, match="limit"):
        tuned.select_by_pct_loss("rmse", order_by="penalty", limit=-1)
    with pytest.raises(ValueError, match="limit"):
        tuned.select_by_pct_loss("rmse", order_by="penalty", limit=float("nan"))
    with pytest.raises(ValueError, match="no candidate"):
        tuned.select_by_pct_loss("rmse", order_by="penalty", limit=0)


# ---------------------------------------------------------------------------
# SelectionRule("pct_loss")
# ---------------------------------------------------------------------------


def test_rule_pct_loss_select(tuned):
    rule = SelectionRule(
        "pct_loss", metric="rmse", order_by=["penalty"], descending=[True], limit=5
    )
    assert rule.select(tuned) == tuned.select_by_pct_loss(
        "rmse", order_by=["penalty"], desc=[True], limit=5
    )


def test_rule_pct_loss_default_limit(tuned):
    rule = SelectionRule("pct_loss", metric="rmse", order_by=["penalty"], descending=[True])
    assert rule.limit is None
    assert rule.select(tuned) == tuned.select_by_pct_loss(
        "rmse", order_by=["penalty"], desc=[True], limit=2
    )


def test_rule_pct_loss_validation():
    with pytest.raises(ValueError, match="rule"):
        SelectionRule("pct_loss")  # needs an ordering, as R does
    with pytest.raises(ValueError, match="limit"):
        SelectionRule("pct_loss", order_by=["penalty"], limit=-0.5)
    with pytest.raises(ValueError, match="limit"):
        SelectionRule("pct_loss", order_by=["penalty"], limit="2")
    with pytest.raises(ValueError, match="limit"):
        SelectionRule("one_std_err", order_by=["penalty"], limit=2)
    with pytest.raises(ValueError, match="limit"):
        SelectionRule("best", limit=2)
    with pytest.raises(ValueError, match="goals"):
        SelectionRule("pct_loss", order_by=["penalty"], goals={"rmse": "minimize"})


def test_rule_pct_loss_with_metric_keeps_limit():
    rule = SelectionRule("pct_loss", order_by=["penalty"], descending=[True], limit=7)
    filled = rule.with_metric("mae")
    assert filled.metric == "mae" and filled.limit == 7
    assert filled.order_by == rule.order_by and filled.descending == rule.descending


# ---------------------------------------------------------------------------
# desirability
# ---------------------------------------------------------------------------


def _ramp(x, low, high, goal, scale=1.0):
    if high == low:
        return np.ones_like(x)
    if goal == "maximize":
        d = (x - low) / (high - low)
    else:
        d = (high - x) / (high - low)
    return np.clip(d, 0.0, 1.0) ** scale


def test_desirability_matches_reference(tuned):
    goals = {
        "rmse": {"goal": "minimize"},
        "r_squared": {"goal": "maximize", "scale": 2.0},
        "penalty": {"goal": "maximize", "low": 0.0, "high": 2.0},
    }
    s = _summary(tuned)
    d = []
    for name, g in goals.items():
        x = s[name].to_numpy(dtype=float)
        low = g.get("low", x.min())
        high = g.get("high", x.max())
        d.append(_ramp(x, low, high, g["goal"], g.get("scale", 1.0)))
    overall = np.prod(np.vstack(d), axis=0) ** (1 / len(d))
    expected = _params(s.iloc[int(np.argmax(overall))])

    rule = SelectionRule("desirability", goals=goals)
    assert rule.select(tuned) == expected
    assert select_by_desirability(tuned, goals) == expected


def test_desirability_single_metric_equals_best(tuned):
    rule = SelectionRule("desirability", goals={"rmse": "minimize"})
    assert rule.select(tuned) == tuned.select_best("rmse")
    rule = SelectionRule("desirability", goals={"r_squared": "maximize"})
    assert rule.select(tuned) == tuned.select_best("r_squared")


def test_desirability_zero_kills_candidate(tuned):
    """A candidate outside a bound scores 0 overall, whatever its other goals say."""
    s = _summary(tuned)
    best_rmse = s["rmse"].min()
    # Only penalty >= 1 is acceptable at all; among those, the lowest rmse wins.
    goals = {
        "penalty": {"goal": "maximize", "low": 0.9, "high": 0.9000001},
        "rmse": {"goal": "minimize"},
    }
    got = select_by_desirability(tuned, goals)
    ok = s[s["penalty"] >= 0.9]
    assert got == _params(ok.loc[ok["rmse"].idxmin()])
    assert got["penalty"] >= 0.9
    assert ok["rmse"].min() >= best_rmse


def test_desirability_detail_table(tuned):
    table = select_by_desirability(tuned, {"rmse": "minimize", "mae": "minimize"}, details=True)
    assert {
        ".config",
        "penalty",
        "mixture",
        "rmse",
        "mae",
        ".d_rmse",
        ".d_mae",
        ".d_overall",
    } <= set(table.columns)
    assert table[".d_overall"].between(0, 1).all()
    assert table[".d_overall"].is_monotonic_decreasing
    np.testing.assert_allclose(
        table[".d_overall"], np.sqrt(table[".d_rmse"] * table[".d_mae"]), rtol=1e-12
    )


def test_desirability_goal_forms_are_equivalent():
    a = SelectionRule(
        "desirability", goals={"rmse": "minimize", "rsq": {"goal": "maximize", "low": 0.1}}
    )
    b = SelectionRule(
        "desirability",
        goals=[DesirabilityGoal("rmse", "minimize"), DesirabilityGoal("rsq", "maximize", low=0.1)],
    )
    assert a == b
    assert hash(a) == hash(b)
    rec = dataclasses.asdict(a)
    assert rec["rule"] == "desirability"
    assert rec["goals"][1] == {
        "name": "rsq",
        "goal": "maximize",
        "low": 0.1,
        "high": None,
        "scale": 1.0,
    }
    # replayable from its record
    replay = SelectionRule(**{**rec, "goals": [DesirabilityGoal(**g) for g in rec["goals"]]})
    assert replay == a
    replay2 = SelectionRule(**rec)  # list of dicts accepted too
    assert replay2 == a


def test_desirability_validation(tuned):
    with pytest.raises(ValueError, match="goals"):
        SelectionRule("desirability")
    with pytest.raises(ValueError, match="goals"):
        SelectionRule("desirability", goals={})
    with pytest.raises(ValueError, match="goal"):
        SelectionRule("desirability", goals={"rmse": "smallest"})
    with pytest.raises(ValueError, match="low"):
        SelectionRule("desirability", goals={"rmse": {"goal": "minimize", "low": 2, "high": 1}})
    with pytest.raises(ValueError, match="scale"):
        SelectionRule("desirability", goals={"rmse": {"goal": "minimize", "scale": 0}})
    with pytest.raises(ValueError, match="limit"):
        SelectionRule("desirability", goals={"rmse": "minimize"}, limit=2)
    with pytest.raises(ValueError, match="order_by"):
        SelectionRule("desirability", goals={"rmse": "minimize"}, order_by=["penalty"])
    with pytest.raises(ValueError, match="goals"):
        SelectionRule("best", goals={"rmse": "minimize"})
    with pytest.raises(ValueError, match="duplicate"):
        SelectionRule(
            "desirability",
            goals=[DesirabilityGoal("rmse", "minimize"), DesirabilityGoal("rmse", "maximize")],
        )
    with pytest.raises(ValueError, match="unknown_metric"):
        SelectionRule("desirability", goals={"unknown_metric": "minimize"}).select(tuned)


def test_desirability_with_metric_keeps_goals():
    rule = SelectionRule("desirability", goals={"rmse": "minimize"})
    assert rule.with_metric("rmse").goals == rule.goals


# ---------------------------------------------------------------------------
# Through the nested driver
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def design(xy):
    return nested_resamples(
        xy,
        vfold_cv,
        inside=vfold_cv,
        outside_args=dict(v=2, seed=11),
        inside_args=dict(v=3, seed=12),
    )


def test_nested_pct_loss(design):
    rule = SelectionRule("pct_loss", order_by=["penalty"], descending=[True], limit=10)
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, select=rule)
    for f in res.folds:
        assert f.selected == f.inner.select_by_pct_loss(
            "rmse", order_by=["penalty"], desc=[True], limit=10
        )
    rec = res.procedure["select"]
    assert rec["rule"] == "pct_loss" and rec["limit"] == 10 and rec["metric"] == "rmse"


def test_nested_desirability(design):
    goals = {"rmse": "minimize", "penalty": {"goal": "maximize", "low": 0.0, "high": 2.0}}
    rule = SelectionRule("desirability", goals=goals)
    res = nested_tune_grid(_wf(), design, grid=GRID, metrics=METRICS, select=rule)
    for f in res.folds:
        assert f.selected == select_by_desirability(f.inner, goals)
    assert res.procedure["select"]["rule"] == "desirability"
    assert len(res.procedure["select"]["goals"]) == 2


def test_existing_rules_unchanged(tuned):
    assert SelectionRule("best", metric="rmse").select(tuned) == tuned.select_best("rmse")
    rule = SelectionRule("one_std_err", metric="rmse", order_by=["penalty"], descending=[True])
    assert rule.select(tuned) == tuned.select_by_one_std_err(
        "rmse", order_by=["penalty"], desc=[True]
    )
    rec = dataclasses.asdict(SelectionRule("best"))
    assert rec["limit"] is None and rec["goals"] is None
