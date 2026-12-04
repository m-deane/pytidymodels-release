"""serialize_tune_landscape() records each workflow's own Best / 1-SE pick and
keeps a parameter a workflow does not tune out of that workflow's rows.

Two real tune_grid runs on refinery_margins (Norway): linear_reg tuning
penalty + mixture and decision_tree tuning tree_depth, wrapped the way the
executor wraps per-workflow tuning (``_TuneResultsCollection``).

Before the fix:
* the landscape carried best/1-SE params of the first workflow only, with no
  workflow attached, so the Tuning chart starred every row that happened to
  share those values, in any workflow;
* after the workflows' metrics were concatenated, each row held NaN for the
  other workflow's parameters. ``iterrows()`` returned it as a Python float,
  which slipped past the ``np.floating`` NaN check and was stored (as null), so
  the chart plotted those rows at 0.
"""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.workflow_executor import (  # noqa: E402
    _TuneResultsCollection,
    serialize_tune_landscape,
)

from py_parsnip import decision_tree, linear_reg  # noqa: E402
from py_rsample import vfold_cv  # noqa: E402
from py_tune import tune, tune_grid  # noqa: E402
from py_workflows import workflow  # noqa: E402
from py_yardstick import mae, metric_set, rmse  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
REFINERY = REPO / "_md" / "__data" / "refinery_margins.csv"
FORMULA = "refinery_kbd ~ brent + dubai + wti + brent_cracking_nw_europe"
LR = "formula_1_linear_reg"
DT = "formula_1_decision_tree"


@pytest.fixture(scope="module")
def tuned():
    data = pd.read_csv(REFINERY, parse_dates=["date"])
    data = data[data["country"] == "Norway"].drop(columns=["country"]).reset_index(drop=True)
    data = data[["date", "refinery_kbd", "brent", "dubai", "wti", "brent_cracking_nw_europe"]]
    folds = vfold_cv(data, v=3, seed=1)
    metrics = metric_set(rmse, mae)

    lr_wf = (
        workflow()
        .add_formula(FORMULA)
        .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
    )
    lr_grid = pd.DataFrame(
        {"penalty": [0.001, 0.001, 1.0, 1.0], "mixture": [0.0, 1.0, 0.0, 1.0]}
    )
    lr = tune_grid(lr_wf, folds, grid=lr_grid, metrics=metrics)
    lr._wflow_id = LR

    dt_wf = workflow().add_formula(FORMULA).add_model(decision_tree(tree_depth=tune()))
    dt = tune_grid(dt_wf, folds, grid=pd.DataFrame({"tree_depth": [2, 4, 6]}), metrics=metrics)
    dt._wflow_id = DT

    landscape = serialize_tune_landscape(_TuneResultsCollection([lr, dt]), primary_metric="rmse")
    assert landscape is not None
    return {"lr": lr, "dt": dt, "landscape": landscape}


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def test_rows_carry_only_their_own_workflow_parameters(tuned):
    combos = tuned["landscape"]["combinations"]
    by_wflow = {}
    for combo in combos:
        assert not any(_is_missing(v) for v in combo["params"].values()), combo
        by_wflow.setdefault(combo["wflow_id"], []).append(combo)

    assert {frozenset(c["params"]) for c in by_wflow[LR]} == {frozenset({"penalty", "mixture"})}
    assert {frozenset(c["params"]) for c in by_wflow[DT]} == {frozenset({"tree_depth"})}
    # Integer hyperparameters come back as integers, not 2.0.
    assert sorted(c["params"]["tree_depth"] for c in by_wflow[DT]) == [2, 4, 6]
    assert all(isinstance(c["params"]["tree_depth"], int) for c in by_wflow[DT])


def test_each_workflow_records_its_own_best_and_one_se(tuned):
    landscape = tuned["landscape"]
    selections = {s["wflow_id"]: s for s in landscape["selections"]}
    assert set(selections) == {LR, DT}

    combos = landscape["combinations"]
    for wflow_id, tr in ((LR, tuned["lr"]), (DT, tuned["dt"])):
        own = [c for c in combos if c["wflow_id"] == wflow_id]
        lowest = min(own, key=lambda c: c["mean"])
        assert selections[wflow_id]["best_params"] == lowest["params"]

        expected_best = {k: v for k, v in tr.select_best(metric="rmse").items() if k in lowest["params"]}
        assert selections[wflow_id]["best_params"] == pytest.approx(expected_best)

        one_se = selections[wflow_id]["one_se_params"]
        assert one_se is not None
        assert any(c["params"] == one_se for c in own)


def test_top_level_pick_names_the_workflow_it_came_from(tuned):
    landscape = tuned["landscape"]
    first = landscape["selections"][0]
    assert landscape["best_wflow_id"] == LR == first["wflow_id"]
    assert landscape["one_se_wflow_id"] == LR
    assert landscape["best_params"] == first["best_params"]
    assert landscape["one_se_params"] == first["one_se_params"]
