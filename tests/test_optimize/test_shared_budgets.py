"""Shared budgets across nested groups (acceptance criteria 35-37)."""

import numpy as np
import pandas as pd
import pytest

from py_optimize import optimize_inputs, optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow


def _positive_slope_groups():
    """Two noiseless lines. Group A is steeper than group B.

    Each group's own box is ``spend`` in ``[0, 10]``, so an independent search
    would spend 10 in both groups (sum 20). A shared cap of 10 has to bind.
    The objective is the unweighted mean of the two predictions, so the
    steeper group may take more of that budget. Equal shares are not required.
    """
    frames = []
    for store, slope in (("A", 2.0), ("B", 1.0)):
        spend = np.linspace(0.0, 10.0, 40)
        frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
    data = pd.concat(frames, ignore_index=True)
    return (
        workflow()
        .add_formula("y ~ spend")
        .add_model(linear_reg())
        .fit_nested(data, group_col="store", min_group_size=30)
    )


def test_shared_spend_cap_sums_to_budget():
    fit = _positive_slope_groups()
    result = optimize_shared(
        fit,
        baseline={"spend": 0.0},
        decision_vars={"spend": (0.0, 10.0)},
        shared_constraints=[{"coef": {"spend": 1.0}, "ub": 10.0}],
        objective="maximize",
        seed=1,
    )
    assert set(result.best_inputs) == {"A", "B"}
    spends = {group: float(result.best_inputs[group]["spend"]) for group in ("A", "B")}
    total = spends["A"] + spends["B"]
    assert total == pytest.approx(10.0, abs=1e-2)
    # Winner-take-all is allowed. A fairness split would give the groups equal
    # spend; the steeper slope must receive at least as much as the shallower one.
    assert spends["A"] > spends["B"]
    by_spend = result.by_group.loc[result.by_group["variable"] == "spend", "value"]
    assert float(by_spend.sum()) == pytest.approx(10.0, abs=1e-2)


def test_optimize_inputs_single_group_ignores_other_group():
    fit = _positive_slope_groups()
    result = optimize_inputs(
        fit,
        baseline={"spend": 0.0},
        decision_vars={"spend": (0.0, 10.0)},
        objective="maximize",
        group="A",
        seed=1,
    )
    assert result.best_inputs["spend"] == pytest.approx(10.0, abs=1e-2)
    assert result.by_group is None


def test_non_nested_fit_raises(quadratic_fit):
    with pytest.raises(ValueError, match="nested"):
        optimize_shared(
            quadratic_fit,
            baseline={"x": 0.0, "z": 0.0},
            decision_vars={"x": (-1.0, 1.0)},
            shared_constraints=[{"coef": {"x": 1.0}, "ub": 1.0}],
        )


def test_shared_target_hit_within_tolerance_converges_without_solver_success():
    """optimize_shared gated target convergence on the solver flag; optimize_inputs
    and optimize_path count a hit within TARGET_TOLERANCE as met (design call G2)."""
    from py_optimize.search import TARGET_TOLERANCE

    fit = _positive_slope_groups()
    result = optimize_shared(
        fit,
        baseline={"spend": 0.0},
        decision_vars={"spend": (0.0, 10.0)},
        shared_constraints=[{"coef": {"spend": 1.0}, "ub": 10.0}],
        objective="target",
        target=5.0,
        seed=1,
        max_evals=50,
        n_starts=1,
    )
    assert result.solver_success is False
    # The top line is NaN (A3-02); the shared mean the target is judged on is logged.
    best = result.history.loc[result.history["feasible"], "predicted"]
    assert (best - 5.0).abs().min() <= TARGET_TOLERANCE * 5.0
    assert result.converged is True
