"""Regression tests for library gaps found while writing the optimisation textbook Part.

Each test names the chapter that found the gap. The fixture is the refinery
panel used by chapters 50 and 56-62, fitted with ``linear_reg``.
"""

import numpy as np
import pandas as pd
import pytest

from py_optimize import OptimizeResult, optimize_desirability, optimize_inputs
from py_optimize.optimize import _NOT_AFFINE
from py_parsnip import linear_reg
from py_workflows import workflow

FORMULA = "margin ~ crack + diff + heavy_share + light_share + throughput + cargoes + unit_mode"
BASELINE = {
    "crack": 18.0,
    "diff": 6.0,
    "heavy_share": 0.30,
    "light_share": 0.30,
    "throughput": 200.0,
    "cargoes": 5,
    "unit_mode": "max_gasoline",
}
DV_SLATE = {
    "heavy_share": (0.05, 0.55),
    "light_share": (0.20, 0.40),
    "throughput": (170.0, 240.0),
}
SLATE = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}


@pytest.fixture(scope="module")
def refinery_data():
    rng = np.random.default_rng(2026)
    n = 360
    refinery = np.repeat(["north", "coast", "inland"], n // 3)
    crack = rng.normal(18.0, 3.0, n)
    diff = rng.normal(6.0, 1.5, n)
    heavy = np.clip(0.30 - 0.03 * (crack - 18.0) + rng.normal(0, 0.05, n), 0.05, 0.55)
    light = rng.uniform(0.20, 0.40, n)
    throughput = rng.uniform(170.0, 240.0, n)
    cargoes = rng.integers(2, 9, n)
    unit_mode = rng.choice(["max_gasoline", "max_distillate"], n)
    gain = pd.Series(refinery).map({"north": 4.0, "coast": 6.0, "inland": 1.5}).to_numpy()
    distillate = (unit_mode == "max_distillate").astype(float)
    margin = (
        2.0
        + 0.55 * crack
        + 0.35 * diff * heavy / 0.3
        + gain * heavy
        + 1.5 * light
        + 0.03 * throughput
        - 0.0015 * (throughput - 215.0) ** 2
        - 0.12 * cargoes
        + 0.8 * distillate
        + rng.normal(0, 0.4, n)
    )
    sulphur = 6.0 + 28.0 * heavy + 0.015 * throughput + 1.5 * distillate + rng.normal(0, 0.5, n)
    return pd.DataFrame(
        {
            "refinery": refinery,
            "margin": margin,
            "sulphur": sulphur,
            "crack": crack,
            "diff": diff,
            "heavy_share": heavy,
            "light_share": light,
            "throughput": throughput,
            "cargoes": cargoes,
            "unit_mode": unit_mode,
        }
    )


@pytest.fixture(scope="module")
def margin_fit(refinery_data):
    return workflow().add_formula(FORMULA).add_model(linear_reg()).fit(refinery_data)


@pytest.fixture(scope="module")
def quad_fit(refinery_data):
    return (
        workflow()
        .add_formula(FORMULA + " + I(throughput**2)")
        .add_model(linear_reg())
        .fit(refinery_data)
    )


@pytest.fixture(scope="module")
def short_fit(refinery_data):
    return (
        workflow()
        .add_formula("margin ~ heavy_share + light_share + throughput + cargoes + unit_mode")
        .add_model(linear_reg())
        .fit(refinery_data)
    )


@pytest.fixture(scope="module")
def sulphur_fit(refinery_data):
    return (
        workflow()
        .add_formula("sulphur ~ heavy_share + light_share + throughput + unit_mode")
        .add_model(linear_reg())
        .fit(refinery_data)
    )


def _has(warnings, *fragments):
    return any(all(fragment in message for fragment in fragments) for message in warnings)


# ch50: the result docstring promised one history row per predict() call.
def test_history_docstring_matches_exact_path(margin_fit):
    result = optimize_inputs(margin_fit, BASELINE, {"throughput": (170.0, 240.0)})
    assert result.method == "linprog"
    assert len(result.history) == result.n_evals == 2
    doc = OptimizeResult.__doc__
    assert "one row per predict() evaluation" not in " ".join(doc.split())
    assert "scored candidate" in doc


# ch56: a baseline lever outside its bounds is projected before scoring.
def test_baseline_outside_bounds_warns(margin_fit):
    base = dict(BASELINE, throughput=260.0)
    result = optimize_inputs(margin_fit, base, {"throughput": (170.0, 240.0)})
    assert _has(result.warnings, "'throughput'", "260", "baseline_predicted")
    plain = optimize_inputs(margin_fit, BASELINE, {"throughput": (170.0, 240.0)})
    assert not _has(plain.warnings, "baseline_predicted")


def test_baseline_level_not_listed_warns(margin_fit):
    result = optimize_inputs(margin_fit, BASELINE, {"cargoes": [2, 4, 6]})
    assert _has(result.warnings, "'cargoes'", "5", "baseline_predicted")


# ch56: a level unseen in training made predict() fail silently, and the
# "not affine" warning blamed the wrong cause.
def test_unseen_level_reports_predict_failure(margin_fit):
    result = optimize_inputs(margin_fit, BASELINE, {"unit_mode": ["max_gasoline", "max_jet"]})
    assert result.best_inputs == {"unit_mode": "max_gasoline"}
    assert _NOT_AFFINE not in result.warnings
    assert _has(result.warnings, "predict() failed", "max_jet")


# ch56 / ch62: columns the fit never saw were accepted silently.
def test_fixed_column_not_in_training_data_warns(margin_fit):
    result = optimize_inputs(
        margin_fit, BASELINE, {"throughput": (170.0, 240.0)}, fixed={"crak": 14.0}
    )
    assert _has(result.warnings, "'crak'", "training data")


def test_decision_column_not_in_training_data_warns(margin_fit):
    result = optimize_inputs(margin_fit, BASELINE, {"blend_temp": (10.0, 30.0)})
    assert _has(result.warnings, "'blend_temp'", "training data")
    plain = optimize_inputs(margin_fit, BASELINE, {"throughput": (170.0, 240.0)})
    assert not _has(plain.warnings, "training data")


# ch57: with no feasible row, best() returned the best-objective infeasible row.
def test_least_violating_row_is_returned(margin_fit):
    tight = dict(SLATE, ub=0.10)
    result = optimize_inputs(margin_fit, BASELINE, DV_SLATE, constraints=[tight], seed=3)
    assert result.converged is False
    chosen = result.history.loc[
        (result.history["heavy_share"] == result.best_inputs["heavy_share"])
        & (result.history["light_share"] == result.best_inputs["light_share"])
        & (result.history["throughput"] == result.best_inputs["throughput"]),
        "violation",
    ]
    assert chosen.min() == pytest.approx(result.history["violation"].min())


# ch57: an infeasible linear problem was reported as "not affine".
def test_infeasible_linear_problem_names_the_cause(margin_fit):
    tight = dict(SLATE, ub=0.10)
    with pytest.raises(ValueError, match="no point inside the bounds"):
        optimize_inputs(margin_fit, BASELINE, DV_SLATE, constraints=[tight], method="linprog")
    result = optimize_inputs(margin_fit, BASELINE, DV_SLATE, constraints=[tight], seed=3)
    assert _NOT_AFFINE not in result.warnings
    assert _has(result.warnings, "no point inside the bounds")


# ch57: an infeasible baseline was used as the improvement reference silently.
def test_infeasible_baseline_warns(margin_fit):
    coker = {"coef": {"heavy_share": 240.0}, "ub": 60.0}
    result = optimize_inputs(
        margin_fit,
        BASELINE,
        {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40)},
        fixed={"throughput": 240.0},
        constraints=[coker],
    )
    assert _has(result.warnings, "baseline row violates")
    feasible = optimize_inputs(
        margin_fit, BASELINE, DV_SLATE, constraints=[SLATE], fixed=None, seed=0
    )
    assert not _has(feasible.warnings, "baseline row violates")


# ch58: a lever with one allowed value was blamed on a non-affine prediction.
def test_degenerate_lever_does_not_blame_prediction(margin_fit):
    result = optimize_inputs(
        margin_fit,
        BASELINE,
        {"throughput": (170.0, 240.0), "cargoes": (5, 5, "integer")},
        seed=1,
    )
    assert _NOT_AFFINE not in result.warnings
    assert _has(result.warnings, "'cargoes'", "single allowed value")


# ch58: enumeration plus DE always reported converged True.
def test_enumeration_de_converged_reflects_inner_solvers(quad_fit):
    result = optimize_inputs(
        quad_fit,
        BASELINE,
        {"throughput": (170.0, 240.0), "unit_mode": ["max_gasoline", "max_distillate"]},
        n_starts=2,
        max_evals=4,
        seed=0,
    )
    assert result.method == "enumeration+differential_evolution+polish"
    assert result.converged is False


# ch59: a declared sign that contradicts the fit chose a worse bound silently.
# G11: the shortcut now steps aside, the search runs and the warning stays.
def test_monotone_bound_worse_than_baseline_warns(short_fit):
    result = optimize_inputs(
        short_fit, BASELINE, {"heavy_share": (0.05, 0.55)}, expected_signs={"heavy_share": 1}
    )
    assert result.method != "monotone_bound"
    assert result.improvement >= 0
    assert _has(result.warnings, "'heavy_share'", "disagrees with the fitted model")


# ch59: a misspelt sign silently disabled the sign check.
def test_sign_names_outside_the_problem_warn(margin_fit):
    result = optimize_inputs(
        margin_fit,
        BASELINE,
        {"heavy_share": (0.05, 0.55)},
        expected_signs={"heavy_shrae": 1, "crack": 1},
    )
    assert len(result.sign_check) == 0
    assert _has(result.warnings, "'heavy_shrae'")
    assert not _has(result.warnings, "'crack'")


# ch60: the stacked nested result did not say its headline numbers are means.
# G13: the headline numbers are now NaN and the docstring says why.
def test_stacked_result_doc_names_the_nan_top_line():
    doc = " ".join(OptimizeResult.__doc__.split())
    assert "NaN" in doc and "by_group" in doc


# ch61: an all-zero composite returned the baseline with no warning.
def test_all_zero_composite_warns(margin_fit, sulphur_fit):
    fits = {"margin": margin_fit, "sulphur": sulphur_fit}
    tight = {
        "margin": {"goal": "maximize", "low": 20.0, "high": 25.0},
        "sulphur": {"goal": "minimize", "low": 10.0, "high": 12.0},
    }
    levers = {**DV_SLATE, "unit_mode": ["max_gasoline", "max_distillate"]}
    result = optimize_desirability(fits, tight, BASELINE, levers, constraints=SLATE, seed=5)
    assert result.predicted == 0.0
    assert _has(result.warnings, "composite desirability of 0")


# ch57: a ValueError raised inside a callable constraint was scored as a violation.
def test_callable_constraint_value_error_propagates(margin_fit):
    def broken(row):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        optimize_inputs(margin_fit, BASELINE, DV_SLATE, constraints=[SLATE, broken], seed=11)


# ch58 review: under method="linprog" the single-value note is raised, so it
# must not claim that the heuristic search ran.
def test_single_value_note_does_not_claim_search_under_linprog(margin_fit):
    pinned = {"throughput": (170.0, 240.0), "cargoes": (5, 5, "integer")}
    with pytest.raises(ValueError, match="single allowed value") as info:
        optimize_inputs(margin_fit, BASELINE, pinned, method="linprog")
    assert "heuristic search was used" not in str(info.value)
