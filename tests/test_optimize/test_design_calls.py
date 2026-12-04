"""Design calls G2, G10, G11, G13, G14, G16 and G18 for ``py_optimize``.

Each test name carries the gap id. All data is seeded synthetic data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_optimize import optimize_desirability, optimize_inputs, optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

DOC = Path(__file__).resolve().parents[2] / "docs" / "design" / "optimisation.md"


def _line_fit(slope, intercept=1.0, column="x", low=0.0, high=10.0, n=41):
    x = np.linspace(low, high, n)
    data = pd.DataFrame({column: x, "y": intercept + slope * x})
    return workflow().add_formula(f"y ~ {column}").add_model(linear_reg()).fit(data)


def _hump_fit():
    """y = 10 + 3x - x**2 on [-4, 4]; vertex at x = 1.5."""
    x = np.linspace(-4.0, 4.0, 60)
    data = pd.DataFrame({"x": x, "y": 10.0 + 3.0 * x - x**2})
    return workflow().add_formula("y ~ x + I(x**2)").add_model(linear_reg()).fit(data)


# ---------------------------------------------------------------- G2


def test_g2_exact_target_hit_reports_converged():
    result = optimize_inputs(
        _hump_fit(), {"x": 0.0}, {"x": (-4.0, 4.0)}, objective="target", target=12.0, seed=0
    )
    assert result.predicted == pytest.approx(12.0, abs=1e-6)
    assert result.converged is True


def test_g2_target_miss_is_not_converged_even_if_solver_succeeds():
    result = optimize_inputs(
        _hump_fit(), {"x": 0.0}, {"x": (-4.0, 4.0)}, objective="target", target=500.0, seed=0
    )
    assert result.converged is False
    assert isinstance(result.solver_success, bool)


def test_g2_solver_success_is_exposed_and_in_to_dict():
    result = optimize_inputs(_hump_fit(), {"x": 0.0}, {"x": (-4.0, 4.0)}, seed=0)
    assert result.solver_success is True
    assert result.to_dict()["solver_success"] is True


def test_g2_maximize_converged_follows_solver_success():
    result = optimize_inputs(
        _hump_fit(), {"x": 0.0}, {"x": (-4.0, 4.0)}, n_starts=1, max_evals=2, seed=0
    )
    assert result.converged == result.solver_success


def test_g2_path_target_hit_reports_converged():
    fit = _line_fit(2.0)
    result = optimize_path(
        fit,
        pd.DataFrame({"x": [1.0, 1.0]}),
        {"x": (0.0, 10.0)},
        objective="target",
        reduce="mean",
        target=9.0,
        seed=0,
    )
    assert result.predicted == pytest.approx(9.0, abs=1e-6)
    assert result.converged is True


# ---------------------------------------------------------------- G10


def test_g10_docs_say_max_evals_is_a_target_not_a_cap():
    text = " ".join(DOC.read_text(encoding="utf-8").split())
    assert "`max_evals` is the target evaluation budget" in text
    assert "not a hard interrupt" in text


# ---------------------------------------------------------------- G11


def test_g11_declared_sign_that_disagrees_with_fit_falls_back_to_search():
    fit = _line_fit(-2.0)  # outcome falls as x rises
    result = optimize_inputs(fit, {"x": 5.0}, {"x": (0.0, 10.0)}, expected_signs={"x": 1}, seed=0)
    assert result.method != "monotone_bound"
    assert result.improvement >= 0


def test_g11_disagreement_keeps_a_warning_and_picks_the_better_bound():
    fit = _line_fit(-2.0)
    result = optimize_inputs(fit, {"x": 5.0}, {"x": (0.0, 10.0)}, expected_signs={"x": 1}, seed=0)
    assert result.best_inputs["x"] == pytest.approx(0.0, abs=1e-6)
    assert result.improvement > 0
    assert any("'x'" in w and "disagrees" in w for w in result.warnings)
    assert bool(result.sign_check["contradicts"].iloc[0])


def test_g11_agreeing_sign_still_uses_the_shortcut():
    fit = _line_fit(2.0)
    result = optimize_inputs(fit, {"x": 5.0}, {"x": (0.0, 10.0)}, expected_signs={"x": 1}, seed=0)
    assert result.method == "monotone_bound"
    assert result.best_inputs["x"] == pytest.approx(10.0)
    assert not any("disagrees" in w for w in result.warnings)


# ---------------------------------------------------------------- nested fixture


@pytest.fixture(scope="module")
def nested_fit():
    frames = []
    for store, center in (("A", 1.0), ("B", 3.0)):
        x = np.linspace(-1.0, 5.0, 40)
        frames.append(pd.DataFrame({"store": store, "y": -((x - center) ** 2), "x": x}))
    data = pd.concat(frames, ignore_index=True)
    return (
        workflow()
        .add_formula("y ~ x + I(x**2)")
        .add_model(linear_reg())
        .fit_nested(data, group_col="store", min_group_size=30)
    )


# ---------------------------------------------------------------- G13


def test_g13_stacked_nested_top_line_is_nan_and_points_to_by_group(nested_fit):
    result = optimize_inputs(nested_fit, {"x": 0.0}, {"x": (-1.0, 5.0)}, seed=0)
    assert np.isnan(result.predicted)
    assert np.isnan(result.baseline_predicted)
    assert np.isnan(result.improvement)
    assert any("by_group" in w for w in result.warnings)
    assert result.by_group["predicted"].notna().all()
    payload = result.to_dict()
    assert payload["predicted"] is None
    assert payload["improvement"] is None


def test_g13_single_group_keeps_numeric_top_line(nested_fit):
    result = optimize_inputs(nested_fit, {"x": 0.0}, {"x": (-1.0, 5.0)}, group="A", seed=0)
    assert np.isfinite(result.predicted)
    assert np.isfinite(result.improvement)


# ---------------------------------------------------------------- G14


def test_g14_per_group_baselines(nested_fit):
    result = optimize_inputs(
        nested_fit,
        {"A": {"x": 0.0}, "B": {"x": 5.0}},
        {"x": (-1.0, 5.0)},
        seed=0,
    )
    rows = result.by_group.drop_duplicates("group").set_index("group")
    # Baseline predictions are -(x - center)**2 at each group's own baseline.
    assert rows.loc["A", "baseline_predicted"] == pytest.approx(-1.0, abs=1e-6)
    assert rows.loc["B", "baseline_predicted"] == pytest.approx(-4.0, abs=1e-6)
    shared = optimize_inputs(nested_fit, {"x": 0.0}, {"x": (-1.0, 5.0)}, seed=0)
    shared_rows = shared.by_group.drop_duplicates("group").set_index("group")
    assert shared_rows.loc["B", "baseline_predicted"] == pytest.approx(-9.0, abs=1e-6)


def test_g14_per_group_baseline_with_group_argument(nested_fit):
    result = optimize_inputs(
        nested_fit, {"A": {"x": 0.0}, "B": {"x": 5.0}}, {"x": (-1.0, 5.0)}, group="B", seed=0
    )
    assert result.baseline_predicted == pytest.approx(-4.0, abs=1e-6)


def test_g14_per_group_bounds(nested_fit):
    result = optimize_inputs(
        nested_fit,
        {"x": 0.0},
        {"A": {"x": (-1.0, 0.5)}, "B": {"x": (2.0, 5.0)}},
        seed=0,
    )
    assert result.best_inputs["A"]["x"] == pytest.approx(0.5, abs=1e-4)
    assert result.best_inputs["B"]["x"] == pytest.approx(3.0, abs=1e-4)


def test_g14_missing_group_in_baseline_dict_is_named(nested_fit):
    with pytest.raises(ValueError, match="'B'"):
        optimize_inputs(nested_fit, {"A": {"x": 0.0}}, {"x": (-1.0, 5.0)}, seed=0)


# ---------------------------------------------------------------- G16


def test_g16_bound_outside_training_range_warns():
    fit = _line_fit(2.0, low=0.0, high=10.0)
    result = optimize_inputs(fit, {"x": 5.0}, {"x": (0.0, 25.0)}, seed=0)
    hits = [w for w in result.warnings if "outside the training range" in w]
    assert len(hits) == 1
    assert "'x'" in hits[0] and "25" in hits[0]


def test_g16_bounds_inside_training_range_do_not_warn():
    fit = _line_fit(2.0, low=0.0, high=10.0)
    result = optimize_inputs(fit, {"x": 5.0}, {"x": (1.0, 9.0)}, seed=0)
    assert not any("training range" in w for w in result.warnings)


def test_g16_path_search_warns_too():
    fit = _line_fit(2.0, low=0.0, high=10.0)
    result = optimize_path(
        fit, pd.DataFrame({"x": [1.0, 1.0]}), {"x": (-5.0, 10.0)}, reduce="mean", seed=0
    )
    assert any("outside the training range" in w for w in result.warnings)


# ---------------------------------------------------------------- G18


def _response(column, slope, n=21):
    x = np.linspace(0.0, 10.0, n)
    data = pd.DataFrame({"x": x, column: slope * x})
    return workflow().add_formula(f"{column} ~ x").add_model(linear_reg()).fit(data)


def _desire_kwargs():
    return dict(
        fits={"sales": _response("sales", 1.0), "cost": _response("cost", 0.5)},
        desirabilities={
            "sales": {"goal": "maximize", "low": 0.0, "high": 10.0},
            "cost": {"goal": "minimize", "low": 0.0, "high": 10.0},
        },
        baseline={"x": 2.0},
        decision_vars={"x": (0.0, 10.0)},
        seed=1,
        n_starts=4,
        max_evals=60,
    )


def test_g18_scalar_history_has_pred_columns_and_responses_at_best_inputs():
    kwargs = _desire_kwargs()
    result = optimize_desirability(**kwargs)
    assert {"pred_sales", "pred_cost"} <= set(result.history.columns)
    x = result.best_inputs["x"]
    assert result.responses["sales"] == pytest.approx(x, abs=1e-6)
    assert result.responses["cost"] == pytest.approx(0.5 * x, abs=1e-6)
    row = result.history.iloc[(result.history["x"] - x).abs().argmin()]
    assert row["pred_sales"] == pytest.approx(row["x"], abs=1e-6)
    assert result.to_dict()["responses"] == result.responses


def test_g18_horizon_history_has_pred_columns_and_responses():
    kwargs = _desire_kwargs()
    del kwargs["baseline"]
    result = optimize_desirability(**kwargs, new_data=pd.DataFrame({"x": [2.0, 4.0, 6.0]}))
    assert {"pred_sales", "pred_cost"} <= set(result.history.columns)
    path = result.best_path
    assert result.responses["sales"] == pytest.approx(float(path["x"].mean()), abs=1e-6)
    assert result.responses["cost"] == pytest.approx(0.5 * float(path["x"].mean()), abs=1e-6)


def test_g18_responses_is_none_for_plain_optimize_inputs():
    result = optimize_inputs(_hump_fit(), {"x": 0.0}, {"x": (-4.0, 4.0)}, seed=0)
    assert result.responses is None
