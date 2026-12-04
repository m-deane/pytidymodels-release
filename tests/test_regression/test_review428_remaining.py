"""Regressions for the remaining review #428 findings.

1. Penalised sklearn ``linear_reg`` influence uses the penalised smoother
   (ridge / lasso active set / elastic net) and df = trace(H), not the
   unpenalised OLS projection.
2. Diagnostic tests (statistic + p-value) refuse to rank.
3. ``Workflow._detect_outcome`` guesses only an unambiguous outcome.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow
from py_yardstick import DIAGNOSTIC_METRICS
from py_yardstick import directions as _directions
from py_yardstick import (
    adf_test,
    ljung_box,
    register_metric_direction,
    resolve_metric_direction,
    runs_test,
    shapiro_wilk,
)

N, P = 60, 4


def _data(seed=0, beta=(1.0, 0.5, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, P))
    y = X @ np.asarray(beta) + rng.normal(size=N)
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df["y"] = y
    return df, X


def _train_outputs(fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outputs = fit.extract_outputs()[0]
    return outputs[outputs["split"] == "train"].reset_index(drop=True)


def _fit(penalty=None, mixture=None, seed=0, beta=(1.0, 0.5, 0.0, 0.0)):
    df, X = _data(seed, beta)
    spec = linear_reg() if penalty is None else linear_reg(penalty=penalty, mixture=mixture)
    fit = spec.set_engine("sklearn").fit(df, "y ~ a + b + c + d")
    return fit, X, df


def _centred_smoother_diag(Z, lam):
    Zc = Z - Z.mean(axis=0)
    S = Zc @ np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T)
    return 1.0 / Z.shape[0] + np.diag(S)


# ---------------------------------------------------------------------------
# Fix 1: penalised influence
# ---------------------------------------------------------------------------


def test_ridge_leverage_is_the_penalised_smoother():
    fit, X, _ = _fit(penalty=10.0, mixture=0.0)
    assert type(fit.fit_data["model"]).__name__ == "Ridge"
    out = _train_outputs(fit)
    expected = _centred_smoother_diag(X, 10.0)
    np.testing.assert_allclose(out["leverage"].to_numpy(), expected, rtol=0, atol=1e-10)
    assert out["leverage"].sum() < P + 1
    # The fitted values really are H y for ridge.
    Xc = X - X.mean(axis=0)
    H = np.full((N, N), 1.0 / N) + Xc @ np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(P), Xc.T)
    np.testing.assert_allclose(H @ fit.fit_data["y_train"].to_numpy(), fit.fit_data["fitted"])


def test_ridge_cooks_distance_uses_effective_df():
    fit, X, _ = _fit(penalty=10.0, mixture=0.0)
    out = _train_outputs(fit)
    h = out["leverage"].to_numpy()
    e = fit.fit_data["residuals"]
    p = h.sum()
    s2 = np.sum(e**2) / (N - p)
    expected = (e**2 / (p * s2)) * h / (1 - h) ** 2
    np.testing.assert_allclose(out["cooks_d"].to_numpy(), expected, rtol=1e-10)


def test_lasso_leverage_trace_is_one_plus_active_set():
    fit, X, _ = _fit(penalty=0.3, mixture=1.0)
    model = fit.fit_data["model"]
    assert type(model).__name__ == "Lasso"
    active = np.flatnonzero(model.coef_ != 0)
    assert 0 < active.size < P, "fixture must zero some coefficients"
    out = _train_outputs(fit)
    assert out["leverage"].sum() == pytest.approx(1 + active.size, abs=1e-10)
    np.testing.assert_allclose(
        out["leverage"].to_numpy(), _centred_smoother_diag(X[:, active], 0.0), atol=1e-10
    )


def test_elastic_net_leverage_matches_its_formula():
    alpha, l1_ratio = 0.2, 0.5
    fit, X, _ = _fit(penalty=alpha, mixture=l1_ratio)
    model = fit.fit_data["model"]
    assert type(model).__name__ == "ElasticNet"
    active = np.flatnonzero(model.coef_ != 0)
    out = _train_outputs(fit)
    expected = _centred_smoother_diag(X[:, active], N * alpha * (1 - l1_ratio))
    np.testing.assert_allclose(out["leverage"].to_numpy(), expected, rtol=0, atol=1e-10)
    assert out["leverage"].sum() < 1 + active.size


def test_ridge_leverage_wide_design_is_bounded_and_exact():
    """Few rows, very many columns: the thin-SVD smoother must not build a
    p x p system (O(p^3) time, O(p^2) memory) yet must equal the n x n form
    Xc Xc'(Xc Xc' + lam I)^-1."""
    import time
    import tracemalloc

    from py_parsnip.utils.influence import penalized_hat_values

    n, p, lam = 20, 5000, 3.0
    X = np.random.default_rng(7).normal(size=(n, p))

    tracemalloc.start()
    start = time.perf_counter()
    h = penalized_hat_values(X, "Ridge", alpha=lam)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    Xc = X - X.mean(axis=0)
    K = Xc @ Xc.T
    S = K @ np.linalg.inv(K + lam * np.eye(n))
    expected = 1.0 / n + np.diag(S)
    np.testing.assert_allclose(h, expected, rtol=0, atol=1e-10)
    assert elapsed < 5.0
    # A p x p Gram matrix alone would be p*p*8 bytes (200 MB here).
    assert peak < (p * p * 8) / 10


def test_ordinary_least_squares_leverage_unchanged():
    fit, X, _ = _fit()
    assert type(fit.fit_data["model"]).__name__ == "LinearRegression"
    out = _train_outputs(fit)
    assert out["leverage"].sum() == pytest.approx(P + 1, abs=1e-10)
    design = np.column_stack([np.ones(N), X])
    H = design @ np.linalg.pinv(design)
    np.testing.assert_allclose(out["leverage"].to_numpy(), np.diag(H), atol=1e-10)


# ---------------------------------------------------------------------------
# Fix 2: diagnostic tests do not rank
# ---------------------------------------------------------------------------

DIAGNOSTICS = ("runs_test", "ljung_box", "shapiro_wilk", "adf_test")


@pytest.mark.parametrize(
    "name",
    DIAGNOSTICS
    + ("runs_test_stat", "runs_test_p", "ljung_box_stat", "ljung_box_p", "adf_stat", "adf_p")
    + ("shapiro_wilk_stat", "shapiro_wilk_p"),
)
def test_diagnostic_tests_refuse_to_rank(name):
    assert name in DIAGNOSTIC_METRICS
    with pytest.raises(ValueError, match="diagnostic test") as exc:
        resolve_metric_direction(name)
    assert "register_metric_direction()" in str(exc.value)


@pytest.mark.parametrize("fn", [runs_test, ljung_box, shapiro_wilk, adf_test])
def test_diagnostic_functions_declare_not_rankable(fn):
    assert fn.rankable is False
    assert set(fn.output_metrics) <= DIAGNOSTIC_METRICS


def test_losses_and_scores_still_resolve():
    assert resolve_metric_direction("rmse") == "minimize"
    assert resolve_metric_direction("rsq") == "maximize"


def test_register_opt_in_allows_ranking_by_a_diagnostic():
    try:
        register_metric_direction("ljung_box_p", "maximize")
        assert resolve_metric_direction("ljung_box_p") == "maximize"
    finally:
        _directions._DIRECTIONS.pop("ljung_box_p", None)
    with pytest.raises(ValueError, match="diagnostic test"):
        resolve_metric_direction("ljung_box_p")


def test_dashboard_registry_marks_diagnostics_not_rankable():
    backend = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
    if not backend.is_dir():
        pytest.skip("react-dashboard backend not present")
    sys.path.insert(0, str(backend))
    try:
        from services.metric_registry import get_metric_info, is_rankable_metric
    finally:
        sys.path.remove(str(backend))
    for name in DIAGNOSTICS:
        info = get_metric_info(name)
        assert info.rankable is False and info.to_dict()["rankable"] is False
        assert not is_rankable_metric(name)
    assert get_metric_info("rmse").to_dict()["rankable"] is True


# ---------------------------------------------------------------------------
# Fix 3: WorkflowSpec outcome detection
# ---------------------------------------------------------------------------


def _frame(**cols):
    rng = np.random.default_rng(1)
    return pd.DataFrame({name: rng.normal(size=10) for name in cols})


def test_detect_outcome_two_conventional_names_raises():
    wf = workflow().add_model(linear_reg())
    with pytest.raises(ValueError, match=r"\['y', 'target'\]"):
        wf._detect_outcome(_frame(y=1, target=1, x=1))


def test_detect_outcome_single_conventional_name():
    wf = workflow().add_model(linear_reg())
    assert wf._detect_outcome(_frame(y=1, x=1)) == "y"


def test_detect_outcome_declared_formula_outcome_wins_over_conventional_name():
    # ``y`` is a predictor here; the formula declares ``sales``.
    wf = workflow().add_formula("sales ~ y + x").add_model(linear_reg())
    assert wf._detect_outcome(_frame(sales=1, y=1, x=1)) == "sales"
    rec = recipe("sales ~ y + x", _frame(sales=1, y=1, x=1))
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    assert wf._detect_outcome(_frame(sales=1, y=1, x=1)) == "sales"


def test_detect_outcome_first_numeric_fallback_skips_declared_predictors():
    rec = recipe()
    rec.roles = {"predictor": ["x"]}
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    assert wf._detect_outcome(_frame(x=1, sales=1)) == "sales"


def test_fit_with_formula_less_recipe_refuses_two_conventional_names():
    wf = workflow().add_recipe(recipe()).add_model(linear_reg())
    with pytest.raises(ValueError, match=r"\['y', 'target'\]"):
        wf.fit(_frame(y=1, target=1, x=1))


def test_detect_outcome_univariate_series_uses_only_numeric_column():
    wf = workflow().add_model(linear_reg())
    data = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=10), "sales": np.arange(10.0)})
    assert wf._detect_outcome(data) == "sales"


def test_detect_outcome_refuses_conventional_name_declared_predictor():
    data = _frame(y=1, x=1)
    rec = recipe()
    rec.roles = {"predictor": ["y", "x"]}
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    with pytest.raises(ValueError, match="declared a predictor"):
        wf._detect_outcome(data)
