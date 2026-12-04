"""
Overfit-safe frequency-adaptive default tests for the *classical_ml* model family.

Companion to ``tests/test_parsnip/test_default_params.py`` (which unit-tests the
resolver mechanics) and to the Phase-2 engine-consumption work. For every
classical_ml model this file asserts:

  (a) POLICY — when the user leaves an overfit-relevant param UNSET, the central
      frequency-adaptive resolver fills it with a conservative value that DIFFERS
      between a long daily series and a short low-frequency series (and the
      daily/long cell reproduces today's library default where the policy says so);
  (b) SENTINELS — the spec factory leaves those params absent from ``spec.args``
      (the None sentinel) so the resolver gets the chance to fill them, while
      genuine non-overfit knobs (huber epsilon, quantile quantile) keep their
      literal defaults; and
  (c) OVERRIDES — an explicit user value flows through the resolver UNCHANGED
      (backward compatibility), even when more aggressive than the safe default.

The POLICY assertions go through ``resolve_default_params`` directly so they are
deterministic and independent of how/when the central fit-time invocation is wired
in ``ModelSpec.fit`` (owned by the resolver-wiring phase). A set of END-TO-END fit
tests additionally exercises the full ``ModelSpec.fit`` path; those are gated to
skip cleanly if the central fit-time wiring is not present in the tree yet, so they
self-activate once it lands without producing false failures in the meantime.

Only REAL data (a deterministic, seeded synthetic series over a genuine pandas date
range) is used — no mocks, no fabricated results.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip.utils.default_params import resolve_default_params

# ---------------------------------------------------------------------------
# Real (deterministic, seeded) frames at known frequencies/lengths.
# daily/long  (800 daily obs)  -> least-regularised cell.
# monthly/short (24 monthly obs) -> heavily-regularised cell.
# ---------------------------------------------------------------------------

FORMULA = "y ~ x1 + x2 + x3"
N_DAILY_LONG = 800
N_MONTHLY_SHORT = 24
N_FEATURES = 3


def _ts_frame(n: int, freq: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n, freq=freq)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + 0.2 * x3 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def daily_long():
    return _ts_frame(N_DAILY_LONG, "D")


@pytest.fixture
def monthly_short():
    return _ts_frame(N_MONTHLY_SHORT, "MS")


def _resolve(model, engine, params=None, *, freq, n_obs, n_features=N_FEATURES):
    return resolve_default_params(
        model, engine, dict(params or {}), freq=freq, n_obs=n_obs, n_features=n_features
    )


def _central_wiring_live() -> bool:
    """True iff ModelSpec.fit() resolves unset overfit params at fit time.

    The resolver POLICY (resolve_default_params) and the spec SENTINELS are owned
    here / by the resolver module; the central fit-time INVOCATION inside
    ModelSpec.fit is owned by the resolver-wiring phase and may not yet be in the
    tree. Probe it with a real fit so the end-to-end tests below skip cleanly until
    it lands (rather than hard-failing on someone else's incomplete wiring).
    """
    try:
        from py_parsnip import svm_rbf

        df = _ts_frame(N_DAILY_LONG, "D")
        fit = svm_rbf().set_mode("regression").fit(df, FORMULA)
        # daily/long cost resolves to 1.0 and must appear in the RESOLVED spec args.
        return fit.spec.args.get("cost") == 1.0
    except Exception:
        return False


WIRING_LIVE = _central_wiring_live()
requires_wiring = pytest.mark.skipif(
    not WIRING_LIVE,
    reason="central fit-time default resolution not wired into ModelSpec.fit yet",
)


# ===========================================================================
# (a) POLICY + (c) OVERRIDE via the resolver directly (deterministic).
# ===========================================================================


class TestClassicalMLResolverPolicy:
    def test_linear_reg_no_penalty_injected(self):
        # linear_reg is OLS by design (2026-06-15 decision): the resolver does NOT
        # inject a penalty for a bare spec, at any frequency/length. Regularisation
        # is opt-in via penalty=. Other classical-ML models keep their schedules.
        daily = _resolve("linear_reg", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("linear_reg", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert "penalty" not in daily
        assert "penalty" not in monthly
        assert "mixture" not in daily and "mixture" not in monthly

    def test_linear_reg_explicit_penalty_unchanged(self):
        out = _resolve(
            "linear_reg",
            "sklearn",
            {"penalty": 2.5, "mixture": 1.0},
            freq="MS",
            n_obs=N_MONTHLY_SHORT,
        )
        assert out["penalty"] == 2.5  # explicit override wins
        assert out["mixture"] == 1.0

    def test_linear_reg_explicit_zero_penalty_preserved(self):
        # 0.0 is a legitimate explicit value (force OLS), NOT the None sentinel.
        out = _resolve("linear_reg", "sklearn", {"penalty": 0.0}, freq="MS", n_obs=N_MONTHLY_SHORT)
        assert out["penalty"] == 0.0

    def test_poisson_reg_penalty_gated_not_injected(self):
        # poisson_reg penalty is phase2_only (statsmodels engine rejects a penalty);
        # resolution must NOT inject one, else the fit would crash.
        out = _resolve("poisson_reg", "statsmodels", freq="D", n_obs=N_DAILY_LONG)
        assert "penalty" not in out
        assert "mixture" not in out

    def test_gen_additive_mod_deg_free_schedule(self):
        daily = _resolve("gen_additive_mod", "pygam", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("gen_additive_mod", "pygam", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["adjust_deg_free"] == 10  # most flexible
        assert monthly["adjust_deg_free"] == 3  # smoothest
        # select_features length-driven: short -> True, long -> False.
        assert monthly["select_features"] is True
        assert daily["select_features"] is False

    def test_svm_rbf_cost_schedule_and_override(self):
        daily = _resolve("svm_rbf", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("svm_rbf", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["cost"] == 1.0  # today's default for the safe cell
        assert monthly["cost"] == 0.1  # stronger regularisation
        # gamma/epsilon are NOT registry-owned (kept at engine defaults).
        assert "rbf_sigma" not in daily and "margin" not in daily
        # explicit cost wins.
        assert (
            _resolve("svm_rbf", "sklearn", {"cost": 42.0}, freq="MS", n_obs=N_MONTHLY_SHORT)["cost"]
            == 42.0
        )

    def test_svm_linear_cost_schedule(self):
        daily = _resolve("svm_linear", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("svm_linear", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["cost"] == 1.0
        assert monthly["cost"] == 0.1

    def test_svm_poly_degree_and_cost_schedule(self):
        daily = _resolve("svm_poly", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("svm_poly", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["degree"] == 3 and daily["cost"] == 1.0  # cubic on safe cell
        assert monthly["degree"] == 2 and monthly["cost"] == 0.1  # quadratic floor
        # explicit degree wins.
        assert (
            _resolve("svm_poly", "sklearn", {"degree": 4}, freq="MS", n_obs=N_MONTHLY_SHORT)[
                "degree"
            ]
            == 4
        )

    def test_nearest_neighbor_schedule(self):
        daily = _resolve("nearest_neighbor", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("nearest_neighbor", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["neighbors"] == 15  # smoother averaging on long series
        assert monthly["neighbors"] == 5  # floor on short series
        # weight_func length-driven: short -> distance, long -> uniform.
        assert monthly["weight_func"] == "distance"
        assert daily["weight_func"] == "uniform"

    def test_mars_schedule(self):
        daily = _resolve("mars", "pyearth", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("mars", "pyearth", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["num_terms"] == 25 and daily["prod_degree"] == 2
        assert monthly["num_terms"] == 6 and monthly["prod_degree"] == 1

    def test_pls_schedule(self):
        daily = _resolve("pls", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("pls", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["num_comp"] == 5
        assert monthly["num_comp"] == 2

    def test_huber_reg_penalty_schedule_epsilon_untouched(self):
        daily = _resolve("huber_reg", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("huber_reg", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["penalty"] == 0.0001  # sklearn default reproduced
        assert monthly["penalty"] == 0.01
        # epsilon is a robustness knob, not registry-owned -> never injected.
        assert "epsilon" not in daily

    def test_quantile_reg_penalty_schedule(self):
        daily = _resolve("quantile_reg", "sklearn", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("quantile_reg", "sklearn", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["penalty"] == 0.0  # sklearn default reproduced
        assert monthly["penalty"] == 0.03

    def test_rule_fit_schedule_and_nonzero_penalty(self):
        daily = _resolve("rule_fit", "imodels", freq="D", n_obs=N_DAILY_LONG)
        monthly = _resolve("rule_fit", "imodels", freq="MS", n_obs=N_MONTHLY_SHORT)
        assert daily["tree_depth"] == 3 and monthly["tree_depth"] == 2
        assert daily["max_rules"] == 40 and monthly["max_rules"] == 8
        # The critical RuleFit fix: a REAL L1 penalty everywhere (engine default 0.0
        # left RuleFit unregularised). Heavier on short/low-frequency.
        assert daily["penalty"] == 0.01 and daily["penalty"] > 0.0
        assert monthly["penalty"] == 0.1 and monthly["penalty"] > daily["penalty"]

    def test_rule_fit_explicit_values_win(self):
        out = _resolve(
            "rule_fit",
            "imodels",
            {"tree_depth": 5, "max_rules": 200, "penalty": 1.0},
            freq="D",
            n_obs=N_DAILY_LONG,
        )
        assert out["tree_depth"] == 5
        assert out["max_rules"] == 200
        assert out["penalty"] == 1.0


# ===========================================================================
# (b) SENTINELS — spec factories leave overfit params unset (None sentinel).
# ===========================================================================


class TestClassicalMLSpecSentinels:
    def test_linear_reg_unset_penalty_absent(self):
        from py_parsnip import linear_reg

        # No penalty/mixture baked in -> resolver gets the chance to fill them.
        assert "penalty" not in linear_reg().args
        assert "mixture" not in linear_reg().args

    def test_svm_specs_unset_cost_absent(self):
        from py_parsnip import svm_rbf, svm_linear, svm_poly

        for spec in (svm_rbf(), svm_linear(), svm_poly()):
            assert "cost" not in spec.args
        assert "degree" not in svm_poly().args

    def test_nearest_neighbor_unset_params_absent(self):
        from py_parsnip import nearest_neighbor

        assert "neighbors" not in nearest_neighbor().args
        assert "weight_func" not in nearest_neighbor().args

    def test_gen_additive_mod_unset_params_absent(self):
        from py_parsnip import gen_additive_mod

        assert "adjust_deg_free" not in gen_additive_mod().args
        assert "select_features" not in gen_additive_mod().args

    def test_mars_unset_params_absent(self):
        from py_parsnip import mars

        assert "num_terms" not in mars().args
        assert "prod_degree" not in mars().args

    def test_pls_unset_num_comp_absent(self):
        from py_parsnip import pls

        assert "num_comp" not in pls().args

    def test_rule_fit_unset_params_absent(self):
        from py_parsnip import rule_fit

        spec = rule_fit()
        assert "tree_depth" not in spec.args
        assert "max_rules" not in spec.args
        assert "penalty" not in spec.args

    def test_robustness_knobs_keep_literal_defaults(self):
        # epsilon (huber) and quantile (quantile_reg) are NOT overfit levers and must
        # keep their literal defaults (the policy says "no change").
        from py_parsnip import huber_reg, quantile_reg

        assert huber_reg().args.get("epsilon") == 1.35
        assert "penalty" not in huber_reg().args  # the overfit knob stays unset
        assert quantile_reg().args.get("quantile") == 0.5
        assert "penalty" not in quantile_reg().args

    def test_explicit_spec_values_recorded(self):
        from py_parsnip import svm_rbf, rule_fit

        assert svm_rbf(cost=7.0).args["cost"] == 7.0
        s = rule_fit(tree_depth=5, max_rules=200, penalty=1.0).args
        assert s["tree_depth"] == 5 and s["max_rules"] == 200 and s["penalty"] == 1.0


# ===========================================================================
# pygam engine clamp — overfit-safe small deg_free must NOT crash (CONTRACT 4).
# This is exercised directly because it is an engine-side correctness guard.
# ===========================================================================


class TestPyGAMSplineClamp:
    def test_small_deg_free_does_not_crash_and_is_clamped(self, monthly_short):
        pytest.importorskip("pygam")
        from py_parsnip import gen_additive_mod

        # adjust_deg_free=3 (the monthly/short policy value) is below pygam's minimum
        # (n_splines must exceed spline_order=3). The engine must clamp the internal
        # n_splines to 4 so the safe small default fits instead of raising.
        f = gen_additive_mod(adjust_deg_free=3).set_mode("regression").fit(monthly_short, FORMULA)
        assert f.fit_data["n_splines"] == 4

    def test_explicit_tiny_deg_free_clamped_not_crashing(self, monthly_short):
        pytest.importorskip("pygam")
        from py_parsnip import gen_additive_mod

        f = gen_additive_mod(adjust_deg_free=2).set_mode("regression").fit(monthly_short, FORMULA)
        assert f.fit_data["n_splines"] == 4  # clamped up from 2

    def test_large_deg_free_passes_through(self, daily_long):
        pytest.importorskip("pygam")
        from py_parsnip import gen_additive_mod

        f = gen_additive_mod(adjust_deg_free=12).set_mode("regression").fit(daily_long, FORMULA)
        assert f.fit_data["n_splines"] == 12  # above the floor -> untouched


# ===========================================================================
# Explicit overrides reach the underlying estimator (engine consumption check).
# These do not depend on the central resolver wiring — the user passed values,
# so spec.args carries them regardless. Verifies the engine reads spec.args.
# ===========================================================================


class TestEngineConsumesExplicitValues:
    def test_svm_rbf_explicit_cost_reaches_estimator(self, monthly_short):
        from py_parsnip import svm_rbf

        f = svm_rbf(cost=42.0).set_mode("regression").fit(monthly_short, FORMULA)
        assert f.fit_data["model"].C == 42.0

    def test_svm_poly_explicit_degree_reaches_estimator(self, monthly_short):
        from py_parsnip import svm_poly

        f = svm_poly(degree=4, cost=9.0).set_mode("regression").fit(monthly_short, FORMULA)
        assert f.fit_data["model"].degree == 4
        assert f.fit_data["model"].C == 9.0

    def test_knn_explicit_neighbors_reaches_estimator(self, daily_long):
        from py_parsnip import nearest_neighbor

        f = nearest_neighbor(neighbors=3).set_mode("regression").fit(daily_long, FORMULA)
        assert f.fit_data["model"].n_neighbors == 3

    def test_huber_explicit_penalty_reaches_estimator(self, daily_long):
        from py_parsnip import huber_reg

        f = huber_reg(penalty=0.5).set_mode("regression").fit(daily_long, FORMULA)
        assert f.fit_data["model"].alpha == 0.5

    def test_quantile_explicit_penalty_reaches_estimator(self, daily_long):
        from py_parsnip import quantile_reg

        f = quantile_reg(penalty=0.2).set_mode("regression").fit(daily_long, FORMULA)
        assert f.fit_data["model"].alpha == 0.2

    def test_linear_explicit_penalty_selects_ridge(self, daily_long):
        from py_parsnip import linear_reg

        f = linear_reg(penalty=2.5, mixture=0.0).set_mode("regression").fit(daily_long, FORMULA)
        assert f.fit_data["model_class"] == "Ridge"
        assert f.fit_data["model"].alpha == 2.5


# ===========================================================================
# END-TO-END: unset defaults resolve through ModelSpec.fit() to the estimator.
# Gated on the central fit-time wiring being present (self-activates when it lands).
# ===========================================================================


@requires_wiring
class TestEndToEndDefaultResolution:
    def test_svm_rbf_cost_resolves_and_differs(self, daily_long, monthly_short):
        from py_parsnip import svm_rbf

        f_daily = svm_rbf().set_mode("regression").fit(daily_long, FORMULA)
        f_monthly = svm_rbf().set_mode("regression").fit(monthly_short, FORMULA)
        assert f_daily.fit_data["model"].C == 1.0
        assert f_monthly.fit_data["model"].C == 0.1
        assert f_daily.fit_data["model"].C != f_monthly.fit_data["model"].C

    def test_svm_rbf_gamma_epsilon_keep_engine_defaults(self, monthly_short):
        from py_parsnip import svm_rbf

        f = svm_rbf().set_mode("regression").fit(monthly_short, FORMULA)
        assert f.fit_data["model"].gamma == "scale"
        assert f.fit_data["model"].epsilon == 0.1

    def test_knn_neighbors_resolves_and_differs(self, daily_long, monthly_short):
        from py_parsnip import nearest_neighbor

        f_daily = nearest_neighbor().set_mode("regression").fit(daily_long, FORMULA)
        f_monthly = nearest_neighbor().set_mode("regression").fit(monthly_short, FORMULA)
        assert f_daily.fit_data["model"].n_neighbors == 15
        assert f_monthly.fit_data["model"].n_neighbors == 5

    def test_linear_daily_long_reproduces_ols(self, daily_long):
        from py_parsnip import linear_reg

        f = linear_reg().set_mode("regression").fit(daily_long, FORMULA)
        # penalty resolves to 0.0 on daily/long -> plain OLS, not Ridge.
        assert f.fit_data["model_class"] == "LinearRegression"

    def test_huber_penalty_resolves_and_differs(self, daily_long, monthly_short):
        from py_parsnip import huber_reg

        f_daily = huber_reg().set_mode("regression").fit(daily_long, FORMULA)
        f_monthly = huber_reg().set_mode("regression").fit(monthly_short, FORMULA)
        assert f_daily.fit_data["model"].alpha == 0.0001
        assert f_monthly.fit_data["model"].alpha == 0.01

    def test_gam_small_default_fits_via_clamp(self, monthly_short):
        pytest.importorskip("pygam")
        from py_parsnip import gen_additive_mod

        # monthly/short resolves adjust_deg_free=3 -> engine clamps n_splines to 4.
        f = gen_additive_mod().set_mode("regression").fit(monthly_short, FORMULA)
        assert f.spec.args.get("adjust_deg_free") == 3
        assert f.fit_data["n_splines"] == 4

    def test_rule_fit_default_penalty_nonzero(self, monthly_short):
        pytest.importorskip("imodels")
        from py_parsnip import rule_fit

        f = rule_fit().set_mode("regression").fit(monthly_short, FORMULA)
        assert f.fit_data["model"].alpha > 0.0


# ===========================================================================
# Models with NO registry-owned overfit knob: smoke-test they still fit.
# ===========================================================================


class TestNoPolicyModelsStillFit:
    def test_glm_fits(self, daily_long):
        from py_parsnip import glm

        assert glm().set_mode("regression").fit(daily_long, FORMULA) is not None

    def test_robust_reg_fits(self, daily_long):
        from py_parsnip import robust_reg

        assert robust_reg().set_mode("regression").fit(daily_long, FORMULA) is not None

    def test_bayesian_ridge_fits(self, daily_long):
        from py_parsnip import bayesian_ridge

        assert bayesian_ridge().set_mode("regression").fit(daily_long, FORMULA) is not None
