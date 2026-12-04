"""
Tests for the central frequency-adaptive default-parameter resolver.

Covers the Phase-1 keystone contract:
  (a) explicit (present, non-None) param values pass through UNCHANGED,
  (b) UNSET (None / absent) params resolve to conservative values that DIFFER by
      frequency / length,
  (c) graceful fallback when freq is None (no crash, conservative static defaults),
  plus end-to-end wiring through ModelSpec.fit() on the standard mold/forge path.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip.utils.default_params import (
    resolve_default_params,
    freq_to_bucket,
    length_to_bucket,
)

# ---------------------------------------------------------------------------
# Bucketing helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "freq,expected",
    [
        ("D", "daily"),
        ("B", "daily"),
        ("W", "weekly"),
        ("W-SUN", "weekly"),
        ("2W-MON", "weekly"),
        ("M", "monthly"),
        ("MS", "monthly"),
        ("ME", "monthly"),
        ("Q", "quarterly"),
        ("QS", "quarterly"),
        ("QS-OCT", "quarterly"),
        ("A", "yearly"),
        ("Y", "yearly"),
        ("YS", "yearly"),
        ("AS-JAN", "yearly"),
        ("H", "daily"),  # sub-daily -> high-frequency cell
        ("15T", "daily"),
        # Minute aliases: pandas 2.x emits 'min' for minute data; 'T'/'2min'/'15T'
        # all normalise to a minute root. These start with 'M' (uppercased) so the
        # monthly branch would mis-route them to "monthly" if not handled first.
        ("min", "daily"),
        ("T", "daily"),
        ("2min", "daily"),
        ("MIN", "daily"),
        ("MI", "daily"),
        (None, "unknown"),
        ("garbage", "unknown"),
    ],
)
def test_freq_to_bucket(freq, expected):
    assert freq_to_bucket(freq) == expected


def test_freq_to_bucket_minute_not_monthly_regression():
    """Regression: minute aliases must NOT be swallowed by the monthly branch.

    pandas 2.3.x emits the 'min' alias for minute-frequency data (also 'T', '2min',
    '15T'). Because 'min'/'MIN'/'MI' all start with 'M' after upper-casing, the monthly
    check ``root.startswith(("M", ...))`` would otherwise return "monthly" -- handing an
    entire high-frequency class the heavily-regularised MONTHLY defaults instead of the
    contract-mandated daily cell (module docstring + CONTRACT item 2: sub-daily->daily).
    """
    assert freq_to_bucket("min") == "daily"
    assert freq_to_bucket("15T") == "daily"
    assert freq_to_bucket("2min") == "daily"
    assert freq_to_bucket("T") == "daily"
    # The minute fix must NOT cannibalise genuine monthly aliases.
    assert freq_to_bucket("M") == "monthly"
    assert freq_to_bucket("MS") == "monthly"
    assert freq_to_bucket("ME") == "monthly"


def test_length_to_bucket_frequency_aware():
    # Daily thresholds: short<180, medium<730
    assert length_to_bucket(50, "daily") == "short"
    assert length_to_bucket(365, "daily") == "medium"
    assert length_to_bucket(2000, "daily") == "long"
    # Monthly thresholds: short<36, medium<72
    assert length_to_bucket(24, "monthly") == "short"
    assert length_to_bucket(60, "monthly") == "medium"
    assert length_to_bucket(120, "monthly") == "long"
    # None / non-positive -> conservative short
    assert length_to_bucket(None, "daily") == "short"
    assert length_to_bucket(0, "daily") == "short"


# ---------------------------------------------------------------------------
# (a) Explicit values pass through unchanged
# ---------------------------------------------------------------------------


def test_explicit_value_passes_through_unchanged():
    params = {"tree_depth": 5, "min_n": 99, "cost_complexity": 0.123}
    out = resolve_default_params(
        "decision_tree", "sklearn", params, freq="D", n_obs=2000, n_features=10
    )
    assert out["tree_depth"] == 5
    assert out["min_n"] == 99
    assert out["cost_complexity"] == 0.123


def test_explicit_value_wins_over_resolution_even_when_zero():
    # 0 is a legitimate explicit value (not the None sentinel) -> must be preserved.
    params = {"tree_depth": 0}
    out = resolve_default_params(
        "decision_tree", "sklearn", params, freq="D", n_obs=50, n_features=5
    )
    assert out["tree_depth"] == 0


def test_input_dict_not_mutated():
    params = {"tree_depth": 5}
    before = dict(params)
    resolve_default_params("decision_tree", "sklearn", params, freq="D", n_obs=2000)
    assert params == before  # input untouched; resolver returns a new dict


def test_unknown_model_returns_params_unchanged():
    params = {"foo": 1}
    out = resolve_default_params("no_such_model", "no_engine", params, freq="D", n_obs=100)
    assert out == {"foo": 1}


def test_none_sentinel_is_resolved_not_preserved():
    # An explicit None means "auto" and MUST be filled, not left as None.
    # NOTE: decision_tree/boost_tree were reverted to pass-through 2026-06-15 (OOS
    # regression on real data), so this contract is now exercised on a still-active
    # model (svm_rbf, which resolves `cost`).
    params = {"cost": None}
    out = resolve_default_params("svm_rbf", "sklearn", params, freq="D", n_obs=2000, n_features=5)
    assert out["cost"] is not None
    assert isinstance(out["cost"], (int, float))


# ---------------------------------------------------------------------------
# (b) None/absent resolves to conservative values that DIFFER by frequency
# ---------------------------------------------------------------------------


def test_resolution_differs_by_frequency_active_model():
    # Same length bucket, different frequency -> different resolved value.
    # NOTE: decision_tree was reverted to pass-through 2026-06-15 (OOS regression on
    # real data); this property is now asserted on svm_rbf's `cost` schedule, which is
    # still active.
    daily = resolve_default_params("svm_rbf", "sklearn", {}, freq="D", n_obs=2000, n_features=5)
    yearly = resolve_default_params("svm_rbf", "sklearn", {}, freq="A", n_obs=2000, n_features=5)
    # daily/long cost=1.0, yearly/long cost=0.3 per _SVM_COST policy.
    assert daily["cost"] == 1.0
    assert yearly["cost"] == 0.3
    assert daily["cost"] != yearly["cost"]


def test_decision_tree_reverted_to_passthrough():
    # REVERT 2026-06-15: decision_tree|sklearn was neutralized (empty policy) after a
    # large OOS regression on real monthly AirPassengers (+60.6%). No overfit params
    # should be injected -> sklearn keeps its library defaults.
    out = resolve_default_params("decision_tree", "sklearn", {}, freq="MS", n_obs=144, n_features=5)
    assert "tree_depth" not in out
    assert "min_n" not in out
    assert "cost_complexity" not in out
    # Also under the freq=None fallback (the realistic-recipe case that triggered revert).
    out_none = resolve_default_params(
        "decision_tree", "sklearn", {}, freq=None, n_obs=103, n_features=5
    )
    assert "tree_depth" not in out_none
    assert "min_n" not in out_none


def test_boost_tree_reverted_to_passthrough():
    # REVERT 2026-06-15: boost_tree was neutralized for all 3 engines after a severe
    # underfit/OOS regression on real monthly AirPassengers (xgboost +236.6%). No overfit
    # params should be injected -> each engine keeps its own library defaults.
    for engine in ("xgboost", "lightgbm", "catboost"):
        out = resolve_default_params("boost_tree", engine, {}, freq="MS", n_obs=144, n_features=12)
        assert "learn_rate" not in out, engine
        assert "tree_depth" not in out, engine
        assert "trees" not in out, engine
        assert "stop_iter" not in out, engine
        assert "reg_lambda" not in out, engine
        assert "reg_alpha" not in out, engine


def test_mtry_fraction_resolves_against_n_features():
    # rand_forest mtry is a FRACTION; daily/long = 0.4 of p.
    out = resolve_default_params("rand_forest", "sklearn", {}, freq="D", n_obs=2000, n_features=10)
    assert out["mtry"] == max(1, round(0.4 * 10))  # == 4
    assert out["trees"] == 500  # constant


def test_mtry_fraction_unset_when_no_n_features():
    # Without n_features a fraction cannot be resolved -> left unset.
    out = resolve_default_params(
        "rand_forest", "sklearn", {}, freq="D", n_obs=2000, n_features=None
    )
    assert "mtry" not in out
    assert out["trees"] == 500  # constant still resolves


def test_null_cell_left_unset_unlimited_depth_bag_tree():
    # bag_tree tree_depth IS wired (param_map maps tree_depth->max_depth).
    # daily/long cell is null (=unlimited) -> must stay unset.
    out = resolve_default_params("bag_tree", "sklearn", {}, freq="D", n_obs=3000, n_features=10)
    assert "tree_depth" not in out  # null cell -> unset
    # short daily bucket caps it at 6.
    short = resolve_default_params("bag_tree", "sklearn", {}, freq="D", n_obs=50, n_features=10)
    assert short["tree_depth"] == 6


def test_rand_forest_tree_depth_phase2_gated():
    # tree_depth is NOT yet a rand_forest spec arg / engine param -> resolver must NOT
    # inject it (would crash sklearn). It stays unset until Phase 2 wires the engine.
    out = resolve_default_params("rand_forest", "sklearn", {}, freq="D", n_obs=50, n_features=10)
    assert "tree_depth" not in out
    # The wired knobs (mtry, min_n, trees) still resolve.
    assert "mtry" in out
    assert "min_n" in out
    assert out["trees"] == 500
    # extra_trees tree_depth likewise gated.
    et = resolve_default_params("extra_trees", "sklearn", {}, freq="D", n_obs=50, n_features=10)
    assert "tree_depth" not in et


def test_ets_boost_seasonal_none_is_valid_not_string():
    # ets_boost seasonal/trend resolve to None on short (a valid component-off value),
    # never the forbidden string "none".
    out = resolve_default_params("ets_boost", "xgboost", {}, freq="MS", n_obs=24, n_features=3)
    # short -> seasonal stays unset (None means "no seasonal component").
    assert out.get("seasonal", None) is None
    assert out.get("seasonal", None) != "none"
    # medium monthly -> additive.
    med = resolve_default_params("ets_boost", "xgboost", {}, freq="MS", n_obs=60, n_features=3)
    assert med["seasonal"] == "additive"


def test_wildcard_engine_match_for_hybrid():
    # arima_boost registered under "arima_boost|*" -> any engine matches.
    out = resolve_default_params("arima_boost", "xgboost", {}, freq="D", n_obs=50, n_features=3)
    assert out["tree_depth"] == 2  # daily/short hybrid depth
    assert out["learn_rate"] == 0.03


# ---------------------------------------------------------------------------
# (c) Graceful fallback when freq is None
# ---------------------------------------------------------------------------


def test_freq_none_uses_conservative_static_fallback():
    # No frequency -> conservative (yearly-ish, short) cell, never crashes.
    # NOTE: decision_tree was reverted to pass-through 2026-06-15; the fallback contract
    # is now asserted on svm_rbf (`cost`), whose schedule is still active.
    out = resolve_default_params("svm_rbf", "sklearn", {}, freq=None, n_obs=None, n_features=5)
    # yearly/short cost = 0.1 (most-regularised corner).
    assert out["cost"] == 0.1


def test_freq_none_does_not_crash_for_any_registered_model():
    for key in [
        ("boost_tree", "xgboost"),
        ("boost_tree", "lightgbm"),
        ("boost_tree", "catboost"),
        ("rand_forest", "sklearn"),
        ("mlp", "sklearn"),
        ("svm_rbf", "sklearn"),
        ("linear_reg", "sklearn"),
        ("prophet_reg", "prophet"),
        ("arima_reg", "auto_arima"),
        ("recursive_reg", "skforecast"),
    ]:
        out = resolve_default_params(key[0], key[1], {}, freq=None, n_obs=None)
        assert isinstance(out, dict)


def test_empty_params_and_none_params_safe():
    # decision_tree is reverted to pass-through (empty policy) 2026-06-15, so it now
    # returns {} for empty input — assert it returns a dict (does not crash), not that
    # it is truthy.
    assert isinstance(
        resolve_default_params("decision_tree", "sklearn", {}, freq="D", n_obs=100), dict
    )


# ---------------------------------------------------------------------------
# (d) ROOT-CAUSE FIX 2026-06-18: frequency is inferred from the ORIGINAL
#     (pre-recipe) frame, not the baked frame.
# ---------------------------------------------------------------------------


def test_freq_inferred_from_original_when_recipe_consumes_date():
    # Realistic TS recipes consume the date column during bake (step_date with
    # keep_original_date=False), leaving the BAKED frame with no datetime column.
    # Inferring freq from the baked frame returns None and collapses the resolver to
    # its most-regularised STATIC cell — the documented cause of the decision_tree
    # (+60%) / boost_tree (+236%) OOS underfit. The resolver context derivation must
    # therefore prefer the ORIGINAL (pre-recipe) frame, which still carries the date.
    from py_parsnip.model_spec import _derive_fit_time_context
    from py_parsnip import rand_forest

    baked = pd.DataFrame(  # post-recipe: date consumed, only engineered numerics remain
        {"x_trend": range(24), "fourier_sin_1": [0.0] * 24, "passengers": range(100, 124)}
    )
    original = pd.DataFrame(  # pre-recipe: still carries the date column
        {
            "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
            "passengers": range(100, 124),
        }
    )
    spec = rand_forest()

    freq, n_obs, _ = _derive_fit_time_context(
        spec, baked, "passengers ~ .", None, original_training_data=original
    )
    assert freq is not None and freq.upper().startswith("M")  # monthly, from original
    assert n_obs == 24  # n_obs still reflects the baked frame the model fits on

    # Without the original frame the baked frame has no date -> freq=None (the old bug).
    freq_none, _, _ = _derive_fit_time_context(spec, baked, "passengers ~ .", None)
    assert freq_none is None
    # None params should not crash.
    out = resolve_default_params("decision_tree", "sklearn", None, freq="D", n_obs=100)
    assert isinstance(out, dict)


# ---------------------------------------------------------------------------
# End-to-end: wiring through ModelSpec.fit() (standard mold/forge path)
# ---------------------------------------------------------------------------


def _make_ts_frame(n, freq):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-01-01", periods=n, freq=freq)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})


def test_end_to_end_active_model_resolves_and_differs_by_frequency():
    # End-to-end wiring proof on a STILL-ACTIVE model (svm_rbf). decision_tree was
    # reverted to pass-through 2026-06-15, so it no longer resolves; svm_rbf's `cost`
    # schedule remains active and exercises the same ModelSpec.fit() wiring.
    from py_parsnip import svm_rbf

    daily_df = _make_ts_frame(800, "D")
    monthly_df = _make_ts_frame(800, "MS")

    spec = svm_rbf().set_mode("regression")
    # Original spec args are empty (all params unset).
    assert "cost" not in spec.args

    fit_daily = spec.fit(daily_df, "y ~ x1 + x2")
    fit_monthly = spec.fit(monthly_df, "y ~ x1 + x2")

    # Resolved spec carried on the fit reflects frequency-aware defaults.
    cost_daily = fit_daily.spec.args["cost"]
    cost_monthly = fit_monthly.spec.args["cost"]
    assert cost_daily is not None
    assert cost_monthly is not None
    # daily/long cost=1.0 vs monthly/long cost=0.5 -> they DIFFER by frequency.
    assert cost_daily != cost_monthly

    # The user's original spec is untouched (immutable, reusable).
    assert "cost" not in spec.args


def test_end_to_end_decision_tree_reverted_is_passthrough():
    # REVERT 2026-06-15: decision_tree resolves NOTHING -> spec args stay empty and the
    # sklearn library default (unlimited depth) applies. The fit must still succeed.
    from py_parsnip import decision_tree

    monthly_df = _make_ts_frame(800, "MS")
    spec = decision_tree().set_mode("regression")
    fit = spec.fit(monthly_df, "y ~ x1 + x2")
    # No overfit param was injected by the resolver.
    assert "tree_depth" not in fit.spec.args
    assert "min_n" not in fit.spec.args
    assert "cost_complexity" not in fit.spec.args


def test_end_to_end_explicit_value_preserved_through_fit():
    from py_parsnip import decision_tree

    df = _make_ts_frame(800, "D")
    spec = decision_tree(tree_depth=3).set_mode("regression")
    fit = spec.fit(df, "y ~ x1 + x2")
    # Explicit tree_depth=3 must survive resolution exactly (revert does not affect
    # explicit user overrides).
    assert fit.spec.args["tree_depth"] == 3


def test_end_to_end_no_date_column_still_fits():
    # No datetime column -> freq uninferable -> conservative fallback, no crash.
    # decision_tree is reverted (pass-through); the fit must still succeed and inject
    # no overfit params.
    from py_parsnip import decision_tree

    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "y": rng.normal(size=120),
            "x1": rng.normal(size=120),
            "x2": rng.normal(size=120),
        }
    )
    spec = decision_tree().set_mode("regression")
    fit = spec.fit(df, "y ~ x1 + x2")
    # Reverted: no tree_depth injected (sklearn library default applies).
    assert "tree_depth" not in fit.spec.args
