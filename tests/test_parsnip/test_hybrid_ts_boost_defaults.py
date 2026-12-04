"""
Overfit-safe defaults for the hybrid_ts_boost family.

Family: arima_boost, prophet_boost, lm_boost, stl_boost, ets_boost, gam_boost.

These tests verify the Phase-2 wiring for this family:
  (a) every overfit-prone spec default is now the auto sentinel (None) so the central
      resolver can fill it at FIT TIME (the spec signature no longer bakes depth=6 etc.),
  (b) explicit user values are OVERRIDES that flow through untouched (backward-compat),
  (c) at fit time the central frequency/length-aware resolver fills the unset knobs with
      conservative values that DIFFER by frequency, and the engine consumes the resolved
      values (no re-imposed library overfit default),
  (d) fits never crash on any frequency/length, including the freq-uninferable fallback,
  (e) the ETS engine normalises the resolver's "additive"/"multiplicative" component
      strings to statsmodels' "add"/"mul" and degrades gracefully (never crashes) when a
      seasonal component is resolved without a seasonal_period.

Real (deterministic, RNG-seeded) data only — no mocks.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    arima_boost,
    prophet_boost,
    lm_boost,
    stl_boost,
    ets_boost,
    gam_boost,
)
from py_parsnip.utils.default_params import resolve_default_params

# ---------------------------------------------------------------------------
# Data helpers (deterministic)
# ---------------------------------------------------------------------------


def _make_ts_frame(n, freq, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n, freq=freq)
    t = np.arange(n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # trend + mild seasonality + exog signal + non-linear residual structure + noise
    y = (
        10.0
        + 0.05 * t
        + 3.0 * np.sin(2 * np.pi * t / 12)
        + 0.8 * x1
        - 0.4 * x2
        + 0.3 * x1 * x2
        + rng.normal(scale=0.5, size=n)
    )
    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})


# Shared overfit-prone XGBoost stage-2 knobs that every hybrid spec must now default None.
_BOOST_KNOBS = (
    "trees",
    "tree_depth",
    "learn_rate",
    "min_n",
    "loss_reduction",
    "sample_size",
    "mtry",
)

_FAMILY = {
    "arima_boost": arima_boost,
    "prophet_boost": prophet_boost,
    "lm_boost": lm_boost,
    "stl_boost": stl_boost,
    "ets_boost": ets_boost,
    "gam_boost": gam_boost,
}


def _resolved_spec(spec, df, *, freq="MS", date_col="date"):
    """Return the spec the central ModelSpec.fit() chokepoint would hand to the engine.

    The central frequency-adaptive resolver lives in py_parsnip.utils.default_params and is
    invoked once per fit from ModelSpec.fit() (Phase-1 wiring). These end-to-end tests verify
    the *engine consumption* side of this family's contribution: that each engine consumes the
    already-resolved spec.args and never re-imposes its own overfit default. We build the
    resolved spec exactly as ModelSpec.fit() does (resolve_default_params + dataclasses.replace
    on the frozen spec) so the test exercises the real engine code path independently of any
    in-flight Phase-1 wiring state in the shared tree. Once ModelSpec.fit() resolves centrally,
    fitting the *unresolved* spec yields the identical result.
    """
    import dataclasses

    n_obs = len(df)
    n_features = sum(
        1 for c in df.columns if c not in ("date", "y") and pd.api.types.is_numeric_dtype(df[c])
    )
    resolved_args = resolve_default_params(
        spec.model_type,
        spec.engine,
        dict(spec.args),
        freq=freq,
        n_obs=n_obs,
        n_features=n_features,
    )
    return dataclasses.replace(spec, args=resolved_args)


# ---------------------------------------------------------------------------
# (a) Spec defaults are the auto sentinel (None)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,factory", list(_FAMILY.items()))
def test_boost_knobs_default_to_none_sentinel(name, factory):
    spec = factory()
    for knob in _BOOST_KNOBS:
        assert (
            spec.args.get(knob) is None
        ), f"{name}.{knob} should default to None, got {spec.args.get(knob)!r}"


def test_base_model_overfit_knobs_default_none():
    # prophet base-model trend/seasonality regularisers
    p = prophet_boost()
    for k in (
        "changepoint_prior_scale",
        "seasonality_prior_scale",
        "n_changepoints",
        "changepoint_range",
    ):
        assert p.args.get(k) is None, f"prophet_boost.{k} should default None"
    # lm base-LM regularisation
    assert lm_boost().args.get("penalty") is None
    assert lm_boost().args.get("mixture") is None
    # stl robust safeguard
    assert stl_boost().args.get("robust") is None
    # ets base-model components (None is a VALID component-off value, never the string)
    assert ets_boost().args.get("trend") is None
    assert ets_boost().args.get("seasonal") is None
    # gam base-model flexibility + selection
    assert gam_boost().args.get("n_splines") is None
    assert gam_boost().args.get("select_features") is None


def test_no_hardcoded_overfit_values_in_spec():
    # Regression guard: the old baked-in overfit values must be gone from the defaults.
    for name, factory in _FAMILY.items():
        spec = factory()
        assert spec.args.get("tree_depth") != 6, f"{name} still bakes tree_depth=6"
        assert spec.args.get("trees") != 100, f"{name} still bakes trees=100"
        # ets/gam previously defaulted learn_rate=0.3 (aggressive)
        assert spec.args.get("learn_rate") not in (0.1, 0.3), f"{name} still bakes a learn_rate"


# ---------------------------------------------------------------------------
# (b) Explicit user values override and flow through untouched
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,factory", list(_FAMILY.items()))
def test_explicit_values_preserved_in_spec(name, factory):
    spec = factory(trees=137, tree_depth=4, learn_rate=0.07, min_n=9, sample_size=0.77, mtry=0.66)
    assert spec.args["trees"] == 137
    assert spec.args["tree_depth"] == 4
    assert spec.args["learn_rate"] == 0.07
    assert spec.args["min_n"] == 9
    assert spec.args["sample_size"] == 0.77
    assert spec.args["mtry"] == 0.66


def test_explicit_values_win_over_resolution():
    # Resolver must return an explicit value verbatim, never overwrite it.
    spec = arima_boost(tree_depth=6, trees=100, learn_rate=0.1)
    resolved = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="MS", n_obs=24, n_features=2
    )
    assert resolved["tree_depth"] == 6
    assert resolved["trees"] == 100
    assert resolved["learn_rate"] == 0.1


def test_explicit_zero_value_not_treated_as_unset():
    # loss_reduction=0.0 is a legitimate explicit value (different from unset/None).
    spec = lm_boost(loss_reduction=0.0)
    resolved = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="D", n_obs=50, n_features=2
    )
    assert resolved["loss_reduction"] == 0.0


# ---------------------------------------------------------------------------
# (c) Resolver fills conservative, frequency-aware values for the unset knobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,factory", list(_FAMILY.items()))
def test_resolver_fills_conservative_tree_depth(name, factory):
    spec = factory()
    # short monthly residual series -> shallow stumps (hybrid policy: monthly/short -> 2)
    resolved = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="MS", n_obs=24, n_features=2
    )
    assert resolved["tree_depth"] is not None
    # Conservative: never the old depth-6 default on a short series.
    assert resolved["tree_depth"] <= 3
    # trees and learn_rate also resolved.
    assert resolved["trees"] is not None
    assert resolved["learn_rate"] is not None
    assert resolved["learn_rate"] < 0.3  # never the old aggressive ets/gam 0.3


def test_resolved_tree_depth_differs_by_frequency():
    spec = lm_boost()
    daily_long = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="D", n_obs=2000, n_features=2
    )
    yearly_short = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="YS", n_obs=8, n_features=2
    )
    # daily/long depth=4 vs yearly/short depth=1 -> they DIFFER by frequency/length.
    assert daily_long["tree_depth"] != yearly_short["tree_depth"]
    assert yearly_short["tree_depth"] < daily_long["tree_depth"]


def test_resolver_enables_early_stopping_for_stop_iter_capable_specs():
    # lm/stl/ets/gam wire early stopping; the resolver fills stop_iter (ON) when unset.
    for factory in (lm_boost, stl_boost, ets_boost, gam_boost):
        spec = factory()
        resolved = resolve_default_params(
            spec.model_type, spec.engine, dict(spec.args), freq="D", n_obs=400, n_features=2
        )
        assert resolved.get("stop_iter") is not None
        assert resolved["stop_iter"] > 0


def test_resolver_never_resolves_seasonal_to_string_none():
    # ETS components must be None or "additive"/"multiplicative" — never the string "none".
    spec = ets_boost()
    short = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="MS", n_obs=24
    )
    assert short["seasonal"] is None  # short -> no seasonal component
    long_ = resolve_default_params(
        spec.model_type, spec.engine, dict(spec.args), freq="MS", n_obs=120
    )
    assert long_["seasonal"] in (None, "additive", "multiplicative")
    assert long_["seasonal"] != "none"


# ---------------------------------------------------------------------------
# (d) End-to-end fits never crash and carry resolved defaults
# ---------------------------------------------------------------------------


def test_lm_boost_end_to_end_resolves_and_fits():
    df = _make_ts_frame(60, "MS")
    spec = lm_boost()  # all overfit knobs unset
    rspec = _resolved_spec(spec, df)
    # The resolved spec reflects conservative, fit-time defaults the engine will consume.
    assert rspec.args["tree_depth"] is not None
    assert rspec.args["tree_depth"] <= 3  # monthly/short..medium -> shallow
    # The user's original spec is untouched (immutable, reusable).
    assert spec.args["tree_depth"] is None
    fit = rspec.fit(df, "y ~ x1 + x2", date_col="date")
    # Prediction works (engine consumed the resolved knobs, no crash).
    preds = fit.predict(df.iloc[:5])
    assert ".pred" in preds.columns
    assert len(preds) == 5


def test_lm_boost_explicit_override_survives_fit():
    df = _make_ts_frame(60, "MS")
    spec = lm_boost(tree_depth=5, trees=42)
    rspec = _resolved_spec(spec, df)
    # Explicit values are OVERRIDES — resolution never touches them.
    assert rspec.args["tree_depth"] == 5
    assert rspec.args["trees"] == 42
    fit = rspec.fit(df, "y ~ x1 + x2", date_col="date")
    assert fit.spec.args["tree_depth"] == 5
    assert fit.spec.args["trees"] == 42


@pytest.mark.parametrize("freq,n", [("D", 365), ("MS", 60), ("QS", 40), ("YS", 12)])
def test_stl_boost_fits_across_frequencies(freq, n):
    # season_period must fit the series; use a small period so STL has enough obs.
    df = _make_ts_frame(n, freq)
    period = min(12, max(2, n // 4))
    spec = stl_boost(season_period=period)
    rspec = _resolved_spec(spec, df, freq=freq)
    # robust + booster knobs resolved (not None) so the engine consumes them.
    assert rspec.args["tree_depth"] is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = rspec.fit(df, "y ~ x1 + x2", date_col="date")
    preds = fit.predict(df.iloc[:5])
    assert ".pred" in preds.columns


def test_arima_boost_fits_with_resolved_defaults():
    df = _make_ts_frame(120, "MS")
    spec = arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1)
    rspec = _resolved_spec(spec, df)
    assert rspec.args["tree_depth"] is not None
    assert rspec.args["tree_depth"] <= 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = rspec.fit(df, "y ~ x1 + x2", date_col="date")
    preds = fit.predict(df.iloc[:5])
    assert ".pred" in preds.columns


def test_gam_boost_consumes_resolved_n_splines_and_fits():
    pytest.importorskip("pygam")
    df = _make_ts_frame(80, "MS")
    spec = gam_boost()  # n_splines unset -> resolved (monthly -> >=4)
    rspec = _resolved_spec(spec, df)
    assert rspec.args["n_splines"] is not None
    assert rspec.args["n_splines"] >= 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = rspec.fit(df, "y ~ x1 + x2", date_col="date")
    preds = fit.predict(df.iloc[:5])
    assert ".pred" in preds.columns


def test_ets_boost_fits_with_resolved_components_no_crash():
    # 120 monthly obs -> "long" -> resolver turns trend/seasonal "additive" ON. The engine
    # must normalise "additive" -> "add" for statsmodels and infer a seasonal_period rather
    # than crash (CONTRACT item 4: never break a fit).
    df = _make_ts_frame(120, "MS")
    spec = ets_boost()
    rspec = _resolved_spec(spec, df)
    # trend resolved to a valid component string (engine maps it internally to "add").
    assert rspec.args["trend"] in ("additive", "add")
    assert rspec.args["seasonal"] in (None, "additive", "add", "multiplicative", "mul")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = rspec.fit(df, "y ~ x1 + x2", date_col="date")
    preds = fit.predict(df.iloc[:5])
    assert ".pred" in preds.columns


def test_ets_boost_explicit_additive_trend_normalised():
    # Explicit "additive" (tidymodels convention) must not crash the statsmodels engine.
    df = _make_ts_frame(60, "MS")
    spec = ets_boost(trend="additive", seasonal=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = spec.fit(df, "y ~ x1 + x2", date_col="date")
    assert fit.spec.args["trend"] == "additive"
    preds = fit.predict(df.iloc[:5])
    assert ".pred" in preds.columns


def test_freq_uninferable_does_not_crash_resolver():
    # No frequency -> conservative static fallback, never raises.
    for name, factory in _FAMILY.items():
        spec = factory()
        resolved = resolve_default_params(spec.model_type, spec.engine, dict(spec.args), freq=None)
        assert isinstance(resolved, dict)
        # tree_depth still resolved to a conservative (small) value via the fallback corner.
        assert resolved.get("tree_depth") is not None
        assert resolved["tree_depth"] <= 3
