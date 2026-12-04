"""
Overfit-safe defaults for the ts_native model family.

This family routes overfit-prone hyper-parameters through the central
frequency-adaptive resolver (``py_parsnip.utils.default_params``). The spec
functions now default these params to ``None`` (the "auto, resolve me" sentinel)
and OMIT them from ``spec.args`` when unset, so the resolver fills a conservative,
frequency/length-aware default at FIT time. Explicit user values always flow
through untouched.

Models covered here (the auto-resolved knobs in parentheses):
  * arima_reg      (non_seasonal_ar / non_seasonal_ma — caps on the auto path,
                    exact orders on the manual statsmodels path)
  * prophet_reg    (n_changepoints, changepoint_prior_scale,
                    seasonality_prior_scale, changepoint_range)
  * exp_smoothing  (damping)
  * varmax_reg     (non_seasonal_ar, non_seasonal_ma)
  * recursive_reg  (lags)
  * window_reg     (window_size)

Each model is checked on two axes:
  (a) DEFAULT (unset) -> omitted from spec.args -> resolver fills a conservative,
      frequency-aware value (and the value DIFFERS by frequency/length where the
      policy says it should),
  (b) EXPLICIT user value -> preserved verbatim through construction AND through
      the resolver (backward compatibility / no silent override).
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    arima_reg,
    prophet_reg,
    exp_smoothing,
    varmax_reg,
    window_reg,
    recursive_reg,
    rand_forest,
)
from py_parsnip.utils.default_params import resolve_default_params

# ---------------------------------------------------------------------------
# arima_reg — engine-aware: caps on the auto path, exact orders on manual path
# ---------------------------------------------------------------------------


class TestArimaRegOverfitDefaults:
    def test_manual_default_preserves_exact_zero_order(self):
        """Manual statsmodels path: unset (p, q) keep the historical 0 (ARIMA(0,d,0))."""
        spec = arima_reg()  # default engine == "statsmodels"
        assert spec.engine == "statsmodels"
        assert spec.args["non_seasonal_ar"] == 0
        assert spec.args["non_seasonal_ma"] == 0
        # d is still the conservative 0 default.
        assert spec.args["non_seasonal_differences"] == 0

    @pytest.mark.parametrize("engine", ["statsforecast", "auto_arima"])
    def test_auto_path_omits_caps_so_resolver_can_fill(self, engine):
        """Auto-search engines: unset (p, q) are OMITTED so the resolver fills caps."""
        spec = arima_reg(engine=engine)
        assert "non_seasonal_ar" not in spec.args
        assert "non_seasonal_ma" not in spec.args

    def test_auto_cap_resolves_conservatively_and_differs_by_freq(self):
        # daily/short caps p=q=2 (well below the library default of 5).
        short = resolve_default_params("arima_reg", "statsforecast", {}, freq="D", n_obs=50)
        assert short["non_seasonal_ar"] == 2
        assert short["non_seasonal_ma"] == 2
        # monthly/long is even more constrained on p? No -> monthly/long caps = 3.
        monthly_long = resolve_default_params(
            "arima_reg", "statsforecast", {}, freq="MS", n_obs=120
        )
        assert monthly_long["non_seasonal_ar"] == 3
        # yearly/short = 1 (most regularised).
        yearly = resolve_default_params("arima_reg", "statsforecast", {}, freq="A", n_obs=5)
        assert yearly["non_seasonal_ar"] == 1
        # The resolved cap is strictly below the library's flat max_p=5.
        assert short["non_seasonal_ar"] < 5

    def test_explicit_cap_overrides_on_auto_path(self):
        spec = arima_reg(non_seasonal_ar=4, non_seasonal_ma=3, engine="statsforecast")
        assert spec.args["non_seasonal_ar"] == 4
        assert spec.args["non_seasonal_ma"] == 3
        # And survives the resolver verbatim.
        out = resolve_default_params(
            "arima_reg", "statsforecast", dict(spec.args), freq="D", n_obs=50
        )
        assert out["non_seasonal_ar"] == 4
        assert out["non_seasonal_ma"] == 3

    def test_explicit_order_overrides_on_manual_path(self):
        spec = arima_reg(non_seasonal_ar=2, non_seasonal_ma=1)
        assert spec.args["non_seasonal_ar"] == 2
        assert spec.args["non_seasonal_ma"] == 1


# ---------------------------------------------------------------------------
# prophet_reg
# ---------------------------------------------------------------------------


class TestProphetRegOverfitDefaults:
    OVERFIT_KEYS = (
        "n_changepoints",
        "changepoint_prior_scale",
        "seasonality_prior_scale",
        "changepoint_range",
    )

    def test_default_omits_overfit_knobs(self):
        spec = prophet_reg()
        for k in self.OVERFIT_KEYS:
            assert k not in spec.args, f"{k} should be unset (None+omit) by default"
        # Non-overfit knobs stay present with their defaults.
        assert spec.args["growth"] == "linear"
        assert spec.args["seasonality_mode"] == "additive"

    def test_resolves_conservatively_and_differs_by_length(self):
        short = resolve_default_params(
            "prophet_reg", "prophet", {}, freq="D", n_obs=50, n_features=0
        )
        long = resolve_default_params(
            "prophet_reg", "prophet", {}, freq="D", n_obs=3000, n_features=0
        )
        # daily/short: 5 changepoints, tight prior, pulled-back range.
        assert short["n_changepoints"] == 5
        assert short["changepoint_prior_scale"] == 0.01
        assert short["changepoint_range"] == 0.7
        # daily/long: Prophet's tuned defaults restored on ample data.
        assert long["n_changepoints"] == 25
        assert long["changepoint_prior_scale"] == 0.05
        assert long["changepoint_range"] == 0.8
        # They differ by length.
        assert short["n_changepoints"] != long["n_changepoints"]
        assert short["changepoint_prior_scale"] != long["changepoint_prior_scale"]

    def test_explicit_values_override(self):
        spec = prophet_reg(
            n_changepoints=40,
            changepoint_prior_scale=0.5,
            seasonality_prior_scale=2.0,
            changepoint_range=0.95,
        )
        assert spec.args["n_changepoints"] == 40
        assert spec.args["changepoint_prior_scale"] == 0.5
        assert spec.args["seasonality_prior_scale"] == 2.0
        assert spec.args["changepoint_range"] == 0.95
        # Survive the resolver verbatim even on a short series.
        out = resolve_default_params(
            "prophet_reg", "prophet", dict(spec.args), freq="D", n_obs=50, n_features=0
        )
        assert out["n_changepoints"] == 40
        assert out["changepoint_prior_scale"] == 0.5
        assert out["seasonality_prior_scale"] == 2.0
        assert out["changepoint_range"] == 0.95


# ---------------------------------------------------------------------------
# exp_smoothing — damping
# ---------------------------------------------------------------------------


class TestExpSmoothingOverfitDefaults:
    def test_default_omits_damping(self):
        spec = exp_smoothing()
        assert "damping" not in spec.args

    def test_resolves_damped_on_short_undamped_on_long(self):
        short = resolve_default_params("exp_smoothing", "statsmodels", {}, freq="D", n_obs=50)
        long = resolve_default_params("exp_smoothing", "statsmodels", {}, freq="D", n_obs=3000)
        # Damped trend is the safer default for short/medium; undamped only when long.
        assert short["damping"] is True
        assert long["damping"] is False

    def test_explicit_damping_overrides(self):
        # damping requires trend to be set (existing validation).
        spec = exp_smoothing(trend="additive", damping=False)
        assert spec.args["damping"] is False
        out = resolve_default_params(
            "exp_smoothing", "statsmodels", dict(spec.args), freq="D", n_obs=50
        )
        assert out["damping"] is False  # explicit False not flipped to True

    def test_damping_still_requires_trend(self):
        with pytest.raises(ValueError):
            exp_smoothing(damping=True)  # trend is None


# ---------------------------------------------------------------------------
# varmax_reg
# ---------------------------------------------------------------------------


class TestVarmaxRegOverfitDefaults:
    def test_default_omits_ar_ma(self):
        spec = varmax_reg()
        assert "non_seasonal_ar" not in spec.args
        assert "non_seasonal_ma" not in spec.args
        assert spec.args["trend"] == "c"  # non-overfit knob preserved

    def test_resolves_conservatively_var1_with_p2_only_for_long_daily(self):
        # Most cells stay VAR(1); MA stays 0 (pure VAR) everywhere.
        monthly = resolve_default_params("varmax_reg", "statsmodels", {}, freq="MS", n_obs=24)
        assert monthly["non_seasonal_ar"] == 1
        assert monthly["non_seasonal_ma"] == 0
        # p=2 only for long daily series with ample obs per coefficient.
        daily_long = resolve_default_params("varmax_reg", "statsmodels", {}, freq="D", n_obs=3000)
        assert daily_long["non_seasonal_ar"] == 2
        assert daily_long["non_seasonal_ma"] == 0

    def test_explicit_values_override(self):
        spec = varmax_reg(non_seasonal_ar=3, non_seasonal_ma=2)
        assert spec.args["non_seasonal_ar"] == 3
        assert spec.args["non_seasonal_ma"] == 2
        out = resolve_default_params(
            "varmax_reg", "statsmodels", dict(spec.args), freq="MS", n_obs=24
        )
        assert out["non_seasonal_ar"] == 3
        assert out["non_seasonal_ma"] == 2


# ---------------------------------------------------------------------------
# recursive_reg — lags
# ---------------------------------------------------------------------------


class TestRecursiveRegOverfitDefaults:
    def test_default_omits_lags(self):
        spec = recursive_reg(base_model=rand_forest(trees=10))
        assert "lags" not in spec.args

    def test_resolves_one_cycle_and_differs_by_frequency(self):
        daily = resolve_default_params("recursive_reg", "skforecast", {}, freq="D", n_obs=50)
        weekly = resolve_default_params("recursive_reg", "skforecast", {}, freq="W", n_obs=30)
        # ~one seasonal cycle: daily/short=7, weekly/short=4.
        assert daily["lags"] == 7
        assert weekly["lags"] == 4
        assert daily["lags"] != weekly["lags"]

    def test_explicit_lags_override(self):
        spec = recursive_reg(base_model=rand_forest(trees=10), lags=21)
        assert spec.args["lags"] == 21
        out = resolve_default_params(
            "recursive_reg", "skforecast", dict(spec.args), freq="D", n_obs=50
        )
        assert out["lags"] == 21

    def test_explicit_list_lags_override(self):
        spec = recursive_reg(base_model=rand_forest(trees=10), lags=[1, 7, 14])
        assert spec.args["lags"] == [1, 7, 14]


# ---------------------------------------------------------------------------
# window_reg — window_size
# ---------------------------------------------------------------------------


class TestWindowRegOverfitDefaults:
    def test_default_omits_window_size(self):
        spec = window_reg()
        assert "window_size" not in spec.args
        assert spec.args["method"] == "mean"

    def test_resolves_one_cycle_and_differs_by_frequency(self):
        daily = resolve_default_params("window_reg", "parsnip", {}, freq="D", n_obs=50)
        monthly_long = resolve_default_params("window_reg", "parsnip", {}, freq="MS", n_obs=120)
        assert daily["window_size"] == 7
        assert monthly_long["window_size"] == 12
        assert daily["window_size"] != monthly_long["window_size"]

    def test_explicit_window_size_override(self):
        spec = window_reg(window_size=30)
        assert spec.args["window_size"] == 30
        out = resolve_default_params("window_reg", "parsnip", dict(spec.args), freq="D", n_obs=50)
        assert out["window_size"] == 30


# ---------------------------------------------------------------------------
# Graceful fallback: no frequency -> conservative static cell, never crashes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model,engine",
    [
        ("arima_reg", "statsforecast"),
        ("prophet_reg", "prophet"),
        ("exp_smoothing", "statsmodels"),
        ("varmax_reg", "statsmodels"),
        ("recursive_reg", "skforecast"),
        ("window_reg", "parsnip"),
    ],
)
def test_freq_none_resolves_without_crash(model, engine):
    out = resolve_default_params(model, engine, {}, freq=None, n_obs=None, n_features=0)
    assert isinstance(out, dict)


# ---------------------------------------------------------------------------
# End-to-end: an unset (None+omit) overfit param must still FIT without crashing
# (the engine consumes the resolved/library default), AND an explicit value must
# survive the fit. We deliberately do NOT assert on whether the central resolver
# wiring has mutated ``fit.spec.args`` (that wiring lives in model_spec.py, which
# this family does not own) — only on behaviour we own: fitting succeeds and
# explicit values are honoured. The resolver-fill behaviour itself is asserted
# directly above via resolve_default_params.
# ---------------------------------------------------------------------------


def _ts_frame(n, freq):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2015-01-01", periods=n, freq=freq)
    y = 10.0 + np.linspace(0, 5, n) + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"date": dates, "y": y})


class TestEndToEndFitWithUnsetParams:
    def test_window_reg_fits_with_unset_window_size(self):
        """Omitted window_size must not break fitting (resolver/library default applies)."""
        spec = window_reg()
        assert "window_size" not in spec.args  # original spec untouched
        fit = spec.fit(_ts_frame(200, "D"), "y ~ date")
        preds = fit.predict(
            _ts_frame(10, "D").assign(date=pd.date_range("2015-07-20", periods=10, freq="D"))
        )
        assert ".pred" in preds.columns
        # The effective window used is a positive integer (resolved or library default).
        eff = fit.spec.args.get("window_size") or fit.fit_data.get("model", {}).get("window_size")
        assert eff is None or int(eff) >= 1
        # Original spec remains immutable / reusable.
        assert "window_size" not in spec.args

    def test_window_reg_explicit_value_preserved_through_fit(self):
        spec = window_reg(window_size=5)
        fit = spec.fit(_ts_frame(200, "D"), "y ~ date")
        # Explicit value must survive (whatever path resolution takes).
        assert fit.spec.args["window_size"] == 5
        assert fit.fit_data["model"]["window_size"] == 5

    def test_recursive_reg_fits_with_unset_lags(self):
        spec = recursive_reg(base_model=rand_forest(trees=20))
        assert "lags" not in spec.args
        # Must fit without KeyError despite lags being omitted.
        fit = spec.fit(_ts_frame(300, "D"), "y ~ date")
        assert fit is not None
        assert "lags" not in spec.args  # original untouched

    def test_recursive_reg_explicit_lags_preserved_through_fit(self):
        spec = recursive_reg(base_model=rand_forest(trees=20), lags=10)
        fit = spec.fit(_ts_frame(300, "D"), "y ~ date")
        assert fit.spec.args["lags"] == 10
