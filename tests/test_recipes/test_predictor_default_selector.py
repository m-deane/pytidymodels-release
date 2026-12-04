"""Policy test: every value/feature recipe step defaults to predictors-only.

POLICY (2026-06-04): recipe steps default their column selector to
``all_numeric_predictors()`` (which excludes the outcome), not ``all_numeric()``.
The outcome is only transformed / used to build features when the user passes
``all_numeric()`` explicitly or names the column. This prevents the outcome-leak
class (scaling/transforming the target corrupts out-of-sample evaluation) and
makes target-derived autoregressive features an explicit, opt-in choice.

Univariate auto-detection (2026-06-04): when a predictors-style request (the
default, or an explicit ``all_numeric_predictors()`` such as the one the dashboard
sends) resolves to ZERO columns, the problem has no numeric predictors — only the
outcome is numeric. The outcome is then the only signal, so the selection falls
back to ``all_numeric()`` automatically. This makes autoregressive FEATURE-CREATION
steps (lag/rolling/…) work without the caller special-casing the univariate setup,
while the multivariate leak protection is untouched (the fallback only fires when
there are no predictors at all).

**Exception (2026-08-16 outcome-leak fix):** in-place rescale steps
(``step_normalize``/``step_center``/``step_scale``/``step_range``) do NOT
participate in this fallback, unlike lag/rolling. Feature-creation steps derive a
NEW column from the outcome, leaving the outcome itself untouched; rescale steps
OVERWRITE the resolved column(s) in place, so falling back to the outcome would
standardize the actual modeling target instead of deriving a predictor from it —
corrupting supervised fitting even in the univariate case. See
``py_recipes/steps/normalize.py`` (``allow_univariate_fallback=False``) and
``tests/test_recipes/test_normalize_outcome_leak.py``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selectors import all_numeric


def _make_df(n: int = 30) -> pd.DataFrame:
    """Multivariate frame: outcome ``y`` + numeric predictor ``x1`` + a date."""
    return pd.DataFrame(
        {
            "y": np.arange(1, n + 1, dtype=float),
            "x1": np.arange(1, n + 1, dtype=float) * 2.0,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )


def _new_columns(rec, df) -> set:
    baked = rec.prep(df).bake(df)
    return set(baked.columns) - set(df.columns)


def _target_derived(cols) -> set:
    """A column is target-derived when 'y' appears as an underscore-delimited token
    (e.g. y_lag_1, lead_y_lead_1, ewm_y_mean_5). Predictors here are 'x1'."""
    return {c for c in cols if "y" in c.split("_")}


# (method name, kwargs) for each TS feature-creation step.
TS_FEATURE_STEPS = [
    ("step_lag", dict(lags=[1])),
    ("step_lead", dict(leads=[1])),
    ("step_diff", dict(lag=1)),
    ("step_rolling", dict(window=3, stats=["mean"])),
    ("step_pct_change", dict(periods=1)),
    ("step_ewm", dict(span=5, statistics=["mean"])),
    ("step_expanding", dict(statistics=["mean"])),
]


@pytest.mark.parametrize("method,kwargs", TS_FEATURE_STEPS, ids=[s[0] for s in TS_FEATURE_STEPS])
def test_ts_feature_default_excludes_outcome(method, kwargs):
    """Default selector must build features from predictors only, never the outcome."""
    df = _make_df()
    rec = recipe("y ~ x1")
    getattr(rec, method)(**kwargs)
    new_cols = _new_columns(rec, df)

    assert new_cols, f"{method} produced no features from the predictor"
    assert not _target_derived(new_cols), (
        f"{method} default selector built target-derived features {_target_derived(new_cols)} "
        f"— the outcome must be excluded by default"
    )


@pytest.mark.parametrize("method,kwargs", TS_FEATURE_STEPS, ids=[s[0] for s in TS_FEATURE_STEPS])
def test_ts_feature_explicit_all_numeric_includes_outcome(method, kwargs):
    """Passing all_numeric() explicitly opts the outcome back in (autoregressive features)."""
    df = _make_df()
    rec = recipe("y ~ x1")
    getattr(rec, method)(all_numeric(), **kwargs)
    new_cols = _new_columns(rec, df)

    assert _target_derived(
        new_cols
    ), f"{method}(all_numeric(), ...) must build target-derived features; got {sorted(new_cols)}"


@pytest.mark.parametrize("method,kwargs", TS_FEATURE_STEPS, ids=[s[0] for s in TS_FEATURE_STEPS])
def test_ts_feature_named_outcome_includes_outcome(method, kwargs):
    """Naming the outcome column explicitly opts it in too."""
    df = _make_df()
    rec = recipe("y ~ x1")
    getattr(rec, method)(["y"], **kwargs)
    new_cols = _new_columns(rec, df)

    assert _target_derived(
        new_cols
    ), f"{method}(['y'], ...) must build target-derived features; got {sorted(new_cols)}"


def _univariate_df(n: int = 30) -> pd.DataFrame:
    """Univariate frame: only the outcome ``y`` is numeric (plus a date)."""
    return pd.DataFrame(
        {
            "y": np.arange(1, n + 1, dtype=float),
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )


@pytest.mark.parametrize("method,kwargs", TS_FEATURE_STEPS, ids=[s[0] for s in TS_FEATURE_STEPS])
def test_ts_feature_univariate_default_uses_outcome(method, kwargs):
    """Univariate auto-detection: with no numeric predictors the default selector
    falls back to the outcome and builds autoregressive features from it."""
    df = _univariate_df()
    rec = recipe("y ~ .")
    getattr(rec, method)(**kwargs)
    new_cols = _new_columns(rec, df)

    assert _target_derived(
        new_cols
    ), f"{method} on a univariate series must auto-use the outcome; got {sorted(new_cols)}"


@pytest.mark.parametrize("method,kwargs", TS_FEATURE_STEPS, ids=[s[0] for s in TS_FEATURE_STEPS])
def test_ts_feature_univariate_default_is_silent(method, kwargs):
    """Auto-detection is silent — no empty-selection / leak warning on the common
    univariate forecasting path."""
    df = _univariate_df()
    rec = recipe("y ~ .")
    getattr(rec, method)(**kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec.prep(df).bake(df)
    offending = [str(w.message) for w in caught if "all_numeric_predictors" in str(w.message)]
    assert not offending, f"{method} should not warn on univariate auto-detection: {offending}"


@pytest.mark.parametrize("method,kwargs", TS_FEATURE_STEPS, ids=[s[0] for s in TS_FEATURE_STEPS])
def test_ts_feature_univariate_explicit_predictors_selector_falls_back(method, kwargs):
    """Dashboard path: an EXPLICIT all_numeric_predictors() selector (role-tagged)
    also auto-falls-back to the outcome on a univariate series."""
    from py_recipes.selectors import all_numeric_predictors

    df = _univariate_df()
    rec = recipe("y ~ .")
    getattr(rec, method)(all_numeric_predictors(), **kwargs)
    new_cols = _new_columns(rec, df)
    assert _target_derived(new_cols), (
        f"{method}(all_numeric_predictors()) on a univariate series must fall back to "
        f"the outcome; got {sorted(new_cols)}"
    )


def test_value_transform_univariate_excludes_outcome():
    """An in-place rescale step (step_normalize) on a univariate series must NOT
    fall back to the outcome, unlike feature-creation steps (step_lag/...).

    Regression test for the outcome-leak bug: step_normalize overwrites its
    resolved columns in place, so letting the univariate auto-detection fallback
    select the outcome would z-score the actual modeling target (mean->0,
    std->1), corrupting supervised fitting. With zero numeric predictors and no
    prior feature-creation step, step_normalize must be a no-op.
    """
    df = _univariate_df()
    original_y = df["y"].copy()
    baked = recipe("y ~ .").step_normalize().prep(df).bake(df)
    pd.testing.assert_series_equal(baked["y"], original_y, check_names=False)


def test_value_transform_default_excludes_outcome():
    """A value-transform step (step_log) must not transform the outcome by default.

    With the preserve-by-default policy (inplace=False), the predictor is
    log-transformed into a NEW ``x1_log`` column while the original ``x1`` and
    the outcome ``y`` are both left untouched. The leak-protection contract
    (outcome excluded from the default selection) is unchanged.
    """
    df = pd.DataFrame(
        {
            "y": np.arange(1, 21, dtype=float),
            "x1": np.arange(1, 21, dtype=float) * 3.0,
        }
    )
    original_y = df["y"].copy()
    rec = recipe("y ~ x1").step_log()
    baked = rec.prep(df).bake(df)
    # Outcome column is preserved unchanged (excluded from default selection).
    pd.testing.assert_series_equal(baked["y"], original_y, check_names=False)
    # There must be NO log-transformed outcome column (no leak).
    assert "y_log" not in baked.columns, "outcome must not be transformed by default"
    # The predictor gets a new transformed column; the original is preserved.
    assert "x1_log" in baked.columns, "predictor should produce a transformed column"
    expected_x1_log = np.log(df["x1"].values)
    assert np.allclose(baked["x1_log"].values, expected_x1_log), "predictor should be transformed"
