"""A4-03 (one history-step registry) and A4-04 (unknown sensitivity kwargs raise)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.history_registry import HISTORY_STEP_NAMES, is_history_step
from py_sensitivity import (
    SUPPORTED_METHODS,
    SensitivityError,
    required_history_buffer,
    sensitivity,
)
from py_sensitivity import core
from py_sensitivity.core import allowed_method_kwargs
from py_sensitivity.preprocess import PreprocessBridge
from py_workflows import workflow
from py_workflows.history_bake import recipe_needs_history


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 120
    x = rng.normal(size=n).cumsum()
    z = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n),
            "x": x,
            "z": z,
            "y": 0.5 * x + z + rng.normal(scale=0.1, size=n),
        }
    )


def _steps(build, df):
    return build(recipe("y ~ x + z", df)).prep(df).prepared_steps


def _fit(build, df):
    rec = build(recipe("y ~ x + z", df)).step_naomit()
    return workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn")).fit(df)


HISTORY_CASES = [
    ("lag", lambda r: r.step_lag(["x"], lags=[1, 3]), 3),
    ("lead", lambda r: r.step_lead(["x"], leads=[2, 5]), 5),
    ("rolling", lambda r: r.step_rolling(["x"], window=[4], stats=["mean"]), 4),
    ("diff", lambda r: r.step_diff(["x"], lag=2), 2),
    ("cumcount_sign", lambda r: r.step_cumcount_sign(["x"]), 1),
    ("hampel", lambda r: r.step_hampel(["x"], window=9), 8),
    ("hampel_centered", lambda r: r.step_hampel(["x"], window=9, center=True), 4),
    ("locf_gap", lambda r: r.step_impute_locf(["x"], max_gap=3), 3),
    ("locf_backward", lambda r: r.step_impute_locf(["x"], direction="backward"), 0),
    ("impute_roll_centered", lambda r: r.step_impute_roll(["x"], window=5), 2),
    ("impute_roll_trailing", lambda r: r.step_impute_roll(["x"], window=5, center=False), 4),
]


@pytest.mark.parametrize("name,build,want", HISTORY_CASES, ids=[c[0] for c in HISTORY_CASES])
def test_required_history_buffer_per_step(df, name, build, want):
    assert required_history_buffer(_steps(build, df)) == want


def test_stationary_history_from_fitted_orders(df):
    steps = _steps(lambda r: r.step_stationary(["x"], test="adf"), df)
    assert required_history_buffer(steps) == max(steps[0]._diff_orders.values()) >= 1
    seasonal = _steps(
        lambda r: r.step_stationary(["x"], seasonal_diff=True, seasonal_period=7), df
    )[0]
    assert any(seasonal._seasonal_diff_applied.values())
    assert required_history_buffer([seasonal]) == max(seasonal._diff_orders.values()) + 7


@pytest.mark.parametrize(
    "build,expected",
    [(c[1], True) for c in HISTORY_CASES if c[2] > 0]
    + [
        (lambda r: r.step_normalize(["x"]), False),
        (lambda r: r.step_impute_mean(["x"]), False),
    ],
)
def test_three_consumers_agree(df, build, expected):
    steps = _steps(build, df)

    class _R:
        prepared_steps = steps

    assert recipe_needs_history(_R) is expected
    assert (required_history_buffer(steps) > 0) is expected
    fit = _fit(build, df)
    assert (PreprocessBridge(fit).required_history() > 0) is expected
    if expected:
        bindings = PreprocessBridge(fit).resolve_variables(
            user_names=["x"], exclude_deterministic=False, exclude_features=None, data=df
        )
        assert any(b.requires_history for b in bindings)


def test_registry_names_cover_every_known_history_class():
    for name in (
        "PreparedStepLag",
        "StepStationary",
        "PreparedStepCumcountSign",
        "PreparedStepHampel",
        "PreparedStepImputeLocf",
        "PreparedStepLead",
    ):
        assert is_history_step(name)
    assert not is_history_step("PreparedStepNormalize")
    assert not is_history_step("StepDeseasonalize")
    assert "lagauto" in HISTORY_STEP_NAMES


def test_cumcount_sign_raw_is_not_downgraded(df):
    fit = _fit(lambda r: r.step_cumcount_sign(["x"]), df)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sensitivity(
            fit, df, method="pdp", variables=["x"], perturb="raw", grid_resolution=5, target="y"
        )
    assert not [w for w in caught if "falling back" in str(w.message)]
    assert core._maybe_fallback_to_baked("raw", PreprocessBridge(fit), warn=False) == "raw"


def test_unbounded_history_uses_full_buffer(df):
    fit = _fit(lambda r: r.step_cumcount_sign(["x"]), df)
    bridge = PreprocessBridge(fit, history_buffer=df.iloc[:100].copy())
    full = bridge.bake(df.copy())
    got = bridge.bake_with_history(df.iloc[100:].copy())
    col = [c for c in full.columns if c.endswith("signrun")][0]
    assert np.array_equal(got[col].to_numpy(), full[col].to_numpy()[-len(got) :])


def test_bounded_history_still_uses_tail_only(df):
    fit = _fit(lambda r: r.step_lag(["x"], lags=[2]), df)
    bridge = PreprocessBridge(fit, history_buffer=df.iloc[:100].copy())
    got = bridge.bake_with_history(df.iloc[100:].copy())
    full = bridge.bake(df.copy())
    col = [c for c in full.columns if "lag" in c][0]
    assert np.allclose(got[col].to_numpy(), full[col].to_numpy()[-len(got) :])


# ---------------------------------------------------------------- kwargs ----


@pytest.fixture(scope="module")
def lag_fit(df):
    return _fit(lambda r: r.step_lag(["x"], lags=[1]), df)


def test_typo_kwarg_names_bad_and_allowed_keys(lag_fit, df):
    with pytest.raises(SensitivityError) as err:
        sensitivity(lag_fit, df, method="pdp", variables=["z"], target="y", grid_resoluton=3)
    assert "grid_resoluton" in str(err.value)
    assert "grid_resolution" in str(err.value)


@pytest.mark.parametrize("method", sorted(SUPPORTED_METHODS))
def test_every_method_rejects_unknown_kwarg(lag_fit, df, method):
    with pytest.raises(SensitivityError, match="bogus_kw"):
        sensitivity(lag_fit, df, method=method, variables=["z"], target="y", bogus_kw=1)


@pytest.mark.parametrize("method", sorted(SUPPORTED_METHODS))
def test_allow_list_has_engine_options_and_shared_bag(method):
    allowed = allowed_method_kwargs(method)
    assert {"grid_resolution", "n_bins", "n_trajectories", "shock_pct"} <= allowed
    assert not allowed & {"fit", "bridge", "data", "bindings", "_unused"}


def test_valid_and_shared_bag_kwargs_still_run(lag_fit, df):
    bag = dict(grid_resolution=4, n_bins=5, n_trajectories=3, shock_pct=0.1)
    for method in ("pfi", "pdp", "ice", "ale", "oat", "tornado", "elasticity"):
        sensitivity(
            lag_fit,
            df,
            method=method,
            variables=["z", "x"],
            target="y",
            n_repeats=2,
            sample_size=40,
            random_state=1,
            **bag,
        )
    res = sensitivity(lag_fit, df, method="pdp", variables=["z"], target="y", grid_resolution=3)
    assert set(res.curves.groupby("feature").size()) == {3}


def test_none_valued_extra_kwarg_is_treated_as_not_set():
    """A shared keyword sent as None (the dashboard sends groups=None to every
    method) must not trip the unknown-keyword check; a real value still raises."""
    from py_sensitivity.core import _check_method_kwargs
    from py_sensitivity.exceptions import SensitivityError

    _check_method_kwargs("pdp", {"groups": None})
    with pytest.raises(SensitivityError, match="groups"):
        _check_method_kwargs("pdp", {"groups": {"g": ["x"]}})
