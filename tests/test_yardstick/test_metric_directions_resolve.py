"""Tests for py_yardstick.resolve_metric_direction and BUILTIN_METRIC_DIRECTIONS."""

import warnings

import pytest

from py_yardstick import directions
from py_yardstick.directions import (
    BUILTIN_METRIC_DIRECTIONS,
    get_metric_direction,
    register_metric_direction,
    resolve_metric_direction,
)

AC1 = {
    "r_squared": "maximize",
    "rsq": "maximize",
    "accuracy": "maximize",
    "roc_auc": "maximize",
    "rmse": "minimize",
    "mae": "minimize",
    "aic": "minimize",
    "bic": "minimize",
    "deviance": "minimize",
    "rmsle": "minimize",
    "pinball": "minimize",
    "quantile_loss": "minimize",
}


@pytest.fixture(autouse=True)
def _restore_registry():
    saved = dict(directions._DIRECTIONS)
    yield
    directions._DIRECTIONS.clear()
    directions._DIRECTIONS.update(saved)


@pytest.mark.parametrize("name,want", sorted(AC1.items()))
def test_builtin_names_resolve_without_warning(name, want):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_metric_direction(name) == want


def test_table_is_read_only():
    with pytest.raises(TypeError):
        BUILTIN_METRIC_DIRECTIONS["rmse"] = "maximize"  # type: ignore[index]


def test_unknown_minimizes_and_warns_every_call():
    for _ in range(2):
        with pytest.warns(UserWarning, match="register_metric_direction") as rec:
            assert resolve_metric_direction("zz_unknown_metric") == "minimize"
        assert "zz_unknown_metric" in str(rec[0].message)


def test_registry_override_wins():
    register_metric_direction("rmse", "maximize")
    assert resolve_metric_direction("rmse") == "maximize"


def test_attribute_path():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_metric_direction("rank_ic") == "maximize"
        assert resolve_metric_direction("weighted_interval_score") == "minimize"
        assert resolve_metric_direction("sharpe") == "maximize"


def test_case_insensitive():
    assert resolve_metric_direction("R_Squared") == resolve_metric_direction("r_squared")
    register_metric_direction("Zz_Custom", "maximize")
    assert resolve_metric_direction("ZZ_CUSTOM") == "maximize"


def test_get_metric_direction_is_registry_only():
    assert get_metric_direction("rmse") is None
