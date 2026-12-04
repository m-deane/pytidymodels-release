"""py_tune and py_workflowsets resolve metric direction exactly as py_yardstick does (AC4)."""

import warnings

import pytest

import importlib

tune_mod = importlib.import_module("py_tune.tune")
from py_tune.racing import _is_maximize_metric
from py_workflowsets.ranking import _is_lower_better
from py_yardstick.directions import BUILTIN_METRIC_DIRECTIONS, resolve_metric_direction

PREVIOUSLY_DISAGREEING = ["aic", "bic", "deviance", "pinball", "quantile_loss", "rmsle"]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", sorted(BUILTIN_METRIC_DIRECTIONS) + ["ac4_unknown_metric"])
def test_three_paths_agree(name):
    want_max = resolve_metric_direction(name) == "maximize"
    assert (not _is_lower_better(name)) == want_max
    assert _is_maximize_metric(name) == want_max
    assert tune_mod._resolve_maximize(name, tune_mod._INFER) == want_max


@pytest.mark.parametrize("name", PREVIOUSLY_DISAGREEING)
def test_workflowset_path_minimizes_formerly_disagreeing_metric(name):
    assert _is_lower_better(name) is True


@pytest.mark.parametrize("explicit", [True, False])
def test_explicit_maximize_overrides_inference(explicit):
    assert tune_mod._resolve_maximize("rmse", explicit) is explicit
    assert tune_mod._resolve_maximize("r_squared", explicit) is explicit


def test_unknown_metric_warns_and_minimizes():
    with pytest.warns(UserWarning):
        assert _is_lower_better("ac4_unknown_metric") is True
