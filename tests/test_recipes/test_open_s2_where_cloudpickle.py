"""where(): optional cloudpickle path for lambda / local predicates."""

import pickle
import sys

import pandas as pd
import pytest

from py_recipes.selectors import where


def _df():
    return pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0], "c": ["x", "y", "z"]})


def _module_pred(s):
    return bool(pd.api.types.is_numeric_dtype(s) and s.max() > 5)


def _local_pred_factory(threshold):
    def local_pred(s):
        return bool(pd.api.types.is_numeric_dtype(s) and s.max() > threshold)

    return local_pred


def test_lambda_pickles_with_cloudpickle():
    pytest.importorskip("cloudpickle")
    sel = where(lambda s: bool(pd.api.types.is_numeric_dtype(s) and s.max() > 5))
    clone = pickle.loads(pickle.dumps(sel))
    assert clone(_df()) == sel(_df()) == ["b"]


def test_local_function_pickles_with_cloudpickle():
    pytest.importorskip("cloudpickle")
    sel = where(_local_pred_factory(2.5))
    clone = pickle.loads(pickle.dumps(sel))
    assert clone(_df()) == sel(_df()) == ["a", "b"]


def test_lambda_raises_typeerror_without_cloudpickle(monkeypatch):
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    sel = where(lambda s: pd.api.types.is_numeric_dtype(s))
    assert sel(_df()) == ["a", "b"]
    with pytest.raises(TypeError, match=r"module-level function"):
        pickle.dumps(sel)


def test_local_function_raises_typeerror_without_cloudpickle(monkeypatch):
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    with pytest.raises(TypeError, match=r"module-level function"):
        pickle.dumps(where(_local_pred_factory(1)))


@pytest.mark.parametrize("cloudpickle_present", [True, False])
def test_module_level_predicate_round_trips(monkeypatch, cloudpickle_present):
    if cloudpickle_present:
        pytest.importorskip("cloudpickle")
    else:
        monkeypatch.setitem(sys.modules, "cloudpickle", None)
    sel = where(_module_pred)
    clone = pickle.loads(pickle.dumps(sel))
    assert clone(_df()) == sel(_df()) == ["b"]


def test_loading_a_cloudpickled_selector_without_cloudpickle_names_the_package(monkeypatch):
    pytest.importorskip("cloudpickle")
    payload = pickle.dumps(where(lambda s: bool(pd.api.types.is_numeric_dtype(s))))
    # Simulate the loading machine: cloudpickle is not importable there.
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    with pytest.raises(ImportError, match="pip install cloudpickle"):
        pickle.loads(payload)
