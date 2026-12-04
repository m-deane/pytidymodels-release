"""Regression test: Blueprint's "deep freeze" only recognized literal
list/dict, so any other legitimate way of supplying roles/factor_levels/
column_order/ptypes (and TSBlueprint's order/seasonal_order) -- a pd.Index
(what df.columns actually is), a np.ndarray (what .values/.unique() return),
a pd.Series, or a value nested inside an already-dict field -- silently
bypassed the freeze and left a live, mutable reference inside an ostensibly
frozen=True dataclass. For numpy fixed-width string arrays this wasn't even
just "still mutable" -- an in-place mutation performed after construction was
silently TRUNCATED to the original array's dtype width instead of raising,
corrupting the blueprint's column order with no exception at all.

py_hardhat/blueprint.py __post_init__ (Blueprint + TSBlueprint) and the
shared py_core/immutable.py `_deep_freeze_value`/`_deep_freeze_dict` helpers
now recognize any Mapping (not just literal dict) and any array-like
sequence (not just literal list/tuple), so every field is genuinely
immutable regardless of which natural container type the caller passed.
"""

import numpy as np
import pandas as pd
import pytest

from py_core.immutable import _deep_freeze_dict, _deep_freeze_value
from py_hardhat.blueprint import Blueprint, TSBlueprint


def _make_blueprint(**overrides):
    kwargs = dict(
        formula="y ~ x1 + x2",
        roles={"outcome": ["y"], "predictor": ["x1", "x2"]},
        factor_levels={},
        column_order=["x1", "x2"],
        ptypes={"x1": "float64", "x2": "float64"},
    )
    kwargs.update(overrides)
    return Blueprint(**kwargs)


class TestDeepFreezeValueArrayLike:
    """Root-cause coverage at the shared py_core.immutable helper level."""

    def test_ndarray_becomes_tuple(self):
        frozen = _deep_freeze_value(np.array(["x1", "x2"]))
        assert isinstance(frozen, tuple)
        assert frozen == ("x1", "x2")

    def test_pandas_index_becomes_tuple(self):
        idx = pd.DataFrame({"x1": [1], "x2": [2]}).columns
        frozen = _deep_freeze_value(idx)
        assert isinstance(frozen, tuple)
        assert frozen == ("x1", "x2")

    def test_pandas_series_becomes_tuple(self):
        frozen = _deep_freeze_value(pd.Series(["a", "b"]))
        assert isinstance(frozen, tuple)
        assert frozen == ("a", "b")

    def test_ndarray_nested_in_dict_value_is_frozen(self):
        frozen = _deep_freeze_dict({"outcome": np.array(["y"])})
        assert isinstance(frozen["outcome"], tuple)
        assert frozen["outcome"] == ("y",)

    def test_mappingproxytype_input_is_accepted_idempotently(self):
        # _deep_freeze_dict/_deep_freeze_value used to require a literal
        # `dict`; a non-dict Mapping (e.g. an already-frozen MappingProxyType)
        # must still work rather than being silently skipped.
        already_frozen = _deep_freeze_dict({"a": [1, 2]})
        refrozen = _deep_freeze_dict(already_frozen)
        assert refrozen["a"] == (1, 2)

    def test_numpy_scalar_passes_through_unchanged(self):
        # Regression guard for the scalar/0-d edge case introduced by the
        # duck-typed `.tolist()` detection: numpy scalars expose `.tolist()`
        # too (returning a plain Python scalar), but have no `__iter__` and
        # must NOT be treated as an iterable sequence.
        assert _deep_freeze_value(np.float64(3.5)) == 3.5
        assert _deep_freeze_value(np.int64(7)) == 7

    def test_string_is_not_exploded_into_characters(self):
        assert _deep_freeze_value("abc") == "abc"


class TestBlueprintColumnOrderArrayLike:
    def test_ndarray_column_order_coerced_to_tuple(self):
        bp = _make_blueprint(column_order=np.array(["x1", "x2"]))
        assert isinstance(bp.column_order, tuple)
        assert bp.column_order == ("x1", "x2")

    def test_ndarray_column_order_mutation_after_construction_raises(self):
        """Before the fix this silently succeeded and, worse, silently
        TRUNCATED the value to the original array's fixed dtype width
        (np.array(['x1','x2'])[0] = 'HACKED' -> '<U2' dtype -> 'HA')."""
        bp = _make_blueprint(column_order=np.array(["x1", "x2"]))
        with pytest.raises(TypeError):
            bp.column_order[0] = "HACKED"

    def test_source_ndarray_mutation_does_not_leak_into_blueprint(self):
        source = np.array(["x1", "x2"])
        bp = _make_blueprint(column_order=source)
        source[0] = "MUTATED"
        assert bp.column_order == ("x1", "x2")

    def test_pandas_index_column_order_coerced_to_tuple(self):
        df = pd.DataFrame({"x1": [1, 2], "x2": [3, 4]})
        bp = _make_blueprint(
            roles={"outcome": ["y"], "predictor": list(df.columns)},
            column_order=df.columns,
        )
        assert isinstance(bp.column_order, tuple)
        assert bp.column_order == ("x1", "x2")

    def test_source_index_values_mutation_does_not_leak_into_blueprint(self):
        df = pd.DataFrame({"x1": [1, 2], "x2": [3, 4]})
        bp = _make_blueprint(
            roles={"outcome": ["y"], "predictor": list(df.columns)},
            column_order=df.columns,
        )
        df.columns.values[0] = "HACKED"
        assert bp.column_order == ("x1", "x2")


class TestBlueprintRolesArrayLikeValue:
    def test_ndarray_value_nested_in_roles_dict_is_frozen(self):
        bp = _make_blueprint(roles={"outcome": np.array(["y"]), "predictor": ["x1", "x2"]})
        assert isinstance(bp.roles["outcome"], tuple)
        assert bp.roles["outcome"] == ("y",)


class TestTSBlueprintOrderArrayLike:
    """The documented HH-6 fix re-tupled `order`/`seasonal_order` only when
    they were a literal `list`, so it was itself vulnerable to the exact
    same array-like bypass as Blueprint's other fields."""

    def _make(self, **overrides):
        kwargs = dict(
            formula="y ~ x",
            roles={"outcome": ("y",), "predictor": (), "time_index": ("date",)},
            factor_levels={},
            column_order=(),
            ptypes={"y": "float64"},
            order=(1, 1, 1),
        )
        kwargs.update(overrides)
        return TSBlueprint(**kwargs)

    def test_ndarray_order_coerced_to_tuple(self):
        ts = self._make(order=np.array([1, 1, 1]))
        assert isinstance(ts.order, tuple)
        assert ts.order == (1, 1, 1)

    def test_ndarray_order_mutation_after_construction_raises(self):
        ts = self._make(order=np.array([1, 1, 1]))
        with pytest.raises(TypeError):
            ts.order[0] = 99

    def test_source_ndarray_mutation_does_not_leak_into_ts_blueprint(self):
        source = np.array([1, 1, 1])
        ts = self._make(order=source)
        source[0] = 99
        assert ts.order == (1, 1, 1)

    def test_ndarray_seasonal_order_coerced_to_tuple(self):
        ts = self._make(seasonal_order=np.array([1, 1, 1, 12]))
        assert isinstance(ts.seasonal_order, tuple)
        assert ts.seasonal_order == (1, 1, 1, 12)
