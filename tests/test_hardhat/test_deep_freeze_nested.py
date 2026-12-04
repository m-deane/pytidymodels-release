"""Deep-freeze immutability tests (F-042).

The freezing helpers in ``py_hardhat.blueprint`` (and, via delegation,
``py_parsnip.model_spec.ModelSpec``) must freeze *deeply*: a dict reached
through a list/tuple element, or through several layers of nesting, must be
immutable.  Before the fix the freeze was shallow — ``_deep_freeze_dict`` only
turned top-level lists into tuples and did not recurse into the elements, so a
dict nested inside a list (e.g. ``args['monotone_constraints'][0]``) stayed
mutable and a caller could corrupt config that is reused across CV folds.

These tests assert:
  * dicts nested inside list/tuple elements become read-only MappingProxyType
  * mutating any such nested dict raises ``TypeError``
  * lists become tuples at every depth
  * ``__getstate__``/``__setstate__`` (pickle) still round-trips and re-freezes
"""

import pickle
from types import MappingProxyType

import pytest

from py_hardhat.blueprint import (
    Blueprint,
    _deep_freeze_dict,
    _deep_freeze_value,
    _unfreeze,
)
from py_parsnip.model_spec import ModelSpec


# --------------------------------------------------------------------------- #
# Helper-level: _deep_freeze_dict / _deep_freeze_value / _unfreeze
# --------------------------------------------------------------------------- #
class TestDeepFreezeHelpers:
    def test_dict_nested_in_list_is_frozen(self):
        d = {"monotone_constraints": [{"x": 1}, {"y": 2}]}
        frozen = _deep_freeze_dict(d)
        inner = frozen["monotone_constraints"][0]
        assert isinstance(inner, MappingProxyType)

    def test_mutating_dict_nested_in_list_raises(self):
        frozen = _deep_freeze_dict({"mc": [{"x": 1}]})
        with pytest.raises(TypeError):
            frozen["mc"][0]["x"] = 999

    def test_lists_become_tuples_at_every_depth(self):
        d = {"a": [1, 2], "b": {"c": [3, 4]}, "d": [[5, 6], [7, 8]]}
        frozen = _deep_freeze_dict(d)
        assert isinstance(frozen["a"], tuple)
        assert isinstance(frozen["b"]["c"], tuple)
        assert isinstance(frozen["d"], tuple)
        assert isinstance(frozen["d"][0], tuple)

    def test_dict_nested_two_levels_deep_in_list_is_frozen(self):
        d = {"outer": [{"inner": {"k": 1}}]}
        frozen = _deep_freeze_dict(d)
        deep = frozen["outer"][0]["inner"]
        assert isinstance(deep, MappingProxyType)
        with pytest.raises(TypeError):
            deep["k"] = 2

    def test_deep_freeze_value_passthrough_scalars(self):
        assert _deep_freeze_value(5) == 5
        assert _deep_freeze_value("s") == "s"
        assert _deep_freeze_value(None) is None

    def test_unfreeze_inverts_deep_freeze(self):
        d = {"mc": [{"x": 1}], "nested": {"a": [1, 2]}}
        frozen = _deep_freeze_dict(d)
        thawed = _unfreeze(frozen)
        # _unfreeze's job is solely to strip the unpicklable MappingProxyType
        # wrappers for __getstate__; it PRESERVES sequence type. Under the
        # default lists_to_tuples=True freeze, the list became a tuple, and
        # _unfreeze keeps it a tuple (converting tuple->list here previously
        # broke pickle round-trips like TSBlueprint.order). The owning dataclass
        # re-freezes on unpickle, so the round trip stays correct.
        assert isinstance(thawed, dict)
        # top-level dict is a plain, mutable dict again
        thawed["new_key"] = 1
        assert thawed["new_key"] == 1
        # sequence type preserved (tuple), nested mapping thawed to a plain dict
        assert isinstance(thawed["mc"], tuple)
        assert isinstance(thawed["mc"][0], dict)
        # and the nested dict is actually mutable
        thawed["mc"][0]["x"] = 99
        assert thawed["mc"][0]["x"] == 99


# --------------------------------------------------------------------------- #
# ModelSpec.args deep-freeze + pickle round-trip
# --------------------------------------------------------------------------- #
class TestModelSpecDeepFreeze:
    def _spec(self):
        return ModelSpec(
            model_type="boost_tree",
            engine="xgboost",
            mode="regression",
            args={
                "monotone_constraints": [{"x": 1}, {"y": -1}],
                "params": {"eta": [0.1, 0.2]},
                "max_depth": 6,
            },
        )

    def test_args_deeply_frozen(self):
        spec = self._spec()
        assert isinstance(spec.args, MappingProxyType)
        # Nested dicts (incl. those reached through a list element) are frozen —
        # this is the F-042 corruption vector that matters.
        assert isinstance(spec.args["monotone_constraints"][0], MappingProxyType)
        # NOTE: ModelSpec.args preserves LIST type for list-valued params (the
        # public spec API documents e.g. quantiles=[...]); the freeze uses
        # lists_to_tuples=False there. So a list value stays a list while any
        # dicts nested inside are still frozen. (Blueprint, by contrast, keeps
        # the list->tuple contract — see TestDeepFreezeHelpers.)
        assert isinstance(spec.args["params"], MappingProxyType)
        assert isinstance(spec.args["params"]["eta"], list)
        assert spec.args["params"]["eta"] == [0.1, 0.2]

    def test_mutating_nested_args_dict_raises(self):
        spec = self._spec()
        # This is the exact F-042 corruption vector.
        with pytest.raises(TypeError):
            spec.args["monotone_constraints"][0]["x"] = 999
        with pytest.raises(TypeError):
            spec.args["params"]["eta"] = (9, 9)

    def test_pickle_round_trip_preserves_equality(self):
        spec = self._spec()
        restored = pickle.loads(pickle.dumps(spec))
        assert restored == spec
        assert restored.model_type == spec.model_type
        assert dict(restored.args["params"]) == dict(spec.args["params"])

    def test_pickle_round_trip_keeps_args_deeply_frozen(self):
        restored = pickle.loads(pickle.dumps(self._spec()))
        assert isinstance(restored.args, MappingProxyType)
        assert isinstance(restored.args["monotone_constraints"][0], MappingProxyType)
        with pytest.raises(TypeError):
            restored.args["monotone_constraints"][0]["x"] = 1

    def test_replace_does_not_share_mutable_nested_state(self):
        from dataclasses import replace

        spec = self._spec()
        new = replace(spec, args={"monotone_constraints": [{"x": 5}]})
        # original untouched and still frozen
        assert spec.args["monotone_constraints"][0]["x"] == 1
        assert isinstance(new.args["monotone_constraints"][0], MappingProxyType)


# --------------------------------------------------------------------------- #
# Blueprint nested freeze + pickle round-trip
# --------------------------------------------------------------------------- #
class TestBlueprintDeepFreeze:
    def _blueprint(self):
        return Blueprint(
            formula="y ~ x",
            roles={"outcome": ["y"], "predictor": ["x1", "x2"]},
            factor_levels={"cat": ["A", "B", "C"]},
            column_order=["x1", "x2"],
            ptypes={"x1": "float64", "x2": "object"},
        )

    def test_roles_and_factor_levels_frozen(self):
        bp = self._blueprint()
        assert isinstance(bp.roles, MappingProxyType)
        assert isinstance(bp.roles["predictor"], tuple)
        assert isinstance(bp.factor_levels["cat"], tuple)
        assert isinstance(bp.column_order, tuple)

    def test_pickle_round_trip(self):
        bp = self._blueprint()
        restored = pickle.loads(pickle.dumps(bp))
        assert restored.formula == bp.formula
        assert dict(restored.roles) == dict(bp.roles)
        assert isinstance(restored.roles, MappingProxyType)
        assert isinstance(restored.column_order, tuple)
        assert dict(restored.factor_levels) == dict(bp.factor_levels)
