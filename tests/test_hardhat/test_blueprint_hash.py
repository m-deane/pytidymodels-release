"""Regression test: Blueprint/TSBlueprint auto-generate __hash__ (implying
hashability) but hash() unconditionally raised TypeError because the
MappingProxyType-wrapped roles/factor_levels/ptypes fields are themselves
unhashable.

``@dataclass(frozen=True)`` (default ``eq=True``) auto-generates a real,
non-None ``__hash__`` method, which is the standard signal that instances are
safe to use as dict keys / set members. Before the fix, calling ``hash()`` on
any real Blueprint instance raised ``TypeError: unhashable type: 'dict'``
because the generated hash tried to hash the MappingProxyType-wrapped fields
directly. The fix gives Blueprint/TSBlueprint an explicit ``__hash__`` that
converts those mappings into a hashable representation first.
"""

import pandas as pd
import pytest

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


def _make_ts_blueprint(**overrides):
    kwargs = dict(
        formula="y ~ x",
        roles={"outcome": ("y",), "predictor": (), "time_index": ("date",)},
        factor_levels={},
        column_order=(),
        ptypes={"y": "float64"},
        date_col="date",
        frequency="M",
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        training_end_date=pd.Timestamp("2024-12-31"),
        training_length=120,
    )
    kwargs.update(overrides)
    return TSBlueprint(**kwargs)


class TestBlueprintHash:
    def test_hash_method_exists(self):
        """@dataclass(frozen=True) claims hashability via a non-None __hash__."""
        assert Blueprint.__hash__ is not None

    def test_hash_does_not_raise_with_nonempty_roles_and_ptypes(self):
        bp = _make_blueprint()
        hash(bp)  # must not raise TypeError

    def test_hash_does_not_raise_with_all_empty_mappings(self):
        """Even an empty dict ({}) still becomes an unhashable MappingProxyType({})
        via __post_init__, so this must be checked independently of the
        non-empty case above."""
        bp = _make_blueprint(roles={}, factor_levels={}, ptypes={}, column_order=[])
        hash(bp)  # must not raise TypeError

    def test_equal_instances_hash_equal(self):
        """The Python hash contract: a == b must imply hash(a) == hash(b)."""
        bp1 = _make_blueprint()
        bp2 = _make_blueprint()
        assert bp1 == bp2
        assert hash(bp1) == hash(bp2)

    def test_hash_is_stable_across_calls(self):
        bp = _make_blueprint()
        assert hash(bp) == hash(bp)

    def test_hash_reflects_field_content(self):
        """Differing roles/formula should (in practice) produce different hashes,
        proving the hash isn't silently collapsing to a constant."""
        bp1 = _make_blueprint()
        bp2 = _make_blueprint(
            formula="y ~ x1",
            roles={"outcome": ["y"], "predictor": ["x1"]},
            column_order=["x1"],
            ptypes={"x1": "float64"},
        )
        assert hash(bp1) != hash(bp2)

    def test_usable_as_dict_key(self):
        bp = _make_blueprint()
        d = {bp: "value"}
        assert d[_make_blueprint()] == "value"

    def test_usable_as_set_member(self):
        bp1 = _make_blueprint()
        bp2 = _make_blueprint()
        bp3 = _make_blueprint(formula="y ~ x1")
        s = {bp1, bp2, bp3}
        assert len(s) == 2


class TestTSBlueprintHash:
    def test_hash_method_exists(self):
        assert TSBlueprint.__hash__ is not None

    def test_hash_does_not_raise(self):
        ts = _make_ts_blueprint()
        hash(ts)  # must not raise TypeError

    def test_equal_instances_hash_equal(self):
        ts1 = _make_ts_blueprint()
        ts2 = _make_ts_blueprint()
        assert ts1 == ts2
        assert hash(ts1) == hash(ts2)

    def test_ts_only_fields_affect_hash(self):
        """A TSBlueprint subclass adds its own dataclass fields (date_col,
        frequency, order, ...); the hash must incorporate them, not just
        delegate to Blueprint's own-field subset."""
        ts1 = _make_ts_blueprint(frequency="M")
        ts2 = _make_ts_blueprint(frequency="D")
        assert hash(ts1) != hash(ts2)

    def test_usable_as_set_member(self):
        ts1 = _make_ts_blueprint()
        ts2 = _make_ts_blueprint()
        s = {ts1, ts2}
        assert len(s) == 1
