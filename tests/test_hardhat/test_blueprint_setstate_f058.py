"""F-058: Blueprint.__setstate__ must fall back to dataclass defaults for fields
absent from an older pickle, instead of injecting None (which breaks
__post_init__ validation and the deep-freeze invariants)."""

import pickle

import pytest

from py_hardhat.blueprint import Blueprint


def _make_blueprint():
    return Blueprint(
        formula="y ~ x1 + x2",
        roles={"outcome": ["y"], "predictor": ["x1", "x2"]},
        factor_levels={},
        column_order=["x1", "x2"],
        ptypes={"x1": "float64", "x2": "float64"},
        intercept=True,
        indicators="traditional",
    )


def test_roundtrip_pickle_ok():
    bp = _make_blueprint()
    restored = pickle.loads(pickle.dumps(bp))
    assert restored.formula == "y ~ x1 + x2"
    assert restored.intercept is True
    assert dict(restored.roles) == {"outcome": ("y",), "predictor": ("x1", "x2")}


def test_old_pickle_missing_later_fields_uses_defaults():
    """Simulate a pickle written before model_spec/outcome_spec existed: those keys
    are simply absent from the state dict. __setstate__ must restore them to their
    dataclass defaults (None), not crash and not leave required fields as None."""
    bp = _make_blueprint()
    state = bp.__getstate__()

    # Emulate an older pickle: drop the optional-with-default fields entirely.
    legacy_state = {k: v for k, v in state.items() if k not in ("model_spec", "outcome_spec")}

    new = Blueprint.__new__(Blueprint)
    new.__setstate__(legacy_state)  # must not raise

    # Optional fields fall back to their dataclass defaults.
    assert new.model_spec is None
    assert new.outcome_spec is None
    # Required fields survive intact and stay frozen/usable.
    assert new.formula == "y ~ x1 + x2"
    assert new.intercept is True
    assert dict(new.roles) == {"outcome": ("y",), "predictor": ("x1", "x2")}


def test_old_pickle_missing_intercept_uses_default():
    """A bool field with a default (intercept=True) absent from the pickle must
    restore to its default rather than None (None would be a silent behavior change)."""
    bp = _make_blueprint()
    state = bp.__getstate__()
    legacy_state = {k: v for k, v in state.items() if k != "intercept"}

    new = Blueprint.__new__(Blueprint)
    new.__setstate__(legacy_state)
    assert new.intercept is True  # dataclass default, not None


def test_tsblueprint_order_fields_retupled():
    """HH-6: TSBlueprint.order/seasonal_order passed as lists must be re-tupled
    in __post_init__ so a 'frozen' blueprint never carries a mutable field."""
    from py_hardhat.blueprint import TSBlueprint

    bp = TSBlueprint(
        formula="y ~ x",
        roles={},
        factor_levels={},
        column_order=(),
        ptypes={},
        order=[1, 1, 1],
        seasonal_order=[1, 1, 1, 12],
    )
    assert isinstance(bp.order, tuple) and bp.order == (1, 1, 1)
    assert isinstance(bp.seasonal_order, tuple) and bp.seasonal_order == (1, 1, 1, 12)
    # None stays None (non-ARIMA models)
    bp2 = TSBlueprint(formula="y ~ x", roles={}, factor_levels={}, column_order=(), ptypes={})
    assert bp2.order is None and bp2.seasonal_order is None
