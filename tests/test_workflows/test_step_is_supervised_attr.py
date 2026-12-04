"""Regression tests for the supervised-step detection contract (ARCH-02 part 2).

``py_workflows.workflow._step_is_supervised`` replaced a hand-maintained
~70-entry class-name allowlist with::

    declared = getattr(step, "is_supervised", None)
    if declared is not None:
        return bool(declared)
    return step.__class__.__name__ in _SUPERVISED_STEP_TYPE_NAMES

These tests lock in the *resolution order*: a declared ``is_supervised``
attribute always wins; only when it is absent do we fall back to the legacy
allowlist.  This keeps behaviour identical for every step that has not yet
adopted the attribute, while letting new steps opt in/out explicitly without
touching the allowlist.

The synthetic step classes below are deliberately not real recipe steps — the
detection logic only ever inspects ``is_supervised`` and ``__class__.__name__``,
so plain stand-ins fully exercise the contract without importing heavy optional
recipe dependencies.
"""

import pandas as pd
import pytest

from py_workflows.workflow import (
    Workflow,
    _SUPERVISED_STEP_TYPE_NAMES,
    _step_is_supervised,
)


# --------------------------------------------------------------------------- #
# Synthetic step stand-ins
# --------------------------------------------------------------------------- #
class _PlainUnsupervisedStep:
    """No ``is_supervised`` attribute and a name not in the allowlist."""


class _DeclaredSupervisedStep:
    is_supervised = True


class _DeclaredUnsupervisedStep:
    is_supervised = False


# A class name that *is* in the legacy fallback allowlist, but with no declared
# attribute — fallback must classify it as supervised.
class StepBoruta:  # noqa: N801 — must match the allowlist entry exactly
    """Stand-in matching a real allowlisted class name; no declared attr."""


# Same allowlisted name, but explicitly declares is_supervised = False.
# The declared attribute must override the allowlist membership.
class _AllowlistedButOptedOut:
    is_supervised = False


_AllowlistedButOptedOut.__name__ = "StepBoruta"
_AllowlistedButOptedOut.__qualname__ = "StepBoruta"


class _FakeRecipe:
    """Minimal object exposing a ``steps`` attribute like a Recipe."""

    def __init__(self, steps):
        self.steps = steps
        self.formula = "y ~ x1 + x2"


# --------------------------------------------------------------------------- #
# _step_is_supervised — direct contract
# --------------------------------------------------------------------------- #
def test_declared_true_attribute_is_supervised():
    assert _step_is_supervised(_DeclaredSupervisedStep()) is True


def test_declared_false_attribute_is_not_supervised():
    assert _step_is_supervised(_DeclaredUnsupervisedStep()) is False


def test_missing_attribute_unknown_name_falls_back_to_false():
    assert _step_is_supervised(_PlainUnsupervisedStep()) is False


def test_missing_attribute_allowlisted_name_falls_back_to_true():
    # No declared attribute -> fallback allowlist by class name.
    step = StepBoruta()
    assert "StepBoruta" in _SUPERVISED_STEP_TYPE_NAMES
    assert _step_is_supervised(step) is True


def test_declared_attribute_overrides_allowlist_membership():
    """A step whose name is in the allowlist but which declares
    ``is_supervised = False`` must be treated as unsupervised — the declared
    contract wins over the legacy name match."""
    step = _AllowlistedButOptedOut()
    assert step.__class__.__name__ in _SUPERVISED_STEP_TYPE_NAMES
    assert _step_is_supervised(step) is False


def test_declared_truthy_nonbool_is_coerced():
    class _Truthy:
        is_supervised = 1

    class _Falsy:
        is_supervised = 0

    assert _step_is_supervised(_Truthy()) is True
    assert _step_is_supervised(_Falsy()) is False


# --------------------------------------------------------------------------- #
# Behaviour-preservation: full allowlist still classifies as supervised
# --------------------------------------------------------------------------- #
def test_every_allowlist_name_is_supervised_via_fallback():
    """For every name in the fallback allowlist, a step with that class name and
    no declared attribute must be detected as supervised — guarantees the
    refactor did not drop any previously-recognised step."""
    for name in _SUPERVISED_STEP_TYPE_NAMES:
        cls = type(name, (), {})
        assert _step_is_supervised(cls()) is True, name


# --------------------------------------------------------------------------- #
# Integration through Workflow._recipe_requires_outcome
# --------------------------------------------------------------------------- #
def _empty_workflow() -> Workflow:
    # Build via object.__new__ to avoid requiring a model spec; we only call the
    # bound helper which does not touch other fields.
    return Workflow.__new__(Workflow)


def test_recipe_requires_outcome_true_for_declared_supervised():
    wf = _empty_workflow()
    rec = _FakeRecipe([_PlainUnsupervisedStep(), _DeclaredSupervisedStep()])
    assert wf._recipe_requires_outcome(rec) is True


def test_recipe_requires_outcome_false_for_all_unsupervised():
    wf = _empty_workflow()
    rec = _FakeRecipe([_PlainUnsupervisedStep(), _DeclaredUnsupervisedStep()])
    assert wf._recipe_requires_outcome(rec) is False


def test_recipe_requires_outcome_true_via_fallback_allowlist():
    wf = _empty_workflow()
    rec = _FakeRecipe([_PlainUnsupervisedStep(), StepBoruta()])
    assert wf._recipe_requires_outcome(rec) is True


def test_recipe_requires_outcome_declared_optout_overrides_allowlist():
    wf = _empty_workflow()
    rec = _FakeRecipe([_AllowlistedButOptedOut()])
    assert wf._recipe_requires_outcome(rec) is False


def test_recipe_requires_outcome_handles_prepared_steps_attr():
    """PreparedRecipe exposes ``prepared_steps`` instead of ``steps``."""
    wf = _empty_workflow()

    class _FakePreparedRecipe:
        def __init__(self, steps):
            self.prepared_steps = steps

    rec = _FakePreparedRecipe([_DeclaredSupervisedStep()])
    assert wf._recipe_requires_outcome(rec) is True


def test_recipe_requires_outcome_no_steps_returns_false():
    wf = _empty_workflow()

    class _NoSteps:
        pass

    assert wf._recipe_requires_outcome(_NoSteps()) is False
