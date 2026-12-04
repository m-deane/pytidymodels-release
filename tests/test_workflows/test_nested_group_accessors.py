"""Public NestedWorkflowFit accessors used by downstream callers."""

import pytest

from py_workflows.nested_workflow_fit import NestedWorkflowFit
from py_workflows.workflow import NestedWorkflowFit as Reexported


def _fit():
    first, second = object(), object()
    nested = NestedWorkflowFit(
        workflow=object(),
        group_col="store",
        group_fits={"B": second, "A": first},
        group_recipes=None,
        group_train_data={},
    )
    return nested, first, second


def test_reexport_is_the_same_class():
    assert Reexported is NestedWorkflowFit


def test_group_names_follow_fit_order():
    nested, _first, _second = _fit()
    assert nested.group_names == ["B", "A"]
    assert isinstance(nested.group_names, list)


def test_get_group_fit_returns_the_stored_fit():
    nested, first, second = _fit()
    assert nested.get_group_fit("A") is first
    assert nested.get_group_fit("B") is second
    for name in nested.group_names:
        assert nested.get_group_fit(name) is nested.group_fits[name]


def test_get_group_fit_unknown_group_lists_available():
    nested, _first, _second = _fit()
    with pytest.raises(KeyError, match="was not fitted") as exc:
        nested.get_group_fit("missing")
    assert "A" in str(exc.value)
    assert "B" in str(exc.value)
