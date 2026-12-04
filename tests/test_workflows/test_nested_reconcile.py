"""Regression tests for NestedWorkflowFit.reconcile() (INT-01, INT-03).

These cover the reconciliation chain that was dead end-to-end:

- INT-01: ``reconcile()`` crashed on a non-existent ``Workflow.formula_str``
  attribute. The fix derives the outcome from ``Workflow.preprocessor``
  (a formula str) or from a fitted group blueprint (recipe path).
- INT-03: unmatched hierarchy bottom names were silently ``np.zeros``-filled,
  producing coherent-but-wrong forecasts. The fix raises a clear ``ValueError``.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflows import workflow
from py_parsnip import linear_reg

pytest.importorskip("py_reconcile")
from py_reconcile import HierarchySpec, BottomUp, MinTrace  # noqa: E402


@pytest.fixture
def grouped_data():
    """Two-group panel time series."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=40, freq="D")

    frames = []
    for grp, base in (("A", 100.0), ("B", 200.0)):
        x1 = rng.standard_normal(40)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "store_id": grp,
                    "x1": x1,
                    "y": base + 3.0 * x1 + rng.standard_normal(40),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _fit_nested(data):
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    return wf.fit_nested(data, group_col="store_id")


def test_reconcile_formula_path_happy(grouped_data):
    """INT-01: formula-based nested reconcile runs (no formula_str crash)."""
    nested_fit = _fit_nested(grouped_data)

    hierarchy = HierarchySpec.from_groups(grouped_data, levels=["store_id"])
    result = nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())

    # Coherent: total == sum of the two bottom series at every time step.
    assert result.coherence_check()
    assert "Total" in result.forecasts.columns
    assert "A" in result.forecasts.columns
    assert "B" in result.forecasts.columns

    total = result.forecasts["Total"].values
    bottom_sum = result.forecasts["A"].values + result.forecasts["B"].values
    np.testing.assert_allclose(total, bottom_sum, atol=1e-8)


def test_reconcile_mintrace_runs(grouped_data):
    """INT-01: a covariance-based method also runs through the fixed path."""
    nested_fit = _fit_nested(grouped_data)
    hierarchy = HierarchySpec.from_groups(grouped_data, levels=["store_id"])

    result = nested_fit.reconcile(hierarchy=hierarchy, method=MinTrace(variant="ols"))
    assert result.coherence_check()


def test_reconcile_does_not_reference_formula_str(grouped_data):
    """INT-01: confirm the removed attribute is never accessed."""
    nested_fit = _fit_nested(grouped_data)
    # Workflow is a frozen dataclass with no formula_str field/property.
    assert not hasattr(nested_fit.workflow, "formula_str")
    # And reconcile must not raise AttributeError for it.
    hierarchy = HierarchySpec.from_groups(grouped_data, levels=["store_id"])
    nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())


def test_reconcile_unmatched_bottom_name_raises(grouped_data):
    """INT-03: an unmatched hierarchy bottom name raises (no silent zeros)."""
    nested_fit = _fit_nested(grouped_data)

    # Hierarchy whose bottom names ("X"/"Y") do not match the fitted groups.
    mismatch = pd.DataFrame({"store_id": ["X", "Y"]})
    hierarchy = HierarchySpec.from_groups(mismatch, levels=["store_id"])

    with pytest.raises(ValueError, match="no matching per-group forecast"):
        nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())


def test_reconcile_partial_missing_train_data_raises_actionable_error(grouped_data):
    """A group with no stored training data (new_data=None path) must not
    silently slip an empty per-group forecast array into ``base_dict``.

    Before the fix, the empty group's zero-length array was still stored
    under its own key, so the ``bn in base_dict`` membership check treated
    it as "matched" and the deliberately-written actionable ValueError
    ("no matching per-group forecast ...") never fired. The failure only
    surfaced several lines later as an opaque
    ``ValueError: operands could not be broadcast together with shapes
    (0,) (40,) (0,)`` that never mentions the group column, the missing
    training data, or which group is at fault.

    After the fix, the empty group is left out of ``base_dict`` entirely,
    so the existing actionable guard fires with a message identifying the
    hierarchy's bottom-level series and the available (non-empty) group
    forecasts.
    """
    import copy
    import warnings

    nested_fit = _fit_nested(grouped_data)
    hierarchy = HierarchySpec.from_groups(grouped_data, levels=["store_id"])

    # Only ONE of the two groups ("A") has no stored training data.
    nested_fit2 = copy.deepcopy(nested_fit)
    nested_fit2.group_train_data["A"] = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc_info:
            nested_fit2.reconcile(hierarchy=hierarchy, method=BottomUp())

    message = str(exc_info.value)
    # Must be the actionable, hierarchy-aware guard -- not the opaque numpy
    # broadcast-shape error the bug produced.
    assert "no matching per-group forecast" in message
    assert "broadcast" not in message
    assert "store_id" in message
    # The available (non-empty) group forecast is still listed; the
    # missing group ("A") must not appear as if it were available.
    assert "'B'" in message
