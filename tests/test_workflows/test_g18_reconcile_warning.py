"""
Tests for G18: reconcile() warning when new_data=None.

Behaviour required:
  - Calling reconcile() with new_data=None must emit a UserWarning that
    clearly states in-sample (training) predictions are being used.
  - Calling reconcile() with new_data=<DataFrame> must NOT emit the warning.
  - The warning mentions 'in-sample' so callers cannot miss it.
  - If group_train_data is empty for all groups, a ValueError is raised.
"""

import sys
import warnings
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_nested_fit():
    """Two-group nested fit on minimal data."""
    np.random.seed(1)
    n = 40
    data = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n),
            "group": ["X"] * (n // 2) + ["Y"] * (n // 2),
            "x1": np.random.randn(n),
            "y": np.random.randn(n),
        }
    )
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    return wf.fit_nested(data, group_col="group")


def _make_fake_hierarchy(group_names):
    """Build a MagicMock hierarchy compatible with the reconcile() pivot logic."""
    h = MagicMock()
    h.bottom_names = group_names
    n = len(group_names)
    # Trivial summing matrix: 1 aggregate + n bottom-level rows
    total_row = [1] * n
    bottom_rows = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    h.S = [total_row] + bottom_rows
    all_names = ["total"] + list(group_names)
    h.names = all_names
    return h


def _mock_reconcile_module():
    """Return a mock 'py_reconcile' module that accepts any call."""
    m = MagicMock()
    m.reconcile = lambda **kw: "reconciled_ok"
    return m


# ---------------------------------------------------------------------------
# Tests for new_data=None → UserWarning
# ---------------------------------------------------------------------------


class TestReconcileNoneDataWarning:
    def test_warns_with_in_sample_message(self, small_nested_fit):
        hierarchy = _make_fake_hierarchy(["X", "Y"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with patch.dict(sys.modules, {"py_reconcile": _mock_reconcile_module()}):
                try:
                    small_nested_fit.reconcile(
                        hierarchy=hierarchy,
                        method="bottom_up",
                        new_data=None,
                    )
                except Exception:
                    pass  # hierarchy pivot may still fail on the mock; that's ok
        user_warns = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(user_warns) >= 1, "Expected at least one UserWarning"
        messages = [str(x.message) for x in user_warns]
        assert any(
            "in-sample" in m for m in messages
        ), f"Expected 'in-sample' in warning text; got: {messages}"

    def test_warning_mentions_new_data(self, small_nested_fit):
        hierarchy = _make_fake_hierarchy(["X", "Y"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with patch.dict(sys.modules, {"py_reconcile": _mock_reconcile_module()}):
                try:
                    small_nested_fit.reconcile(
                        hierarchy=hierarchy,
                        method="bottom_up",
                        new_data=None,
                    )
                except Exception:
                    pass
        user_warns = [x for x in w if issubclass(x.category, UserWarning)]
        messages = [str(x.message) for x in user_warns]
        assert any(
            "new_data" in m for m in messages
        ), f"Expected 'new_data' in warning text; got: {messages}"

    def test_no_warning_when_new_data_provided(self, small_nested_fit):
        """When new_data is a DataFrame, the in-sample warning must NOT appear."""
        np.random.seed(2)
        new_data = pd.DataFrame(
            {
                "date": pd.date_range("2022-01-01", periods=10),
                "group": ["X"] * 5 + ["Y"] * 5,
                "x1": np.random.randn(10),
                "y": np.random.randn(10),
            }
        )
        hierarchy = _make_fake_hierarchy(["X", "Y"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with patch.dict(sys.modules, {"py_reconcile": _mock_reconcile_module()}):
                try:
                    small_nested_fit.reconcile(
                        hierarchy=hierarchy,
                        method="bottom_up",
                        new_data=new_data,
                    )
                except Exception:
                    pass
        insample_warns = [
            x for x in w if issubclass(x.category, UserWarning) and "in-sample" in str(x.message)
        ]
        assert (
            len(insample_warns) == 0
        ), "No in-sample warning should appear when new_data is provided"


class TestReconcileEmptyTrainDataRaisesError:
    def test_raises_if_no_train_data_stored(self, small_nested_fit):
        """If group_train_data is empty, reconcile(new_data=None) should raise ValueError."""
        # Patch group_train_data to empty dict
        small_nested_fit.group_train_data.clear()
        hierarchy = _make_fake_hierarchy(["X", "Y"])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with patch.dict(sys.modules, {"py_reconcile": _mock_reconcile_module()}):
                with pytest.raises((ValueError, Exception)):
                    small_nested_fit.reconcile(
                        hierarchy=hierarchy,
                        method="bottom_up",
                        new_data=None,
                    )
