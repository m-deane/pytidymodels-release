"""Sprint S3: reconcile() accepts documented string method names."""

import numpy as np
import pandas as pd
import pytest

from py_reconcile.hierarchy import HierarchySpec
from py_reconcile.reconciler import reconcile


@pytest.fixture
def hierarchy():
    S = np.array([[1, 1], [1, 0], [0, 1]])
    return HierarchySpec.from_matrix(
        S,
        names=["Total", "A", "B"],
        bottom_names=["A", "B"],
        levels=["total", "item"],
        level_map={"total": ["Total"], "item": ["A", "B"]},
    )


@pytest.fixture
def base():
    return pd.DataFrame({"Total": [100.0, 110.0], "A": [55.0, 60.0], "B": [50.0, 55.0]})


@pytest.mark.parametrize(
    "name", ["bottom_up", "top_down", "min_trace", "ols", "optimal_combination"]
)
def test_string_method_names_are_coherent(hierarchy, base, name):
    res = reconcile(base, hierarchy, name)
    assert res.coherence_check()


def test_unknown_string_raises_clear_value_error(hierarchy, base):
    with pytest.raises(ValueError, match="bottom_up"):
        reconcile(base, hierarchy, "nope")
