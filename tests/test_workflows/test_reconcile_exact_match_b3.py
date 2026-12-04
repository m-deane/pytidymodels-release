"""B3 regression: NestedWorkflowFit.reconcile() must bind bottom-level series
to per-group forecasts by EXACT name, never by substring.

The old code mapped an unmatched hierarchy bottom name ``bn`` to a group
forecast via ``bn.endswith(key) or key in bn``. With substring-overlapping
group values (e.g. "S1" and "S11"), that bound the wrong group's forecasts to
a bottom series, producing coherent-but-WRONG reconciliations:

    bn = "East/S11", key = "S1"  ->  "S1" in "East/S11" == True  (WRONG)

The fix binds on the exact full name or the exact last path-segment
(``bn.split("/")[-1] == key``) and raises on ambiguity / no match.

Mirrors ``tests/test_workflows/test_nested_reconcile.py``.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflows import workflow
from py_parsnip import linear_reg

pytest.importorskip("py_reconcile")
from py_reconcile import HierarchySpec, BottomUp  # noqa: E402


def _make_panel(store_ids, base_levels, periods=40, seed=7):
    """Build a panel with one distinct, well-separated level per store.

    Each store's outcome is centred on a unique ``base`` so that, after
    fitting, each per-group forecast sits in a non-overlapping value band.
    That lets the test detect a mis-bind: if "East/S11" is wrongly bound to
    the "S1" forecast, its values land in S1's band, not S11's.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=periods, freq="D")
    frames = []
    for store, base in zip(store_ids, base_levels):
        x1 = rng.standard_normal(periods)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "region": "East",
                    "store_id": store,
                    "x1": x1,
                    # Tiny x1 coefficient -> forecasts stay near ``base``.
                    "y": base + 0.01 * x1 + 0.001 * rng.standard_normal(periods),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _fit_nested(data):
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    return wf.fit_nested(data, group_col="store_id")


def test_reconcile_substring_group_names_bind_to_correct_series():
    """B3 core: "S1" must not capture "East/S11" via substring matching.

    base levels: S1 -> ~1000, S11 -> ~5000, S2 -> ~9000. If the buggy
    substring path bound "East/S11" to the "S1" forecast, the S11 bottom
    series would sit near 1000 instead of 5000.
    """
    store_ids = ["S1", "S11", "S2"]
    bases = [1000.0, 5000.0, 9000.0]
    data = _make_panel(store_ids, bases)

    nested_fit = _fit_nested(data)

    # Multi-level hierarchy: bottom names are "East/S1", "East/S11", "East/S2".
    hierarchy = HierarchySpec.from_groups(data, levels=["region", "store_id"])
    assert set(hierarchy.bottom_names) == {"East/S1", "East/S11", "East/S2"}

    result = nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())

    # Each bottom series must carry ITS OWN group's forecast band, proving the
    # leaf "S11" bound to the S11 group and not to the "S1" group.
    f = result.forecasts
    assert abs(f["East/S1"].mean() - 1000.0) < 50.0, f["East/S1"].mean()
    assert abs(f["East/S11"].mean() - 5000.0) < 50.0, f["East/S11"].mean()
    assert abs(f["East/S2"].mean() - 9000.0) < 50.0, f["East/S2"].mean()

    # And the reconciliation is still coherent.
    assert result.coherence_check()


def test_reconcile_single_level_substring_names_still_exact():
    """B3: even single-level bottom names "S1"/"S11" bind exactly, not by
    substring (the direct ``bn in base_dict`` path)."""
    store_ids = ["S1", "S11"]
    bases = [1000.0, 5000.0]
    data = _make_panel(store_ids, bases)

    nested_fit = _fit_nested(data)
    hierarchy = HierarchySpec.from_groups(data, levels=["store_id"])
    assert set(hierarchy.bottom_names) == {"S1", "S11"}

    result = nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())

    f = result.forecasts
    assert abs(f["S1"].mean() - 1000.0) < 50.0
    assert abs(f["S11"].mean() - 5000.0) < 50.0
    assert result.coherence_check()


def test_reconcile_unmatched_bottom_name_still_raises():
    """B3: a bottom name with no matching group still fails loudly (no silent
    zero-fill, and no accidental substring rescue)."""
    data = _make_panel(["S1", "S11"], [1000.0, 5000.0])
    nested_fit = _fit_nested(data)

    # "East/SX" has leaf "SX" which matches no fitted group.
    mismatch = pd.DataFrame({"region": ["East", "East"], "store_id": ["S1", "SX"]})
    hierarchy = HierarchySpec.from_groups(mismatch, levels=["region", "store_id"])

    with pytest.raises(ValueError, match="no matching per-group forecast"):
        nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())


def test_reconcile_ambiguous_one_to_many_raises():
    """B3: if two distinct bottom names resolve to the same single group
    forecast, the one-to-many bind is rejected loudly rather than duplicating
    a forecast across two coherent slots.

    Here the fitted group is just "S1" (single-level grouping), but the
    supplied hierarchy has bottom names "S1" AND "East/S1", both of which
    resolve (exact / leaf-exact) to the same group forecast.
    """
    data = _make_panel(["S1"], [1000.0])
    nested_fit = _fit_nested(data)

    # Hand-built hierarchy: two bottom series both resolving to group "S1".
    # Total = S1_a + S1_b ; both bottoms map to the lone "S1" forecast.
    S = np.array(
        [
            [1.0, 1.0],  # Total
            [1.0, 0.0],  # S1     (exact match -> group "S1")
            [0.0, 1.0],  # East/S1 (leaf "S1"  -> same group "S1")
        ]
    )
    hierarchy = HierarchySpec.from_matrix(
        S=S,
        names=["Total", "S1", "East/S1"],
        bottom_names=["S1", "East/S1"],
        levels=["total", "store_id"],
    )

    with pytest.raises(ValueError, match="multiple hierarchy"):
        nested_fit.reconcile(hierarchy=hierarchy, method=BottomUp())
