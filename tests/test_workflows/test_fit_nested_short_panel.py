"""Short panels must still fit when every group is under min_group_size.

Regression: ``fit_nested`` skipped every group below the default threshold
(30) and raised "No groups were successfully fitted out of 2". A panel of
equally short series has no larger group to pool, so each group is prepped
on its own rows. Mixed panels (one group at or above the threshold) still
skip the short group; that contract lives in
``test_nested_min_group_size_no_pool.py``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow


def _short_panel(n_per_group=20):
    rng = np.random.default_rng(42)
    frames = []
    for i, group in enumerate(("A", "B")):
        x1 = rng.normal(loc=10.0 * (i + 1), scale=1.0, size=n_per_group)
        x2 = rng.normal(size=n_per_group)
        y = (2 + i) * x1 + 3 * x2 + rng.normal(scale=0.1, size=n_per_group)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=n_per_group, freq="D"),
                    "group_id": group,
                    "y": y,
                    "X1": x1,
                    "X2": x2,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_all_groups_below_min_group_size_fit_on_own_rows():
    """Two groups of 20 rows (under the default 30) both fit, without pooling."""
    data = _short_panel()
    wf = workflow().add_recipe(recipe().step_normalize()).add_model(linear_reg())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nested = wf.fit_nested(data, group_col="group_id")

    assert set(nested.group_fits) == {"A", "B"}
    assert any("own rows" in str(w.message) for w in caught)

    for group in ("A", "B"):
        raw = data.loc[data["group_id"] == group].drop(columns=["group_id"])
        own = recipe().step_normalize(["X1", "X2"]).prep(raw).bake(raw)
        processed = nested.group_fits[group].extract_preprocessed_data(raw)
        assert processed["X1"].mean() == pytest.approx(own["X1"].mean(), abs=1e-6)
        assert processed["X1"].std(ddof=0) == pytest.approx(own["X1"].std(ddof=0), abs=1e-6)
