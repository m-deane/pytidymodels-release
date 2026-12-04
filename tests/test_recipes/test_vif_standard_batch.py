"""Standard VIF matches statsmodels, computed from one correlation inverse."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.advanced_selection import _standard_vifs


def test_standard_vifs_match_statsmodels_on_a_full_rank_matrix():
    variance_inflation_factor = pytest.importorskip(
        "statsmodels.stats.outliers_influence"
    ).variance_inflation_factor
    rng = np.random.default_rng(0)
    n, p = 1500, 8
    exog = rng.normal(size=(n, p))
    exog[:, 3] = 0.9 * exog[:, 1] + 0.2 * rng.normal(size=n)
    exog[:, 6] *= 1e5
    batch = _standard_vifs(exog)
    assert batch is not None
    # 0.15 standardizes by default and matches this inverse. 0.14 does not,
    # so the reference is standardized the same way before the old helper.
    compared = exog
    kwargs = {}
    if "standardize" in inspect.signature(variance_inflation_factor).parameters:
        kwargs["standardize"] = True
    else:
        scale = np.std(exog, axis=0)
        compared = (exog - np.mean(exog, axis=0)) / scale
    reference = np.array([variance_inflation_factor(compared, i, **kwargs) for i in range(p)])
    np.testing.assert_allclose(batch, reference, rtol=1e-8, atol=1e-8)
    assert int(np.argmax(batch)) == int(np.argmax(reference))


def test_standard_vifs_returns_none_for_a_constant_column():
    exog = np.column_stack([np.ones(40), np.linspace(0, 1, 40), np.linspace(1, 2, 40)])
    assert _standard_vifs(exog) is None


def test_step_vif_drops_the_same_collinear_columns():
    rng = np.random.default_rng(7)
    n = 8000
    x1 = rng.normal(size=n)
    data = {
        "x1": x1,
        "decoy": 0.92 * x1 + 0.05 * rng.normal(size=n),
        "y": 2 * x1 + rng.normal(size=n),
    }
    for i in range(10):
        data[f"n{i}"] = rng.normal(size=n)
    data["n0"] = 0.99 * data["n1"] + 0.01 * rng.normal(size=n)
    df = pd.DataFrame(data)
    prepared = recipe("y ~ .", df).step_vif(threshold=10.0, outcome="y").prep(df)
    step = prepared.steps[-1]
    assert step._removed_features == ["n0", "decoy"]
    assert "x1" in step._selected_features
    assert "n0" not in step._selected_features
    # Scores recorded from the per-column statsmodels path on this seed.
    assert step._vif_scores["n0"] == pytest.approx(9672.68461076, rel=1e-6)
    assert step._vif_scores["decoy"] == pytest.approx(328.95036025, rel=1e-6)
    assert step._vif_scores["x1"] == pytest.approx(1.00070418, rel=1e-6)
