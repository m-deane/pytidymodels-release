"""Tests for step_umap, step_lencode_*, and step_pca_sparse."""

import sys

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_workflows.supervised_steps import _step_is_supervised


def _cities(seed=0):
    rng = np.random.default_rng(seed)
    city = np.array(["a"] * 40 + ["b"] * 4)
    y = np.where(city == "a", 10.0, 0.0) + rng.normal(0, 0.05, size=len(city))
    return pd.DataFrame({"city": city, "y": y})


def test_lencode_steps_are_supervised():
    rec = (
        recipe()
        .step_lencode_bayes(columns=["city"], outcome="y")
        .step_lencode_glm(columns=["city"], outcome="y")
        .step_lencode_mixed(columns=["city"], outcome="y")
    )
    assert all(_step_is_supervised(step) for step in rec.steps)


def test_lencode_bayes_shrinks_rare_level_toward_grand_mean():
    data = _cities()
    fitted = recipe().step_lencode_bayes(columns=["city"], outcome="y", prior_count=5).prep(data)
    baked = fitted.bake(data)
    encoded = baked["city"].to_numpy(dtype=float)
    a_value = float(encoded[0])
    b_value = float(encoded[-1])
    grand = float(data["y"].mean())
    assert a_value > b_value
    assert 0.0 < b_value < grand
    unseen = fitted.bake(pd.DataFrame({"city": ["z"]}))
    assert unseen["city"].iloc[0] == pytest.approx(fitted.prepared_steps[0].global_mean)


def test_lencode_glm_orders_levels_and_fills_unseen():
    data = _cities()
    fitted = recipe().step_lencode_glm(columns=["city"], outcome="y", alpha=1.0).prep(data)
    baked = fitted.bake(data)
    assert float(baked["city"].iloc[0]) > float(baked["city"].iloc[-1])
    unseen = fitted.bake(pd.DataFrame({"city": ["z"]}))
    assert np.isfinite(unseen["city"].iloc[0])


def test_lencode_mixed_stays_between_level_mean_and_grand_mean():
    data = _cities()
    fitted = recipe().step_lencode_mixed(columns=["city"], outcome="y").prep(data)
    mapping = fitted.prepared_steps[0].mappings["city"]
    grand = float(data["y"].mean())
    mean_a = float(data.loc[data["city"] == "a", "y"].mean())
    encoded_a = mapping["a"]
    low, high = sorted([mean_a, grand])
    assert low - 1e-6 <= encoded_a <= high + 1e-6


def test_lencode_bayes_rejects_missing_outcome():
    data = pd.DataFrame({"city": ["a", "b"], "y": [1.0, 2.0]})
    with pytest.raises(ValueError, match="outcome"):
        recipe().step_lencode_bayes(columns=["city"]).prep(data)


def test_pca_sparse_replaces_columns_with_components():
    rng = np.random.default_rng(4)
    latent = rng.normal(size=40)
    data = pd.DataFrame(
        {
            "x1": latent + rng.normal(scale=0.05, size=40),
            "x2": latent + rng.normal(scale=0.05, size=40),
            "x3": rng.normal(size=40),
            "y": latent,
        }
    )
    baked = (
        recipe()
        .step_pca_sparse(columns=["x1", "x2", "x3"], num_comp=2, alpha=1.0)
        .prep(data)
        .bake(data)
    )
    assert "SPC1" in baked.columns
    assert "SPC2" in baked.columns
    assert "x1" not in baked.columns
    assert "y" in baked.columns
    assert np.isfinite(baked["SPC1"]).all()


def test_umap_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 3)), columns=["x1", "x2", "x3"])
    with pytest.raises(ImportError, match="umap"):
        recipe().step_umap(columns=["x1", "x2", "x3"], n_neighbors=5, n_components=2).prep(data)


def test_umap_prep_when_installed():
    pytest.importorskip("umap")
    rng = np.random.default_rng(5)
    data = pd.DataFrame(rng.normal(size=(40, 4)), columns=["x1", "x2", "x3", "x4"])
    baked = (
        recipe()
        .step_umap(columns=["x1", "x2", "x3", "x4"], n_neighbors=5, n_components=2, min_dist=0.1)
        .prep(data)
        .bake(data)
    )
    assert "UMAP1" in baked.columns
    assert "UMAP2" in baked.columns
    assert "x1" not in baked.columns
    assert np.isfinite(baked["UMAP1"]).all()
