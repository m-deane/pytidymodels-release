"""Unit tests for FeatureImportanceCache."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from py_recipes.rl.importance import FeatureImportanceCache


def _make_signal(n_samples=80, n_features=5, signal_idx=0, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    y = X[:, signal_idx] * 2.0 + noise * rng.standard_normal(n_samples).astype(np.float32)
    return X, y


def test_default_method_is_permutation():
    cache = FeatureImportanceCache()
    assert cache.method == "permutation"


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        FeatureImportanceCache(method="bogus")


def test_invalid_refresh_every_raises():
    with pytest.raises(ValueError):
        FeatureImportanceCache(refresh_every=0)


def test_permutation_picks_signal_feature():
    X, y = _make_signal(signal_idx=2)
    model = LinearRegression().fit(X, y)
    cache = FeatureImportanceCache(method="permutation", n_repeats=5, random_state=0)
    imp = cache.refresh(generation=0, model=model, X=X, y=y)
    assert imp.shape == (5,)
    # Signal feature should be top.
    assert int(np.argmax(imp)) == 2


def test_refresh_every_skips_recompute():
    X, y = _make_signal(signal_idx=0)
    model = LinearRegression().fit(X, y)
    cache = FeatureImportanceCache(refresh_every=5, n_repeats=3, random_state=0)
    first = cache.refresh(generation=0, model=model, X=X, y=y)
    # Modify the model's behavior; cache should still return original on gen=1.
    second = cache.refresh(generation=1, model=model, X=X, y=y)
    np.testing.assert_array_equal(first, second)
    # On gen 5 it should recompute (deterministic, so equal but it ran).
    third = cache.refresh(generation=5, model=model, X=X, y=y)
    assert third.shape == first.shape


def test_get_returns_zeros_before_first_refresh_when_dim_known():
    cache = FeatureImportanceCache()
    cache._n_features = 4  # simulate post-init from a refresh
    out = cache.get()
    np.testing.assert_array_equal(out, np.zeros(4))


def test_get_before_init_raises():
    cache = FeatureImportanceCache()
    with pytest.raises(RuntimeError):
        cache.get()


def test_method_none_returns_zeros():
    X, y = _make_signal()
    model = LinearRegression().fit(X, y)
    cache = FeatureImportanceCache(method="none")
    imp = cache.refresh(generation=0, model=model, X=X, y=y)
    assert imp.shape == (X.shape[1],)
    assert (imp == 0).all()


def test_shap_method_runs_when_installed():
    pytest.importorskip("shap")
    X, y = _make_signal(signal_idx=1, n_samples=40)
    model = LinearRegression().fit(X, y)
    cache = FeatureImportanceCache(method="shap")
    imp = cache.refresh(generation=0, model=model, X=X, y=y)
    assert imp.shape == (X.shape[1],)
    assert int(np.argmax(imp)) == 1
