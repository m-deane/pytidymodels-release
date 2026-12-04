"""
State management tests - registry isolation, LRU eviction, TTL expiry.
"""

import time
import pytest
import pandas as pd
import numpy as np

from py_mcp.registries import DatasetRegistry, ModelRegistry, ResultsRegistry


@pytest.mark.mcp
class TestDatasetRegistry:
    """Test DatasetRegistry state management."""

    def test_register_and_retrieve(self):
        """Basic register/get round-trip."""
        reg = DatasetRegistry(max_count=5)
        df = pd.DataFrame({"a": [1, 2, 3]})
        did = reg.register(df, name="test")
        retrieved = reg.get(did)
        assert retrieved.equals(df)

    def test_lru_eviction(self):
        """Oldest entries evicted when max_count exceeded."""
        reg = DatasetRegistry(max_count=3)
        ids = []
        for i in range(5):
            df = pd.DataFrame({"x": [i]})
            did = reg.register(df, name=f"d{i}")
            ids.append(did)
            time.sleep(0.01)  # Ensure unique timestamps

        # Only 3 should remain (the last 3)
        assert len(reg) == 3
        # First 2 should be evicted
        with pytest.raises(KeyError):
            reg.get(ids[0])
        with pytest.raises(KeyError):
            reg.get(ids[1])
        # Last 3 should exist
        assert reg.get(ids[2]) is not None
        assert reg.get(ids[3]) is not None
        assert reg.get(ids[4]) is not None

    def test_list_datasets(self):
        """list_datasets returns metadata for all stored datasets."""
        reg = DatasetRegistry(max_count=5)
        df = pd.DataFrame({"a": [1, 2, 3]})
        reg.register(df, name="first")
        reg.register(df, name="second")

        listing = reg.list_datasets()
        assert len(listing) == 2
        names = [item["name"] for item in listing]
        assert "first" in names
        assert "second" in names

    def test_remove(self):
        """Remove a specific dataset by ID."""
        reg = DatasetRegistry(max_count=5)
        df = pd.DataFrame({"a": [1]})
        did = reg.register(df, name="removable")
        assert len(reg) == 1
        assert reg.remove(did) is True
        assert len(reg) == 0

    def test_clear(self):
        """Clear removes all datasets."""
        reg = DatasetRegistry(max_count=5)
        for i in range(3):
            reg.register(pd.DataFrame({"x": [i]}), name=f"d{i}")
        assert len(reg) == 3
        reg.clear()
        assert len(reg) == 0

    def test_key_not_found_error(self):
        """KeyError includes available datasets."""
        reg = DatasetRegistry(max_count=5)
        with pytest.raises(KeyError, match="not found"):
            reg.get("nonexistent_id")


@pytest.mark.mcp
class TestModelRegistry:
    """Test ModelRegistry state management."""

    def test_register_and_retrieve(self):
        """Basic register/get round-trip."""
        reg = ModelRegistry(max_count=5)
        model = {"type": "test"}
        mid = reg.register(model, model_type="linear_reg", engine="sklearn")
        assert reg.get(mid) == model

    def test_same_second_same_type_fits_get_distinct_ids(self):
        """Three fits of one model_type/engine in the same second must not collide."""
        reg = ModelRegistry(max_count=10)
        fits = ["fit_a", "fit_b", "fit_c"]
        ids = [reg.register(f, model_type="linear_reg", engine="sklearn") for f in fits]
        assert len(set(ids)) == 3
        assert len(reg) == 3
        assert [reg.get(i) for i in ids] == fits

    def test_metadata_stored(self):
        """Metadata is stored and retrievable."""
        reg = ModelRegistry(max_count=5)
        meta = {"formula": "y ~ x1", "dataset_id": "d1"}
        mid = reg.register(
            "dummy_model",
            model_type="boost_tree",
            engine="xgboost",
            metadata=meta,
        )
        retrieved_meta = reg.get_metadata(mid)
        assert retrieved_meta["formula"] == "y ~ x1"
        assert retrieved_meta["dataset_id"] == "d1"

    def test_lru_eviction(self):
        """Oldest models evicted when max_count exceeded."""
        reg = ModelRegistry(max_count=2)
        mid1 = reg.register("m1", model_type="a", engine="e1")
        time.sleep(0.01)
        mid2 = reg.register("m2", model_type="b", engine="e2")
        time.sleep(0.01)
        mid3 = reg.register("m3", model_type="c", engine="e3")
        assert len(reg) == 2
        with pytest.raises(KeyError):
            reg.get(mid1)

    def test_list_models(self):
        """list_models returns all registered models."""
        reg = ModelRegistry(max_count=5)
        reg.register("m1", model_type="linear_reg", engine="sklearn")
        reg.register("m2", model_type="boost_tree", engine="xgboost")
        listing = reg.list_models()
        assert len(listing) == 2
        types = [item["model_type"] for item in listing]
        assert "linear_reg" in types
        assert "boost_tree" in types


@pytest.mark.mcp
class TestResultsRegistry:
    """Test ResultsRegistry caching."""

    def test_store_and_retrieve(self):
        """Store and retrieve result tuples."""
        reg = ResultsRegistry(max_count=5)
        out = pd.DataFrame({"actual": [1, 2], "fitted": [1.1, 2.1]})
        coef = pd.DataFrame({"term": ["x1"], "estimate": [3.0]})
        stats = pd.DataFrame({"metric": ["rmse"], "value": [0.1]})

        reg.store("model_1", out, coef, stats)
        result = reg.get("model_1")
        assert result is not None
        outputs, coefficients, statistics = result
        assert outputs.equals(out)
        assert coefficients.equals(coef)
        assert statistics.equals(stats)

    def test_cache_miss(self):
        """Returns None for uncached model_id."""
        reg = ResultsRegistry(max_count=5)
        assert reg.get("nonexistent") is None

    def test_invalidate(self):
        """Invalidate removes cached results."""
        reg = ResultsRegistry(max_count=5)
        out = pd.DataFrame({"a": [1]})
        reg.store("m1", out, out, out)
        assert reg.get("m1") is not None
        reg.invalidate("m1")
        assert reg.get("m1") is None

    def test_lru_eviction(self):
        """LRU eviction when max_count exceeded."""
        reg = ResultsRegistry(max_count=2)
        df = pd.DataFrame({"a": [1]})
        reg.store("m1", df, df, df)
        reg.store("m2", df, df, df)
        reg.store("m3", df, df, df)
        assert len(reg) == 2
        assert reg.get("m1") is None
