"""
Thread-safe DataFrame storage with LRU eviction and memory limits.
"""

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime
from typing import Optional

import pandas as pd

logger = logging.getLogger("py_mcp.registries")


class DatasetRegistry:
    """Thread-safe DataFrame storage with LRU eviction and memory limits.

    Key format: {name}_{md5_4chars}_{HHMMSS}
    """

    def __init__(
        self,
        max_count: int = 10,
        max_memory_mb: int = 500,
        ttl_seconds: int = 3600,
    ):
        self._store: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.max_count = max_count
        self.max_memory_mb = max_memory_mb
        self.ttl_seconds = ttl_seconds

    def _generate_id(self, name: str, df: pd.DataFrame) -> str:
        """Generate a unique dataset ID."""
        content_hash = hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:4]
        timestamp = datetime.now().strftime("%H%M%S")
        clean_name = name.replace(" ", "_").replace(".", "_")[:30]
        return f"{clean_name}_{content_hash}_{timestamp}"

    def _memory_usage_mb(self) -> float:
        """Total memory usage of all stored DataFrames in MB."""
        total = sum(entry["df"].memory_usage(deep=True).sum() for entry in self._store.values())
        return total / 1024 / 1024

    def _evict_expired(self):
        """Remove entries past their TTL."""
        now = time.time()
        expired = [
            key
            for key, entry in self._store.items()
            if now - entry["created_at"] > self.ttl_seconds
        ]
        for key in expired:
            del self._store[key]
            logger.info(f"Evicted expired dataset: {key}")

    def _evict_lru(self):
        """Remove oldest entries until within limits."""
        while len(self._store) > self.max_count:
            evicted_key, _ = self._store.popitem(last=False)
            logger.info(f"Evicted LRU dataset: {evicted_key}")

        while self._memory_usage_mb() > self.max_memory_mb and self._store:
            evicted_key, _ = self._store.popitem(last=False)
            logger.info(f"Evicted dataset for memory: {evicted_key}")

    def register(self, df: pd.DataFrame, name: str = "dataset") -> str:
        """Store a DataFrame and return its ID.

        Parameters
        ----------
        df : pd.DataFrame
            The data to store.
        name : str
            Human-readable name for the dataset.

        Returns
        -------
        str
            The generated dataset_id.
        """
        with self._lock:
            self._evict_expired()
            dataset_id = self._generate_id(name, df)
            self._store[dataset_id] = {
                "df": df,
                "name": name,
                "created_at": time.time(),
                "shape": df.shape,
            }
            self._store.move_to_end(dataset_id)
            self._evict_lru()
            logger.info(f"Registered dataset '{name}' as {dataset_id} ({df.shape})")
            return dataset_id

    def get(self, dataset_id: str) -> pd.DataFrame:
        """Retrieve a DataFrame by ID.

        Expired entries (past TTL) are removed on access and treated as
        not found.

        Parameters
        ----------
        dataset_id : str
            The dataset ID.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        KeyError
            If dataset_id not found or expired.
        """
        with self._lock:
            entry = self._store.get(dataset_id)
            if entry is None:
                available = list(self._store.keys())
                raise KeyError(
                    f"Dataset '{dataset_id}' not found. "
                    f"Available: {available if available else 'none (use load_dataset first)'}"
                )
            # Enforce TTL on read
            if time.time() - entry["created_at"] > self.ttl_seconds:
                del self._store[dataset_id]
                logger.info(f"Evicted expired dataset on read: {dataset_id}")
                raise KeyError(
                    f"Dataset '{dataset_id}' has expired (TTL={self.ttl_seconds}s). "
                    "Please reload the dataset with load_dataset."
                )
            self._store.move_to_end(dataset_id)
            return entry["df"]

    def list_datasets(self) -> list:
        """List all registered datasets with metadata."""
        with self._lock:
            return [
                {
                    "dataset_id": key,
                    "name": entry["name"],
                    "shape": list(entry["shape"]),
                    "age_seconds": round(time.time() - entry["created_at"]),
                }
                for key, entry in self._store.items()
            ]

    def remove(self, dataset_id: str) -> bool:
        """Remove a dataset by ID. Returns True if removed."""
        with self._lock:
            if dataset_id in self._store:
                del self._store[dataset_id]
                return True
            return False

    def clear(self):
        """Remove all datasets."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        return len(self._store)
