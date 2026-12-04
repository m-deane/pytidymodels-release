"""
Cache for extract_outputs() result tuples.
"""

import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple

import pandas as pd

logger = logging.getLogger("py_mcp.registries")


class ResultsRegistry:
    """Cache for (outputs, coefficients, stats) tuples from extract_outputs()."""

    def __init__(self, max_count: int = 50, ttl_seconds: int = 3600):
        self._store: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.max_count = max_count
        self.ttl_seconds = ttl_seconds

    def _evict_expired(self):
        now = time.time()
        expired = [
            key
            for key, entry in self._store.items()
            if now - entry["created_at"] > self.ttl_seconds
        ]
        for key in expired:
            del self._store[key]

    def _evict_lru(self):
        while len(self._store) > self.max_count:
            self._store.popitem(last=False)

    def store(
        self,
        model_id: str,
        outputs: pd.DataFrame,
        coefficients: pd.DataFrame,
        stats: pd.DataFrame,
    ):
        """Cache extract_outputs() results for a model."""
        with self._lock:
            self._evict_expired()
            self._store[model_id] = {
                "outputs": outputs,
                "coefficients": coefficients,
                "stats": stats,
                "created_at": time.time(),
            }
            self._store.move_to_end(model_id)
            self._evict_lru()

    def get(self, model_id: str) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """Retrieve cached results. Returns None if not cached."""
        with self._lock:
            if model_id not in self._store:
                return None
            entry = self._store[model_id]
            if time.time() - entry["created_at"] > self.ttl_seconds:
                del self._store[model_id]
                return None
            self._store.move_to_end(model_id)
            return (entry["outputs"], entry["coefficients"], entry["stats"])

    def invalidate(self, model_id: str):
        """Remove cached results for a model."""
        with self._lock:
            self._store.pop(model_id, None)

    def clear(self):
        """Remove all cached results."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        return len(self._store)
