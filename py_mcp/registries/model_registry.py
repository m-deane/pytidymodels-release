"""
Thread-safe fitted model storage with LRU eviction and optional persistence.
"""

import hashlib
import logging
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger("py_mcp.registries")


class ModelRegistry:
    """Thread-safe fitted model storage with LRU eviction.

    Key format: {model_type}_{engine}_{md5_4chars}_{timestamp}_{random_6hex}
    """

    def __init__(
        self,
        max_count: int = 20,
        ttl_seconds: int = 7200,
        persist_dir: Optional[str] = None,
    ):
        self._store: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.max_count = max_count
        self.ttl_seconds = ttl_seconds
        self.persist_dir = persist_dir

        # Restore any models persisted in a previous process.
        if persist_dir:
            self._load_persisted()

    def _generate_id(self, model_type: str, engine: str) -> str:
        """Generate a unique model ID."""
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        content_hash = hashlib.md5(
            f"{model_type}_{engine}_{timestamp}_{id(self)}".encode()
        ).hexdigest()[:4]
        # The timestamp has one-second resolution, so fits of the same model
        # type/engine inside one second would collide and overwrite each other.
        # A random suffix makes every id unique.
        suffix = uuid.uuid4().hex[:6]
        return f"{model_type}_{engine}_{content_hash}_{timestamp}_{suffix}"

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
            logger.info(f"Evicted expired model: {key}")

    def _evict_lru(self):
        """Remove oldest entries until within limits."""
        while len(self._store) > self.max_count:
            evicted_key, _ = self._store.popitem(last=False)
            logger.info(f"Evicted LRU model: {evicted_key}")

    def register(
        self,
        fitted_object: Any,
        model_type: str,
        engine: str,
        metadata: Optional[dict] = None,
    ) -> str:
        """Store a fitted model/workflow and return its ID.

        Parameters
        ----------
        fitted_object : Any
            A WorkflowFit, ModelFit, or similar fitted object.
        model_type : str
            The model type (e.g. 'linear_reg', 'boost_tree').
        engine : str
            The engine used (e.g. 'sklearn', 'xgboost').
        metadata : dict, optional
            Additional metadata (formula, dataset_id, metrics, etc.).

        Returns
        -------
        str
            The generated model_id.
        """
        with self._lock:
            self._evict_expired()
            model_id = self._generate_id(model_type, engine)
            self._store[model_id] = {
                "fitted_object": fitted_object,
                "model_type": model_type,
                "engine": engine,
                "metadata": metadata or {},
                "created_at": time.time(),
            }
            self._store.move_to_end(model_id)
            self._evict_lru()
            logger.info(f"Registered model {model_type}/{engine} as {model_id}")

        # Persist outside the lock to avoid blocking other threads on disk I/O
        if self.persist_dir:
            self._persist(model_id)

        return model_id

    def get(self, model_id: str) -> Any:
        """Retrieve a fitted object by ID.

        Expired entries (past TTL) are removed on access and treated as
        not found.

        Returns
        -------
        The fitted object (WorkflowFit, ModelFit, etc.)

        Raises
        ------
        KeyError
            If model_id not found or expired.
        """
        with self._lock:
            entry = self._store.get(model_id)
            if entry is None:
                available = list(self._store.keys())
                raise KeyError(
                    f"Model '{model_id}' not found. "
                    f"Available: {available if available else 'none (use build_and_fit_workflow first)'}"
                )
            # Enforce TTL on read
            if time.time() - entry["created_at"] > self.ttl_seconds:
                del self._store[model_id]
                logger.info(f"Evicted expired model on read: {model_id}")
                raise KeyError(
                    f"Model '{model_id}' has expired (TTL={self.ttl_seconds}s). "
                    "Please rebuild and fit the model with build_and_fit_workflow."
                )
            self._store.move_to_end(model_id)
            return entry["fitted_object"]

    def get_metadata(self, model_id: str) -> dict:
        """Retrieve metadata for a model."""
        with self._lock:
            if model_id not in self._store:
                raise KeyError(f"Model '{model_id}' not found.")
            return self._store[model_id]["metadata"]

    def list_models(self) -> list:
        """List all registered models with metadata."""
        with self._lock:
            return [
                {
                    "model_id": key,
                    "model_type": entry["model_type"],
                    "engine": entry["engine"],
                    "metadata": entry["metadata"],
                    "age_seconds": round(time.time() - entry["created_at"]),
                }
                for key, entry in self._store.items()
            ]

    def remove(self, model_id: str) -> bool:
        """Remove a model by ID. Returns True if removed."""
        with self._lock:
            if model_id in self._store:
                del self._store[model_id]
                return True
            return False

    def clear(self):
        """Remove all models."""
        with self._lock:
            self._store.clear()

    def _load_persisted(self):
        """Restore models previously written by ``_persist``.

        Scans ``persist_dir`` for ``*.joblib`` files whose stem matches the
        model-ID naming convention used by ``_persist`` (i.e. the file
        ``<model_id>.joblib``).  Each successfully loaded entry is inserted
        into the store subject to the normal TTL and LRU limits.  Files that
        fail to load (corrupt pickle, missing deps, etc.) are skipped with a
        warning so a bad file never prevents the registry from starting.

        Only files inside the configured ``persist_dir`` are read, ensuring
        that the directory boundary is respected.
        """
        import os
        import joblib

        try:
            if not os.path.isdir(self.persist_dir):
                return
            files = sorted(f for f in os.listdir(self.persist_dir) if f.endswith(".joblib"))
        except OSError as exc:
            logger.warning(f"Could not list persist_dir '{self.persist_dir}': {exc}")
            return

        loaded = 0
        for fname in files:
            model_id = fname[: -len(".joblib")]  # strip extension
            path = os.path.join(self.persist_dir, fname)
            # Guard: only load files that live inside persist_dir
            if not os.path.abspath(path).startswith(os.path.abspath(self.persist_dir)):
                logger.warning(f"Skipping suspicious path: {path}")
                continue
            try:
                data = joblib.load(path)
                if not isinstance(data, dict) or "fitted_object" not in data:
                    logger.warning(f"Skipping {path}: unexpected format")
                    continue
                # Skip if already expired
                created_at = data.get("created_at", 0.0)
                if time.time() - created_at > self.ttl_seconds:
                    logger.info(f"Skipping {path}: entry has expired")
                    continue
                with self._lock:
                    self._store[model_id] = data
                    self._store.move_to_end(model_id)
                    self._evict_lru()
                loaded += 1
                logger.info(f"Restored persisted model: {model_id}")
            except Exception as exc:
                logger.warning(f"Failed to load persisted model from {path}: {exc}")

        if loaded:
            logger.info(f"Restored {loaded} model(s) from '{self.persist_dir}'")

    def _persist(self, model_id: str):
        """Optionally persist a model to disk via joblib.

        Called outside the lock so disk I/O does not block other threads.
        """
        if not self.persist_dir:
            return
        try:
            import joblib
            import os

            # Grab a snapshot of the entry under the lock
            with self._lock:
                entry = self._store.get(model_id)
                if entry is None:
                    return
                data = dict(entry)  # shallow copy

            os.makedirs(self.persist_dir, exist_ok=True)
            path = os.path.join(self.persist_dir, f"{model_id}.joblib")
            joblib.dump(data, path)
            logger.info(f"Persisted model to {path}")
        except Exception as e:
            logger.warning(f"Failed to persist model {model_id}: {e}")

    def __len__(self) -> int:
        return len(self._store)
