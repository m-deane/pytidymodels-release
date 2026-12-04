"""Generated catalog of model specs and recipe steps.

``list_models`` and ``list_steps`` are the stable projections other packages
code against. Each model dict has ``name``, ``engines``, ``category``, and
``factory``. Each step dict has ``name``, ``module``, and ``supervised``.
``engines[0]`` is the factory's default engine; remaining engines are sorted.

The checked-in ``catalog.json`` is produced by ``scripts/generate_catalog.py``.
This module reads that file and imports nothing from other ``py_*`` packages.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

_PATH = Path(__file__).with_name("catalog.json")

_MODEL_KEYS = ("name", "engines", "category", "factory")
_STEP_KEYS = ("name", "module", "supervised")


@lru_cache(maxsize=1)
def load() -> Dict[str, Any]:
    """Return the full catalog document, including description text.

    Call ``load.cache_clear()`` after replacing ``catalog.json`` in-process.
    """
    with _PATH.open(encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError("catalog.json must be a JSON object")
    return document


def list_models() -> List[Dict[str, Any]]:
    """Model identity rows. Keys: name, engines, category, factory."""
    rows: List[Dict[str, Any]] = []
    for row in load()["models"]:
        item = {key: row[key] for key in _MODEL_KEYS}
        engines = item["engines"]
        if not isinstance(engines, list) or not all(isinstance(engine, str) for engine in engines):
            raise ValueError("model {0} engines must be a list of strings".format(item["name"]))
        item["engines"] = list(engines)
        rows.append(item)
    return rows


def list_steps() -> List[Dict[str, Any]]:
    """Recipe-step identity rows. Keys: name, module, supervised."""
    rows: List[Dict[str, Any]] = []
    for row in load()["steps"]:
        item = {key: row[key] for key in _STEP_KEYS}
        if not isinstance(item["supervised"], bool):
            raise ValueError("step {0} supervised must be a bool".format(item["name"]))
        rows.append(item)
    return rows
