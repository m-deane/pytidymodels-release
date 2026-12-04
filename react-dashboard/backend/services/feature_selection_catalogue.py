"""Parse the feature-selection catalogue review into rows.

The markdown file is the source of truth. This module does not keep a
second copy of the step list.

Path resolution is lazy and never runs at import. The HuggingFace image
copies the backend flat into ``/app``, so ``Path(__file__).parents[3]``
raises ``IndexError`` there (``/app/services/<module>.py`` has only three
parents). Callers walk parents instead, and a missing file becomes a
``FileNotFoundError`` from :func:`load_feature_selection_catalogue`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

_RELATIVE = Path("docs") / "reviews" / "feature-selection-catalogue.md"
_ENV_VAR = "FEATURE_SELECTION_CATALOGUE_PATH"
_START = "<!-- catalogue-rows:start -->"
_END = "<!-- catalogue-rows:end -->"
_COLUMNS = (
    "step",
    "role",
    "class_name",
    "implementation",
    "needs_outcome",
    "allowlist",
    "test",
    "studio",
    "mcp",
    "textbook",
    "status",
)
_MISSING = (
    "Feature-selection catalogue markdown was not found. "
    "Set FEATURE_SELECTION_CATALOGUE_PATH or place "
    "docs/reviews/feature-selection-catalogue.md beside the backend."
)


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def resolve_catalogue_path() -> Optional[Path]:
    """Locate the catalogue markdown. Never raises.

    Search order:

    1. ``FEATURE_SELECTION_CATALOGUE_PATH`` when it is set (that path only;
       a missing override does not fall through to another file).
    2. Walk this file's parents for ``docs/reviews/feature-selection-catalogue.md``.
       No fixed depth, so both the repo checkout and the flat ``/app`` image work.
    3. The same relative path beside the backend root (``/app/docs/reviews/...``
       in the image, ``react-dashboard/backend/docs/reviews/...`` in a checkout).
    """
    override = os.environ.get(_ENV_VAR, "").strip()
    if override:
        candidate = Path(override).expanduser()
        return candidate if _is_file(candidate) else None

    module_file = Path(__file__).resolve()
    seen = set()
    candidates = [parent / _RELATIVE for parent in module_file.parents]
    # parents[1] is the backend directory (repo) or /app (image). Checking it
    # and its parent again is cheap and keeps the flat-image location obvious
    # if the walk above is ever narrowed.
    if len(module_file.parents) >= 2:
        backend_root = module_file.parents[1]
        candidates.append(backend_root / _RELATIVE)
        candidates.append(backend_root.parent / _RELATIVE)

    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if _is_file(candidate):
            return candidate
    return None


def _cell(value: str) -> str:
    return value.strip().strip("`").strip()


def parse_feature_selection_catalogue(text: str) -> List[Dict[str, object]]:
    """Return one dict per markdown row between the catalogue markers."""
    start = text.find(_START)
    end = text.find(_END)
    if start < 0 or end < 0 or end < start:
        raise ValueError("feature-selection catalogue markers are missing")
    group = ""
    rows: List[Dict[str, object]] = []
    for line in text[start:end].splitlines():
        if line.startswith("### "):
            group = line[4:].strip()
            continue
        if not line.startswith("| `step_"):
            continue
        cells = [_cell(cell) for cell in line.strip().strip("|").split("|")]
        if len(cells) < len(_COLUMNS):
            raise ValueError("catalogue row has {0} cells: {1}".format(len(cells), line))
        record = dict(zip(_COLUMNS, cells))
        record["group"] = group
        record["needs_outcome"] = record["needs_outcome"] == "yes"
        record["allowlist"] = record["allowlist"] == "yes"
        rows.append(record)
    if not rows:
        raise ValueError("feature-selection catalogue has no step rows")
    return rows


def load_feature_selection_catalogue() -> List[Dict[str, object]]:
    """Read the catalogue from the repository review document.

    Raises ``FileNotFoundError`` with a fixed message when the markdown is
    absent. Importing this module does not read the file.
    """
    path = resolve_catalogue_path()
    if path is None:
        raise FileNotFoundError(_MISSING)
    return parse_feature_selection_catalogue(path.read_text(encoding="utf-8"))
