"""The engine-file map scans py_parsnip/engines once and gives the same answer.

``_registered_engine_files(engine)`` used to re-read and ``ast.parse`` every module
in py_parsnip/engines for each engine (about 6 s on the first
``/api/models/availability`` call). It now reads a map built by one scan. These
tests pin that the map returns exactly the files the per-engine scan returned, and
that ``model_availability()`` is unchanged.
"""

from __future__ import annotations

import ast
import importlib.util
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from api.routes import models as models_mod  # noqa: E402


def _engines_dir() -> Path:
    spec = importlib.util.find_spec("py_parsnip")
    return Path(list(spec.submodule_search_locations)[0]) / "engines"


def _per_engine_scan(engine: str) -> List[Path]:
    """The previous implementation: a full scan of the folder for one engine."""
    files: List[Path] = []
    for path in sorted(_engines_dir().glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None)) == "register_engine"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == engine
            ):
                files.append(path)
                break
    return files


def _all_engine_names() -> List[str]:
    names = set(models_mod._engine_file_map())
    for model in models_mod.MODEL_DEFINITIONS.values():
        names.update(model.engines)
    names.update(["no_such_engine_xyz", ""])
    return sorted(names, key=str)


def test_map_matches_per_engine_scan_for_every_engine():
    models_mod._engine_file_map.cache_clear()
    for engine in _all_engine_names():
        assert models_mod._registered_engine_files(engine) == _per_engine_scan(engine), engine


def test_map_is_built_once_and_returns_fresh_lists():
    models_mod._engine_file_map.cache_clear()
    a = models_mod._registered_engine_files("xgboost")
    a.append(Path("mutated"))
    b = models_mod._registered_engine_files("xgboost")
    assert Path("mutated") not in b
    assert models_mod._engine_file_map.cache_info().misses == 1


def test_availability_unchanged_against_per_engine_scan(monkeypatch):
    models_mod._engine_third_party_imports.cache_clear()
    models_mod._engine_file_map.cache_clear()
    new = models_mod.model_availability()

    monkeypatch.setattr(models_mod, "_registered_engine_files", _per_engine_scan)
    models_mod._engine_third_party_imports.cache_clear()
    old = models_mod.model_availability()
    monkeypatch.undo()
    models_mod._engine_third_party_imports.cache_clear()
    assert new == old


def test_refresh_clears_the_file_map(monkeypatch):
    cleared = []
    monkeypatch.setattr(models_mod._engine_file_map, "cache_clear", lambda: cleared.append(1))
    models_mod.model_availability()
    assert not cleared
    models_mod.model_availability(refresh=True)
    assert cleared


_BENCH = """
import sys, time
sys.path.insert(0, {backend!r})
from api.routes import models as m
{patch}
t = time.perf_counter()
m.model_availability()
print(time.perf_counter() - t)
"""

_OLD_PATCH = """
import ast
from pathlib import Path
def _old(engine):
    import importlib.util
    spec = importlib.util.find_spec("py_parsnip")
    d = Path(list(spec.submodule_search_locations)[0]) / "engines"
    files = []
    for path in sorted(d.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None)) == "register_engine"
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == engine):
                files.append(path)
                break
    return files
m._registered_engine_files = _old
"""


@pytest.mark.slow
def test_benchmark_first_availability_call():
    """Prints the first-call time in a fresh process, per-engine scan vs map (median of 3)."""

    def run(patch: str) -> float:
        code = _BENCH.format(backend=str(backend_dir), patch=patch)
        times = []
        for _ in range(3):
            out = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True
            )
            times.append(float(out.stdout.strip().splitlines()[-1]))
        return statistics.median(times)

    before = run(_OLD_PATCH)
    after = run("")
    print(f"first model_availability(): before {before:.3f}s, after {after:.3f}s")
    assert after < before
