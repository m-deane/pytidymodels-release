"""N9: py_signals is canonical; the standalone py_tidysignals copy must match it.

Every module in the standalone package must equal its py_signals counterpart
after renaming ``py_tidysignals`` -> ``py_signals``, except the documented
intentional differences below. Skipped when the sibling checkout is absent.
"""

from pathlib import Path

import pytest

CANONICAL = Path(__file__).resolve().parents[2] / "py_signals"
STANDALONE = Path(__file__).resolve().parents[3] / "py-tidysignal" / "py_tidysignals"

# Intentional differences: the 3.10 import gate / canonical notice (__init__)
# and py_yardstick-backed Brier/ECE (bayesian).
ALLOWED_DIFFERENT = {"__init__.py", "analysis/bayesian.py"}

pytestmark = pytest.mark.skipif(
    not STANDALONE.is_dir(), reason="standalone py-tidysignal checkout not found"
)


def _modules():
    if not STANDALONE.is_dir():
        return []
    return sorted(
        p.relative_to(STANDALONE).as_posix()
        for p in STANDALONE.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def test_standalone_has_no_extra_modules():
    missing = [m for m in _modules() if not (CANONICAL / m).is_file()]
    assert missing == []


@pytest.mark.parametrize("module", [m for m in _modules() if m not in ALLOWED_DIFFERENT])
def test_standalone_module_identical_to_canonical(module):
    standalone = (
        (STANDALONE / module).read_text(encoding="utf-8").replace("py_tidysignals", "py_signals")
    )
    canonical = (CANONICAL / module).read_text(encoding="utf-8")
    assert standalone == canonical, f"{module} has drifted from py_signals (canonical)"


def test_standalone_points_to_canonical():
    for module in ALLOWED_DIFFERENT:
        text = (STANDALONE / module).read_text(encoding="utf-8")
        assert "Canonical source" in text and "py_signals" in text, module


# Canonical-only modules: tidymodels.py bridges into py_tidymodels internals
# (workflows, VintageCV) that the standalone package does not depend on.
CANONICAL_ONLY = {"tidymodels.py"}


def _unmirrored(canonical, standalone, allowed=CANONICAL_ONLY):
    return sorted(
        rel
        for rel in (
            p.relative_to(canonical).as_posix()
            for p in canonical.rglob("*.py")
            if "__pycache__" not in p.parts
        )
        if rel not in allowed and not (standalone / rel).is_file()
    )


def test_canonical_has_no_unmirrored_modules():
    assert _unmirrored(CANONICAL, STANDALONE) == []
