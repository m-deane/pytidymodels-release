"""Public exports stay on the API pages with the live signature."""

import importlib.util
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "check_api_coverage",
    ROOT / "textbook" / "scripts" / "check_api_coverage.py",
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


@lru_cache(maxsize=1)
def _report():
    return _MODULE.audit(ROOT)


def test_owned_exports_match_live_signatures():
    report = _report()
    assert report["missing"] == []
    assert report["mismatches"] == []


def test_factory_signatures_match_in_both_mirrors():
    report = _report()
    assert report["factory_mismatches"] == []


def test_optimize_and_sensitivity_are_reported_separately():
    report = _report()
    assert set(report["separate"]) == {"py_optimize", "py_sensitivity"}
    for info in report["separate"].values():
        assert info["exports"] > 0
        assert "rst_absent" in info
        assert "md_absent" in info
