"""pygam is an optional extra so [mcp] can resolve next to scipy 1.17."""

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project():
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]


def test_pygam_is_not_a_core_dependency():
    core = _project()["dependencies"]
    assert not any(req.strip().startswith("pygam") for req in core)


def test_gam_extra_declares_pygam():
    gam = _project()["optional-dependencies"]["gam"]
    assert any(req.strip().startswith("pygam") for req in gam)


def test_mcp_extra_does_not_pull_pygam():
    mcp = _project()["optional-dependencies"]["mcp"]
    assert not any("pygam" in req for req in mcp)


def test_all_extra_still_includes_pygam():
    all_extra = _project()["optional-dependencies"]["all"]
    assert any(req.strip().startswith("pygam") for req in all_extra)
