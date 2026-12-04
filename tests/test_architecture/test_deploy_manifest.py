"""Drift guard for the HuggingFace dashboard Space deploy manifest.

The Space's Dockerfile (``react-dashboard/deploy/Dockerfile``) copies each ``py_*``
library package into the image with an *explicit* ``COPY`` line. Adding a new
top-level ``py_*`` package without a matching ``COPY`` line does not fail the Docker
build — it fails at *runtime* with ``ModuleNotFoundError`` when the backend imports
the package (this is exactly how the Layer-0 ``py_core`` extraction broke a deploy).

These tests assert the manifest stays in sync with the actual package layout so the
drift is caught here, at test time, instead of at deploy time.
"""

import re
from pathlib import Path

# tomllib is stdlib on 3.11+. The 3.10 matrix jobs use tomli, declared on
# the [dev] extra, which exposes the same loads/load API.
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "react-dashboard" / "deploy" / "Dockerfile"


def _optional_dependencies() -> dict:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["optional-dependencies"]


def _repo_py_packages() -> set:
    """Top-level importable ``py_*`` packages in the repo (excludes egg-info/venv)."""
    return {
        p.name
        for p in REPO_ROOT.glob("py_*")
        if p.is_dir()
        and (p / "__init__.py").is_file()
        and "." not in p.name  # excludes py_tidymodels.egg-info
    }


def _dockerfile_copied_packages() -> set:
    text = DOCKERFILE.read_text(encoding="utf-8")
    # Matches: COPY py_hardhat/ ./py_hardhat/
    return set(re.findall(r"^COPY (py_[a-z_]+)/", text, flags=re.MULTILINE))


def test_deploy_dockerfile_exists():
    assert DOCKERFILE.is_file(), (
        f"Missing {DOCKERFILE.relative_to(REPO_ROOT)} — the dashboard Space deploy "
        f"manifest must be versioned in the repo."
    )


def test_every_py_package_is_copied_in_deploy_dockerfile():
    repo_pkgs = _repo_py_packages()
    copied = _dockerfile_copied_packages()
    assert repo_pkgs, "no py_* packages discovered — test harness path is wrong"

    # Studio owns react-dashboard/. See the Studio change request in
    # .claude/specs/mcp-skills-textbook/spec.md. Remove this set after both COPY lines land.
    STUDIO_PENDING_COPY = frozenset({"py_skills_ai"})
    missing = repo_pkgs - copied - STUDIO_PENDING_COPY
    assert not missing, (
        "react-dashboard/deploy/Dockerfile is missing COPY lines for: "
        f"{sorted(missing)}. Add 'COPY <pkg>/ ./<pkg>/' for each so the HuggingFace "
        "dashboard Space build includes them (otherwise the app crashes at startup "
        "with ModuleNotFoundError), then re-upload the Dockerfile to the Space. "
        "Pending Studio copies are listed in "
        ".claude/specs/mcp-skills-textbook/spec.md (Studio change request): "
        f"{sorted(STUDIO_PENDING_COPY)}."
    )


def test_feature_selection_catalogue_is_shipped_to_the_space():
    """The flat /app image cannot see the repo's docs/ tree unless we copy it."""
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "docs/reviews/feature-selection-catalogue.md" in dockerfile
    deploy = (REPO_ROOT / "react-dashboard" / "deploy" / "deploy_to_hf.py").read_text(
        encoding="utf-8"
    )
    assert "docs/reviews/feature-selection-catalogue.md" in deploy
    catalogue = REPO_ROOT / "docs" / "reviews" / "feature-selection-catalogue.md"
    assert catalogue.is_file()


def test_deploy_dockerfile_fail_closes_public_bind():
    """C1: Space image must advertise the public bind so auth fail-closes."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "ENV API_HOST=0.0.0.0" in text


def test_no_stale_copy_entries_for_removed_packages():
    """A COPY line for a package that no longer exists is dead weight / a rename smell."""
    repo_pkgs = _repo_py_packages()
    copied = _dockerfile_copied_packages()
    stale = copied - repo_pkgs
    assert not stale, (
        "react-dashboard/deploy/Dockerfile copies packages that no longer exist in the "
        f"repo: {sorted(stale)}. Remove the stale COPY lines (and update the Space)."
    )


# Heavy extras that stay off the Space. #217 registered adam_reg and bumped
# the image to python:3.11-slim so ``smooth`` is installed there on purpose;
# neural_forecast_reg / survival_reg still are not (torch ~1.4–6 GB; lifelines
# is a (time, event) raw-path model the dashboard contract does not host).
_SPACE_FORBIDDEN_PIP = (
    "neuralforecast",
    "torch",
    "pytorch-lightning",
    "lifelines",
)


def test_deploy_dockerfile_does_not_pip_install_library_only_extras():
    """neural_forecast_reg / survival_reg extras stay off the Space."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    leaked = [pkg for pkg in _SPACE_FORBIDDEN_PIP if pkg in text]
    assert leaked == [], (
        "react-dashboard/deploy/Dockerfile references library-only extras "
        f"{leaked}; installing them OOMs the HuggingFace cpu-basic Space."
    )


def test_core_numpy_allows_1x_and_2x():
    """Python >=3.10. One numpy pin accepts 1.26.4 and 2.4.6; 3.9 is gone."""
    from packaging.requirements import Requirement

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["requires-python"] == ">=3.10"
    classifiers = data["project"]["classifiers"]
    assert "Programming Language :: Python :: 3.9" not in classifiers
    assert "Programming Language :: Python :: 3.10" in classifiers
    numpy_reqs = [
        Requirement(req)
        for req in data["project"]["dependencies"]
        if req.strip().startswith("numpy")
    ]
    assert len(numpy_reqs) == 1
    numpy_req = numpy_reqs[0]
    assert numpy_req.marker is None
    assert "1.26.4" in numpy_req.specifier
    assert "2.0.2" in numpy_req.specifier
    assert "2.4.6" in numpy_req.specifier


def test_report_extra_requires_weasyprint_67():
    """WeasyPrint 67+ needs Python >=3.10, which is now the package floor."""
    report = _optional_dependencies()["report"]
    assert any(req.replace(" ", "").startswith("weasyprint>=67") for req in report)
    assert all("<67" not in req for req in report)


def test_pyproject_adam_extra_pins_nlopt_off_numpy2():
    """smooth leaves nlopt unpinned; nlopt>=2.8 pulls numpy>=2 and would drop NumPy 1.x."""
    adam = _optional_dependencies()["adam"]
    assert any(req.startswith("smooth") for req in adam)
    assert any(req.replace(" ", "").startswith("nlopt<2.8") for req in adam)


def test_pyproject_neural_and_survival_extras_exist():
    extras = _optional_dependencies()
    assert any("neuralforecast" in req for req in extras["neural"])
    assert any("lifelines" in req for req in extras["survival"])
