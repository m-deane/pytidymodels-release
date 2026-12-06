"""The dashboard Space image installs the [bayes] extra with pyproject's caps.

PyMC models (``linear_reg(engine="pymc")``, ``dynamic_reg``, ``poisson_bayes``,
``logistic_bayes``, ``mars(engine="pymc")``) need pymc, pytensor, arviz and
pymc-bart at runtime. The Space image (``react-dashboard/deploy/Dockerfile``)
installs its packages from an explicit list, not from ``pyproject.toml``, so a
bayes package missing from that list, or pinned differently from the extra,
breaks those models only on the Space. These tests read both files and fail
when they drift apart.

The image carries no C++ compiler, so PyTensor compiles through numba
(``py_bayes.utils.backend``); numba must therefore be installed explicitly
rather than relied on as a transitive dependency of another package.
"""

import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 matrix jobs
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "react-dashboard" / "deploy" / "Dockerfile"


def _bayes_extra() -> list:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return [Requirement(r) for r in data["project"]["optional-dependencies"]["bayes"]]


def _dockerfile_pip_requirements() -> dict:
    """Map canonical package name -> Requirement for every quoted pip argument."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    reqs = {}
    for block in re.findall(r"^RUN pip install(?:[^\n]*\\\n)*[^\n]*", text, flags=re.MULTILINE):
        for quoted in re.findall(r'"([^"]+)"', block):
            req = Requirement(quoted)
            reqs[canonicalize_name(req.name)] = req
    return reqs


def test_dockerfile_installs_every_bayes_package_with_pyproject_caps():
    installed = _dockerfile_pip_requirements()
    extra = _bayes_extra()
    assert extra, "pyproject.toml has an empty [bayes] extra"
    names = {canonicalize_name(r.name) for r in extra}
    assert {"pymc", "pytensor"} <= names
    for req in extra:
        name = canonicalize_name(req.name)
        assert name in installed, (
            f"react-dashboard/deploy/Dockerfile does not install {req.name!r} from the "
            f"[bayes] extra; PyMC models fail on the Space without it."
        )
        assert installed[name].specifier == req.specifier, (
            f"Dockerfile pins {installed[name]} but pyproject's [bayes] extra says {req}; "
            "keep the two caps identical."
        )


def test_dockerfile_installs_numba_for_the_no_compiler_backend():
    installed = _dockerfile_pip_requirements()
    assert "numba" in installed, (
        "The Space image has no C++ compiler, so PyTensor needs numba "
        "(py_bayes.utils.backend falls back to it); install it explicitly."
    )


def test_space_caps_feature_selection_run_time():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(r"^ENV FEATURE_SELECTION_MAX_RUN_SECONDS=3600\s*$", text, flags=re.MULTILINE)
