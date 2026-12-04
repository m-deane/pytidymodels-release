"""Guard: hand-kept package lists must name every top-level py_* package.

py_optimize was missing from three of these lists until 2026-10-25, so a new
package could ship without being smoke-imported, measured or layer-checked.
"""

import re

# tomllib is stdlib on 3.11+; tomli is the same parser for 3.10.
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {p.name for p in ROOT.glob("py_*") if (p / "__init__.py").is_file()}


def test_coverage_sources_cover_every_package():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert PACKAGES <= set(cfg["tool"]["coverage"]["run"]["source"])


def test_wheel_smoke_imports_every_package():
    text = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    listed = set(re.findall(r'"(py_[a-z_]+)"', text))
    assert PACKAGES <= listed, sorted(PACKAGES - listed)


def test_layer_test_lists_every_package():
    text = (ROOT / "tests" / "test_architecture" / "test_dependencies.py").read_text(
        encoding="utf-8"
    )
    block = text.split("ALL_PY_PACKAGES = {", 1)[1].split("}", 1)[0]
    ALL_PY_PACKAGES = set(re.findall(r'"(py_[a-z_]+)"', block))
    assert PACKAGES <= ALL_PY_PACKAGES, sorted(PACKAGES - ALL_PY_PACKAGES)


def test_root_dashboard_dockerfile_copies_every_package():
    text = (ROOT / "react-dashboard" / "Dockerfile").read_text(encoding="utf-8")
    copied = set(re.findall(r"^COPY (py_[a-z_]+) ", text, re.M))
    # Studio owns react-dashboard/. See the Studio change request in
    # .claude/specs/mcp-skills-textbook/spec.md. Remove this set after both COPY lines land.
    STUDIO_PENDING_COPY = frozenset({"py_skills_ai"})
    missing = (PACKAGES - STUDIO_PENDING_COPY) - copied
    assert not missing, (
        f"{sorted(missing)}. Pending Studio copies are listed in "
        ".claude/specs/mcp-skills-textbook/spec.md (Studio change request): "
        f"{sorted(STUDIO_PENDING_COPY)}."
    )


def test_claude_md_package_count_matches_tree():
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    match = re.search(r"across (\d+) packages", text)
    assert match, "CLAUDE.md no longer states 'across N packages'"
    assert int(match.group(1)) == len(PACKAGES), (match.group(1), len(PACKAGES))


def test_all_extra_includes_signals_extra():
    """`pip install .[all]` must give DivergencePanel.to_xarray() its xarray."""
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]

    def names(reqs):
        return {re.split(r"[<>=!~;\[ ]", r, maxsplit=1)[0].lower() for r in reqs}

    assert names(extras["signals"]) <= names(extras["all"]), sorted(
        names(extras["signals"]) - names(extras["all"])
    )


def test_codegen_workflow_triggers_on_signals_sources():
    """The signals round-trip test compares generated code against py_signals and the backend service."""
    text = (ROOT / ".github" / "workflows" / "dashboard-codegen.yml").read_text(encoding="utf-8")
    for path in (
        "py_signals/**",
        "react-dashboard/backend/services/signals_*.py",
        "react-dashboard/backend/api/routes/signals.py",
        "react-dashboard/tests/signals_fixture.py",
    ):
        assert text.count(f"'{path}'") == 2, f"{path} must trigger both push and pull_request"


def _black_step_targets(workflow_text):
    """Return the paths passed to `black --check` in test.yml's lint job."""
    lines = [ln for ln in workflow_text.splitlines() if "black --check" in ln]
    assert len(lines) == 1, f"expected one `black --check` command, found {len(lines)}"
    tokens = lines[0].split("black --check", 1)[1].split()
    return {t.rstrip("/") for t in tokens if not t.startswith("-")}


def test_black_check_covers_every_package_except_signals():
    """CI's black step must lint every py_* package and tests/, but not py_signals.

    py_signals mirrors the standalone py-tidysignal repo byte for byte, and that
    repo is formatted at line-length 88, so black at 100 would rewrite it.
    """
    text = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    targets = _black_step_targets(text)
    expected = (PACKAGES - {"py_signals"}) | {"tests"}
    assert expected <= targets, sorted(expected - targets)
    assert "py_signals" not in targets
    assert not any("egg-info" in t for t in targets), sorted(targets)


def test_black_is_pinned_in_lint_job():
    """An unpinned black lets a new release fail the check on untouched code."""
    text = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    assert re.search(
        r"pip install [^\n]*[\"']?black==\d+\.\d+\.\d+", text
    ), "the lint job must install an exact black version"


def _ci_black_pin() -> str:
    text = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    m = re.search(r"pip install [^\n]*[\"']?black==(\d+\.\d+\.\d+)", text)
    assert m, "the lint job must install an exact black version"
    return m.group(1)


def test_dev_extra_black_pin_matches_ci():
    """`pip install -e .[dev]` must give the same black CI checks with.

    A looser dev pin (``black>=24``) lets a local black format code that CI's
    pinned black then rejects (or the reverse).
    """
    ci = _ci_black_pin()
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev = cfg["project"]["optional-dependencies"]["dev"]
    black_reqs = [r for r in dev if re.match(r"black\b", r)]
    assert black_reqs == [f"black=={ci}"], black_reqs


def test_requirements_dev_black_pin_matches_ci():
    ci = _ci_black_pin()
    lines = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    black_reqs = [ln.split("#")[0].strip() for ln in lines if re.match(r"\s*black\b", ln)]
    assert black_reqs == [f"black=={ci}"], black_reqs


def test_black_excludes_blob_pinned_fixture():
    """The git-blob-pinned yardstick fixture must never be reformatted."""
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "qs_strategy_lab_metrics_7350089" in cfg["tool"]["black"]["exclude"]
