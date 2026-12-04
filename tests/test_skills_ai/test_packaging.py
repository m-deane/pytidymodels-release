"""py_skills_ai must ship the SKILL.md files that load_skill reads.

Regression: package-data listed only *.json / *.yaml / *.yml, so a wheel or a git install
(`pip install "py-tidymodels @ git+..."`) had no skills/<name>/SKILL.md and
`py_skills_ai.load_skill(...)` raised FileNotFoundError. Only an editable install worked.
"""

import fnmatch
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import py_skills_ai

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "py_skills_ai"


def _package_data_patterns(package: str) -> list:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    data = cfg["tool"]["setuptools"].get("package-data", {})
    return list(data.get("*", [])) + list(data.get(package, []))


def test_every_skill_file_load_skill_reads_is_package_data():
    patterns = _package_data_patterns("py_skills_ai")
    skill_files = sorted(PKG.glob("skills/*/SKILL.md"))
    assert skill_files, "expected seeded skills under py_skills_ai/skills/"
    unshipped = [
        str(f.relative_to(PKG))
        for f in skill_files
        if not any(fnmatch.fnmatch(f.relative_to(PKG).as_posix(), p) for p in patterns)
    ]
    assert not unshipped, f"not in [tool.setuptools.package-data]: {unshipped}"


def test_every_listed_skill_path_exists_and_loads():
    skills = [i for i in py_skills_ai.list_items() if i["kind"] == "skill"]
    assert skills
    for item in skills:
        assert (PKG / item["path"]).is_file(), item["path"]
        assert py_skills_ai.load_skill(item["name"])["body"]
