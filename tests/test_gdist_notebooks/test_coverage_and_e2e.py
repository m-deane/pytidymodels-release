"""Coverage matrix, the synthetic fit-forecast notebook, and the Trelliscope guard."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GDIST = REPO / "notebooks" / "gdist"
E2E = GDIST / "e2e" / "e2e-07-fit-forecast-evaluate-postprocess.ipynb"
GALLERY = REPO / "_md" / "07-trelliscope_visualization_gallery.ipynb"
DOC = REPO / "docs" / "notebooks-coverage.md"


def _matrix():
    path = GDIST / "coverage_matrix.py"
    spec = importlib.util.spec_from_file_location("gdist_coverage_matrix", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _notebook_text(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in notebook["cells"]:
        source = cell.get("source", "")
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def _code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        cells.append("".join(source) if isinstance(source, list) else source)
    return cells


def test_coverage_doc_matches_scanner():
    module = _matrix()
    assert DOC.read_text(encoding="utf-8") == module.render()


def test_py_skills_ai_is_the_only_unreferenced_package():
    assert _matrix().unreferenced_packages() == ["py_skills_ai"]


def test_e2e07_is_classified_on_the_daily_panel():
    scanned = _matrix().scan()
    row = next(
        item
        for item in scanned["rows"]
        if item["notebook"].endswith("e2e-07-fit-forecast-evaluate-postprocess.ipynb")
    )
    assert row["datasets"] == ["daily_panel"]
    for name in ("py_parsnip", "py_recipes", "py_workflows", "py_yardstick"):
        assert name in row["modules"]
    unread = scanned["unread_gdist_notebooks"]
    assert [Path(name).name for name in unread] == [
        "14-iterative-search.ipynb",
        "42-approve-gated-operator-sessions.ipynb",
        "44-mcp-for-modelers.ipynb",
        "48-agentic-workflows.ipynb",
    ]


def test_e2e07_notebook_runs_on_the_synthetic_panel(monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.delenv("GDIST_E2E_RECORD", raising=False)
    namespace: dict = {"__name__": "__main__"}
    for cell in _code_cells(E2E):
        exec(compile(cell, str(E2E), "exec"), namespace)
    summary = namespace["summary"]
    assert summary["dataset"] == "gdist_fvm_synthetic"
    assert summary["group"] == "GOE_NW"
    assert summary["n_train"] == 220
    assert summary["n_holdout"] == 20
    assert summary["postprocessor"]["round"] == 2
    assert summary["forecast_rows"] == 20
    assert summary["sqlite_matches_rounded_predict"] is True
    metrics = {row["metric"]: row["value"] for row in summary["metrics"]}
    assert set(metrics) == {"rmse", "mae", "r_squared"}
    for value in metrics.values():
        assert math.isfinite(value)
    shard = (
        GDIST / "_state" / "shards" / "e2e" / "e2e-07-fit-forecast-evaluate-postprocess.ipynb.json"
    )
    assert not shard.exists()


def test_trelliscope_import_and_server_are_guarded():
    text = _notebook_text(GALLERY)
    assert "py-trelliscope2 is optional and is not a py-tidymodels extra" in text
    assert "tests/test_notebooks/test_smoke_execute.py" in text
    assert text.count('os.environ.get("TRELLISCOPE_SERVE") == "1"') == 2
    smoke = (REPO / "tests" / "test_notebooks" / "test_smoke_execute.py").read_text(
        encoding="utf-8"
    )
    assert "07-trelliscope" not in smoke
    readme = (REPO / "_md" / "README.md").read_text(encoding="utf-8")
    assert "TRELLISCOPE_SERVE" in readme
    assert ".github/workflows/notebooks.yml" in readme
    project = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "py-trelliscope2>=" not in project
    assert "trelliscope>=" not in project
