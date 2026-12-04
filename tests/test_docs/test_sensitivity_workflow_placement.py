"""The quickstart states where sensitivity sits, and its example runs."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICKSTART = REPO_ROOT / "textbook" / "textbook" / "quickstart" / "COMPLETE_WORKFLOW_REFERENCE.md"
CHAPTER = REPO_ROOT / "textbook" / "textbook" / "chapters" / "07-a-model-workflow.md"
WORKFLOWS_RST = REPO_ROOT / "docs" / "user_guide" / "workflows.rst"
SENSITIVITY_RST = REPO_ROOT / "docs" / "user_guide" / "sensitivity.rst"
EXAMPLE_MARK = "# doc-example: sensitivity-workflow"
HEADING = "Where sensitivity fits in the workflow"


def _section(text, heading):
    marker = "## " + heading
    start = text.find(marker)
    assert start != -1, "missing heading: " + heading
    rest = text[start + len(marker) :]
    nxt = rest.find("\n## ")
    return rest if nxt == -1 else rest[:nxt]


def _example_source(section):
    fence = "```python\n"
    start = section.find(fence)
    assert start != -1, "section has no python fence"
    body = section[start + len(fence) :]
    end = body.find("\n```")
    assert end != -1, "python fence is not closed"
    source = body[:end]
    assert EXAMPLE_MARK in source
    return source


def test_quickstart_section_and_links_exist():
    quickstart = QUICKSTART.read_text(encoding="utf-8")
    assert HEADING in quickstart
    section = _section(quickstart, HEADING)
    assert "initial_time_split" in section
    assert 'method="pfi"' in section or "method='pfi'" in section
    assert "NotImplementedError" in section
    assert "morris" in section
    # Sobol is not a registered method. The section must say so.
    assert "Sobol" in section
    source = _example_source(section)
    assert "all_numeric()" not in source

    chapter = CHAPTER.read_text(encoding="utf-8")
    assert HEADING in chapter
    assert "COMPLETE_WORKFLOW_REFERENCE.md" in chapter

    workflows = WORKFLOWS_RST.read_text(encoding="utf-8")
    sensitivity = SENSITIVITY_RST.read_text(encoding="utf-8")
    assert HEADING in workflows
    assert HEADING in sensitivity


def test_quickstart_example_runs():
    section = _section(QUICKSTART.read_text(encoding="utf-8"), HEADING)
    source = _example_source(section)
    namespace = {"__name__": "__not_main__"}
    exec(compile(source, str(QUICKSTART), "exec"), namespace, namespace)
    result = namespace["result"]
    scores = result.scores
    assert list(scores["feature"])
    assert "importance" in scores.columns
    top = scores.sort_values("importance", ascending=False).iloc[0]
    assert top["feature"] == "x1"
    summary = namespace["summary"]
    assert isinstance(summary, str)
    assert summary.strip()
