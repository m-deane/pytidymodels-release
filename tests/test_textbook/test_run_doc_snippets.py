"""The reference-section snippet runner executes changed python fences."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "textbook" / "scripts" / "run_doc_snippets.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_doc_snippets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_fences_keeps_python_only():
    runner = _load()
    text = (
        "```python\nprint(1)\n```\n\n```bash\necho hi\n```\n\n```python\nraise SystemExit(2)\n```\n"
    )
    fences = runner.extract_fences(text)
    assert len(fences) == 2
    assert fences[0][1].strip() == "print(1)"
    assert "SystemExit" in fences[1][1]


def test_run_snippet_reports_the_exit_code():
    runner = _load()
    code, _output = runner.run_snippet("print(1)\n")
    assert code == 0
    code, output = runner.run_snippet("raise SystemExit(3)\n")
    assert code == 3
    assert output == "" or isinstance(output, str)


def test_changed_markdown_on_this_tree_ignores_python(tmp_path):
    runner = _load()
    paths = runner.changed_markdown("origin/main")
    assert all(path.suffix == ".md" for path in paths)


def test_changed_markdown_missing_ref_falls_back_to_head():
    runner = _load()
    paths = runner.changed_markdown("origin/this-ref-does-not-exist-pytidymodels")
    assert all(path.suffix == ".md" for path in paths)
