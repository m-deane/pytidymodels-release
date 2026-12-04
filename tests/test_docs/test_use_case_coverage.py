"""The use-case matrix has a cited path or an explicit gap on every row."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX = REPO_ROOT / "docs" / "reviews" / "use-case-coverage.md"
HEADER = "| Use case |"


def _data_rows(text):
    rows = []
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        if line.startswith(HEADER) or line.startswith("| ---"):
            continue
        rows.append(line)
    return rows


def _cells(line):
    parts = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return parts


def test_matrix_has_at_least_15_cited_rows():
    text = MATRIX.read_text(encoding="utf-8")
    rows = _data_rows(text)
    assert len(rows) >= 15
    for line in rows:
        cells = _cells(line)
        assert len(cells) == 5, line
        use_case, library_path, gap, roadmap_id, evidence = cells
        assert use_case
        assert library_path
        assert gap
        assert roadmap_id
        assert evidence.startswith("http") or evidence.startswith("`") or "/" in evidence
        lowered = library_path.lower()
        assert ("`" in library_path) or ("missing" in lowered)


def test_cited_repo_paths_exist():
    text = MATRIX.read_text(encoding="utf-8")
    missing = []
    for token in text.split("`"):
        if not token.startswith(("py_", "docs/", "react-dashboard/", "textbook/")):
            continue
        # Keep the path and drop a trailing symbol citation such as `:1738`.
        path = token.split()[0].rstrip(".,);:")
        if ":" in path:
            path = path.split(":", 1)[0]
        if not path or path.endswith("/"):
            continue
        if not (REPO_ROOT / path).exists():
            missing.append(path)
    assert missing == []
