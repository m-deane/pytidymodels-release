"""Every chapter shows at least one figure from a file that exists, and the
optimisation and sensitivity chapters show at least three."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"

IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
# chapters that teach py_optimize or py_sensitivity
OPTIMIZE_AND_SENSITIVITY = (34, 50, *range(56, 70), 84, 87, 99)
MIN_FOR_OPTIMIZE_AND_SENSITIVITY = 3


def _number(path):
    return int(path.name.split("-")[0])


def _figures(path):
    """Image files a chapter embeds that exist on disk."""
    out = []
    for _alt, target in IMAGE_RE.findall(path.read_text(encoding="utf-8")):
        resolved = (path.parent / target).resolve()
        if not target.startswith(("http://", "https://")) and resolved.is_file():
            out.append(resolved)
    return out


def _chapters():
    return sorted(CHAPTERS.glob("*.md"), key=_number)


def test_every_chapter_embeds_a_figure():
    bare = [p.name for p in _chapters() if not _figures(p)]
    assert not bare, f"{len(bare)} chapters have no figure: {bare}"


def test_optimisation_and_sensitivity_chapters_embed_three_figures():
    by_number = {_number(p): p for p in _chapters()}
    missing = sorted(set(OPTIMIZE_AND_SENSITIVITY) - set(by_number))
    assert not missing, f"chapter numbers not found: {missing}"
    thin = {
        by_number[n].name: len(_figures(by_number[n]))
        for n in OPTIMIZE_AND_SENSITIVITY
        if len(_figures(by_number[n])) < MIN_FOR_OPTIMIZE_AND_SENSITIVITY
    }
    assert not thin, f"fewer than {MIN_FOR_OPTIMIZE_AND_SENSITIVITY} figures: {thin}"
