"""Chapter prose is free of the three writing tells the house voice rules forbid.

The rules are in ``.claude/skills/run-voice-dna/voice-dna.md``: no sentence that
ends by negating an alternative ("X, not Y."), no announcement of what the
chapter is about to cover, and no em dashes. Code, program output, inline code
and quoted text are left alone.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"

FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
HTML_BLOCK_RE = re.compile(r"<(div|pre|code|kbd|samp|script|style)\b[^>]*>.*?</\1>", re.S | re.I)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
URL_RE = re.compile(r"https?://\S+")
QUOTE_RE = re.compile(r"“[^”]{0,400}”|\"[^\"\n]{0,400}\"|‘[^’]{0,200}’")
TAG_RE = re.compile(r"<[^>]+>")

REFRAME_RE = re.compile(
    r"[a-z0-9)\]]\s*,\s+not\s+"
    r"(?!only\b|just\b|least\b|necessarily\b|always\b|yet\b|all\b|even\b|to\s+mention\b)"
    r"[^,.;:!?]{1,50}[.;:!?](?=\s|$)"
)
META_RE = re.compile(r"\b(?:This|The)\s+chapter\s+(?:covers|will\s+cover|explores)\b")


def _blank(match):
    return re.sub(r"[^\n]", " ", match.group(0))


def _prose_lines(path):
    """Yield (line number, text) for authored prose, one table cell at a time."""
    text = HTML_BLOCK_RE.sub(_blank, path.read_text(encoding="utf-8"))
    fence = None
    for number, raw in enumerate(text.split("\n"), start=1):
        opened = FENCE_RE.match(raw.strip())
        if opened:
            if fence is None:
                fence = opened.group(1)
            elif raw.strip().startswith(fence):
                fence = None
            continue
        if fence is not None:
            continue
        line = INLINE_CODE_RE.sub(_blank, raw)
        line = URL_RE.sub(_blank, line)
        line = QUOTE_RE.sub(_blank, line)
        line = TAG_RE.sub(_blank, line)
        cells = line.split("|") if line.lstrip().startswith("|") else [line]
        for cell in cells:
            cell = " ".join(cell.split())
            if cell:
                yield number, cell


def _hits(pattern):
    found = []
    for path in sorted(CHAPTERS.glob("*.md"), key=lambda p: int(p.name.split("-")[0])):
        for number, cell in _prose_lines(path):
            for match in pattern.finditer(cell):
                found.append(f"{path.name}:{number}: {match.group(0)[:70]!r}")
    return found


def test_no_sentence_ends_by_negating_an_alternative():
    hits = _hits(REFRAME_RE)
    assert not hits, f"{len(hits)} 'X, not Y.' sentences:\n" + "\n".join(hits)


def test_no_chapter_announces_what_it_covers():
    hits = _hits(META_RE)
    assert not hits, f"{len(hits)} meta openers:\n" + "\n".join(hits)


def test_no_em_dash_in_chapter_prose():
    hits = _hits(re.compile(r"[^\s|]*\s?—\s?[^\s|]*"))
    assert not hits, f"{len(hits)} em dashes:\n" + "\n".join(hits)
