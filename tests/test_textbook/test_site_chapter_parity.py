"""The textbook-site chapter copies must be byte-identical to the canonical chapters."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CANON = REPO / "textbook" / "textbook" / "chapters"
SITE = REPO / "textbook-site" / "docs" / "chapters"
SITE_ONLY = {"appendix-debugging.md"}


def test_site_has_exactly_canon_chapters_plus_appendix():
    canon = {p.name for p in CANON.glob("*.md")}
    site = {p.name for p in SITE.glob("*.md")}
    assert site == canon | SITE_ONLY, (
        f"missing from site: {sorted(canon - site)}; "
        f"unexpected in site: {sorted(site - canon - SITE_ONLY)}"
    )


def test_site_chapters_match_canon_byte_for_byte():
    differ = [
        p.name
        for p in sorted(CANON.glob("*.md"))
        if not (SITE / p.name).exists() or p.read_bytes() != (SITE / p.name).read_bytes()
    ]
    assert not differ, (
        "textbook-site/docs/chapters differs from textbook/textbook/chapters for: "
        + ", ".join(differ)
        + ". Edit the canonical chapter, then copy it over the site copy."
    )
