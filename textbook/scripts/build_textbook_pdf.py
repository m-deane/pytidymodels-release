#!/usr/bin/env python3
"""Build a single PDF of the py-tidymodels teaching textbook.

Reads ``textbook/mkdocs.yml`` nav (the Streamlit / MkDocs teaching tree),
converts each page to print-ready HTML with rewritten local image paths,
prints via headless Chrome, and merges the parts into one bookmarked PDF.

This does **not** include the Sphinx ``docs/`` mirror under ``sphinx/``
(API Reference, User Guide, Model Reference, Examples, Development).
Those pages are on the Vercel MkDocs site for HF Streamlit parity but
stay out of the teaching PDF. The PDF covers front matter, chapters
1–46, QuickStart guides, and review reports.

Usage (from the repository root):

    python textbook/scripts/build_textbook_pdf.py
    python textbook/scripts/build_textbook_pdf.py --output /tmp/book.pdf

Dependencies (not part of the library extra):

    pip install markdown pymdown-extensions pygments pypdf PyYAML

Chrome / Chromium must be on PATH (``google-chrome``, ``chromium``, or
``chromium-browser``). Mermaid fences are rendered in-page via a local
copy of mermaid.min.js (downloaded on first run).
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import yaml

try:
    import markdown
    from markdown.extensions.toc import slugify as md_slugify
except ImportError:  # optional — smoke tests import helpers without the PDF stack
    markdown = None
    md_slugify = None

try:
    from pypdf import PdfReader, PdfWriter
except ImportError:
    PdfReader = None
    PdfWriter = None

_PDF_STACK = "markdown pymdown-extensions pygments pypdf PyYAML"


def _require_markdown() -> None:
    if markdown is None:
        raise ImportError(
            "The textbook PDF builder needs the markdown stack. "
            f"Install with: pip install {_PDF_STACK}"
        )


def _require_pypdf() -> None:
    if PdfReader is None or PdfWriter is None:
        raise ImportError(
            "The textbook PDF builder needs pypdf. "
            f"Install with: pip install {_PDF_STACK}"
        )


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXTBOOK_DIR = REPO_ROOT / "textbook"
DOCS_DIR = TEXTBOOK_DIR / "textbook"
MKDOCS_YML = TEXTBOOK_DIR / "mkdocs.yml"
DEFAULT_OUTPUT = TEXTBOOK_DIR / "_pdf" / "py-tidymodels-textbook-complete.pdf"
MERMAID_JS_URL = (
    "https://cdn.jsdelivr.net/npm/mermaid@10.9.3/dist/mermaid.min.js"
)

IMAGE_MD_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
HTML_IMG_RE = re.compile(
    r'(<img\b[^>]*?\bsrc=["\'])([^"\']+)(["\'])',
    re.IGNORECASE,
)
MERMAID_FENCE_RE = re.compile(
    r"```mermaid\n(.*?)```",
    re.DOTALL,
)
TITLE_FENCE_RE = re.compile(
    r"```([a-zA-Z0-9_+-]+)[^\n]*\btitle=\"([^\"]+)\"[^\n]*\n",
)

CHROME_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
)


# ---------------------------------------------------------------------------
# Nav + pages
# ---------------------------------------------------------------------------


@dataclass
class NavPage:
    title: str
    rel_path: str
    section: str
    md_path: Path


def _walk_nav(node, section: str = "") -> Iterable[tuple[str, str, str]]:
    """Yield (title, rel_path, section) from a MkDocs nav tree."""
    if isinstance(node, list):
        for item in node:
            yield from _walk_nav(item, section)
        return
    if isinstance(node, str):
        yield (Path(node).stem, node, section)
        return
    if not isinstance(node, dict):
        return
    for title, value in node.items():
        if isinstance(value, str):
            yield (title, value, section)
        else:
            yield from _walk_nav(value, section=title)


def load_nav_pages(mkdocs_yml: Path, docs_dir: Path) -> list[NavPage]:
    text = mkdocs_yml.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    docs_rel = Path(cfg.get("docs_dir", "textbook"))
    if not docs_dir:
        docs_dir = mkdocs_yml.parent / docs_rel
    pages: list[NavPage] = []
    seen: set[str] = set()
    for title, rel, section in _walk_nav(cfg.get("nav") or []):
        key = rel.replace("\\", "/")
        if key.startswith("sphinx/"):
            continue
        if key in seen:
            continue
        seen.add(key)
        pages.append(
            NavPage(
                title=title,
                rel_path=key,
                section=section,
                md_path=docs_dir / key,
            )
        )
    return pages


# ---------------------------------------------------------------------------
# Markdown → HTML
# ---------------------------------------------------------------------------


def _file_uri(path: Path) -> str:
    resolved = path.resolve()
    return "file://" + quote(resolved.as_posix(), safe="/:")


def _existing_image(path: Path) -> Path | None:
    if path.is_file():
        return path
    for ext in (".png", ".svg", ".jpg", ".jpeg", ".webp", ".gif"):
        alt = path.with_suffix(ext)
        if alt.is_file():
            return alt
    return None


def rewrite_media_urls(text: str, md_path: Path, missing: list[str]) -> str:
    """Rewrite local image targets to absolute file:// URIs."""

    def resolve(raw: str) -> str:
        target = raw.strip()
        if target.startswith(("http://", "https://", "data:", "file://", "#")):
            return raw
        # strip optional title: path "title"
        path_part = target.split()[0].strip("<>")
        candidate = (md_path.parent / path_part).resolve()
        found = _existing_image(candidate)
        if found is None:
            missing.append(f"{md_path.relative_to(REPO_ROOT)} -> {path_part}")
            return raw
        return _file_uri(found)

    def md_sub(match: re.Match[str]) -> str:
        alt, dest = match.group(1), match.group(2)
        return f"![{alt}]({resolve(dest)})"

    def html_sub(match: re.Match[str]) -> str:
        return f"{match.group(1)}{resolve(match.group(2))}{match.group(3)}"

    text = IMAGE_MD_RE.sub(md_sub, text)
    text = HTML_IMG_RE.sub(html_sub, text)
    return text


def extract_mermaid(text: str) -> tuple[str, int]:
    """Turn mermaid fences into ``pre.mermaid`` blocks (source is the fallback)."""
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        src = html.escape(match.group(1).strip())
        return (
            "\n\n<div class=\"diagram-block\">\n"
            f'<pre class="mermaid">{src}</pre>\n'
            "</div>\n\n"
        )

    return MERMAID_FENCE_RE.sub(repl, text), count


def md_to_html(text: str) -> str:
    _require_markdown()
    # Preserve fence titles as a caption paragraph before the block.
    def title_repl(match: re.Match[str]) -> str:
        lang, title = match.group(1), match.group(2)
        return f'<p class="fence-title">{html.escape(title)}</p>\n```{lang}\n'

    text = TITLE_FENCE_RE.sub(title_repl, text)
    return markdown.markdown(
        text,
        extensions=[
            "extra",
            "admonition",
            "footnotes",
            "attr_list",
            "sane_lists",
            "toc",
            "pymdownx.superfences",
            "pymdownx.highlight",
            "pymdownx.inlinehilite",
            "pymdownx.details",
            "pymdownx.tasklist",
            "pymdownx.tabbed",
        ],
        extension_configs={
            "pymdownx.highlight": {
                "anchor_linenums": False,
                "linenums": False,
                "use_pygments": True,
                "noclasses": True,
            },
            "pymdownx.tasklist": {"custom_checkbox": True},
            "toc": {"permalink": False, "slugify": md_slugify},
        },
        output_format="html",
    )


PRINT_CSS = """
:root {
  --ink: #1a2332;
  --muted: #4a5568;
  --rule: #d0d7de;
  --teal: #0f766e;
  --code-bg: #f6f8fa;
  --admon-bg: #f0fdfa;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  color: var(--ink);
  font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.45;
}
@page {
  size: letter;
  margin: 0.65in 0.6in 0.75in 0.6in;
}
h1, h2, h3, h4, h5 {
  color: #0f172a;
  page-break-after: avoid;
  line-height: 1.25;
}
h1 {
  font-size: 22pt;
  border-bottom: 2px solid var(--teal);
  padding-bottom: 0.2em;
  margin-top: 0;
}
h2 {
  font-size: 15pt;
  margin-top: 1.4em;
  border-bottom: 1px solid var(--rule);
  padding-bottom: 0.15em;
}
h3 { font-size: 12.5pt; margin-top: 1.15em; }
h4 { font-size: 11pt; }
p { orphans: 3; widows: 3; }
a { color: var(--teal); text-decoration: none; }
code, pre, kbd {
  font-family: "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
}
code {
  font-size: 0.86em;
  background: var(--code-bg);
  padding: 0.08em 0.28em;
  border-radius: 3px;
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 0.7em 0.85em;
  font-size: 8pt;
  line-height: 1.35;
  white-space: pre-wrap;
  word-break: break-word;
  page-break-inside: auto;
}
pre code { background: transparent; padding: 0; font-size: inherit; }
.fence-title {
  font-size: 8.5pt;
  font-weight: 600;
  color: var(--teal);
  margin: 1em 0 -0.55em;
}
img, svg {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0.6em auto;
  page-break-inside: avoid;
}
figure { page-break-inside: avoid; margin: 1em 0; }
figcaption, .figure-caption {
  font-size: 8.5pt;
  color: var(--muted);
  text-align: center;
  margin-top: 0.25em;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 8.5pt;
  margin: 0.8em 0;
  page-break-inside: auto;
}
th, td {
  border: 1px solid var(--rule);
  padding: 0.28em 0.45em;
  vertical-align: top;
}
th { background: #f0fdfa; color: #134e4a; }
blockquote {
  border-left: 4px solid var(--teal);
  margin: 1em 0;
  padding: 0.4em 0.9em;
  background: var(--admon-bg);
  color: #1e293b;
}
.admonition {
  border-left: 4px solid var(--teal);
  background: var(--admon-bg);
  padding: 0.6em 0.9em;
  margin: 1em 0;
  page-break-inside: avoid;
}
.admonition-title { font-weight: 700; color: var(--teal); }
.page-break { page-break-before: always; }
.cover {
  min-height: 9.2in;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 0.4in 0.2in;
}
.cover h1 {
  font-size: 34pt;
  border: 0;
  color: var(--teal);
}
.cover .subtitle { font-size: 14pt; color: var(--muted); margin-top: 0.4em; }
.cover .meta { margin-top: 2.2em; font-size: 11pt; color: var(--muted); }
.toc a { color: var(--ink); }
.toc li { margin: 0.18em 0; }
.toc .sec { font-weight: 700; color: var(--teal); margin-top: 0.7em; list-style: none; }
.section-label {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 8.5pt;
  color: var(--teal);
  margin-bottom: 0.2em;
}
.article { page-break-before: always; }
.article.first { page-break-before: auto; }
.mermaid {
  background: #fff;
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 0.6em;
  page-break-inside: avoid;
}
.mermaid svg { max-width: 100%; height: auto; }
.diagram-block { page-break-inside: avoid; margin: 1em 0; }
"""


def wrap_html(
    body: str,
    title: str,
    *,
    mermaid_js: Path | None,
    extra_head: str = "",
) -> str:
    mermaid_block = ""
    if mermaid_js and mermaid_js.is_file() and "class=\"mermaid\"" in body:
        mermaid_block = f"""
<script src="{_file_uri(mermaid_js)}"></script>
<script>
  mermaid.initialize({{ startOnLoad: true, theme: "neutral", securityLevel: "loose" }});
</script>
"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>{PRINT_CSS}</style>
{extra_head}
</head>
<body>
{body}
{mermaid_block}
</body>
</html>
"""


def render_page_html(page: NavPage, missing: list[str]) -> tuple[str, bool]:
    raw = page.md_path.read_text(encoding="utf-8")
    raw = rewrite_media_urls(raw, page.md_path, missing)
    raw, n_mermaid = extract_mermaid(raw)
    body = md_to_html(raw)
    section = (
        f'<div class="section-label">{html.escape(page.section)}</div>'
        if page.section
        else ""
    )
    html_body = (
        f'<article class="article">\n{section}'
        f"<h1>{html.escape(page.title)}</h1>\n{body}\n</article>"
    )
    return html_body, n_mermaid > 0


def cover_and_toc_html(pages: list[NavPage], built: str) -> str:
    today = dt.date.today().isoformat()
    items: list[str] = []
    last_sec = object()
    for page in pages:
        if page.section != last_sec and page.section:
            items.append(f'<li class="sec">{html.escape(page.section)}</li>')
            last_sec = page.section
        items.append(f"<li>{html.escape(page.title)}</li>")
    toc = "\n".join(items)
    return f"""
<section class="cover">
  <p class="section-label">py-tidymodels textbook</p>
  <h1>Tidy Modeling with Python</h1>
  <p class="subtitle">A practical guide to machine learning and forecasting
  with the py-tidymodels ecosystem.</p>
  <p class="meta">
    Complete teaching PDF — chapters, Visual Atlas, QuickStart guides,
    and review reports from <code>textbook/textbook/</code>
    (MkDocs nav in <code>textbook/mkdocs.yml</code>).<br/>
    Built {html.escape(today)} from {html.escape(built)}.<br/>
    Sphinx API reference is not included.
  </p>
</section>
<section class="page-break">
  <h1>Contents</h1>
  <ol class="toc">
    {toc}
  </ol>
</section>
"""


# ---------------------------------------------------------------------------
# Chrome
# ---------------------------------------------------------------------------


def find_chrome() -> str:
    env = os.environ.get("CHROME_BIN") or os.environ.get("CHROMIUM_BIN")
    if env and shutil.which(env):
        return env
    for name in CHROME_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit(
        "Chrome/Chromium not found. Install Google Chrome or set CHROME_BIN."
    )


def ensure_mermaid_js(cache_dir: Path) -> Path:
    dest = cache_dir / "mermaid.min.js"
    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading mermaid.js → {dest}", flush=True)
    urllib.request.urlretrieve(MERMAID_JS_URL, dest)
    return dest


def chrome_print(chrome: str, html_path: Path, pdf_path: Path, budget_ms: int) -> None:
    """Print one HTML file to PDF.

    Uses a throwaway ``--user-data-dir`` so this job never attaches to an
    already-running desktop Chrome (which hangs ``--print-to-pdf``). Old
    headless exits after writing the PDF; new headless is accepted if the
    file landed even when the process is killed by timeout.
    """
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if pdf_path.exists():
        pdf_path.unlink()
    uri = _file_uri(html_path)
    profile = Path(tempfile.mkdtemp(prefix="chrome-pdf-profile-"))
    timeout_s = max(180, int(budget_ms / 1000) + 90)
    cmd = [
        chrome,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-translate",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-pdf-header-footer",
        f"--user-data-dir={profile}",
        f"--virtual-time-budget={budget_ms}",
        f"--print-to-pdf={pdf_path}",
        uri,
    ]
    env = os.environ.copy()
    env.setdefault("CHROME_HEADLESS", "1")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
    )
    deadline = time.time() + timeout_s
    last_size = -1
    stable_hits = 0
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            if pdf_path.is_file():
                size = pdf_path.stat().st_size
                if size >= 1000 and size == last_size:
                    stable_hits += 1
                    if stable_hits >= 4:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                else:
                    stable_hits = 0
                    last_size = size
            time.sleep(0.25)
        else:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)

    ok = pdf_path.is_file() and pdf_path.stat().st_size >= 1000
    if not ok:
        err = b""
        if proc.stderr is not None:
            err = proc.stderr.read()[-2000:]
        raise RuntimeError(
            f"Chrome PDF print failed for {html_path.name}:\n"
            f"{err.decode('utf-8', 'replace')}"
        )


# ---------------------------------------------------------------------------
# Merge + page numbers
# ---------------------------------------------------------------------------


def merge_pdfs(
    parts: list[tuple[str, Path]],
    output: Path,
    *,
    title: str,
) -> int:
    _require_pypdf()
    writer = PdfWriter()
    for label, path in parts:
        start = len(writer.pages)
        writer.append(str(path))
        writer.add_outline_item(label, page_number=start)

    writer.add_metadata(
        {
            "/Title": title,
            "/Author": "py-tidymodels textbook",
            "/Creator": "textbook/scripts/build_textbook_pdf.py",
            "/Producer": "headless Chrome + pypdf",
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as fh:
        writer.write(fh)
    return len(writer.pages)


def stamp_page_numbers_simple(output: Path) -> int:
    """Fallback: skip annotations; just report page count."""
    _require_pypdf()
    reader = PdfReader(str(output))
    return len(reader.pages)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


@dataclass
class BuildResult:
    output: Path
    pages: int
    bytes: int
    nav_count: int
    missing_images: list[str] = field(default_factory=list)


def group_pages(pages: list[NavPage]) -> list[tuple[str, list[NavPage]]]:
    """Group nav pages so Chrome prints reasonable-sized HTML files.

    Front matter and review reports are batched. Each Part and each
    QuickStart guide is its own print job so a 11k-line catalog chapter
    cannot take down the whole book.
    """
    groups: list[tuple[str, list[NavPage]]] = []
    current_key: str | None = None
    current: list[NavPage] = []

    def flush() -> None:
        nonlocal current, current_key
        if current and current_key is not None:
            groups.append((current_key, current))
        current = []
        current_key = None

    for page in pages:
        sec = page.section or "Front matter"
        # QuickStart guides are individually large — print one file each.
        if sec == "Quickstart Guides":
            flush()
            groups.append((f"Quickstart — {page.title}", [page]))
            continue
        # Deep-dive extras chapters (35–37 especially) are huge.
        if sec.startswith("Part VI") or page.rel_path.startswith("chapters/"):
            # Keep Part I–V as one job each; Part VI per chapter.
            if sec.startswith("Part VI"):
                flush()
                groups.append((f"{sec} — {page.title}", [page]))
                continue
            key = sec
        else:
            key = sec or "Front matter"
        if current_key != key:
            flush()
            current_key = key
        current.append(page)
    flush()
    return groups


def budget_for(pages: list[NavPage]) -> int:
    lines = 0
    for p in pages:
        try:
            lines += p.md_path.read_text(encoding="utf-8").count("\n")
        except OSError:
            pass
    # ~3ms per line plus a floor for mermaid + images
    return max(20_000, min(180_000, 8_000 + lines * 4))


def build(output: Path, keep_work: bool = False) -> BuildResult:
    if not MKDOCS_YML.is_file():
        raise SystemExit(f"mkdocs.yml not found: {MKDOCS_YML}")
    pages = load_nav_pages(MKDOCS_YML, DOCS_DIR)
    missing_files = [p for p in pages if not p.md_path.is_file()]
    if missing_files:
        names = ", ".join(p.rel_path for p in missing_files)
        raise SystemExit(f"Nav points at missing markdown: {names}")

    chrome = find_chrome()
    work = Path(tempfile.mkdtemp(prefix="textbook-pdf-"))
    try:
        mermaid_js = ensure_mermaid_js(work)
        missing_images: list[str] = []
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        try:
            branch = subprocess.check_output(
                ["git", "branch", "--show-current"],
                cwd=REPO_ROOT,
                text=True,
            ).strip()
        except subprocess.CalledProcessError:
            branch = ""
        built = f"{branch}@{sha}" if branch else sha

        groups = group_pages(pages)
        parts: list[tuple[str, Path]] = []

        # Cover + TOC
        cover_html = wrap_html(
            cover_and_toc_html(pages, built),
            "Tidy Modeling with Python",
            mermaid_js=None,
        )
        cover_path = work / "00-cover.html"
        cover_path.write_text(cover_html, encoding="utf-8")
        cover_pdf = work / "00-cover.pdf"
        print("Printing cover + contents…", flush=True)
        chrome_print(chrome, cover_path, cover_pdf, budget_ms=15_000)
        parts.append(("Cover and contents", cover_pdf))

        for i, (label, group) in enumerate(groups, start=1):
            bodies: list[str] = []
            needs_mermaid = False
            for j, page in enumerate(group):
                body, has_mmd = render_page_html(page, missing_images)
                if j == 0:
                    body = body.replace(
                        'class="article"', 'class="article first"', 1
                    )
                bodies.append(body)
                needs_mermaid = needs_mermaid or has_mmd
            html_doc = wrap_html(
                "\n".join(bodies),
                label,
                mermaid_js=mermaid_js if needs_mermaid else None,
            )
            slug = re.sub(r"[^a-zA-Z0-9]+", "-", label).strip("-")[:80]
            html_path = work / f"{i:02d}-{slug}.html"
            pdf_path = work / f"{i:02d}-{slug}.pdf"
            html_path.write_text(html_doc, encoding="utf-8")
            budget = budget_for(group)
            print(
                f"[{i}/{len(groups)}] {label} "
                f"({len(group)} page(s), budget={budget}ms)",
                flush=True,
            )
            chrome_print(chrome, html_path, pdf_path, budget_ms=budget)
            parts.append((label, pdf_path))

        print(f"Merging {len(parts)} parts → {output}", flush=True)
        try:
            page_count = merge_pdfs(
                parts,
                output,
                title="Tidy Modeling with Python — complete textbook",
            )
        except ImportError:
            raise
        except Exception as exc:  # pragma: no cover - annotation fallback
            print(f"Page-number annotations failed ({exc}); merging plain.", flush=True)
            writer = PdfWriter()
            for label, path in parts:
                start = len(writer.pages)
                writer.append(str(path))
                writer.add_outline_item(label, page_number=start)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("wb") as fh:
                writer.write(fh)
            page_count = stamp_page_numbers_simple(output)

        if missing_images:
            print("\nMissing images (left as original paths):", flush=True)
            for item in missing_images:
                print(f"  - {item}", flush=True)

        return BuildResult(
            output=output,
            pages=page_count,
            bytes=output.stat().st_size,
            nav_count=len(pages),
            missing_images=missing_images,
        )
    finally:
        if keep_work:
            print(f"Work dir kept: {work}", flush=True)
        else:
            shutil.rmtree(work, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination PDF (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep intermediate HTML/PDF parts for debugging",
    )
    args = parser.parse_args(argv)
    result = build(args.output.resolve(), keep_work=args.keep_work)
    mb = result.bytes / (1024 * 1024)
    print(
        f"\nWrote {result.output}\n"
        f"  nav entries : {result.nav_count}\n"
        f"  PDF pages   : {result.pages}\n"
        f"  file size   : {mb:.1f} MiB ({result.bytes} bytes)\n"
        f"  missing img : {len(result.missing_images)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
