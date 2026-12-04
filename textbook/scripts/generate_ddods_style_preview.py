# Recovered 2026-12-03 from git history (10065ec0); renders the ayu dark preview.
"""Regenerate DDODS style-preview figures through the native figure API.

Thin consumer — all drawing lives in
``textbook.ddods_styling_guide.graphics.ddods_figures``. Original
py-tidymodels teaching graphics only. Inspired by the public Daily Dose of
Data Science visual language; no third-party artwork is copied or scraped.

Writes PNG + SVG twins under
``textbook/textbook/assets/images/ddods-style-preview/``.
Content width is capped at 800px (8.0 in at 100 dpi).
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textbook.ddods_styling_guide import PREVIEW_STEMS, build_preview_figure, save  # noqa: E402
from textbook.ddods_styling_guide.graphics.ddods_figures import (  # noqa: E402
    write_annotated_code_svg,
)

OUT_DIR = REPO_ROOT / "textbook" / "textbook" / "assets" / "images" / "ddods-style-preview"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem in PREVIEW_STEMS:
        for path in save(build_preview_figure(stem), stem, OUT_DIR):
            print("wrote", path)
    extra = write_annotated_code_svg(OUT_DIR)
    if extra:
        print("wrote", extra)


if __name__ == "__main__":
    main()
