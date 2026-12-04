"""The 2025-26 gap-review delta cites the upstream pages it claims."""

from pathlib import Path

REVIEW = Path("docs/reviews/models-recipes-gap-review.md")
REQUIRED = [
    "https://workflows.tidymodels.org/news/index.html",
    "https://workflows.tidymodels.org/reference/add_tailor.html",
    "https://tailor.tidymodels.org/",
    "https://filtro.tidymodels.org/",
    "https://important.tidymodels.org/index.html",
    "https://orbital.tidymodels.org/",
    "https://parsnip.tidymodels.org/news/index.html",
    "https://tidyverse.org/blog/2025/04/recipes-1-3-0/",
    "quantile regression",
    "add_postprocessor",
]


def test_delta_section_cites_upstream_pages():
    text = REVIEW.read_text(encoding="utf-8")
    assert "## 2025–26 delta" in text
    for needle in REQUIRED:
        assert needle in text, needle
