# DDODS styling guide (restored portable pack)

> **Decision 2026-12-03 (Helwyr55, 14:44 GMT): the whole book is ayu dark.**
> Style A keeps its shapes (rounded wells, hairline strokes, soft arrows, data dots)
> but now renders on the ayu night-owl palette: navy paper `#0F1626`, dark tinted
> wells, light ink `#E6EDF7`, ayu accents (amber `#FFB454`, teal `#5CCFC6`,
> purple `#B58CF0`). This supersedes the 2026-09-17 decision that Style A is a
> light whiteboard. Tokens: `graphics/tokens.py` (the `LIGHT` dict keeps the old
> values); data plots and old light scripts go through `graphics/ayu_dark.py`.
> Where this page still describes light values below, read them as the
> historical light variant.

This directory is the **portable DDODS course styling pack** for the py-tidymodels
textbook. It was recovered from git history at
`7527ec84529c5c0c8185981e494c635c1eeda887` (`ddods_styling_guide/`), after the
pack was removed from `main` on 2026-06-23 into gitignored `_assets/`.

It is **not** a full textbook restyle. The Streamlit textbook injects
`streamlit/custom.css` so chapters *can* use the components. The worked examples
live on the style-preview page:

- Streamlit / MkDocs page: `textbook/textbook/style-preview/ddods-style-examples.md`
- Generated figures: `textbook/textbook/assets/images/ddods-style-preview/`
- Native API: `textbook/ddods_styling_guide/graphics/ddods_figures.py`
- Preview (thin API consumer): `textbook/scripts/generate_ddods_style_preview.py`

## Canonical style: Style A (ayu dark since 2026-12-03)

**Finalized 2026-09-17.** Style A is the textbook default. Author card:
[`STYLE_A_CANON.md`](STYLE_A_CANON.md). Tokens and rules:
[`STYLING_GUIDE.md`](STYLING_GUIDE.md) (section “Canonical style”). Style B
(purple→pink gradient) stays available as an **opt-in** for comparison slides
and code+visual hero panels — not the chapter default.

## Native generation

Chapter authors produce figures from a declarative spec — no matplotlib
primitives. Builders default to `style=Style.A`. Every style-preview stem is
regenerated through this API.

```python
from textbook.ddods_styling_guide import flow_diagram, save

fig = flow_diagram(
    [
        {"label": "Proposal", "sub": "draft", "color": "amber"},
        {"label": "approve()", "sub": "human gate", "color": "lavender"},
        {"label": "execute", "sub": "mark_executed", "color": "mint"},
    ],
    title="Approve before execute",
    reject={"label": "reject()", "sub": "dead end", "color": "rose"},
    # style=Style.A is the default — omit it
)
save(fig, "approve-gate", out_dir="textbook/textbook/assets/images")
```

Opt-in Style B (special-case gradient slide):

```python
from textbook.ddods_styling_guide import Style, width_comparison, save

fig = width_comparison(
    title="Point vs conformal",
    subtitle="One number  ·  or a coverage band",
    style=Style.B,  # opt-in; not the chapter default
    code={"filename": "conformal.py", "lines": ["fit.conformal_predict(data, alpha=0.05)"]},
)
save(fig, "point-vs-conformal", out_dir="assets")
```

Builders: `flow_diagram`, `comparison`, `partition_bars`, `width_comparison`
(alias `interval_vs_point`), `annotated_code_window`, `transformation`. All
default to `Style.A`. Tokens live on `Style` / `Palette`.
`save(..., formats=("png", "svg"), max_width_px=800)` writes PNG+SVG twins.

```bash
# regenerate the 12-stem style-preview gallery
python textbook/scripts/generate_ddods_style_preview.py
python -m textbook.ddods_styling_guide preview

# sleek Style A chapter figures (prep/bake, workflow, CV, tune, ensembles, …)
python textbook/scripts/generate_style_a_chapter_figures.py

# one-off figure
python textbook/scripts/ddods_figure.py flow \
  --steps "prep,bake,fit" --title "Recipe path" --style A -o /tmp/recipe
```

Copy-paste demo: `examples/generate_chapter_figure.py`. Import the pack with
the repo root on `sys.path` (pytest and the CLI do this). This is **not** a
mass chapter restyle — generate a figure when a chapter needs one.

Style A language is locked in `STYLE_A_CANON.md` (soft wells, pastel fills,
cool-gray hairlines `#D0D5DD` / `#B0B8C0`, soft gray arrows `#95A5A6`,
`#2C3E50` ink, sparse labels, ≤4 colors, ≤800px). Improve *detail* —
frost, pack icons, gutters — do not invent a new brand. Anti-overlap is a
hard gate: figure titles must not repeat the embedding H2, and text AABBs
must not intersect (`graphics/layout.py`).

Original teaching graphics only. Inspired by the public Daily Dose of Data
Science visual language; do not scrape or copy DDODS blog/course image bytes.

## Pack contents

| Path | Role |
|------|------|
| `STYLE_A_CANON.md` | One-pager: Style A is the finalized textbook default; anti-overlap rules and detail checklist |
| `STYLING_GUIDE.md` | Tokens, typography, components, contrast rules |
| `themes/course-theme.css` | Marp / slide theme (H2 60px orange rule, callouts, code windows) |
| `streamlit/custom.css` | Streamlit injection stylesheet (Hugging Face Space) |
| `web/ddods-docs.css` | MkDocs + Sphinx theme (Vercel, textbook-site, `docs/_static/ddods.css`) |
| `graphics/ddods_figures.py` | Native Style A/B figure API (`flow_diagram`, `save`, …) |
| `graphics/tokens.py` | `Style`, `Palette`, semantic color tokens |
| `graphics/plot_theme.py` | `COURSE_COLORS` + `apply_plot_theme()` |
| `graphics/diagram_generator.py` | SVG process flows, architecture, annotated code |
| `graphics/icons/` | Course icons (SVG) |
| `templates/` | Guide / notebook / slide starters |
| `examples/generate_chapter_figure.py` | Copy-paste chapter-author demo |
| `CHAPTER_USAGE.md` | How textbook chapters should use callouts, code windows, and the API |
| `REFERENCE_COMPOSITION.md` | Public-post layout patterns (do/don’t; no copied images) |

## Companion diagram guides (py-iku)

Hand-drawn Style A (canonical) / gradient Style B (opt-in) language, placement
rules, and the existing DDODS teaching-asset catalog live in **m-deane/py-iku**
(`ddods_style_guide/`):

- `DIAGRAM_STYLE_GUIDE.md` — palette, sizing, typography for concept diagrams
- `course-illustration-guide.md` — Style A whiteboard (default) vs Style B
  purple/pink slides, density, attribution

A twin of the illustration guide also sits in this repo at
`textbook-site/docs/assets/course-illustration-guide.md`. Existing DDODS
teaching assets (do not invent a new brand) are catalogued there under
`textbook-site/docs/assets/images/ddods/`.

## Wiring

The canonical Streamlit entry is `streamlit_docs/app.py` (it reads
`textbook/textbook/`). It injects this pack's `streamlit/custom.css` when the
file exists. MkDocs (`textbook/mkdocs.yml`, `textbook-site/mkdocs.yml`) and
Sphinx (`docs/conf.py`) load `web/ddods-docs.css` so Vercel, the unhosted
textbook-site, and the Sphinx HTML match the Hugging Face course chrome
(navy sidebar, Playfair headings, pastel admonitions, orange H2 rule).

## Accessibility (do not regress)

- Body / title text on pastels stays `#2C3E50` (`--text-primary`).
- Style A strokes are cool-gray hairlines (`#D0D5DD` / `#B0B8C0`) and soft
  gray arrows (`#95A5A6`) — never `#000` or charcoal `#6B7280`.
- Soft shadows stay ≤ `rgba(0,0,0,0.06)`.
- Do not use accent-green (`#4caf50`) as the sole color of essential text
  (3.07:1 on white — fails AA). Pair it with a border, icon, or high-contrast
  body copy.
- `--text-muted` (`#757575`) is captions only, not body on pastel backgrounds.
