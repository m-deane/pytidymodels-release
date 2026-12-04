# How textbook chapters should use DDODS components

> **Decision 2026-12-03 (Helwyr55, 14:44 GMT): the whole book is ayu dark.**
> Style A keeps its shapes (rounded wells, hairline strokes, soft arrows, data dots)
> but now renders on the ayu night-owl palette: navy paper `#0F1626`, dark tinted
> wells, light ink `#E6EDF7`, ayu accents (amber `#FFB454`, teal `#5CCFC6`,
> purple `#B58CF0`). This supersedes the 2026-09-17 decision that Style A is a
> light whiteboard. Tokens: `graphics/tokens.py` (the `LIGHT` dict keeps the old
> values); data plots and old light scripts go through `graphics/ayu_dark.py`.
> Where this page still describes light values below, read them as the
> historical light variant.

These are the **opt-in** markup patterns for chapter callouts, code windows, and
figures. Site chrome (sidebar, headings, admonitions) is already on the DDODS /
Hugging Face theme via `web/ddods-docs.css`. Use the [style preview](../textbook/style-preview/ddods-style-examples.md)
as the before/after sample.

**Canonical figure style is Style A, ayu dark since 2026-12-03 (light whiteboard 2026-09-17 to 2026-12-02).** See
[`STYLE_A_CANON.md`](STYLE_A_CANON.md). Style B is opt-in for comparison slides
and code+visual hero panels only.

Visual-first teaching order: **concept diagram → short prose → annotated code → output plot**.
Target: a visual every 2–3 paragraphs.

## Callouts (semantic pastel cards)

Streamlit (`streamlit_docs/app.py`) converts MkDocs admonitions into
`.callout-*` divs. Prefer admonitions so both Streamlit and MkDocs stay in
sync. Body text on the pastel stays `#2C3E50` — do not put muted gray on mint /
amber / blue / lavender / rose.

| Kind | Admonition | CSS class | Background | Accent |
|------|------------|-----------|------------|--------|
| Insight | `!!! insight` or `!!! example` | `.callout-insight` | `#f3e5f5` | `#7c4dff` |
| Warning | `!!! warning` / `!!! caution` | `.callout-warning` | `#fff8e1` | `#ff9800` |
| Key Point | `!!! tip` / `!!! important` / `!!! key` | `.callout-key` | `#e8f5e9` | `#4caf50` |
| Danger | `!!! danger` | `.callout-danger` | `#fce4ec` | `#ef5350` |
| Info | `!!! info` / `!!! note` | `.callout-info` | `#e3f2fd` | `#1976D2` |

```markdown
!!! insight "Insight"
    `Recipe.prep` learns statistics on the training window only.

!!! warning "Warning"
    `time_series_cv` uses `initial=`, `assess=`, `slice_limit=` — not `v=`.

!!! tip "Key Point"
    A `Workflow` is `add_recipe()` (or `add_formula()`) plus `add_model()`.

!!! danger "Danger"
    Never evaluate fitness or tune on the holdout. Nested CV keeps the test set
    untouched.

!!! info "Info"
    Accent green is a border/icon color, not the only color of essential text.
```

Raw HTML is also valid (and is what the restored CSS styles directly):

```html
<div class="callout-insight">
  <strong>Insight:</strong> One concept per figure.
</div>
```

## Code windows (macOS traffic lights)

A fenced ` ```python ` block in Streamlit already gets a traffic-light header
(`.code-window`). Use a Material title when the filename matters:

````markdown
```python title="workflow_fit.py"
from py_recipes import recipe
from py_parsnip import linear_reg
from py_workflows import workflow

rec = recipe("sales ~ date + price", train)
rec.step_normalize()
rec.step_lag(lags=[1, 7])

wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(train)
```
````

For a **right-side annotation pill** (the DDODS “this line matters” pattern),
wrap the window and add `.code-annotation.right`. Keep pill text under ~40
characters. Estimate `top` at ~22px per line in guide-sized type:

```html
<div class="code-window" style="position: relative;">
  <div class="code-header">
    <div class="dots">
      <span class="dot-red"></span>
      <span class="dot-yellow"></span>
      <span class="dot-green"></span>
    </div>
    <span class="filename">workflow_fit.py</span>
  </div>
  <div class="code-body">
    <!-- fenced code, or a generated SVG/PNG of the annotated window -->
  </div>
  <div class="code-annotation right" style="top: 78px;">
    Bind recipe + spec before fit
  </div>
</div>
```

`graphics/diagram_generator.annotated_code()` emits the same chrome as SVG when
you need a committed figure instead of live HTML.

## Headings and tokens

- Headings: Georgia / Playfair (serif). Body: Inter. Code: JetBrains Mono.
- H2 draws a **60px orange** underline via `h2::after` on every docs surface:
  Marp (`themes/course-theme.css`), Hugging Face Streamlit (`streamlit/custom.css`),
  and MkDocs / Sphinx (`web/ddods-docs.css`, copied to Vercel extra.css,
  textbook-site extra.css, and `docs/_static/ddods.css`).
- Section pastels: mint `#e8f5e9`, amber `#fff8e1`, blue `#e3f2fd`,
  lavender `#f3e5f5`, rose `#fce4ec`.
- Accents: `#4caf50`, `#ff9800`, `#1976D2`, `#ef5350`, `#7c4dff`.
- Code background `#1e1e2e`. Sidebar `#1a1a2e`.

## Native generation

Prefer the importable API over hand-drawn matplotlib. Repo root on `sys.path`.
Builders default to `style=Style.A` (canonical whiteboard).

```python
from textbook.ddods_styling_guide import (
    flow_diagram,
    comparison,
    partition_bars,
    width_comparison,
    annotated_code_window,
    transformation,
    save,
)

fig = transformation(
    "train",
    {"label": "prep()", "sub": "learn stats", "color": "mint"},
    {"label": "blueprint", "sub": "leak-safe", "color": "mint"},
    title="prep learns",
    warning="never prep(test)",
)
save(fig, "ch-prep", out_dir="textbook/textbook/assets/images")
```

```python
fig = flow_diagram(
    [
        {"label": "Proposal", "sub": "draft", "color": "amber"},
        {"label": "approve()", "sub": "human gate", "color": "lavender"},
        {"label": "execute", "sub": "mark_executed", "color": "mint"},
    ],
    title="Approve before execute",
    reject={"label": "reject()", "sub": "dead end", "color": "rose"},
)
save(fig, "ch-approve", out_dir="textbook/textbook/assets/images")
```

Opt-in Style B for a comparison-slide / code+visual hero:

```python
from textbook.ddods_styling_guide import Style

fig = comparison(
    [
        {"title": "Holdout", "kicker": "1 look", "body": "Train once.\nTest once."},
        {"title": "Nested CV", "kicker": "outer sealed", "body": "Tune inside.\nTest stays shut."},
    ],
    title="How many times the test set stays sealed",
    style=Style.B,  # special-case; not the chapter default
)
save(fig, "ch-nested", out_dir="textbook/textbook/assets/images")
```

`save()` writes PNG+SVG twins and caps raster width at 800px. CLI (`--style`
defaults to A):

```bash
python -m textbook.ddods_styling_guide flow --steps "prep,bake,fit" --title "Recipe path" -o /tmp/recipe
python textbook/ddods_styling_guide/examples/generate_chapter_figure.py
```

Do not scrape dailydoseofds.com. Figures must be original py-tidymodels teaching
graphics in this visual language.

## Plots

```python
from textbook.ddods_styling_guide import apply_plot_theme

apply_plot_theme()
# COURSE_COLORS cycle: green, blue, orange, purple, red, cyan
```

## Diagram language

- **Style A (canonical, default)** — whiteboard, white / near-white canvas,
  soft pastel wells, pastel data dots, imperfect gray arrows, one concept.
  Use for algorithm flows, prep/bake, workflow = recipe + spec, bagging vs
  boosting, human approve gates, transformation diagrams. Locked in
  [`STYLE_A_CANON.md`](STYLE_A_CANON.md).
- **Style B (opt-in)** — purple/pink gradient slide, white labels, glass
  panels, optional dark code inset. Use only for comparison slides and
  code+visual hero panels.
- Green = good / leak-safe. Coral = bad / leakage. Blue = data.
- ≤4 colors per figure; 1–3 word labels; ≤800px width.

### Anti-overlap (hard gate)

- Do not put a figure title that equals the page heading (`"Callout stack"`
  under `### 3. Callout stack`). `callout_stack()` draws **no** outer title
  by default.
- Text AABBs must not intersect. The layout engine (`graphics/layout.py`)
  reserves a title band and a caption band and bumps colliding labels.
- Arrow labels sit in a clear lane, never on the stroke. Card stacks keep
  ≥10px gutters (`MIN_GUTTER_PX`).
- Tests in `tests/test_textbook/test_ddods_layout.py` fail the gallery if a
  stem regresses.

### Detail checklist (Style A)

Frosted well (fill + border + soft shadow) · pack icon in a white disc when
the well is semantic · pastel data dots with jitter · ≤3-word labels ·
`#2C3E50` body on pastel · cool-gray hairlines · ≤800px. Full list: `STYLE_A_CANON.md`.

See [`STYLE_A_CANON.md`](STYLE_A_CANON.md), the companion guides in
m-deane/py-iku (`ddods_style_guide/`), and
`textbook-site/docs/assets/course-illustration-guide.md`. Public-post layout
patterns (do/don’t, no copied images) live in `REFERENCE_COMPOSITION.md`.
