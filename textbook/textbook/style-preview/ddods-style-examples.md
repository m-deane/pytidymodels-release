# DDODS style preview

> **Decision 2026-12-03 (Helwyr55, 14:44 GMT): the whole book is ayu dark.**
> Style A keeps its shapes (rounded wells, hairline strokes, soft arrows, data dots)
> but now renders on the ayu night-owl palette: navy paper `#0F1626`, dark tinted
> wells, light ink `#E6EDF7`, ayu accents (amber `#FFB454`, teal `#5CCFC6`,
> purple `#B58CF0`). This supersedes the 2026-09-17 decision that Style A is a
> light whiteboard. Tokens: `graphics/tokens.py` (the `LIGHT` dict keeps the old
> values); data plots and old light scripts go through `graphics/ayu_dark.py`.
> Where this page still describes light values below, read them as the
> historical light variant.

These are **examples** of applying the DDODS course styling guide — not a full
rewrite of every chapter. Site chrome now matches the Hugging Face Streamlit
course look on Vercel MkDocs, textbook-site, and Sphinx (`web/ddods-docs.css`).
The portable pack lives
at `textbook/ddods_styling_guide/` (restored from git history). Companion
diagram guides live in m-deane/py-iku (`ddods_style_guide/`:
`DIAGRAM_STYLE_GUIDE.md`, `course-illustration-guide.md`). Composition patterns
from public posts are summarized in
[`REFERENCE_COMPOSITION.md`](https://github.com/m-deane/py-tidymodels2/blob/main/textbook/ddods_styling_guide/REFERENCE_COMPOSITION.md).
Author one-pager: [`STYLE_A_CANON.md`](https://github.com/m-deane/py-tidymodels2/blob/main/textbook/ddods_styling_guide/STYLE_A_CANON.md).

> Inspired by the public Daily Dose of Data Science visual language (whiteboard
> Style A, gradient Style B). Every figure here is an **original**
> py-tidymodels teaching graphic — no copyrighted DDODS artwork was copied or
> scraped. **Style A was finalized as the textbook default on 2026-09-17.**

Visual-first order on this page: **figure → short prose**. Graphic density is
the target for later chapters (a visual every 2–3 paragraphs), demonstrated
here rather than applied to every QuickStart.

---

## Tokens & type

Shared system — these specimens are the token board, type scale, and callout
stack that Style A chapter figures sit on.

### 1. Token board

![DDODS token board: pastel section backgrounds mint amber blue lavender rose, surfaces white / code / sidebar, and five accents with hex labels. Body text on pastels is #2C3E50. Accents are hue, not well outlines.](../assets/images/ddods-style-preview/01-token-board.png)

Pastel section backgrounds (`#e8f5e9` mint, `#fff8e1` amber, `#e3f2fd` blue,
`#f3e5f5` lavender, `#fce4ec` rose) group ideas. Saturated accents are borders
and icons only. Code sits on `#1e1e2e`; the sidebar is `#1a1a2e`.

!!! info "Info"
    Accent green (`#4caf50`) is 3.07:1 on white — it fails AA as the only color
    of essential text. Pair it with a hairline, an icon, and `#2C3E50` body copy.

### 2. Typography specimen

![Typography specimen: serif H1 / H2 with a 60px orange underline / H3, Inter body, italic caption, and JetBrains Mono on the dark code surface.](../assets/images/ddods-style-preview/02-typography-specimen.png)

Headings are Georgia / Playfair (Liberation Serif in CI). Body is Inter. Code
is JetBrains Mono. The H2 rule is a **60px** orange underline, not a full-width
border. That rule is *not* applied globally to every chapter H2 in this PR.

### 3. Callout stack

![Five semantic callout cards — Insight, Warning, Key Point, Danger, Info — each with a pack icon, frost well, cool-gray hairline, accent bar, and #2C3E50 body. No in-figure title; the page heading names the stack.](../assets/images/ddods-style-preview/03-callout-stack.png)

The figure itself has **no** outer title (the H2 already names the stack) so
the cards cannot collide with the heading. Live markup — Streamlit maps these
admonitions onto the restored `.callout-*` classes:

!!! insight "Insight"
    `Recipe.prep` learns statistics on the training window only. `bake()`
    applies the stored blueprint; it does not refit.

!!! warning "Warning"
    `time_series_cv` uses `initial=`, `assess=`, `slice_limit=` — not `v=`.

!!! tip "Key Point"
    A `Workflow` is `add_recipe()` (or `add_formula()`) plus `add_model()`.

!!! danger "Danger"
    Never score or tune on the holdout. Nested CV keeps the outer test set
    sealed until the end.

!!! info "Info"
    Chapter authors: copy the admonition kinds above. Do not invent a sixth
    pastel. See `textbook/ddods_styling_guide/CHAPTER_USAGE.md`.

---

## Canonical Style A (ayu dark since 2026-12-03)

Whiteboard language: white / near-white paper, soft pastel wells, cool-gray
hairline strokes (`#D0D5DD` / `#B0B8C0`), pastel data dots, soft gray arrows
(`#95A5A6`), `#2C3E50` titles, 1–3 word labels, one concept per figure. This
is the **default** for new chapter figures. Builders omit `style=` or pass
`style=Style.A`. Sleek stroke tokens locked 2026-09-17.

### 4. Style A — Recipe prep vs bake

![Whiteboard diagram: pastel data-dot wells for train and new_data. prep() learns a leak-safe blueprint; bake() applies those stats only. A coral prep(test) well is the anti-pattern.](../assets/images/ddods-style-preview/05-style-a-prep-vs-bake.png)

One concept: **prep learns, bake applies**. Green is leak-safe. Coral is
prep-on-test. Blue is data. Gray arrows are flow. Ties to the recipes chapter:
`Recipe.prep` on the training window, `bake()` on `new_data`.

### 5. Style A — Workflow = recipe + spec

![Whiteboard: a recipe well and a hexagonal model_spec well curve into a mint workflow card, then an amber fit() card.](../assets/images/ddods-style-preview/09-workflow-recipe-model.png)

One concept: **ingredients combine**. `add_recipe()` (or `add_formula()`) plus
`add_model()` bind the bundle; `fit()` runs the bundle, not the estimator
alone. See the workflows QuickStart.

### 6. Style A — Bagging vs Boosting

![Two-column whiteboard: left, train fans out to three bootstrap wells and three trees then averages (rand_forest / bag_tree). Right, a sequential m1 → resid → m2 → resid → m3 chain ends in a weighted sum (boost_tree / fit_residuals).](../assets/images/ddods-style-preview/10-style-a-bagging-vs-boosting.png)

One concept: **parallel vs sequential ensembles**, framed for py-tidymodels.
`rand_forest` / `bag_tree` bootstrap in parallel and average.
`boost_tree` and `NestedWorkflowFit.fit_residuals` correct residuals in
sequence. Composition follows the public DDODS split-flow pattern; the art and
API labels are original.

### 7. Style A — human approve gate

![Whiteboard flow: amber Proposal (draft) to a lavender approve() human gate to a mint execute / mark_executed well. A coral reject() well is the dead end.](../assets/images/ddods-style-preview/12-style-a-operator-approve.png)

One concept: **approve before execute**. A draft proposal is approved by a
human before anything runs; a rejected one is a dead end. This is a generic
style example only: the `OperatorSession` / `Proposal` code and
`/api/operator/*` it was originally drawn from were removed (see chapter 42).

---

## Special-case Style B

Purple→pink gradient slides (`#9C27B0` → `#E91E63`): white type, glass panels,
optional dark traffic-light code inset. **Opt-in only** — pass
`style=Style.B`. Use for comparison slides and code+visual hero panels, not as
the chapter default.

### 8. Style B — annotated code window

![Purple-to-pink gradient slide with a dark macOS traffic-light code pane for workflow_fit.py. White curving connectors point at three pills: recipe on train, bind before fit, then fit().](../assets/images/ddods-style-preview/04-annotated-code-window.png)

One concept: **recipe → workflow → fit**. Streamlit already wraps fenced
blocks in traffic-light chrome. Use a generated annotated window (or
`.code-annotation.right`) when a specific line is the lesson.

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

### 9. Style B — Holdout vs CV vs Nested CV

![Purple-to-pink gradient slide with three glass panels. Each shows colored partition bars: holdout (one train / one coral test), time_series_cv (sliding gold assess windows), time_series_nested_cv (outer coral test sealed while inner windows tune).](../assets/images/ddods-style-preview/06-style-b-holdout-cv-nested.png)

One concept: **how many times the test set stays untouched**. Holdout is one
look (`initial_time_split`). `time_series_cv` slides the assess window.
`time_series_nested_cv` tunes inside and keeps the outer test sealed.

### 10. Style B — Point estimate vs conformal interval

![Gradient comparison: left glass card is a single ŷ point from predict(); right is a residual-score band from conformal_predict. A dark code inset shows fit.conformal_predict(data, alpha=0.05).](../assets/images/ddods-style-preview/11-style-b-point-vs-conformal.png)

One concept: **a point has no width**. `predict()` returns `ŷ`.
`WorkflowFit.conformal_predict(data, alpha=0.05, method='auto')` scores
residuals and takes a quantile — a distribution-free band, not a parametric
CI. Ties to the quantile-vs-conformal chapter.

---

## Specimens (theme + density)

### 11. Example plot (`apply_plot_theme`)

![Synthetic tune-results line plot: decision_tree and rand_forest RMSE versus tree_depth with soft fills, hollow markers, COURSE_COLORS cycle, orange select_best marker. Generated with apply_plot_theme().](../assets/images/ddods-style-preview/07-example-tune-plot.png)

`graphics/plot_theme.py` sets the `COURSE_COLORS` cycle
(`#4caf50`, `#2196f3`, `#ff9800`, `#7c4dff`, `#ef5350`, `#00bcd4`), drops the
top/right spines, and uses a light grid. The series are synthetic — this is a
style specimen, not a fitted engine.

### 12. Before / after page mock

![Side-by-side page mock: left is a plain markdown wall of text plus an unstyled code fragment; right is the same lesson with a three-step diagram, an Insight callout, a traffic-light code window, and a sparkline plot.](../assets/images/ddods-style-preview/08-before-after-page-mock.png)

Readers should judge the system by this pair, not by a CSS diff. Left is how
most chapters still read. Right is the density a later Autopilot should apply:
diagram, then a sentence, then a callout, then a code window, then a plot.

---

## Native API cookbook

The gallery above is regenerated by
`textbook.ddods_styling_guide.graphics.ddods_figures` — chapter authors call
the same builders. **Style A first** (the Python that produced stem 12). Style
B is the opt-in that produced stem 11.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from textbook.ddods_styling_guide import flow_diagram, save

fig = flow_diagram(
    [
        {"label": "Proposal", "sub": "draft", "color": "amber"},
        {"label": "approve()", "sub": "human gate", "color": "lavender"},
        {"label": "execute", "sub": "mark_executed", "color": "mint"},
    ],
    title="Approve before execute",
    reject={"label": "reject()", "sub": "dead end", "color": "rose"},
    footnote="human approve gate  ·  proposal approved before it runs",
    # style=Style.A is the canonical default
)
save(fig, "12-style-a-operator-approve", out_dir="textbook/textbook/assets/images/ddods-style-preview")
```

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from textbook.ddods_styling_guide import Style, width_comparison, save

fig = width_comparison(
    title="Point vs conformal",
    subtitle="One number  ·  or a coverage band",
    style=Style.B,  # opt-in special-case gradient slide
    code={
        "filename": "conformal.py",
        "lines": [
            "fit.conformal_predict(data, alpha=0.05)",
            "# distribution-free band, not a CI",
        ],
    },
)
save(fig, "11-style-b-point-vs-conformal", out_dir="textbook/textbook/assets/images/ddods-style-preview")
```

Other builders: `comparison`, `partition_bars`, `transformation`,
`annotated_code_window`. All default to `Style.A`. Tokens: `Style.A` /
`Style.B`, `Palette`. See
[`STYLE_A_CANON.md`](https://github.com/m-deane/py-tidymodels2/blob/main/textbook/ddods_styling_guide/STYLE_A_CANON.md),
[`CHAPTER_USAGE.md`](https://github.com/m-deane/py-tidymodels2/blob/main/textbook/ddods_styling_guide/CHAPTER_USAGE.md), and
`examples/generate_chapter_figure.py`.

## How to regenerate

```bash
python textbook/scripts/generate_ddods_style_preview.py
# equivalent:
python -m textbook.ddods_styling_guide preview
```

Figures write to `textbook/textbook/assets/images/ddods-style-preview/` at
≤800px content width. Do not copy copyrighted DDODS course images into this
tree — only original figures in this visual language.
