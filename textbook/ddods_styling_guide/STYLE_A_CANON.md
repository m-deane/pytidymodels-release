# Style A canon (one-pager)

> **Decision 2026-12-03 (Helwyr55, 14:44 GMT): the whole book is ayu dark.**
> Style A keeps its shapes (rounded wells, hairline strokes, soft arrows, data dots)
> but now renders on the ayu night-owl palette: navy paper `#0F1626`, dark tinted
> wells, light ink `#E6EDF7`, ayu accents (amber `#FFB454`, teal `#5CCFC6`,
> purple `#B58CF0`). This supersedes the 2026-09-17 decision that Style A is a
> light whiteboard. Tokens: `graphics/tokens.py` (the `LIGHT` dict keeps the old
> values); data plots and old light scripts go through `graphics/ayu_dark.py`.
> Where this page still describes light values below, read them as the
> historical light variant.

**Finalized 2026-09-17; dark since 2026-12-03.** Style A is the **canonical default**
visual language for py-tidymodels textbook figures. Style B remains available
as an opt-in for special cases — it is not the chapter default.

This file locks the language so later PRs improve *detail*, not invent a new
brand. Inspired by the public Daily Dose of Data Science visual language.
Every figure is an original py-tidymodels teaching graphic — no copyrighted
DDODS course/newsletter art is copied or scraped.

Full tokens live in `STYLING_GUIDE.md`. Layout patterns live in
`REFERENCE_COMPOSITION.md`. Importable API: `graphics/ddods_figures.py`.
How chapters call it: `CHAPTER_USAGE.md`.

## What Style A looks like

Whiteboard / near-white paper (`#FFFEFB`). Soft FancyBbox wells in pastel
fills with cool-gray hairline strokes. Pastel data dots. Soft gray arrows.
Sparse 1–3 word labels. **One concept per figure.**

```python
from textbook.ddods_styling_guide import Style, flow_diagram, save

fig = flow_diagram(["prep", "bake", "fit"], title="Recipe path")  # Style.A default
save(fig, "recipe-path", out_dir="assets")
```

Omit `style=` or pass `style=Style.A`. Do not pass `Style.B` unless the
figure is a special-case slide (below).

## Locked language

| Rule | Meaning |
|------|---------|
| Soft wells | Rounded pastel fills, not hard matplotlib rectangles |
| Pastel semantic fills | mint / amber / blue / lavender / rose only |
| Soft gray arrows | `#95A5A6` / `#B0B8C0`, slight arc, `-|>` heads — never charcoal or black |
| Sparse 1–3 word labels | Lecture lives in the caption, not on the arrow |
| ≤4 semantic colors | green = leak-safe, coral = leak, blue = data, gray = flow |
| ≤800px | `save()` caps raster width; SVG twin always written |

Do **not** change the paper (`#FFFEFB`), the pastel fills, or the sleek
stroke tokens (cool-gray hairlines / soft gray arrows / `#2C3E50` ink)
to chase a different brand.

## Tokens (already in use)

Pastel wells (section backgrounds — the fill, not the ink):

| Name | Hex | Use |
|------|-----|-----|
| mint | `#e8f5e9` | good / leak-safe / success |
| amber | `#fff8e1` | process / warning |
| blue | `#e3f2fd` | data / info |
| lavender | `#f3e5f5` | insight / human gate |
| rose | `#fce4ec` | bad / leakage / danger |

Accents (`#4caf50`, `#ff9800`, `#1976D2`, `#ef5350`, `#7c4dff`) are for
**left-bars and semantic hue only** — not well outlines. Body / title ink
on pastels is `#2C3E50`. Captions are `#757575`. Accent green is never the
sole color of essential text (fails AA at 3.07:1 on white).

### Sleek stroke tokens (locked 2026-09-17)

Less black ink. Geometric Style A — not arty.

| Token | Hex | Role |
|-------|-----|------|
| hairline | `#D0D5DD` | card / well outlines — **never** `#000` |
| stroke med | `#B0B8C0` | slightly stronger geometric strokes, icon outlines |
| arrow | `#95A5A6` | flow arrows (or `#B0B8C0`) — not charcoal `#6B7280` |
| title / body | `#2C3E50` | muted dark ink — not `#000` / `#212121` |
| caption | `#757575` | figure lessons, not body |
| shadow | `rgba(0,0,0,0.06)` | soft drop max |

Semantic ink on the canvas:

- **Green fill** = good / leak-safe
- **Coral fill** = bad / leakage
- **Blue fill** = data
- **Gray stroke** = flow arrows (`#95A5A6`)

## Hard rules

- ≤4 semantic colors per figure
- Labels are 1–3 words; the lecture lives in the caption
- Width ≤800px; write PNG+SVG twins via `save()`
- One concept: bagging is not boosting; prep is not bake
- Soft wells + pastel dots + cool-gray hairlines + soft gray arrows — not hard matplotlib boxes or black outlines

## Prefer Style A for

Algorithm flows, prep vs bake, workflow = recipe + spec, bagging vs boosting,
human approve-gate diagrams, and transformation diagrams (`train → prep() →
blueprint`).

Builders: `flow_diagram`, `comparison`, `partition_bars`, `width_comparison`,
`annotated_code_window`, `transformation`. All default to `Style.A`.

## When to use Style B (opt-in)

Purple→pink gradient slides (`#9C27B0` → `#E91E63`), white type, optional
dark traffic-light code inset. Pass `style=Style.B` only for:

- Comparison slides that need glass panels (holdout vs CV vs nested)
- Code + visual hero panels (annotated `workflow_fit.py`, conformal width)

Do not use Style B as the chapter default. Do not scrape or copy DDODS art.

---

## Anti-overlap (hard gate)

A generated PNG/SVG fails review if any of these are true:

1. Two text AABBs intersect (after a 1.25px hairline tolerance).
2. A figure title string equals the embedding page heading (normalized:
   `"3. Callout stack"` == `"Callout stack"`).
3. A label sits on an arrow stroke (use a reserved perpendicular lane).
4. Stacked callout titles collide with each other or with an outer heading.

Layout engine (`graphics/layout.py`) enforces this at draw time:

- Reserved **title band** (top ≥ `TITLE_BAND_BOTTOM` = 0.86) and **caption
  band** (bottom ≤ `CAPTION_BAND_TOP` = 0.07).
- `MIN_GAP_PX = 8`, `MIN_GUTTER_PX = 10` (8–12px gutters on card stacks).
- `place_text()` refuses an intersecting AABB and **bumps / reflows** instead
  of drawing on top.
- `MAX_LABEL_CHARS = 28` / `MAX_LABEL_WORDS = 6` — wrap, do not overflow.

Tests: `tests/test_textbook/test_ddods_layout.py` (synthetic fixtures + every
preview stem). If a new stem lands in `PREVIEW_STEMS`, it inherits the gate.

### Figure title vs page heading

The style-preview page names the section. The PNG must not repeat that name
as a display title.

| Preview heading | In-figure title |
|-----------------|-----------------|
| `3. Callout stack` | **none** (cards are Insight / Warning / Key Point / Danger / Info) |
| `6. Style A — Bagging vs Boosting` | `Parallel vs sequential` |
| other stems | a *lesson* phrase, not the section heading |

`callout_stack()` takes an optional `title=` for chapter authors. Leave it
`None` when the figure sits under a heading that already says “Callout stack”.

---

## Detail checklist (richer, still Style A)

Upgrade drawing primitives — do not add a fifth color or a new typeface.

- [ ] **Frosted well:** fill + 1.15px cool-gray hairline (`#D0D5DD`) + 3-layer
      soft shadow (≤ `rgba(0,0,0,0.06)`) + a faint white top highlight.
      No hard drop-shadow boxes. No black / charcoal outlines.
- [ ] **Icon slot:** 24×24 pack SVG (`graphics/icons/`) in a small white
      disc when the well is semantic (Insight / Warning / Key / Danger / Info).
      Icon strokes are cool gray (`#B0B8C0`). Geometric `info` glyph if the
      pack has no file.
- [ ] **Pastel data dots:** 6–9 dots, slight jitter, white hairline stroke.
- [ ] **Arrow labels:** short (≤3 words) in a clear lane above/beside the
      stroke — never on the shaft.
- [ ] **Card stack gutters:** ≥10px vertical gap; body text wrapped (`wrap_body`).
- [ ] **Body on pastel is `#2C3E50`.** Accent green is left-bar / hue only.
- [ ] **One concept per figure.** If you need two ideas, draw two figures.

### Callout specimen

Five cards, one kind each, generous vertical spacing, pack icons, no outer
title that repeats the page heading. Footer may be a muted caption
(`pastel wells · cool-gray hairlines · #2C3E50 body`) — that is not a title.

### Live markdown callouts

Streamlit maps `!!! insight` / `!!! warning` / … onto `.callout-*`.
MkDocs Material keeps `.admonition`. Both stylesheets reserve space under a
heading at ~390px (`@media (max-width: 430px)`): extra top margin on the first
admonition / callout so the heading underline and the card do not collide.

---

## Native API is the source of truth

Regenerate the gallery only through

```bash
python textbook/scripts/generate_ddods_style_preview.py
# or
python -m textbook.ddods_styling_guide preview
```

Do not hand-edit PNG/SVG bytes. Do not scrape dailydoseofds.com.
