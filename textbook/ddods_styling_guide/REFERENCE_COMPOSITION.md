# Public DDODS composition patterns (study only)

> **Decision 2026-12-03 (Helwyr55, 14:44 GMT): the whole book is ayu dark.**
> Style A keeps its shapes (rounded wells, hairline strokes, soft arrows, data dots)
> but now renders on the ayu night-owl palette: navy paper `#0F1626`, dark tinted
> wells, light ink `#E6EDF7`, ayu accents (amber `#FFB454`, teal `#5CCFC6`,
> purple `#B58CF0`). This supersedes the 2026-09-17 decision that Style A is a
> light whiteboard. Tokens: `graphics/tokens.py` (the `LIGHT` dict keeps the old
> values); data plots and old light scripts go through `graphics/ayu_dark.py`.
> Where this page still describes light values below, read them as the
> historical light variant.

Composition notes from **public** Daily Dose of Data Science posts. This file
records *layout patterns* so py-tidymodels textbook figures can feel closer to
that visual language. It does **not** reproduce artwork.

**Sources (public blog only — no paywalled course, no downloaded images):**

- [A Visual and Overly Simplified Guide To Bagging and Boosting](https://blog.dailydoseofds.com/p/a-visual-and-overly-simplified-guide-4b1) (2023-06-23)
- [An Animated Guide to Bagging and Boosting](https://blog.dailydoseofds.com/p/an-animated-guide-to-bagging-and)
- [5 Cross Validation Techniques Explained Visually](https://blog.dailydoseofds.com/p/5-cross-validation-techniques-explained) (2024-07-01)
- [Confidence Interval and Prediction Interval](https://blog.dailydoseofds.com/p/confidence-interval-and-prediction-d53) (2024-07-02)
- [How to Actually Use Train, Validation, and Test Sets](https://blog.dailydoseofds.com/p/how-to-actually-use-train-validation-e2a)

Companion language already in-repo: `STYLE_A_CANON.md` (author one-pager),
`STYLING_GUIDE.md` (Style A is the **canonical default**, finalized
2026-09-17), `textbook-site/docs/assets/course-illustration-guide.md`
(Style A whiteboard / Style B gradient). Those guides describe tokens; this
note describes *how public posts compose a figure*. Style A patterns below
are **primary**. Style B is optional / special-case.

Every preview figure in this repo is an **original** py-tidymodels teaching
graphic. Inspired by public DDODS visual language; no copyrighted art copied.

---

## Layout patterns (what to borrow)

### 1. Parallel vs sequential (bagging / boosting family) — Style A primary

Public posts split one idea into **two facing flows** on a single canvas:

- **Left / parallel:** one dataset fans out into several subsets → one model
  per subset → arrows collapse into a single aggregate.
- **Right / sequential:** a chain. Each stage consumes the previous error, then
  a final weighted combination.

Eye path is top→bottom inside each column, left→right across the comparison.
Labels stay at 1–3 words (`bootstrap`, `aggregate`, `next residual`). The
surrounding article carries the prose.

**py-tidymodels original, not a clone:** `rand_forest` / `bag_tree` (parallel)
vs `boost_tree` / `NestedWorkflowFit.fit_residuals` (sequential residual
stages). Do not redraw DDODS trees, stick-bundle analogies, or their icons.

### 2. Partition bars (holdout / CV / nested) — Style A primary; Style B optional

The public CV guide treats each technique as **one panel, one partition
story**. The graphic *is* the explanation: colored train vs assess vs sealed
test strips, repeated so the reader sees “how many times the future is
touched.”

- Holdout: one train bar, one test bar — a single look.
- CV: the assess window slides; many trains, still no nested seal.
- Nested: an outer test strip stays closed while inner windows tune.

Flow is left→right through time. Color is semantic (blue = data / train,
amber = assess, coral = “do not touch”). Short API captions sit under the bars
(`initial_time_split`, `time_series_cv`, `time_series_nested_cv`).

### 3. Width comparison (point vs interval) — Style A primary; Style B optional

Public interval posts put a **narrow claim next to a wider band**. Left: a
point (the mean / `ŷ`). Right: the same axis with a filled interval so width
is the lesson. A small residual-score → quantile step is enough; the article
explains coverage.

**py-tidymodels framing:** `predict()` vs
`WorkflowFit.conformal_predict(data, alpha=0.05)`. This is conformal /
distribution-free, not a DDODS CI-vs-PI clone.

### 4. Code + visual (Style B special case)

Gradient posts often pair a **dark macOS traffic-light pane** with a white
label or plot. The code is an inset, not the whole page. A curving white
connector points at the one line that matters. Filename in the chrome;
annotation pill ≤ ~6 words.

This is the main Style B use case in the textbook: comparison-slide heroes
and annotated code+visual panels. Pass `style=Style.B` explicitly. Do not
treat this as the chapter default — Style A `annotated_code_window` covers
the everyday traffic-light window on white paper.

### 5. Transformation flow (input → process → output) — Style A primary

Whiteboard posts read as a **recipe card**: pastel wells, gray arrows, one
verb per box (`learn`, `apply`, `bind`, `fit`). Rows stack when two paths
share a blueprint. A coral dead-end is allowed for the anti-pattern — never a
fifth semantic color. This is the default language for prep/bake, workflow
bind, and human approve-gate figures.

---

## Do

- One concept per figure. Bagging is not boosting. Prep is not bake.
- ≤4 semantic colors: green = good / leak-safe, coral = bad / leakage,
  blue = data, gray = flow. Gold/white are typography on Style B, not a fifth
  data color.
- Progressive disclosure: left→right or top→bottom. The eye should not hunt.
- Short labels (1–3 words). Put the lecture in the caption.
- **Style A (canonical / primary):** near-white paper, rounded wells, soft
  pastel fills, cool-gray hairline strokes (`#D0D5DD` / `#B0B8C0`), soft
  gray arrows (`#95A5A6`), `#2C3E50` titles, pastel data dots, sparse bold
  titles. Default for chapter figures (sleek stroke language locked
  2026-09-17). Locked in `STYLE_A_CANON.md` — richer frost/icon/gutter
  detail is in-canon; a new brand is not. No text AABB may intersect;
  figure titles must not repeat the embedding page heading. Never pure-black
  outlines.
- **Style B (optional / special):** full-bleed purple→pink (`#9C27B0` →
  `#E91E63`), white type, optional dark code inset, curving white connectors,
  side-by-side glass panels. Opt-in for comparison slides and code+visual
  heroes — not the chapter default.
- Width ≤800px. Prefer PNG+SVG twins from a script.

## Don’t

- Do not scrape or save third-party image bytes (blog, course, GitHub
  notebooks with embedded art).
- Do not copy DDODS icons, stick-bundle / single-stick analogies, or their
  exact panel copy.
- Do not open paywalled course modules.
- Do not cram a chapter into one figure. If you need two ideas, draw two
  figures.
- Do not use default matplotlib boxes (hard corners, full-width spines, five
  saturated colors, paragraph-length labels).
- Do not restyle every textbook chapter from this preview. This pack is a
  specimen, not a mass restyle.
