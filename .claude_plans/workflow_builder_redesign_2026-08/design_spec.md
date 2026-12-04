# Workflow Builder redesign — chosen direction: **Ledger**

Decided 2026-08-22 (autopilot; user authorised full execution of `prompt.md`).

Directions considered: **Ledger** (single column, each section collapsed to a sentence +
headline controls, one hatch each, persistent run rail), **Studio** (left stepper rail, one
section on screen at a time), **Canvas** (pipeline is the hero, details in a right drawer).
Ledger chosen because it re-uses the existing `PanelTier`/`TieredSection`/PlainSpeak machinery
(zero-loss guarantee already engineered), keeps the scroll-spy spine and `#section-*` anchors,
and is the smallest behavioural change for existing users/tests. Trade-off: the page is still
a long column — mitigated by collapsing every section to ~2 lines by default.

## Page anatomy (1440 wide, left pane; Code pane optional right 50%)

```
┌ sticky header, ONE band ──────────────────────────────────────────────────────────┐
│ ◐ Required 2/3 │ ○ Data  ◐ Recipe  ✓ Model  ✓ Split  ○ Tuning  🔒 Execute │ [Guided|Standard|Expert] [</> Code] [✨ Setup with AI] [⋯] │
└───────────────────────────────────────────────────────────────────────────────────┘
  Start from a template ▾                                        (one row; gallery on demand)
  ┌ Data ───────────────────────────────────────┐ compact summary card (unchanged content)
  ┌ Recipe · 1 recipe ──────────────────────────┐
  │ "Predict sales from 4 predictors; normalise, lag 1/7."        ← PlainSpeak sentence
  │ [normalize] [lag] [+ Add step] [✨ Recommend]                   ← headline row (depth 1)
  │ Customise →                                                   ← hatch → full studio
  ┌ Model · 1 model ────────────────────────────┐
  │ "Linear Regression (sklearn)"                                  ← sentence
  │ [Linear Regression ✓] [+ Add model]                            ← headline row
  │ Customise →
  ┌ Split & CV · 80% train ─────────────────────┐
  │ "80% train · expanding time-series CV, 5 slices"
  │ Train [====|----] 80%   Cross-validation (○ off / ● on)        ← headline row
  │ Customise →
  ┌ Tuning · No tunables ───────────────────────┐
  │ "No tuning — fit_resamples only"
  │ Tuning (○ off)  Method [Grid ▾]                                ← headline row
  │ Customise →
  ┌ Execute ────────────────────────────────────┐
  │ "Fits 1 recipe × 1 model · ~6 fits · ≈ 10 s"                   ← ExecutePlainSpeak
  │ Fit mode [Standard ▾]  Group column [— ▾] (only when nested/global)
  │ Customise → (WorkflowSet name, combination mode, n_jobs, seed) · Advanced ▸ (Metrics / Fitting / Execution tabs)
  │ (live log appears here only once a run starts)
  Execution History (after first run) · Export
┌ sticky bottom RUN RAIL (`.run-bar`, single useRunExecution owner) ─────────────────┐
│ Will do: "1 recipe × 1 model × 5 folds = 6 fits"   ~10 s      [▶ Start workflow]  │
└────────────────────────────────────────────────────────────────────────────────────┘
```

Depth semantics (global `builderDepth`, default 1; segmented control in the header):
- **Guided (1)** — sentence + headline row + "Customise →" hatch per section.
- **Standard (2)** — sentence + full panel (`controls`).
- **Expert (3)** — + `advanced` slot (BatchMatrix, Advanced config tabs), model params auto-expanded.
Local hatches only ever ADD reach (PanelTier rule). Headline-row buttons ("+ Add step",
"+ Add model", a step/model chip) open the section's controls hatch locally (new
`PanelTier` prop `requestTier`) — never the global depth.

## Recipe Studio (inside the Recipe section controls)

Flattened from 4 inner tabs to ONE surface:
- Toolbar (unchanged actions): recipe tabs · Add · Duplicate · ✕ · Formula grid · Recipe grid ·
  Advanced formula · templates (Save/Load) · Insert step group · Preview. Adds **[+ Add step]**
  which opens the **Step Library palette** (popover/drawer anchored under the toolbar; contains
  the existing `Library` component unchanged — search, category index, list, Recommend panel,
  recent strip; the palette owns its scroll; Esc/outside-click closes; inserting a step keeps
  it open so several can be added).
- **Formula strip** under the toolbar: `sales ~ x1 + x2 + 2 more` · **Configure ▾** disclosure
  that reveals the existing `RecipeConfigPanel` inline (rename, target, predictor picker).
- **Pipeline canvas** full-width. Selecting a step opens the **Inspector** as a right-hand
  drawer at `lg+` (grid `[minmax(0,1fr) 22rem]`), stacked below the canvas under `lg`;
  ✕ closes it. No Inspector tab.
- **No Code tab** — the single code surface is the header's Code pane (section-aware).
- `VariableShortlistPanel` stays above the studio but collapsed to its header + active
  version line by default (its own disclosure).

## Split / Tuning panels

- Remove the inner `max-h-[34rem] overflow-y-auto` scroller in `TuningConfigPanel` and any
  `max-h`/`overflow-y-auto` in `TrainTestSplitPanel` — the page scrolls.
- Group fields into `<fieldset>` clusters with a `<legend>`: Split → "How to split" /
  "Training window" / "Cross-validation"; Tuning → "Method" / "Budget & safeguards" /
  "<Method> settings" (method-specific cluster only for the chosen method).
- Model list: drop `max-h-80 overflow-y-auto` on the model palette grid.

## Header consolidation

- ONE sticky band: status caption · spine pills (glyph + label; micro-summary under the label
  at `lg+` only) · depth segmented control · Code toggle · Setup with AI · ⋯ overflow
  (Save workflow as template, Clear all — destructive last, red on hover).
- Remove: the separate utility row, the depth-1 helper sentence ("Prefer a head start?…"),
  the inline "Save Workflow as Template" row (now in ⋯).
- Templates: one row `Start from a template ▾` (existing TemplateSelector, collapsed by
  default; applying a template sets depth to Guided, as now).

## Tokens / primitives (match exactly)

`index.css`: `--surface`, `--background`, `--border`, `--border-strong`, `--primary`,
`--primary-hover`, `--on-primary`, `--accent-text`, `--text-primary/secondary/muted/faint`,
`--bg-primary/secondary/tertiary/hover`, `--radius-md 6px`, `--radius-lg 8px`,
`--space-1..12`, `--text-xs 12px / sm 13px / base 14px / lg 18px`, `--font-sans Inter`,
`--font-mono JetBrains Mono`, `--motion-fast/base`, `--ease-standard`. Controls: 32px
(`py-1.5 px-3 text-xs` buttons), inputs `h-8`/`h-9`, cards `rounded-lg border`.
Icons: lucide 14/16/20px stroke icons only.

## Accessibility (unchanged commitments)

Status glyph + ARIA word (never colour alone); spine is a keyboard `tablist`; every icon
button has an accessible name; `prefers-reduced-motion` collapses reveals; closed tiers are
`inert`.

## Test contract

Keep: `data-testid="start-workflow"`, `"cancel-workflow"`, `"recommend-steps"`,
`"quick-check-no-date"`, `"walk-forward-no-date-column"`, `"will-do-line"`,
`"recipe-add"`, `"recipe-duplicate"`, `"recipe-delete"`, `"recipe-preview"`,
`"toolbar-insert-stepgroup"`, `"toolbar-recipe-grid"`, `"toolbar-advanced-formula"`,
`"recipe-studio-rail"`; aria-labels "Start workflow execution", "Cancel workflow execution",
"Open settings for <step>", "Search preprocessing steps", "Add recipe", "Recipes" tablist.
Tests that encode the old four-tab studio / always-mounted Library are updated, and the
update is called out in the commit.
