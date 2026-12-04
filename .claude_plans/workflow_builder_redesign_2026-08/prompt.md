# Prompt: redesign the React dashboard Workflow Builder layout

Use with `/design` (mockups on a canvas) or as the brief for an implementation pass.

---

Redesign the layout of the React dashboard **Workflow Builder** — the `build` tab of the
`workflow` section, rendered by `react-dashboard/frontend/src/features/workflow/UnifiedWorkflowBuilder.tsx`
(4,262 lines) and the panels it composes. It must keep **every** piece of functionality it has today,
but the page currently reads as an over-complicated, cramped wall of options. The job is intelligent
simplification: expose only what the user needs at each moment, and keep everything else one
deliberate click away — never removed, never buried so it can't be found.

## Match the app, don't invent a new one

Lift exact values from the existing design system before drawing anything:

- Tokens: `react-dashboard/frontend/src/index.css` (122 CSS variables on `<html data-theme>`;
  emerald action palette — `--primary #10b981` dark / `#059669` light, `--accent-text`, slate
  surfaces `--surface`, `--border`, `--bg-primary/secondary/tertiary`, `--text-primary/secondary/muted/faint`).
- Primitives in `src/components/ui/` — `Card`, `Button`, `Badge`, `Input`, `Select`, `Switch`,
  `MultiSelect`, `Modal`, `Tooltip`, `PanelTier`, `ConfigurationPanel`, `CommandPalette`, `RunLedger`.
  Reproduce their anatomy, control heights, radii and type ramp exactly; new UI extends this
  vocabulary. Both light and dark themes must hold.
- The shell: the builder lives inside `<main id="main-content">` (the real scroll root) with the
  app's top nav above it; the sibling `data` tab is `DataUploadSection.tsx`.

## What the page is today (the problem, concretely)

One long single column, in this order:

1. **Sticky two-band header** — a utility row (`Required N/3` caption · Show Code · Setup with AI ·
   Clear All) **plus** a six-pill "spine" stepper (Data · Recipe · Model · Split · Tuning · Execute),
   each pill carrying a status glyph (○ ◐ ✓ 🔒) and a one-line micro-summary.
2. **Workflow Templates** gallery, expanded by default, with category filters and a preview pane.
3. A **Save Workflow as Template** row.
4. **Data Summary** card.
5. Five bordered **section cards**, every one of them fully expanded:
   - **Recipe Configuration** → `VariableShortlistPanel` (versioned predictor shortlists) stacked on
     top of `RecipeStudio`, which is itself a toolbar (recipe tabs, Add/Duplicate/Delete recipe,
     Load template menu, Insert step group menu, Preview/bake) + a two-pane
     `[Library | work panel]` grid, where the Library is an index-rail + scrolling step list
     (`max-h-[60vh]`) and the work panel has **its own four tabs** (Configure · Pipeline · Inspector ·
     Code). `BatchMatrix` (compare preprocessing strategies) sits behind an "advanced" hatch.
   - **Model Configuration** → `ModelManager`: search, category filter, Enable/Disable all, a model
     list where each model expands to engine + parameter editors with per-parameter "tune" toggles.
   - **Train/Test Split & Cross-Validation** → `TrainTestSplitPanel` (1,561 lines): split type
     (percentage / explicit date boundaries / row counts), train/test date pickers, resampling
     method, CV presets, initial/assess/skip/gap windows with units, expanding vs rolling, slice
     count, a CV slice preview chart.
   - **Hyperparameter Tuning** → `TuningConfigPanel` (1,356 lines): enable toggle, method
     (none/grid/random/bayes/race_anova/race_win_loss/sim_anneal/genetic), search effort, primary
     metric, tuning CV folds, max grid size, fit-count safeguards, and method-specific knobs (racing
     burn-in/confidence/margin, annealing cooling/restart, GA population/generations/mutation/
     crossover/elite/selection) — each in 2-column grids, with a fit-cost ledger in a sticky rail
     and a `max-h-[34rem]` inner scroller.
   - **WorkflowSet & Execution** → three stacked sub-panels: `WorkflowSetConfiguration` (name,
     combination mode cross/individual, fit mode standard/nested/global, grouping column, n_jobs,
     seed, and the docked **Run** bar with progress/ETA/cancel/view results),
     `AdvancedConfigSection` (tabs: Metrics picker · Fitting Options — per_group_prep,
     min_group_size, pre_prep_recipes, flatten_folds · Execution — verbose, progress bar, suppress
     warnings), `ExecutionSection` (live log).
6. **Execution History** panel (after first run), then **Export** (results + code export).
7. Optional **Live Code Preview** right pane (50% width, sticky) when Show Code is on; a
   `WorkflowWizard` modal (AI setup, modes A/B/C: describe → formula grid → advanced formula);
   ⌘K `CommandPalette`; a `ForecastPanel` and `ConformalConfig` reachable from related surfaces.

Specific reasons it feels cramped, which the redesign must fix:

- **Nested tabs inside sections inside a page-level stepper** — the Recipe section alone is a
  stepper pill → section card → studio toolbar → two-pane grid → four inner tabs. Three levels of
  navigation for one task.
- **Scroll-within-scroll-within-scroll** — the main scroller contains the Library scroller, the
  Tuning scroller, the execution-log scroller and the Model list, so the wheel keeps getting
  captured by the wrong region.
- **Everything expanded at once.** A three-tier progressive-disclosure system already exists
  (`PanelTier` + `TieredSection`, `builderDepth` 1 Guided / 2 Standard / 3 Expert with local
  "Customise → / Advanced ▸" hatches) but the Depth picker was removed and panels are pinned at
  Expert, so the tiers do nothing. The page is the worst case of a design that had a better case.
- **Duplicated affordances**: Show Code toggle *and* a Code tab in the Recipe studio *and* a
  per-recipe code fallback; "Setup with AI" in the utility row *and* in a helper sentence *and* as
  links inside the Recipe panel; Templates gallery *and* Load-template menu *and* Insert-step-group
  menu *and* Save-as-template row.
- **Header chrome spends ~110px** on two bands before any content; the Templates gallery then
  pushes the actual configuration below the fold on a laptop.
- Dense 2-column grids of small `text-xs` labelled inputs in Split and Tuning with no grouping
  hierarchy — you can't tell which three fields matter from the twenty that don't.

## Design principles for the redesign

1. **One primary decision per section, visible; everything else behind one hatch.** Each section
   should open as a *sentence + the 1–3 controls that matter* (e.g. Split: "80% train, then
   expanding time-series CV · 5 slices of 12 months" with the split slider and CV toggle), with a
   single "Customise" reveal for the full panel. Re-purpose the existing `PanelTier` tiers and
   PlainSpeak sentences (`RecipePlainSpeak`, `ExecutePlainSpeak`, `recipeSummary`/`modelSummary`/
   `splitSummary`/`tuningSummary`) — they already derive from store state.
2. **Defaults are the product.** A user who uploads data, picks an outcome, and accepts every default
   must be able to press Run without opening a single hatch. Make that path visually obvious.
3. **Flatten navigation to two levels max**: the page stepper, and the section content. The Recipe
   studio's inner tabs should become a single surface — pipeline as the canvas, the step Inspector
   as a side panel/drawer that opens on selection, the Library as a searchable insertion menu
   (palette-style) rather than a permanently rendered 60vh list, Configure (outcome/predictors)
   folded into the recipe header.
4. **One scroller.** Kill inner `max-h`/`overflow-y-auto` regions; let the page scroll, or put the
   genuinely long lists (step library, model catalogue) in drawers/popovers that own their scroll.
5. **Consolidate duplicated entry points**: one Code surface (the right pane, section-aware via
   `activeSection`), one AI entry, one Templates entry (gallery collapsed to a single row/button
   unless the workflow is empty), one Save-as-template action in an overflow menu.
6. **Header: one band.** Merge the utility row into the spine — status caption on the left, the
   six pills, actions in a compact overflow on the right. Keep the non-colour status glyphs and
   the tablist/ARIA semantics (`T-a11y`); keep `#section-*` anchors and scroll-spy working.
7. **Sticky summary, not sticky controls.** The Run bar is the only thing that earns a persistent
   position (currently docked inside WorkflowSet config — consider a slim bottom/ right-rail Run
   ledger showing recipes × models × CV = N fits, est. time, and Run/Cancel).
8. **Density with hierarchy.** Group Split and Tuning fields into labelled clusters with one
   headline control each; method-specific tuning knobs appear only for the chosen method; use the
   fit-cost ledger as the feedback loop for "how much am I asking for".
9. **Desktop first, must still work at `md`**: the right Code pane stacks below at `<lg`, as now.
10. Tokens only, no new hues, no gradients, no emoji in UI (the existing status glyphs are lucide
    icons — keep that).

## Hard constraints

- Zero functionality loss. Every control listed above stays reachable and every store setter
  keeps its single write path (`useWorkflowStore`, `RecipeStateContext`, `navigationStore`).
- No new global state just for layout; `builderDepth` + `PanelTier` local hatches are the
  disclosure mechanism — fix and re-expose them rather than adding a parallel one.
- Existing tests keep passing: `src/features/workflow/__tests__/*`,
  `src/components/workflow/__tests__/*` (notably `recipeStudioParity`, `recipeStudioSmoke`,
  `libraryStickyOverlap`, `runCancel`, `variableShortlistPanel`) and the Playwright specs in
  `frontend/e2e/` (`cancel`, `lag`, `nodate`, `recommend`). Where a test encodes the *old*
  layout rather than behaviour, update it and say so.
- Keep the `T-a11y` commitments: status never by colour alone, every icon button has an accessible
  name, keyboard tablist on the stepper, `prefers-reduced-motion` respected.
- Do not touch `preview-orbital/` (a separate shell) or backend routes.

## Deliverable

**Phase 1 — canvas (`/design`):** On one canvas, at 1440×900, show (a) the current layout as a
reference artboard traced from the real components, then (b) 2–3 genuinely different directions,
each named and each with its trade-off stated, e.g.:

- *Ledger* — single column, each section collapsed to a sentence + headline controls, one hatch
  each; fixed right rail holds the fit-cost ledger + Run.
- *Studio* — left stepper rail, one section on screen at a time (wizard-like), next/previous, code
  pane toggled in place.
- *Canvas* — recipe pipeline is the hero; model/split/tuning are compact cards around it, details
  open in a right drawer.

Pick the one you'd recommend and build it fully into `Main.dc.html` for all six sections at the
default state *and* with one section's "Customise" hatch open, so the disclosure model is visible.
Include a second artboard of the Recipe section at Expert depth to prove nothing is lost.

**Phase 2 — implementation (after sign-off):** refactor `UnifiedWorkflowBuilder.tsx` into
`features/workflow/builder/` (header, sections, run rail) and adjust the panels; re-enable the
depth lens; run `npm run test` and `npm run test:e2e`; record decisions in
`.claude_plans/workflow_builder_redesign_2026-08/`.
