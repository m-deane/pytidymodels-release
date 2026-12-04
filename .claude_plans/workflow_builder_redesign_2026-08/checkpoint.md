# Workflow Builder "Ledger" redesign — checkpoint

**Last updated:** 2026-08-22 (autopilot session; user authorised full execution of `prompt.md`
with a single "autopilot").
**Status:** Phase 1 (design canvas) and Phase 2 (implementation) both DONE, validated, committed.

## Deliverables

- **Design canvas (Phase 1):** https://claude.ai/code/artifact/64744073-98ec-46ae-b223-6c8a79e3e24b
  ("Workflow Builder Ledger"). Artboards: `Main` (Ledger at Guided depth, Split hatch open),
  `RecipeExpert` (Recipe at Expert — palette + Inspector drawer + BatchMatrix), `Current`
  (reference trace of the old layout), `DirectionStudio` / `DirectionCanvas` (unchosen
  low-fi directions). Working files in `canvas/` (the 2.4 MB seeded
  `workflow-builder-ledger.html` is NOT committed — re-seed from the `.dc.html` files with the
  `/design` helper if needed).
- **Direction decision:** `design_spec.md` (Ledger — sentence + headline row + one hatch per
  section; one-band header; persistent run rail; single-surface Recipe Studio).
- **Implementation (Phase 2):** see the commit on `main` titled
  `feat(dashboard): Ledger redesign of the Workflow Builder`.

## What changed (implementation)

`react-dashboard/frontend/src/`

- `features/workflow/UnifiedWorkflowBuilder.tsx` — 4,262 → ~450 lines; pure composition root.
  The sub-panels were split (mechanically, bodies unchanged) into
  `features/workflow/builder/`: `BuilderHeader`, `TieredSection`, `SectionHeadlines`,
  `sections`, `PlainSpeak`, `RecipeCodeFallback`, `TemplateSelector`, `DataSummary`,
  `ModelManager`, `WorkflowSetConfiguration`, `runExecution`, `StickyRunBar`,
  `ExecutionSection`, `ExportSection`, `TimeDisplays`, `ModelCompatibilityWarnings`, `ids`.
  Back-compat re-exports (`RecipeCodeFallback`, `StickyRunBar`) remain on the root.
- **Header:** one sticky band (`BuilderHeader`) — Required N/3 caption · six-pill spine
  (role=tablist, roving tabindex, status glyph + ARIA word) · Depth segmented control
  (Guided/Standard/Expert, re-enabled; was removed and pinned to Expert) · Code · Setup with AI ·
  ⋯ menu (Save workflow as template, Clear all). Old utility row, helper sentence and inline
  save-template row removed.
- **Sections:** every section (incl. Model, previously pinned at depth 3) is a `TieredSection`
  driven by `builderDepth` (store default 1 = Guided). New `PanelTier` props: `headline`
  (rendered only while the controls tier is hidden) and `revealRequest` (opens the controls
  tier locally — never global depth). Headline rows (`SectionHeadlines.tsx`): Recipe (step
  chips, + Add step, Recommend steps), Model (enable/disable chips, + Add model), Split (train %
  slider, CV switch), Tuning (on/off switch, method select), Execute (fit mode, group column).
  All write through the same store setters as the full panels.
- **Run rail:** `<StickyRunBar />` (undocked, `.run-bar` sticky-bottom CSS already existed) is
  the single run owner at the bottom of the config pane; the docked copy inside
  `WorkflowSetConfiguration` is gone. `WorkflowSetConfiguration` and `ExecutionSection` are
  now `<fieldset>`s (no nested Cards); `ExecutionSection` is promoted out of the tier once a
  run starts so logs are never inert.
- **Recipe Studio** (`features/workflow/recipe/`): the four inner tabs are gone. Toolbar gains
  **+ Add step** opening `StepLibraryPalette.tsx` (role=dialog, hosts the unchanged
  `Library`, Esc/outside-click close, inserting keeps it open, status live region). Formula
  strip with `Configure ▾` disclosure (→ `RecipeConfigPanel`). Pipeline full width; Inspector
  is a right drawer (`lg:grid-cols-[minmax(0,1fr)_22rem]`) on step select. No Code tab (the
  header Code pane is the one code surface). `RecipeStudio` prop: `paletteRequest?: number`.
  `VariableShortlistPanel` collapsed to a header + Show/Hide disclosure.
- **Split / Tuning panels:** inner `max-h`/`overflow-y-auto` scrollers removed (one scroller);
  fields regrouped into `<fieldset>` clusters with legends (Split: How to split /
  Cross-validation / Training window; Tuning: Method / Budget & safeguards / `<Method>`
  settings — only the selected method's knobs are in the DOM). Inner Card titles removed (the
  host section carries the title). `PanelTier`'s reveal track uses `overflow-clip` so sticky
  rails inside panels can pin to the page scroller.
- **ModelManager:** gallery grid no longer has an inner scroller; `paletteRequest` prop opens
  the gallery from the headline.
- **Data summary:** empty state uses the same section shell as the other sections.

## Tests

- New: `unifiedBuilderLedger.test.tsx` (composition smoke at Guided), `builderHeader.test.tsx`,
  `sectionHeadlines.test.tsx`, `PanelTierHeadline.test.tsx`, `splitPanelClusters.test.tsx`,
  `tuningPanelClusters.test.tsx`, `_studioHelpers.tsx`; `recipeStudioSmoke` rewritten for the
  single surface.
- Updated because they encoded the OLD layout (not behaviour): `recipeStudioParity`,
  `recipeStudioStepGroups`, `libraryStickyOverlap`, `recipeLibrarySearch`,
  `recipeFormulaSurfaces`, `variableShortlistPanel` (open palette / Configure / Show first);
  `a11y.test.ts` + `executionTimeEstimateDisplay.test.ts` (source scans re-pointed at
  `builder/BuilderHeader.tsx` / `builder/ExecutionSection.tsx`); `templateStorageMigration`
  imports `__templateStorageInternals` from `templateStore` (its real home).
- E2E: `helpers.ts` gains `openSectionPanel()` and waits for the upload to reach the persisted
  store (fixes a pre-existing cold-backend race in `cancel.spec`); `nodate.spec` opens the
  Split hatch; `recommend.spec` uses the headline "Recommend steps" → palette.
- Results: `vitest run` 1791 passed; only pre-existing failures remain (the 4 Playwright
  specs vitest picks up, and 2 in `aggregateModelStatsNullActuals.test.ts`). `tsc -p
  tsconfig.app.json` clean. `npm run build` OK. Playwright `test:e2e` 4/4 (cold and warm
  backend; run with `PATH="$PWD/../../.venv_dashboard_test/bin:$PATH"`).

## Known follow-ups (not blockers)

- Light-theme pass was not screenshot-verified (the app's theme store overrides a manual
  `data-theme` flip); all new UI uses existing tokens that have light values.
- Header micro-summaries under the pills only show at `2xl`; depth labels collapse to
  initials below `xl` (aria-label carries the full word).
- `preview-orbital/` still imports `UnifiedWorkflowBuilder` lazily — untouched, still works.

## Update — 2026-08-22 (later same day): two more full-fidelity directions added

Per a follow-up "give me 2 additional variants to choose from /design", the `DirectionStudio.dc.html`
and `DirectionCanvas.dc.html` artboards were upgraded IN PLACE (same identity, per the skill's
"keep option names stable" rule) from low-fi wireframes to full-fidelity mockups — same tokens,
icon set and sample data as `Main.dc.html`/`RecipeExpert.dc.html`:

- **Studio** — vertical stepper rail (Data/Recipe/Model/Split/Tuning/Execute, status glyphs),
  the ACTIVE section's full panel fills the stage (no hatch — the wizard shows everything for
  the current step), Previous/Next navigation, and a persistent right context rail (fit-cost
  ledger, Setup with AI, Start-from-template, and a Run block captioned "reachable from any
  step").
- **Canvas** — the recipe pipeline as a large dotted-grid hero stage with step nodes connected
  by arrows, Model/Split/Tuning/Execute reduced to compact left-rail cards, a single right-hand
  details drawer (generic — "Recipe → Lag" breadcrumb, not recipe-only), and the same full-width
  sticky run bar as Ledger/Studio for parity.

Both carry an honest Why/Trade-off strip (same idiom as the original low-fi sketches) and a
"full mockup · vs Ledger (shipped) & <other>" badge instead of "not chosen · low-fi sketch".
`canvas.json` repositioned all 5 artboards (Main, RecipeExpert, DirectionStudio, DirectionCanvas,
Current) with no overlaps and updated the sticky annotations (one now states plainly that Ledger
is already shipped in the codebase; a new one at the top of the Studio/Canvas column explains
what to compare). `_build.py`'s shared `EXTRA_CSS` gained `.vstep`/`.card`/`.node`/`.arrow`/
`.canvasgrid`/`.runbar` classes (additive — doesn't touch existing artboards).

Republish flow note (useful precedent): the first two publish attempts were refused —first
because this session hadn't "viewed" the live artifact yet (fixed by `action: "read"` on the
URL), second because the re-seeded output was byte-identical to the already-refused attempt
(fixed by re-reading again so the system registered the view before resending the same
content). Diffed the extracted live version against the untouched artboards (`Main`,
`RecipeExpert`, `Current`) first and confirmed byte-identical — no drift to merge.

A background review of the two new `.dc.html` files + `canvas.json` (HTML well-formedness, no
leaked `{{}}` holes, no data-props tweaks, icon ids all resolve, no bounding-box overlaps,
honest/differentiated Why-Trade-off copy) came back clean.

Canvas link (same artifact, now with 5 artboards):
https://claude.ai/code/artifact/64744073-98ec-46ae-b223-6c8a79e3e24b

No code changes in this update — design-canvas assets only. The shipped implementation
(Ledger, commit `9c41d41c`) is unchanged.
