# py-tidymodels — TODO / Implementation Backlog

1. update docs, textbooks, guides and commit and push to huggingface
   - ✅ docs/textbook/quickstart synced + on GitHub `main` (`774d6d45`; Sphinx + mkdocs builds green).
   - ✅ HuggingFace **dashboard** deploy SOLVED + hardened (2026-06-19/20). The Space is a curated **Docker
     Space**, not a git mirror; `git push hf-dashboard` is wrong (rejects). Correct path:
     `python react-dashboard/deploy/deploy_to_hf.py` (uploads `py_*/` + backend + **prebuilt** frontend via
     `huggingface_hub`; needs `huggingface-cli login` / `HF_TOKEN`). Hardening this session: HF's free build
     container **OOM-kills** in-Docker `npm run build` (exit 137) → switched to a prebuilt-`dist/` Dockerfile;
     added `--prune` (mirror/delete stale) + `--branch` (staging); un-broke the production Space (purged dead
     `src/three/`). Live: production `main` Space fixed + a public **preview Space** (see the 3D-Orbital item).
   - ✅ **Redeployed 2026-06-23** (post-Recipe-Studio + repo declutter): rebuilt frontend `dist/` locally +
     `python react-dashboard/deploy/deploy_to_hf.py --prune` → `helwyr55/py-tidymodels-dashboard` refreshed with the
     Recipe Studio discoverability redesign + post-merge review fixes + causal-FS/catalog parity. `_assets/` is now
     gitignored, so the relocated design-kit dirs are NOT shipped to the Space.
   - ✅ **Redeployed 2026-07-06** (post dashboard-review-2026-07-02 remediation — see ARCHIVE entry below):
     `origin/main` fast-forwarded `0cad1dc1`→`f8ff0369` (18 commits), local app verified running (backend real
     data + frontend screenshot-confirmed), frontend rebuilt + `python react-dashboard/deploy/deploy_to_hf.py`
     (no `--prune` this round) → Space confirmed **RUNNING** + authenticated content check served the freshly
     built bundle.
   - ⏳ Optional remaining: a docs-corpus deploy to HF (separate from the dashboard) — only if wanted.


_Consolidated 2026-06-07 from four root TODO files (`TODO.md`, `TODO 20260531_1211.md`,
`TODO 20260601.md`, `TODO_20260518.md`); last updated 2026-06-19 (ultra-review 2026-06-10 remediation
complete + dashboard pivot away from the "cinematic" aesthetic toward a front-office-trading direction +
**ultra-review 2026-06-12 reconciled** + **cross-branch/PR/session consolidation 2026-06-19** — see the
reconciliation notes). The dated files were superseded —
their open items are either completed (verified on disk / git) or carried into the **OPEN** section below.
Full sprint detail lives in `.claude_plans/`; per-commit ledgers are in git history._

> **Reconciliation note (2026-06-14):** `ultra_review_2026-06-12.md` (8-agent, all 20 packages) was run on a
> separate branch (`claude/library-ultra-review-prompt-kh0t6w`) that did **not** include the 06-10
> remediation commits, so ~half its high-severity findings overlap with items already fixed on
> `cinematic-reimagine-v2`. Every Critical/High overlap was re-checked against current disk: the Critical
> (dashboard-executor bad kwargs, X1), the impute-family outcome leak, and StepPls supervised registration
> are **already fixed** (left out of OPEN). The verified-still-live remainder is carried into OPEN below.

> **Cross-branch consolidation (2026-06-19):** TODO.md was reconciled across all branches, both open PRs
> (#61 integration, #62 p2-foundation), and the three live worktrees. This integration TODO is the canonical
> **superset** — every other branch's TODO is a strict older subset except `feat/build-execute-wave-b` and the
> older `claude/*` research branches, whose unique open items are folded in below (tagged with provenance).
> Status claims were re-verified against code (10-agent pass): **R2 is fully landed here** (`b508313b`; the
> worktree twin `9446017b` is redundant — no cherry-pick needed), **Build & Execute P2 is complete**
> (`802018aa`/`0c195ae9`/`60eb2935`), and **F10/F16 landed** (`6732de8b`). Every other `[x]` ultra-review-06-12
> fix was spot-checked present on disk.

Active branch: `cinematic-reimagine-v2` (rebased on `origin/main`; open as **PR #60**, MERGEABLE).
The 06-09→13 stream addressed review findings + the dashboard redesign (now superseded by the
institutional/front-office-trading direction) — recorded in the ARCHIVE; the new design direction is the
first **OPEN** item below.

---

## OPEN — actionable backlog

- [x] **Forecast API leftovers (R23)** — `resolve_horizon` turns a phrase such as `"1 year"` into a step count from the training dates (pandas `DateOffset` at the inferred frequency, leap day included). `WorkflowFit.forecast` and `NestedWorkflowFit.forecast` accept `conf_method` (`conformal_default` vs `conformal_split`), `keep_data` (default False), and `arrange_index` (default False). A single `WorkflowFit` has no calibration id and raises on `conf_by_id`. `NestedWorkflowFit` accepts `conf_by_id` only when it equals `group_col`, does not store a calibration id, and forwards a phrase as `h=` so each group counts from its own last date. See `docs/reviews/forecast-api-review.md`.

### R16 — leftovers from the 2025–26 tidymodels delta (2026-10-17)

- [x] **R16** Probability calibration (tailor, and workflows `fit(data_calibration=)`). `add_postprocessor(calibrate="logistic"|"isotonic"|"beta"|"linear", calibration_prop=)` or `fit(data_calibration=)` fits the calibrator on rows the model did not train on. `expected_calibration_error` is in yardstick. See https://workflows.tidymodels.org/reference/add_tailor.html (Data Usage) and https://tailor.tidymodels.org/.
- [x] **R16** Equivocal-zone class adjustment from tailor. `add_postprocessor(threshold=, buffer=)` writes class `equivocal`. Class metrics drop that label and record `attrs["n_equivocal"]`.
- [x] **R16** Parsnip mode `"quantile regression"` (`set_mode`, quantile levels, `hardhat::quantile_pred()`). `quantile_reg()` and `boost_tree(quantile=)` already estimate one quantile. A new mode has to be honored by every engine that branches on `mode`. https://parsnip.tidymodels.org/news/index.html (parsnip 1.3.0).
- [x] **R16** recipes 1.3.0 tidyselect-in-every-argument and `step_dummy(contrasts=)`. Python selectors are callables (`py_recipes/selectors.py`). Do not deprecate `step_select`. https://tidyverse.org/blog/2025/04/recipes-1-3-0/
- [x] **R14** Filtro score objects and the R names `step_predictors_best` / `step_predictors_desirability` are not aliases. The blend itself landed as `step_select_auto` in `py_recipes/recipe.py`. https://important.tidymodels.org/index.html https://filtro.tidymodels.org/
- [x] **R17** `to_sql` scores `linear_reg`, gaussian-identity / binomial-logit / poisson-log `glm`, and sklearn `decision_tree`, plus log, sqrt, arithmetic mutate, raw poly, interact, mode impute, and other. Spark scoring stays out. https://orbital.tidymodels.org/

> **Backlog audit (2026-06-22):** a 37-agent workflow re-verified every open `- [ ]` item against the
> current code/git/disk (6 section auditors → an adversarial refutation pass on every "done" claim). Result of
> the 71 items audited: **15 were already shipped** (checkbox flipped to `[x] ✓ DONE (verified …)` in place — mostly
> dashboard fixes/removals already implemented: GA UI, `/api/recipes/bake`, frequency-aware date-gap + window-unit,
> capped fit-count, progress-bar 100%, conformal-tab + Model-Selection + Stacking removals; plus the
> `step_select_stepwise` / coefficient-stability / EDA-FS / Gas-Demand items); **4 are genuinely partial** (tagged
> `⚠ PARTIAL` inline); **~20 still-open** engineering items and **~20 product/UX decisions** remain (the substantive
> remainder is summarised at the foot of this section). 6 further "done"-looking claims were **refuted** and left open
> (e.g. `Remove forecast-components plot` = hidden from the UI but the file + its snapshot test are retained; `TEST:
> exports`/`TEST: Save` = backend routes tested, the Model-Details UI + dataset-save paths are not).

### 3D "Orbital" dashboard — exploration shipped to a preview Space (2026-06-19→20, ACTIVE)
_A React-Three-Fiber 3D design exploration driven this session. NOTE the tension with the `dashboard-design-taste`
memory ("too themed" cinematic was rejected) — the user explicitly drove this 3D direction; treat it as an
exploration to JUDGE, not yet a committed pivot. Built on branch `studio-3d-variants`; live on the **public
preview Space** `helwyr55/py-tidymodels-dashboard-preview` (`…hf.space/orbital-app` + `/studio-3d`). Production
Space + the classic app at `/` are untouched. Memory: `studio-3d-variants-2026-06-19`._
- [x] `/studio-3d` — 3 standalone interactive R3F hero concepts (Orbital planet / Lattice relief manifold /
      Specimen turntable): drag-orbit, fog/shadows, reduced-motion-safe, no external assets/postprocessing
      (`e4be367d`→`abe97941`).
- [x] `/orbital-app` — the Orbital language applied to the REAL dashboard: a reimagined "Flight Deck" nav hosting
      all 10 real feature tabs UNCHANGED + planet backdrop, then **3 end-to-end variations** (Mission Control /
      Spatial Hub / Ambient+Chrome), reviewed + refined (`30fd41e6`, `c7e8c464`, `885830e8`).
- [x] **6-theme system** (emerald/light/amber/indigo/mono + **Ayu Owl** — carbon-navy + gold, ported from
      `_assets/ayu-carbon-owl`, `3ab1383b`; cross-product, re-themes the real tabs too) + global **⌘K command
      palette** + **WorkflowPipeline** (Data→Recipe→Model→Split→Tune→Execute→Results, real state) + **ResultsGlance**
      (`c5099954`).
- [x] **Converge to ONE style — DONE 2026-06-20 (`1c4065c3`): chose "Spatial Hub".** /orbital-app now renders
      Spatial Hub directly (home/overview launchpad → focused dives), keeping the 5-theme system + ⌘K palette +
      WorkflowPipeline + ResultsGlance; Mission Control + Ambient retired (git-recoverable). Live on the preview Space.
- [x] **Spatial Hub = DEFAULT + dashboard polish — DONE 2026-06-21/22 (`86ca4733`→`6ea60908`, 14 commits, 1306 tests, build green).**
      - **Spatial Hub promoted to the DEFAULT shell** (`86ca4733`): `/` (and the `/orbital-app` alias) render Spatial
        Hub; classic is opt-in via `/classic|/workflow|/dashboard|/exploration` ("Spatial Hub" link in classic header,
        "Classic" link in the Hub). Deleted the studio-3d previews (`src/variants/`) + dead `preview-orbital/shell/`.
      - **Theme-aware 3D scene** (`86ca4733`): the R3F planet reads per-palette CSS tokens via getComputedStyle and
        re-themes (was emerald in every palette) — amber→gold, night-owl→blue, etc.
      - **Palette system → 5 curated palettes** (`86ca4733`, `6040f40c`): Ayu Emerald (default; carbon-navy + emerald +
        gold), Ayu Owl (reinstated gold), Light, Mono, Night Owl (revised to dark clean blues). Removed amber/indigo;
        coerce-migration for removed ids + main.tsx anti-flash.
      - **Classic dashboard palette picker** (`6040f40c`): replaced the light/dark toggle with `PaletteMenu`; the whole
        classic UI re-themes via `useAppPalette` (data-orbital-theme on <html> + isDark→plotly sync).
      - **Chart theming — the keystone, DONE** (`6ea60908`): `charts/plotlyTheme.ts` bridge (live palette tokens →
        Plotly layout) injected via SafePlot + swept ~38 chart files; charts follow all 5 palettes — VERIFIED in Light
        mode. 27 chart snapshots updated. (6-agent workflow.)
      - **Review-batch fixes** (`01e03fea`): removed Auto-Build + "Recommended for your data" rail + redundant Formula
        box; fixed empty Target dropdown (parsedData stripped on persist → columnRoles fallback); Model Details (dup
        formula removed, new Coefficients Table, SHAP-by-date + bigger labels + moved dependence filter, prediction
        intervals filtered to the active group); leaderboard conditional formatting + CV metrics restored; Reports
        group filter; Reconcile autopopulate. Builder: default resampling → walk-forward (`86ca4733`); clearer
        "Customise" pill (`64664785`); one-click Reload-data recovery (`e40127a6`); run trigger → top of Execution
        panel + browse-before-apply templates + Execution History own panel (`3b6f6f26`).
- [x] **Theme refinements — gold toggle + Night Owl → Cobalt — DONE 2026-06-22 (`4ca741fc`, `c437c794`, `0e0e498d`).**
      - **"Gold highlights" toggle** (`4ca741fc`): opt-in `data-gold-highlights` overlay that re-skins the accent +
        scene-highlight tokens of the dark non-gold palettes (Ayu Emerald / Mono / Night Owl) to Ayu Owl's gold,
        keeping each palette's surfaces/text/status/series. Shared `GoldHighlightToggle` in the Hub header + classic
        `PaletteMenu` (self-hides off the supported palettes); mirrored pre-paint in the main.tsx anti-flash. Gold
        #ffcc66 reads AA on all three dark surfaces; the compound selector (0,2,0) outranks the base palette block.
      - **Night Owl → Cobalt** (`c437c794`→`0e0e498d`): the canonical Night Owl accent (`#82aaff`) read periwinkle/
        violet. A 4-agent workflow designed four AA-verified clean-blue variants (Teal / Cobalt / Azure / Steel) on the
        navy chassis; shipped them as selectable palettes for side-by-side comparison (screenshots), then adopted
        **Cobalt `#3b8eff`** (user pick) as the single Night Owl + retired the rest (switcher back to 5). Cobalt is
        dead-centre blue — no green pull (the off-teal move) and no red-channel violet drift; accent-text #7ab4ff =
        5.44:1 / on-primary 5.67:1 (AA). Comparison-time picks fold into `nightowl` via `coerceTheme` + the anti-flash
        guard so no one is reset to default. tsc + eslint clean; 1306 frontend tests green.
- [ ] **Promote Spatial Hub to the PRODUCTION Space — HELD for explicit go-ahead.** `/` is Spatial Hub by default in
      the CODE (committed, live on local dev); the production HF Space `/` still serves classic. Promoting = redeploy
      the branch to production (destructive swap; best AFTER the a11y/perf polish). _Verified 2026-07-07: the Night
      Owl Cobalt commits (`c437c794`/`0e0e498d`) are already ancestors of `origin/main` — the "2 ahead" push claim
      below was stale, nothing left to push for that work._ Still pending: redeploy the **preview** Space (several
      commits behind: a11y, responsive, data-3D ribbon, gold toggle, Night Owl Cobalt).
- [x] **Chart theming — DONE (`6ea60908`)** — see the consolidated entry above.
- [x] **Contrast + a11y audit — DONE 2026-06-22 (`a0f73f00`, `19f47019`).** Deterministic WCAG check across all 5
      palettes: all text/accent/status/series/header pass AA, focus ring 5.1–12.3:1; bumped `--border-strong` to
      3.1:1 (1.4.11) + light `--success` to 4.9:1-as-text. axe scan → fixed 20 nameless selects (central Select
      aria-label fallback) + migrated ~63 components' raw Tailwind semantic colours → design tokens (broke contrast
      in light mode + ignored the palette). **axe now reports 0 violations** on the Exploration view in Light + Night
      Owl, Spatial Hub already clean. (Remaining a11y depth: a full screen-reader pass on every tab.)
- [x] **Performance budget — baseline DONE 2026-06-22.** Measured the PRODUCTION build (vite preview + Playwright):
      default Spatial Hub FCP **892ms** / classic FCP **564ms**; only ~503KB / 241KB of JS around first paint, and
      NEITHER the plotly (~10MB) NOR three.js chunks load before FCP — they are React.lazy + Suspense (planet loads
      after the shell paints; plotly only on first chart view). The "3D never blocks first paint" guarantee holds.
      Optional follow-up: shrink the 10MB plotly chunk (plotly-basic / custom bundle) + a full Lighthouse score.
- [x] **Responsive / mobile — DONE 2026-06-22.** Mobile-overflow swept at 360/390px across the key routes (Spatial
      Hub, /workflow/data, /workflow/build, ?recipe=studio, /classic, /exploration) + tablet (820px): all clean. One
      breakage found + fixed — the Spatial-Hub header overflowed (the 5-name ThemeSwitcher); now collapses to
      swatch-only chips below `sm` (names kept for screen readers via aria-label + title). Layouts otherwise stack via
      responsive grids. (Optional: per-tab chart/table polish on phones once a run is loaded.)
- [ ] **Data-driven 3D — not present in this checkout.** This was previously marked done (first increment via
      `useSceneSeries` + `DataRing`, commit `d42d1445`), but neither symbol exists anywhere under `frontend/src` —
      the planet is still decorative/telemetry-only, not driven by the loaded series. Needs re-implementing (or the
      commit re-applying) before the "forecasts as arcs + per-model result markers" follow-up can start.  ← NEXT
- [ ] **Run orchestration from the shell** — a global Run that triggers execution with live pipeline progress
      feeding the planet + ResultsGlance (close the upload→build→run→compare loop without diving into tabs).
- [ ] **E2E + judge panel** — Playwright tests for the core journey per variation + a scored design/UX judge pass.

### Library — recipes
- [x] **`step_remove_original_predictors()` — DONE 2026-06-22 (`1c8d37c9`, 6 tests).** Drops the original predictor
      columns after engineering (keeps lags/rolling + outcome + datetime index + group/categorical), via the original
      columns Recipe.prep stamps on `data.attrs['_original_columns']`. Params `keep`/`numeric_only`. Wired into the
      recipe API + MCP catalog + dashboard (Row Operations); backend dispatches it generically.
- [x] **G2 — `step_naomit` empty-bake guard — DONE (PR #75 follow-up commit).** `PreparedStepNaOmit.bake()` now
      emits a loud `UserWarning` when it removes *every* row (empty baked frame) instead of silently corrupting
      fitting/metrics and making transform variants look metrically identical; `error_on_empty=True` raises
      `ValueError` instead, and `min_rows=N` warns on near-empty degenerate folds. Threaded through
      `recipe.step_naomit(min_rows=, error_on_empty=)`; also fires at `prep()` time. 13 tests
      (`tests/test_recipes/test_naomit_empty_guard.py`). Defaults backward-compatible; `filterwarnings=["default"]`.

### Recipe-step + Workflow-Builder LAYOUT — review + staged implementation (2026-06-20, ACTIVE)
_4-lens read-only review (recipe-config / builder-stepper / progressive-disclosure / best-in-class patterns) →
synthesis. Diagnosis: modal palette⟷pipeline swap (no co-visibility), invisible pipeline grammar, overloaded
step cards, no completeness in the stepper + buried Run, wasted wide canvas + depth that dies at the panel. The
project already owns the ingredients (stage model, recommendation engine, PanelTier, getCappedFitInfo, run scrim,
reorder path) — it's spatial re-orchestration, not new logic. Improves the Build tab in BOTH the classic app and
Spatial Hub. Don't big-bang the 6.1k-line monolith — carve opportunistically; keep ↑↓ reorder as the canonical a11y path._
- [x] **Stage 1 (the three S's) — DONE (`dfb08235`, 1302 tests pass).** Recipe **stage bands** (canonical
      PIPELINE_STAGES, amber out-of-order, Expert-only empty-stage drops); **faceted library** (FS 47 sub-grouped +
      All/For-data/Leak-safe facets, StepDefinition.subgroup); **spine completeness** (per-pill status glyphs +
      summaries, Required-rail folded in, utilities lifted to a row).
- [x] **Stage 2 (the Mediums) — DONE 2026-06-21 (`304ec75e`, 1302 tests pass).** #4 CV→Split relocation +
      two-column Split/Tuning interiors (controls|preview at width≥880 & depth≥2, new useContainerWidth hook, F10
      walk-forward mirror preserved); #5 persistent sticky Run Bar (extracted single-owner useRunExecution hook +
      StickyRunBar, M3 crossfade + CT-1 'Will do' reused verbatim, ExecutionSection slimmed); #6-compact dense
      rows + dissolved the duplicate column selector; #8 depth-aware panel bodies (builderDepth threaded).
- [x] **Stage 3 (the Larges) — DONE 2026-06-21 (`90c05cb0`→`50767fbc`, 1306 tests pass).** Shipped behind a
      `?recipe=studio` URL flag (+ a Classic|Studio toggle on the Recipe tabs row) so the new layout ships
      ALONGSIDE the untouched classic builder for live A/B comparison — never a big-bang. Phased, opportunistic:
      - **Phase 0** (`90c05cb0`): carve `isLeakSensitiveStep`/`StepColumnSelector`/`StepFacet` into the leaf
        `recipe/stepHelpers.tsx`; fixed zone prop contract `recipe/types.ts`; shared `recipe/useRecipeState.ts`
        (stage-band plan + stage-aware insert + recommendations) + `recipe/useRecipeLayout.ts` (the flag).
      - **Phase 0.6** (`44fdc8ba`, #10): extract the presentation helpers (`formatColumnsChip`,
        `summariseStepParams`, `leakVerdictFor`, `bandLabel`, `groupStepsBySubgroup`, `STEP_FACETS`,
        `StepParamField`) into the leaf `recipe/stepPresentation.tsx` + `recipe/RecipeStateContext.tsx`
        (one shared state instance for all zones) — the cycle-free prerequisite for the zones.
      - **Zones + shell** (`cef7efb5`, #7+#9, 3 parallel agents + synthesis): always-visible faceted
        **Library** ▸ stage-banded **PipelineCanvas** (P1-8 reorder, ST3 bands, #6 compact summary, QW1 inline
        leak selector — selecting a step routes the editor to the Inspector so the list NEVER reflows) ▸ docked
        **Inspector** (presets, the single live Columns selector, Core|Advanced params). **RecipeStudio** shell:
        responsive 3-col grid (sticky rail lg+, bottom-sheet below lg); **#9** the right rail shows the Inspector
        OR LiveCodePreview, mutually exclusive, via a slim Show-code toggle (no abrupt 50/50 split).
      - **Smoke guard** (`03a9afbe`): 4 tests pinning flag-gating + zones render + selection→Inspector + code ledger.
      - **Deployed + cutover-verified LIVE** on the public preview Space `helwyr55/py-tidymodels-dashboard-preview`
        (builder → toggle **Studio (new)**, or `?recipe=studio`). New studio chunk `UnifiedWorkflowBuilder-Bxa6d2GF.js`
        serves HTTP 200; the container stuck on the old build → fixed with `pause()→restart()` (the known HF cutover
        gotcha, memory `studio-3d-variants-2026-06-19`). Build is slow (~25 min — pip-installs the full ML stack in-image).
      - Also runs locally: `react-dashboard/backend` (uvicorn :8000) + `react-dashboard/frontend` (vite :5173, HMR
        serves the live studio source) → http://localhost:5173 → Build → Recipe → **Studio (new)**.
      - Classic builder + production app at `/` untouched. Invariants preserved: F-01/M3/QW1/CT-1/F10/P1-8.
      - Pushed to GitHub origin + **merged to `main` via PR #63** (`5437bf58`) on 2026-06-23.
- [x] **Studio discoverability redesign + post-merge review — DONE 2026-06-23 (merged `main` via PR #63 `5437bf58`,
      commit `f6d6664e`; review follow-ups merged `main` via **PR #64** (`6a2a40cf`)).**
      User-driven iteration on the live `?recipe=studio` Library: **removed the All/For-data/Leak-safe facet filter**
      from BOTH the studio Library and the classic palette (and deleted `STEP_FACETS`/`StepFacetMeta`/`StepFacet`) —
      the per-card leak-safety glyph is retained; **Library rebuilt** as a sticky category index-rail + one continuous
      scroll list with **one step per row** (full name + 2-line description, no truncation), recently-used strip,
      `/`-to-search; **pipeline panel narrowed ~30%** (grid `1.3fr|1.0fr|1.1fr`) to give the Library room;
      **multi-select step groups** in the PipelineCanvas → save/insert as `{type:'step-group'}` templates (unified
      `py-tidymodels-templates` store, fresh ids on insert); **toolbar surfacing** of the existing Advanced-Formula
      (interactions/polynomials/leave-one-out) + Formula-grid builders + Save-as-template. **Post-merge multi-agent
      review** (35 agents, 5 lenses, adversarially verified): **0 Critical / 0 High**, 4 Medium + Lows. Follow-ups
      fixed + verified (tsc clean, 138/138 frontend tests): Cmd/Ctrl-K focus-war removed (the Command Palette owns the
      chord); Insert-step-group menu given WAI-ARIA focus management; PipelineCanvas header + toolbar wrap at the
      narrower width; orphaned `recommendedStepIds` fetch deleted; scroll-spy reset; `step_outlier` `remove`-strategy
      leakage-guard test (rides with the uncommitted recipeSteps parity pair).
- [x] **Studio tabbed work panel + recipe switcher; builder declutter — DONE 2026-06-23 (commit `85cbbb1c`,
      branch `feat/recipe-studio-tabs-and-model-panel`; local — not yet pushed/PR'd; 1336/1336 frontend tests).**
      Recipe Studio: **recipe switcher** (a tab per recipe + Add) in the toolbar — add/switch recipes without leaving
      the Studio (surfaces `recipes[]` / `setSelectedRecipeId` / `addRecipe`); **Pipeline + Inspector + Code merged
      into ONE tabbed panel** (2-zone layout `Library | tabbed panel`; selecting a step → Inspector tab; the old
      Show-code toggle became the Code tab; PipelineCanvas stays mounted across tabs so multi-select state survives).
      Workflow builder: **templates panel auto-hidden on open** (`showTemplates` defaults closed); **Guided/Standard/
      Expert depth picker removed**; the **Model Configuration section always shows the model LIST** (its
      `TieredSection` pinned to full depth) while each model's PARAMETER config stays collapsed (ModelManager reads the
      global depth, default 1) — "show the models, not their configs". The global depth default stays 1 (the
      everything-Expert experiment was reverted; only the model section is pinned). Verified: all **167** catalog
      steps render in the Studio Library (every step maps to one of the 11 categories — zero orphans); **formula grid
      combinations** work end-to-end (combination / interactions+polynomials / positional modes via
      `/api/formula/generate`).

### Dashboard visual redesign — institutional / front-office-trading direction (ACTIVE)
_User taste (memory `dashboard-design-taste`, 2026-06-13): the metaphor-themed "cinematic" concepts read
as **"too themed."** The dashboard is a serious all-day quant/analyst tool — anchor design to real
institutional exemplars (Bloomberg Terminal, Refinitiv Eikon, FactSet, TradingView, sell-side quant
research, bank risk/PnL), lead with typographic rigor (tabular numerals), colorblind-safe up/down color,
panel density, and restrained/data-justified motion._
- [ ] **Pick + execute a front-office-trading concept.** Two design-exploration rounds ran 2026-06-13:
      round 1 (Observatory, Press, Biome, Flightdeck, Foil) — all **rejected as too themed**; round 2
      "pro" (Terminal, Desk, Tape, Quant, Risk) — front-office-trading framings. _The exploration scratch
      dirs (`.claude_plans/design_exploration*_2026-06-13/`, gitignored HTML mockups) are no longer in the
      working tree — only the distilled conclusions in the `dashboard-design-taste` memory survive; the
      mockups would need regenerating if wanted._
- [x] Interim state already shipped on `cinematic-reimagine-v2` (commit `7b15958c`): the R3F/WebGL 3D  ✓ DONE (verified 2026-06-22 audit — already shipped)
      backdrop was **replaced with a static SVG `ContourBackdrop`** (`src/three/` fully removed; `src/motion/`
      GSAP/Lenis retained, tied to content scroll/reveal). This is the restrained base to build the
      institutional redesign on top of — not the final design.
- [ ] Retire remaining "cinematic"/metaphor framing (naming, `VERNIER`/"Calibrated Bench" labels, emerald  ⚠ PARTIAL (2026-06-22 audit): ContourBackdrop shipped + src/three removed; VERNIER / Calibrated-Bench labels remain — gated on choosing an institutional concept
      "instrument" chrome) in favor of institutional neutrality once a concept is chosen.
- [x] **Workflow-builder page — taste/UX review + implementation (2026-06-14).** Multi-agent review of the
      Data + Build & Execute routes (taste MCP anti-slop guardrails + documented institutional taste; 24
      findings, 3C/7H/9M/5L) → full file-partitioned implementation on branch
      `impl/workflow-builder-review-2026-06-14` (commit `a1e416df`), **adversarially audited (31/31 satisfied)** with the build/test
      gate **green (1130 tests / 80 files, zero regressions)**. Criticals: stepper scroll-spy re-bound to
      `#main-content` (was dead); Show-Code split responsive (was 390px overflow); Setup-with-AI drawer wired to
      `useDialogA11y` (focus trap + Escape). Also: fonts now load (Inter/JetBrains Mono); `Setup N/5` meter with
      `progressbar` role derived from live state (was unlabelled stale 60%); `--primary`/`--on-primary` token
      discipline on chips/CTAs; neutral kicker replaced the engraved "PLATE 0N" eyebrow; manual stack behind a
      disclosure + audience signposting; FormulaBuilder surfaced as a 3rd wizard mode; DataTable a11y; dtype hues
      → `--series` tokens; Card header unified. Detail: `.claude_plans/workflow_builder_review_2026-06-14/`
      (REVIEW.md + IMPLEMENTATION.md, gitignored — git history holds per-commit detail). Refreshed + verified
      live in the local dev app on 2026-06-14 (build route renders cleanly, no console errors).
- [x] **Build & Execute — taste/UX reimagination + P0–P2 implementation (2026-06-14, AUTOPILOT — P0/P1/P2 COMPLETE).**
      Goes *past* the 24-fix review above: a 5-panel source-grounded audit (Recipe/Model/Split/Tuning/Execute)
      → 3 reimagination concepts (Novice-First / Quant Terminal / Adaptive, judged A 21 · B 16 · C 23 / 25) →
      unified spec **"The Adaptive Instrument"** (adaptive depth = terminal intensity; Concept B's `⌘.` mode axis
      folded into Concept C's depth lens; zero-loss made structural). Spec + 3 concepts + 5 panel docs +
      synthesis: `.claude_plans/build-execute-review-2026-06-14/` (`FINAL_design_spec.md`, gitignored).
      Roadmap = 24 items across P0/P1/P2.
      - [x] **P0 — token/primitive/default sweep (committed `8e70a0c0`; 8 files; build green; 0 new lint
            errors).** 7-hue Tuning rainbow + Split's ~22 raw hues + formula-preview gray-50 + ProgressBar/Spinner
            raw hues → semantic tokens (+ reduced-motion shimmer); `tuningMethod` default `grid`→`none`;
            AdvancedConfigSection collapsed-by-default; reactive model-count badge; tabular-nums.
      - [x] **P1 — leverage fixes + grafts (committed `2f1b204e`; build green tsc+vite; 1131/1131 tests; 0 new
            lint errors).** Leak-safe `all_numeric_predictors` as the first column-selector option (the #1
            correctness footgun); new shared `<RunLedger>` cost strip + `<GuidedEmptyState>`; Split plain-language
            choice tiles + promoted CV preview + wired help; Tuning Fast/Balanced/Thorough effort tiers + GA
            collapse; single dominant Start CTA + mechanically-derived "Will do" line + themed-Modal confirms; the
            Ignition completion flare; cross-panel nav buttons. (P1-9 repo-wide raw-hue lint rule deferred.)
      - [x] **P2 — structural (DONE 2026-06-14 — `802018aa` Phase 1 + `0c195ae9` Phase 2 "P2 complete" +
            `60eb2935` follow-ups; vitest 1169 pass).** `builderDepth` depth-lens + `<PanelTier>` shell, ⌘K
            command spine (`CommandPalette.tsx`), Batch Matrix (`BatchMatrix.tsx`), CVSelector retired
            (deleted), two-way Code Ledger (`codeLedgerParser.ts` + `LiveCodePreview.tsx`), PlainSpeak plan
            (`buildExpressPlan.ts`).
- [ ] **Merge / retire `feat/build-execute-wave-b`** — the parallel Wave A/B branch (the depth-dial "one
      object, three depths" framing of the same Build & Execute work). Reconcile against the Adaptive Instrument
      (canonical), graft anything unique, then `git worktree remove …/py-tidymodels-waveB` and delete the branch.
      (Folded from `feat/build-execute-wave-b` 2026-06-19.)
- [ ] **Wave-C accelerators (residual).** Most of the original Wave-C list already shipped via the Adaptive
      Instrument P2 + `6732de8b`: ⌘K command spine, Batch Matrix, two-way code↔config Code Ledger, **F10**
      (single CV source — `slices` vs `cvFolds`, DONE `6732de8b`) and **F16** (unify the two template
      `localStorage` keys, DONE `6732de8b`). _Remaining:_ raw-config / raw-formula editors, preset bundles,
      keyboard-nav polish. (Folded from `feat/build-execute-wave-b` 2026-06-19.)
- [ ] **Color-discipline sweep (deferred — now partially done).** Taste verdict flagged ~97 raw
      `bg-emerald-*` fills bypassing `--primary`. The workflow-builder page's flagged instances + the 5 Build &
      Execute panels + the shared `ProgressBar`/`Spinner` primitives are now tokenised (P0 `8e70a0c0`, P1
      `2f1b204e`). Systemic remainder lives in the rest of the frontend (`DataTable` sort icons/focus ring,
      `LiveCodePreview`/`FormulaBuilder` active states, non-builder components) — the repo-wide raw-hue lint rule
      (P1-9) that locks it in is deferred until that full-frontend sweep lands.

### Ultra-review 2026-06-12 — verified-still-live findings (reconciled 2026-06-14)
_Source: `.claude_plans/ultra_review_2026-06-12.md`. `✓live` = re-checked against current disk on 2026-06-14;
`(rev)` = review-reported, not yet independently disk-confirmed. The Critical (X1 dashboard-executor kwargs),
the 7-step impute-family outcome leak, and StepPls supervised registration were verified **already fixed** and
are intentionally omitted._

> **REMEDIATION STATUS (2026-06-14):** 12 findings fixed + regression-tested across two agent waves —
> commit `2170f3a1` (B1, §6.1 non-impute leak, W3, F2, F3, X2, X3 + R2 recipes-side) and a second commit
> (F5, B3, B4, X4, X5). Each carries a new regression test; per-agent checkpoints in
> `.claude_plans/p0_remediation_2026-06-14/`. **Remaining open:** the architecture block (A1 / god-file
> splits — schedule) and the CLAUDE.md doc-drift roll-up. _Done since:_ W1/W2 (`7dca893f`), engine
> column-drift (`98e6e04f`), W5/W6/B2/B5/F1 (`6f4e704d`), W7/W9 (`29d6d3a9`), and **R2 workflows-side**
> (landed on this integration branch as `b508313b`; the worktree twin `9446017b` on
> `autopilot/correctness-arch-2026-06-14` is now redundant — no cherry-pick needed). _Architecture deferred:
> it collides with a concurrent session actively editing `model_spec.py`/
> `workflow.py` (the frequency-adaptive default-params feature); do not split those files in parallel._

**Correctness / silent-wrong-answer (do first):**
- [x] **[High · B1] PyMC engines return `stats` in wide format** (columns `rmse`/`mae`/… instead of long
      `metric`/`value`) — every Bayesian `extract_outputs()` warns; `model_comparison_cb.py:490` crashes on
      `stats['metric']`. `✓live` `py_bayes/engines/pymc_linear_reg.py:705-731` + 3 siblings (pymc_poisson,
      pymc_hierarchical, pymc_logistic). Mechanical melt-to-long, 4 files.
- [x] **[High · §6.1] ~11 non-impute recipe steps still default columns to all-numeric *including the
      outcome*** (the 7-imputer family was fixed in 06-10; these were not). `✓live` verified: StepStationary
      (`timeseries_transformations.py:344-352`) and StepVMD (`vmd.py:215-221`) default to `select_dtypes(number)`
      with no `resolve_step_columns`. Also flagged: StepWinsorizer/StepOutlierTrimmer (`feature_engine_steps.py:
      266-267,424-425` — OutlierTrimmer **drops rows by target value at bake**), StepDeseasonalize/StepDetrend
      (`timeseries_transformations.py:605-606,873-874`), and Medium/Low: CleanAnomalies, BreakpointDummies,
      SelectPsi, SelectVarianceThreshold/Stationary/Seasonal, FilterMissing, IndicateNa, Dummy. Fix: route Group C
      defaults through `resolve_step_columns()` + add a policy test asserting the outcome is excluded for every step.
- [x] **[High · W3] `NestedWorkflowFit.conformal_predict` bypasses recipe baking** — `✓live`
      `py_workflows/workflow.py:3164` still calls `group_fit.fit.conformal_predict(...)` (the ModelFit) with raw
      un-baked data; silently wrong intervals for shape-preserving recipes (e.g. `step_normalize`). Fix: call
      `group_fit.conformal_predict(...)` (the WorkflowFit method).
- [x] **[High · R2] Univariate selector fallback now fires in `fit_nested`** — recipes-side loud zero-column
      warn (`2170f3a1`) + **workflows-side outcome-name threading DONE in `b508313b`** (landed directly on this
      integration branch; the worktree twin `9446017b` on `autopilot/correctness-arch-2026-06-14` is redundant). New
      `Workflow._is_univariate_numeric()` keeps the outcome present during per-group / global recipe prep+bake at
      all three sites, so univariate nested TS fits build autoregressive lag/rolling features from the outcome
      (was `PreparedStepLag columns=[]` → group-fit crash "at least one array or dtype is required"); multivariate
      fits still exclude the outcome (leak protection intact). 10 new tests
      (`tests/test_workflows/test_nested_univariate_fallback.py`), 170 `test_workflows` pass, 0 regressions.
- [x] **[Med/High · F2] Stratified `vfold_cv` confuses index labels with positions** — `✓live`
      `py_rsample/vfold_cv.py:286` collects `.index.tolist()` but `RSplit.training()` consumes positionally via
      `.iloc`; silently wrong rows on non-RangeIndex data. Fix: `np.where(strata.values == value)[0]`.
- [x] **[High · W1] Racing tuners statistically invalid** — single-element resample lists re-enumerate folds → all
      post-burn-in folds labeled `"Fold01"`, mis-specifying the ANOVA blocking factor / discarding win-loss obs.
      `(rev)` `py_tune/tune_race_anova.py:220`, `tune_race_win_loss.py:225`, `racing.py:280,396-398`.
- [x] **[High · W2] `WorkflowSet.fit_nested_resamples(flatten_folds=True)` broken end-to-end** — default
      `metric_set(...)` not iterable → every fold fails (warnings + empty results); wide metrics `collect_metrics()`
      can't read. `(rev)` `py_workflowsets/workflowset.py:1905,2208-2216,3826`. Suggests zero test coverage.
- [x] **[Med · F3] `initial_time_split` negative-lag bypasses validation** → train/test overlap leakage. `✓live`
      `py_rsample/initial_split.py:354` (int branch sets `lag_rows = lag` with no `>= 0` guard; only the
      `date_column` branch validates). Fix: validate `lag_rows >= 0` after resolution.
- [x] **[Med · F5] `metric_set(interval_width)` silently returns a wrong number** — signature mismatch binds
      `lower=truth, upper=estimate`, returns `mean(estimate − truth)` mislabeled. `(rev)` `py_yardstick/metrics.py:1740,1871`.
- [x] **[Med · B3] `NestedWorkflowFit.reconcile()` substring-matches group names** — `"S1" in "East/S11"` →
      coherent-but-wrong reconciliations. `(rev)` `py_workflows/workflow.py:3931-3937`. Use exact last-segment match.
- [x] **[Med · B4] py_stacks meta-target falls back to the first unrecognized column** → `.fold`/`date`/`residual`
      silently becomes the meta-learner target; no cross-candidate row alignment (positional stacking). `(rev)`
      `py_stacks/stacks.py:341-351`.

**Loud-failure / import & contract hygiene:**
- [x] **[High · X2] `import py_visualize` crashes on base installs** — `✓live` top-level `from .dash.app import …`
      in `py_visualize/__init__.py:13` pulls `dash`/`dash_bootstrap_components` (only in the `[dashboard]` extra) →
      `plot_forecast`/`plot_residuals` unimportable without the extra. Lazy-import dash inside `create_dashboard`.
- [x] **[High · X3] py_mlflow registry evaluates against the wrong column** — `✓live` `py_mlflow/registry.py:437-447`
      probes nonexistent `blueprint.outcome_name` (role lives in `blueprint.roles["outcome"]`) → falls back to first
      column = the **date** for TS data; `compare_model_versions` computes RMSE of predictions vs dates.
- [x] **[Med · X4] py_story `StorySet` performance comparison never renders** — assumes wide stats
      (`stats['rsq']`/`stats['rmse']`) against the long contract → section silently omitted for every model set.
      `(rev)` `py_story/story.py:1559-1584`.
- [x] **[Med · X5] py_visualize dash partial-residuals crashes on PyMC coefficients** — unguarded
      `coefficients['variable']`/`['coefficient']`. `(rev)` `py_visualize/dash/utils/data_processing.py:483-487`
      (line 762 of the same file already handles both conventions — apply the shim).
- [x] **[Med] Engine column-drift cleanups** `(rev)`: glm/robust now emit canonical `ci_0.025`/`ci_0.975`
      (was `conf_low`/`conf_high` → blank CIs downstream); varmax stats lack rmse/mae/r² → dropped from
      `rank_results`; bayesian_ridge/huber
      outputs miss `group`/`model_group_name`; MARS coefficients have no `variable` column (UserWarning each extract).
- [x] **[Med] Other orchestration findings (W5/W6/B2/B5/F1 DONE 2026-06-14):** W5 `fit_global_resamples` now
      honours the user's `metrics` arg; W6 `WorkflowSet.tune_grid` worker now try/excepts (one failure no longer
      crashes the set — covered by regression, dedicated test deferred); B2 SHAP on Bayesian fits now raises a clean
      `NotImplementedError` (was opaque AttributeError — `fit.engine` is `None` for Bayesian so the raw-path guard
      never fired); B5 `fit_backtests` now uses `VintageCV.date_col` (was hardcoded `"date"`); F1 `forge()` no longer
      over-requires unused categoricals (`mold._extract_factor_levels` intersects with the design matrix).
- [x] **[Med] Remaining orchestration (W7/W9 DONE 2026-06-14, `29d6d3a9`):** W7 row-alignment gaps +
      TS-horizon comparison; W9 nested-resamples `autoplot` now respects metric direction (no longer plots the
      worst models as "Top N"). Covered by `tests/test_workflowsets/test_w7w9_alignment_autoplot.py`.

**Architecture / structural (new — never in scope of prior reviews; schedule, don't rush):**
> **Phased plan: `.claude_plans/architecture_refactor_plan_2026-06-14.md`** (Phase 0 low-risk → A1 cycle →
> god-file splits → consolidation; per-phase full-gate gates; ~6–8 engineer-days; one PR per phase; NOT
> autopilot). Blocked for now by the concurrent session editing `model_spec.py`/`workflow.py` — don't split
> those files in parallel.
- [x] **[High · A1] py_parsnip ⇄ py_bayes module-level import cycle** — both package import
      orders succeed on Python 3.12 and 3.9, and `pymc` is not in `sys.modules` after
      `import py_bayes` (2026-10-23). `py_parsnip/__init__.py` does not import `py_bayes`.
      `get_engine` imports it on a `pymc*` miss (`engine_registry._ensure_optional_engines`);
      engine methods import `pymc`. Locked by
      `tests/test_architecture/test_parsnip_bayes_import_order.py`.
- [ ] **[A5/A6] Two god files over documented size**: `workflow.py` ~180 KB / 180,624 B (CLAUDE.md says
      ~172 KB); `model_spec.py` ~118 KB / 117,683 B (CLAUDE.md says ~106 KB; ~28% is conformal/MAPIE that
      belongs in `conformal_utils.py`). Split — even more warranted now (both have grown past the prior figures).
- [ ] **[A2/A3/A4]** Lazy import-cycle hub (parsnip⇄interpret/sensitivity/mlflow; story⇄visualize) — `_optional.py`
      accessors + contract tests. **[A7/A8]** `fit_nested` at 3 layers with divergent semantics + ModelFit
      conformal Layer-5 duck-typing that silently falls back to the leaky path. **[A10-A13]** metric duplication,
      stray inline RMSE (2 MCP tools, py_stacks), date/frequency handling scattered across 6 homes.

**Doc-drift roll-up — fix in CLAUDE.md (Info, but actionable):**
- [x] CLAUDE.md doc-drift fixed (2026-06-14): "19 packages" → **20** (incl. `py_core`); `workflow.py` ~117 KB
      → ~172 KB; `model_spec.py` ~81 KB → ~106 KB; `supervised_step_types` → `_SUPERVISED_STEP_TYPE_NAMES` (×2);
      reconcile "5 methods" → 4 method classes; MCP "80 tools" → **83** (+ note constants in `_model_constants.py`);
      added 8th tune method `tune_genetic`; **`exp_smoothing(trend/season="none")` guard added** at construction +
      engine backstop with a regression test (`test_exp_smoothing.py::TestExpSmoothingTrendNoneGuard`).
- [ ] _Remaining doc-drift:_ standardize user-facing deprecations on `FutureWarning` (not suppressed
      `DeprecationWarning`) — deferred (cross-file warning-category sweep, some tests assert the current category);
      R5 recipe param-name drift (`date_col`/`date_column`/`time_column`; three meanings of `alpha`) — pick canonical
      names + deprecated aliases.
- [x] **RESOLVED:** the catalog↔signature parity guard **does** exist — `react-dashboard/tests/test_catalog_parity.py`
      (the 06-10 claim was right; it lives under the dashboard tests, not `tests/`). Structural defense against the
      X1 bug class is in place.
- [x] **Recipe Studio "not available" audit  ✓ DONE (2026-06-23, merged `main` via PR #64 `6a2a40cf`):** added a *bidirectional* recipe-step parity test
      (`react-dashboard/tests/test_recipe_step_parity.py`, 187 checks — forward: every enabled catalog step maps to a
      real `Recipe.step_*`; reverse: prints backend methods missing from the palette). Fixes: `step_outlier` was wrongly
      `disabled` → **enabled** (`Recipe.step_outlier` exists); surfaced + added 4 backend steps missing from the palette
      (`step_select_autocorr_filter`, `step_select_domain_constraints`, `step_select_purged_background_shap`,
      `step_select_sage`) plus the 8 new causal steps. The 5 row-mutation steps (`sample`/`filter`/`slice`/`arrange`/
      `shuffle`) stay disabled with **honest** labels (row ops break truth↔prediction alignment / TS ordering inside a
      recipe). `step_eix` / `step_select_corr` intentionally absent (need a pre-fitted model / already aliased as
      `step_corr`). Frontend 1334 tests + parity 187 pass, lint clean.

### Use cases & feature selection
- [x] EDA feature-selection use case  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Two-stage selection: keep features from the first selection subset, pass to the second selection
- [ ] DEFER-6 (review 2026-04-25): selection-frequency heatmap in the dashboard DataExploration tab (M4) + per-step timing telemetry surfaced in the UI (M5)
- [x] `step_select_stepwise` manual — match R's stepwise process  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [x] Coefficient-stability analysis  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [x] Merge extra causal feature-selection branches  ✓ DONE (2026-06-23, merged `main` via PR #64 `6a2a40cf`):
      ported the 8 extra methods from `feature-selection-research-…` via `fix/recipe-studio-review-followups` —
      details in the Core library entry below.

### Core library
- [x] Causal feature-selection methods — **DONE (2026-06-23, merged `main` via PR #64 `6a2a40cf`)**: ported the 8 extra methods (Transfer Entropy,
      Causal Impact, CCM, CI-tests, GES, DYNOTEARS, DoWhy, IV) + PCMCI+ from `feature-selection-research-…` into
      `py_recipes` (`causal_selection_extended.py` / `causal_selection_advanced.py`), wired into `recipe.py`,
      `__init__`, MCP metadata, and registered all 8 classes in `_SUPERVISED_STEP_TYPE_NAMES`. Smoke tests (12) +
      full causal recipe suite (52) pass; 0 new regressions. **NOTE:** the branch's implementations are **pure
      numpy/scipy/sklearn** (no `tigramite`/`dowhy`/`causal-learn`), so **no `[causal-fs]` extra was needed** — only
      the pre-existing `step_select_pcmci` still lazy-imports `tigramite`. Surfaced in Recipe Studio (see audit above).
      (G1 audit: `.claude_plans/phase3_specs_2026-06-14/G1_causal_feature_selection_audit.md`.)
      _Follow-up:_ leakage / TS-correctness hardening beyond smoke-only remains advisable for the from-scratch methods.
- [ ] Multi-output / global XGBoost
- [ ] Multi-horizon forecasting
- [ ] p-values / std errors for the linear stage via OLS formula (optional interpretability)
- [ ] Test auto-build functionality
- [ ] Compare against `modeltime-resample`
- [ ] Research the `ahead` package + models (tectonique, dynrmf, SHAP waterfall)
- [ ] **Test hygiene — `pytest.warns` cross-contamination isolation.** Warning-assertion tests share one process and
      pollute each other's warning filters: the full fast gate shows ~83 batch failures that **all pass file-in-isolation**
      (widened from ~62 by new `UserWarning`s added in PR #75 — `reconcile` in-sample, exec-summary fallback, knockoff
      fallback, panel/ALE warnings). Add per-test `warnings.catch_warnings()` / `filterwarnings` isolation so the flaky
      set shrinks toward zero and the gate gives a clean signal.

### React Dashboard — UI/UX
**General**
- [ ] Summary-statistics table refactor
- [x] Save uploaded datasets for later reuse (shipped #265)

**Model Details**
- [ ] Remove forecast-components plot
- [ ] Reconsider placement of the model-coefficients panel
- [ ] Change forecast-vs-actuals plot design to match the Model Comparison page
- [ ] TEST: exports
- [ ] TEST: Save
- [ ] Model Details PDF export doesn't include plots (folded from `claude/*` research backlog 2026-04-06)

**Model Comparison**
- [x] Remove the "Model Selection" panel  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Review the HTML dashboard-export layout
- [x] Remove the model-stacking page  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [x] Remove the report-export panel; review report-export options  ✓ DONE (already absent from Compare — CSV plus the Reports tab; `ModelComparisonTabNew.tsx` MC4 note)
- [x] Summary-statistics panel: remove mini data/plot bars  ✓ DONE (already absent — `ModelSummaryTable.tsx` B8/MC-E; heatmap toggle remains)
- [x] Remove the conformal-method comparison tab  ✓ DONE (already absent from Compare; `ConformalCalibrationPicker` is not mounted)
- [x] What-If: select a specific model on this page  ✓ DONE (R8 — Compare prediction profiler uses the models selected in the summary table)
- [ ] Reports plot tiles: review vs Model Details & Comparison tabs
- [ ] TEST: CV tab
- [x] Additional model-analysis plots that exist in the Plotly dashboard  ✓ DONE (partial residuals and SHAP over time are Compare views; PDP stays on What-If)

**Reports**
- [ ] Reports tile plots vs Data Explorer / Plotly dashboard — UX & feature-parity review
      (the "complete overhaul or delete" overhaul landed 2026-06-06/07; this is the remaining parity pass)

**Testing**
- [ ] TEST: conformal predictions · bayesian models · panel models

### React Dashboard — Workflow Builder
**Data tab**
- [x] Date-gap validation is frequency-unaware (flags false gaps; should account for data frequency)  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Remove the distribution + time-series plots from the bottom of the page
- [ ] Reorder the Data tab top-to-bottom: data validation → date range → group categories → date ranges by
      group (folded from `claude/*` research backlog 2026-04-06 — re-verify against current layout)

**Build & Execute**
- [x] Window-unit frequency detection looks wrong  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Expand/hide the time-series-CV section (default hidden)
- [x] Hyperparameter tuning: estimated model-fits count is excessively high  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [x] Tuning: apply model-fits + max-grid-size top-down to the grid  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Workflowset & execution: expand to full horizontal width
- [x] Remove the uncertainty tab + conformal prediction intervals (for now)  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Review additional advanced fitting options
- [ ] Expand premade config templates
- [ ] Fit-time estimate accuracy (does it update for parallel workers?)
- [ ] Move the export panel to the bottom
- [ ] Review workflow progress / fitting-time performance
- [x] Progress bar shows 62% even on completed workflows  ✓ DONE (verified 2026-06-22 audit — already shipped)
   - ⏳ Fix F-BL-14 landed (`6510f968`): forces progress→100 the instant `status==='completed'`
     (`UnifiedWorkflowBuilder.tsx:3857`). Confirm the 62% freeze no longer reproduces in the running app.

**Data Exploration tab** (folded from `claude/*` research backlog 2026-04-06 — re-verify each against the current dashboard before actioning)
- [ ] Distribution + time-series plot buttons have no effect
- [ ] Make the distribution + time-series plot panels bigger (full horizontal width)
- [ ] Correlation matrix is hard to read
- [ ] Remove group-performance outliers
- [ ] Enable variable-vs-variable scatter plots with dynamic colouring by month/year + facet
- [ ] Compare the Data Explorer vs the EDA tab of the Plotly dashboard (feature-parity)

### Dashboard bugs
- [ ] Boosting models overfit / memorise training data — how to control bias/variance?  ⚠ PARTIAL (2026-06-22 audit): frequency-adaptive defaults shipped for the hybrid-TS boosts; standalone boost_tree reverted (still underfits monthly) + daily-data validation pending
   - ⏳ PARTIAL (2026-06-19): frequency-adaptive overfit-safe default resolver added
     (`py_parsnip/utils/default_params.py`, wired in `ModelSpec.fit()`). Root cause of an
     early underfit was fixed — freq is now inferred from the ORIGINAL (pre-recipe) frame,
     not the baked frame (which is dateless after `step_date`). Validated on monthly
     AirPassengers (3 splits): trees recover, but **standalone `boost_tree` regularization
     robustly UNDERFITS a trending series (+74% OOS) → reverted to library defaults** (so
     this item is NOT fully solved for boosting). Hybrid boosts (fit residuals) keep
     regularization. Open: source real daily data; consider trend-aware boosting guard;
     re-tune/restore the reverted `decision_tree`/`boost_tree` schedules.
- [x] Genetic-algorithm config settings don't appear to be available in the UI  ✓ DONE (verified 2026-06-22 audit — already shipped)
   - ⏳ Likely RESOLVED: GA config UI present in `TuningConfigPanel.tsx` (population / generations / elite +
     large-search guardrail), rendered at `UnifiedWorkflowBuilder.tsx:5213` (commits `11d64f92`/`0e9aa56e`/
     `2f1b204e`). Confirm runtime visibility before closing.
- [x] "Preview not available yet" — the backend endpoint is not deployed  ✓ DONE (verified 2026-06-22 audit — already shipped)

### Big-ticket priorities
- [ ] **GenAI integration** — (a) RAG over textbook + notebooks + guides; (b) Story-tab LLM narratives via
      Anthropic API; (c) decide the fate of the `py_agent` branch. Status per the 2026-09-29 GenAI/MCP/Bayesian
      review (`.claude_plans/genai_mcp_bayesian_review_2026-09-29/roadmap.md`; the earlier "G2 audit spec" link
      was removed because that file never existed):
      - **(a) NOT delivered.** No docs-corpus RAG exists.
      - **(b) Delivered as opt-in.** Story-tab LLM narratives exist in
        `react-dashboard/backend/api/routes/story.py` via `py_story.llm.NarrativeEnhancer`. The default Anthropic
        model id is a single constant, `DEFAULT_ANTHROPIC_MODEL` in `py_story/llm/models.py`; the SDKs install
        via the `[llm]` extra (`pip install -e ".[llm]"`).
      - **(c) Open, NOT satisfied.** `py_agent` lives only on unmerged `origin/claude/ai-integration-011CV4d2Ymc2GP91GT2UDYT6`
        (~7.9k package lines + ~4.4k test lines, 9 test files). Its own client tests fail (9 failed, 1 passed,
        3 skipped; three call a nonexistent `_calculate_cost`), its model ids are malformed, and its client drops
        tool-use blocks on continuation and retries on every error incl. auth. Do not reuse it as the shared LLM
        client. Recommended: archive (tag + close) — see
        `.claude_plans/genai_mcp_bayesian_review_2026-09-29/py_agent_decision.md`.
      - The empty `py_judge/` package and `tests/test_judge/` were deleted (F-24, 2026-10-02): no LLM-judge
        layer exists; the narrative checks needed are deterministic.
      Open product Qs: embeddings provider for (a) (no first-party Anthropic embeddings), on-demand vs auto
      narratives, token-budget ceiling.
- [ ] **Deep Learning support** — torch/lightning backend for `mlp` + Temporal Fusion Transformer
- [ ] React Dashboard — backtesting view — **G3 gap analysis done 2026-06-14**  ⚠ PARTIAL (2026-06-22 audit): BacktestTab fully wired to 7 real backend endpoints; only minor polish remains
      (`.claude_plans/phase3_specs_2026-06-14/G3_dashboard_backtest_gap_analysis.md`): **~90% built AND wired**
      — real `py_backtest`-backed backend (7 endpoints: run / results / drift-analysis / visualize / list / delete),
      full `api/backtest.ts` client, and a 514-line `BacktestTab.tsx` wired as the Model Comparison **"Backtest"
      sub-tab**. Remaining = verification + **E2E test** (the real work) + `not_available` UX dead-end + confirm the
      `workflow_id` ("backtest an already-fitted model") path is reachable from the UI + a product call on promoting
      it from a buried sub-tab to a top-level destination. ~2–4 days. **Not greenfield.**
- [ ] Scope Deep Learning models

### Commercial examples & docs
- [ ] GDIST example 2
- [ ] Univariate time-series example
- [x] Gas Demand example  ✓ DONE (verified 2026-06-22 audit — already shipped)
- [ ] Additional quickstart guides
- [ ] More worked examples in docs & textbook — cover py_reconcile, py_story, py_mlflow, py_backtest,
      py_visualize, py_workflowsets (folded from `claude/*` research backlog 2026-04-06)
- [ ] Add example plots to every docs page where they're referenced/needed (folded from same)

---

## ARCHIVE — completed (newest first)

Condensed summaries; full reports in `.claude_plans/`, commit ledgers in git history.

### 2026-07-02→06 — React dashboard review + Bayesian-vs-deterministic A/B implementation — MERGED to `main`
Source: `_md/react-dashboard-review-2026-07-02.md` (merged via **PR #89**), a Bayesian multi-agent audit of
`react-dashboard/` (functionality/parity/E2E/UX) against the core library at v1.0.2 — 11 confirmed-broken
findings (C1–C11), 3 latent dead-code items (L1–L3), 8 enhancement-shortlist items (E1–E8). Full ledger +
comparison report: `.claude_plans/dashboard_review_impl_2026-07-04/` (`LEDGER.md`, `WF_B_report.md`,
`WF_D_report.md`, `COMPARISON.md`).
- **Experiment design:** two Workflow orchestrations independently implemented the full 22-item ledger in
  isolated worktrees — **WF-B** (Bayesian-conditioned agent prompts: review-derived confidence priors, agents
  must verify+update to a posterior before editing) vs **WF-D** (plain deterministic checklists) — mirroring
  the 2026-06-24 `ts_trading_research` Bayesian-vs-plain design, now applied to implementation rather than
  research.
- **Tooling defect discovered + reconciled:** repeated account session-limit hits forced multiple
  `resumeFromRunId` restarts; some agent dispatches received the literal string `"undefined"` for their
  worktree/branch args. Agents self-diagnosed via `LEDGER.md`, found partially-completed work, and converged
  onto whichever worktree already matched — breaking the intended isolation (bayes ended up with only
  B1/B2/B3/F1 committed, determ with only F2/F3/F4). Manually reconciled (not agent-driven): recovered
  genuine orphaned bayes-regime F2/F3/F4 work from 3 stray worktrees the agents had spun up as a fallback,
  cherry-picked it onto `pytm-wt-bayes` (2 small conflicts resolved — a Suspense-fallback hunk, a comment),
  cherry-picked the shared B1/B2/B3/F1 commits onto `pytm-wt-determ` — restoring both branches to complete,
  independently-implemented-where-it-matters (F2/F3/F4) states. Also fixed a real quality defect this
  surfaced: bayes had accidentally duplicated the C11 reload-rehydration logic across two commits (race
  fixed in `670eba8b`, re-verified against all 4 affected tests).
- **Judge panel (3 lenses, F2/F3/F4 scope only — B1-B3/F1 are byte-identical on both branches, no signal):**
  correctness bayes 8.0/determ **8.5**; completeness bayes **8.5**/determ 8.0; quality bayes 6.5/determ **8.0**.
  Determ won 2 of 3 — its E8-pointer fix addressed the root cause in the shared `ContextualTooltip` component
  (3 call-sites) vs bayes's structural refactor covering only 2 of 3. No lens showed a decisive, systemic gap;
  every difference traced to a specific agent decision, not the prompting regime — **consistent with the
  2026-06-24 finding that Bayesian vs plain prompting is largely indistinguishable.** The more consequential
  result was operational: the worktree-resolution bug cost far more (~12M subagent tokens, 7 launch/resume
  cycles) than any signal the comparison itself produced.
- **Best-of-both merge executed on `impl/dashboard-review-determ-2026-07-04`** (chosen as base — won 2/3
  lenses): `d2992738` ported bayes's `group_val` fix into `WaterfallChart.tsx` (closed determ's one real
  completeness gap — nested/grouped fits silently used the wrong sub-model for the waterfall breakdown);
  `3ef5b4e1` added a from-scratch component-render test for the Pareto/Desirability leaderboard toggles
  (bayes's version wasn't directly portable — different module structure, `switch` vs `button` ARIA role,
  and a real implementation difference: determ gates both toggles off one shared `scoringAvailable` flag
  rather than per-control); `f8ff0369` fixed a cosmetic `group_vfold_cv` "Coming Soon" mislabel (it's real,
  confirmed via `py_rsample/vfold_cv.py:164`).
- **Gate (full, uncontended, both branches before + after merge):** `tsc -b` clean; vitest 136/136 files,
  1606/1606 tests, 0 failures; pytest 971 passed / 32 skipped / 19 pre-existing "needs a live server" errors
  (unchanged from the pre-ledger 904/32/19 baseline — no regressions).
- **Shipped:** `origin/main` fast-forwarded `0cad1dc1`→`f8ff0369` (18 commits) directly (per explicit
  instruction, not via PR); GitHub sync confirmed; app launched + verified locally (backend real data,
  frontend screenshot-confirmed); HF Space redeployed via the project's `deploy_to_hf.py` and confirmed
  **RUNNING** (see the HF-deploy tracking item above).

### 2026-06-12→14 — Ultra-review 2026-06-12 (all 20 packages) — RECONCILED, not yet remediated
Read-only 8-agent re-audit (architecture/cross-compat/API design) on branch
`claude/library-ultra-review-prompt-kh0t6w`, run **before** the 06-10 remediation landed on
`cinematic-reimagine-v2` — so it re-found already-fixed issues. Report: `.claude_plans/ultra_review_2026-06-12.md`.
Grades: Architecture **B**, Cross-compat **C+**, API design **B+**. On 2026-06-14 every Critical/High overlap
was re-checked against current disk:
- **Verified already-fixed (omitted from OPEN):** X1 Critical dashboard-executor bad kwargs (`workflow_executor.py`
  now maps `cv_folds`/`kernel`/`transformations`/`global_step` + handles `step_eix`/`step_splitwise`/`step_safe`
  with 04-H2/H3 comments); the 7-step impute-family outcome leak (now routes through `resolve_step_columns`);
  R1 StepPls supervised (`reduction.py:265` `is_supervised = True`).
- **Verified still-live → carried into OPEN** ("Ultra-review 2026-06-12" subsection): B1 PyMC wide stats, ~11
  non-impute recipe-leak steps (VMD/Winsorizer/OutlierTrimmer/Stationary/Deseasonalize/Detrend + Medium/Low),
  W3 nested conformal baking bypass, R2 univariate-fallback-in-nested, F2 stratified vfold, X2 py_visualize dash
  import, X3 py_mlflow registry, F3 negative-lag, plus the architecture (A1 cycle, A5/A6 god files) and doc-drift roll-up.
- **Flagged discrepancy:** the 06-10 archive (below) claims a permanent `test_catalog_parity.py` guard; no file by
  that name found under `tests/` on 2026-06-14 — needs confirmation (carried as a VERIFY item in OPEN).

### 2026-06-09→13 — Dashboard redesign — cinematic 3D shipped, then pivoted away — on `cinematic-reimagine-v2` (PR #60)
**Superseded direction.** The cinematic/metaphor aesthetic below was felt "too themed" by the user
(see the ACTIVE "institutional / front-office-trading" item in OPEN). On 2026-06-13 the R3F/WebGL 3D
backdrop was **replaced with a static SVG `ContourBackdrop`** (`7b15958c`; `src/three/` removed, `src/motion/`
GSAP/Lenis retained). The redesign body of work below is preserved as the base for the institutional pass.
- **v1 (06-09/10)**: R3F cinematic backdrop (`src/three/`: SRGB+ACES, bloom, fog, ForecastRibbon hero,
  tier system) + GSAP/Lenis motion layer (`src/motion/`, smooth-scroll behind `VITE_SMOOTH_SCROLL=1`) +
  glass-chrome shell. Judge panel 3.75→7.53/10 after orchestrator root-cause fixes. Textured backdrop
  system (10 variants via `?backdrop=`, default `topo-grain`). Commits `61743d09`, `15680a00`,
  `9458f3de`, `6c68fa07`. Report: `.claude_plans/cinematic_redesign_2026-06-09/`.
- **v2 (06-12)**: bench instrument layer — 3 parallel agents (scene/motion+shell/chrome). Graticule +
  ResidualPosts + StaticBackdrop bench tier; CalibrationSweep tab transitions + PlateEyebrow plate
  numbering; `.engraved`/`.dial-readout` utilities, nav-needle layoutId split, ChartFigure render LED.
  Clean `npm ci`+`tsc -b`+vite build green; vitest 1,130/1,130 solo. Commits `2d978a00` (04-C1 deps),
  `9a543860`. Notes: `.claude_plans/cinematic_redesign_2026-06-10/` (incl. screenshot set in `screens/`).

### 2026-06-10→13 — Ultra-review 2026-06-10 (84 findings) — REMEDIATION COMPLETE (Phases 0–4) — PR #60
_Shipping via **PR #60** (`cinematic-reimagine-v2` → `main`, rebased on `origin/main`, MERGEABLE) together
with the dashboard redesign + contour pivot above._
Full-repo ultra-review: 84 findings (1C/14H/28M/41L), 12/12 high-severity adversarially verified, 0%
false-claim rate. Themes: catalog↔signature drift (no parity tests), default-selector copy-paste,
head-slice row-alignment. Report: `.claude_plans/ultra_review_2026-06-10/`. **1 Critical + all 14 High +
every actionable Medium + all meaningful Lows committed**; every fix carries a regression test; gates
green throughout (`make html` 0 import failures, frontend tsc+build, Python suites). Commit ledger:
- **P0 deploy blocker** — 04-C1 npm deps + gsap (`2d978a00`).
- **P1+2 silent-wrong-results** (`020ec5bd`, ~100 tests, 0 regressions): R-2 impute-outcome leak (7
  steps), R-1 StepPls supervised, R-3 conditional-supervised, HH-1/2/3/4 mold/forge NaN bookkeeping,
  WS-1 needs_outcome, 02-H-1 MCP `[]`→`None`, 02-M-3/M-4 MCP row-align, 02-M-1 MLflow pyfunc type,
  02-M-2 vintage_cv warning, 02-M-5 stacks meta-feature guards.
- **P2 dashboard parity** (`99e16af2`, 153 tests): 04-H1/H2/H3 catalog/signature drift + permanent
  `test_catalog_parity.py` guard, 04-H4 treatment plumbing, 04-H5 wizard dismissal, 04-H6 CV pre-flight.
- **P3 docs & consistency**: 03-F1/F2 broken examples (`9b33a039`); 03-F3 autodoc 62→0 import failures —
  ~50 step + 4 bayes + story/yardstick/stacks/rsample pages (`9ae982eb`); 03-F4 meta-learner docs
  (`e7548471`) + CLAUDE.md counts 52/60/429→56/66/468 (`140a1767`); 03-F5/04-M4/04-M7 + stale UI copy
  (`21f5bce6`); 03-F11 stacks API rewrite across 5 files, verified-runnable OOF flow (`005c75e5`);
  `_build` rebuilds (`a796f24f`, `21c04f11`).
- **P4 lows**: BUG-002 `fit_stacks` tail-align + VintageCV `.date_column` (`3374ac89`); M10 heading
  contrast + M9 grain `willReadFrequently` (`cce3b896`); M8 leaderboard double-count, ranking-metric
  identity filter, 17/159 results affected (`70d01e0e`); P-1 MARS `variable`/HH-6 TSBlueprint tuple/P-2
  evaluate tail-align/Y-2 CRPS masked divide/SG-1 knockoff RNG restore (`f2c0ee2a`); L-5
  log_prediction_batch NameError + L-10 `_ERROR_MAP` MRO walk (`757a654a`).
- **Deliberately NOT done (with reasons)**: 03-F6/F7 deprecated-alias doc migration (aliases still
  function; parsnip's `fit(date_col=)` is canonical — a blanket migration would add TypeErrors).
- **Residuals — won't-fix / design / noise (not actionable)**: M9 null-alpha bloom pageerror core
  (absorbed by BloomErrorBoundary; software-GL/StrictMode artifact); M6 dead camera parallax (cosmetic);
  L-6 drift-score semantics (design call); ~26 cross-file duplicate-object autodoc warnings (structural);
  micro-lows (NaT ordinal, `_TRAINLESS_METRIC_WARNED` vestige, `_detect_outcome` guess, interior-NaN
  rsample warning, SHAP perf, 2-part MCPToolError messages); the 62 fast-gate baseline failures
  (order/parallelism noise — all pass standalone, root-caused as non-bugs).

### 2026-06-06/07 — Reports tab overhaul
- Reports tab E2E robustness across 9 result shapes (8 fixes: NaN-coordinate guards, missing-coefficient
  placeholders, ACF date-ordering, group-slicer/metrics-table consistency, print-mode try/finally,
  3 backend export 500-crashes) + honest export (PDF via browser print, PPTX dropped — stub backend) +
  post-merge housekeeping. Commits `47acefdf`, `ab37a4f0`, `2dab59c1`. Resolves "Reports: complete
  overhaul or delete". Report: `.claude_plans/reports_tab_e2e_2026-06-06.md`.

### 2026-06-05 — Dashboard E2E fuzz + retest (autopilot, DONE)
- Combinatorial fuzz (186 generated configs) + 62-config retest — verdict PASS, 0 genuine bugs remaining.
  Fixed EnbPI conformal ensemble interval, `~ .` predictor-allowlist bypass on the fit path, dead-CV
  surfacing, meta-learners wired into the dashboard registry, `step_vif` outcome leak. `_e2e_gen.py`
  committed for reproducible future fuzz passes.

### 2026-06-04 — Selector policy + remaining-backlog autopilot (DONE)
- **Predictor-default selector policy**: every recipe step defaults to `all_numeric_predictors()`
  (outcome-safe) with univariate auto-detection (`resolve_step_columns()`); mirrored in the dashboard;
  `per_group_prep` defaults `True`.
- **Library↔dashboard drift audit** (14 fixes: WC-01/02 Pydantic field stripping, PM-01..08 recipe-kwarg
  mismatches, LCA-01..04 nested-CV degeneration).
- **Remaining-backlog run** landed I1–I15: meta-learners (T/S/X/R) in Workflow, model cards
  (`py_mlflow/model_card.py`), `/api/leaderboard` + real per-fold CV sparklines, `POST /api/results/import`,
  feature-eng automation (`py_recipes/auto_recipe.py`), onboarding wizard, group-vfold CV, XGB TreeExplainer
  SHAP, explain_hybrid attribution, mlflow idempotent registration. Multiple E2E validation rounds (33/44/62
  configs) hardening the harness with real leakage/CV-authenticity/scale/overfit detectors.

### 2026-06-03 — Ultra-review + all-themes implementation (DONE)
- 62-agent full-repo ultra-review (53 findings) + 39-agent all-themes run (3 waves). `py_core` (Layer 0)
  extracted with back-compat re-exports; AIPW doubly-robust ATE + overlap diagnostics (`py_causal/aipw.py`);
  R-Learner (completes T/S/X/R family); recurrence-hardening (Theme R — 16 siblings); conformal / security
  path-traversal / dashboard-honesty fixes. ~6200 targeted tests green, 0 real regressions.

### 2026-06-01 — Autopilot runs 2 & 3 (DONE)
- 41 commits. Medium findings F-055/056/066/067/068/069/029/099/100; low findings F-030..103; Themes B/C/D/E
  guardrails + diagnostics (numeric-correctness floor, Hypothesis property tests, PPC, sensitivity CIs,
  2D PDP/ALE + H-statistic, hybrid TS-SHAP, interval calibration); pytest-xdist (32-min parallel gate).

### 2026-05-31 — Autopilot run 1 + 84-failure triage (DONE)
- forge `I()` functional-formula predict fix (10 nodes); F-031/036/037/058; triaged the 84-failure
  allowlist via git A/B → 0 product-code regressions (only 2 trivial test-quote regressions, fixed).

### 2026-05-19/22/24/25 — Dashboard + feature-selection sessions (DONE)
- Feature-selection BUG-1/2/3 + DEFER-1..5 (step_select_corr corr_method/drop_policy, ts_stability prep
  contract, base_step interface unification); ARIMA exogenous fix across 5 engines; quantile-scatter plots;
  data-explorer↔EDA cross-navigation; What-If group context sync; AutoML N/A-scores fix; Data Exploration
  grouped-data support (decomp/data-quality group selectors); workflow-name collision suffixes; HF Space
  cleanup (10,420 → 1,210 files) + requirements/runtime fixes.

### Earlier (DONE)
- **2026-03-26** consolidation + housekeeping (v0.9.6): cross/backward-compat audit, deprecated-feature
  removal, full test/mock-data audit, docs sync, `.claude_plans` consolidation.
- **Dataiku-parity research (2026-02-27)** — auto_ml, interactive leaderboard, stacking `predict()`,
  model cards, feature-eng automation, subpopulation `group_evaluate()`, causal meta-learners, dashboard
  HTML export, onboarding wizard, cross-tile filtering, hierarchical drill-down, report tiles — **all since
  implemented** (verified on disk).
