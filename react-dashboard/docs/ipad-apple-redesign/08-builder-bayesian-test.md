# 08. Workflow Builder: clarity, library parity and ease of use

**Verdict.** The Builder exposes the whole library by name: every model type, every recipe step and every tuning method can be picked. Depth thins below that, and the screens get in the user's way in three places that matter more than any parity gap:

- The Start button is not sticky, so it is off-screen while you configure.
- On short series the default split blocks Start, yet the Execute badge says "Ready".
- The first model you add can share an id with the seeded model, so tuning settings leak between them.

None of the four test tasks crashed the page. Two of the four (recipe and tuning) need well over the 10-tap budget.

Evaluated code: branch `fix/ipad-landscape-data-layout` at `22d4f83` (main `86960a4` plus PR #377). All browser evidence comes from Chromium with touch emulation at 1024×1366 and 1366×1024. No real iPad or Safari run was made.

## 1. Scope and method

The six Builder sections were scored on three questions:

- **Clarity:** can the user tell what to do next? (The brief called this intuitiveness.)
- **Complete:** does it reach what `py_tidymodels` offers?
- **Ease:** how many taps, and how good are the targets?

Two personas were scored separately:

| Persona | Depth | Expectation |
|---|---|---|
| A: analyst new to tidymodels | Guided | plain language, safe defaults |
| E: R tidymodels expert | Expert | R names and concepts, full control |

A capability counts as complete if it can be reached at any depth. Discoverability is scored under Clarity.

The four tasks start from a loaded dataset and end at Start. Typing a value counts as one tap, and the budget is 10 taps.

| Task | What it asks |
|---|---|
| T1 Univariate forecast | set target and date, pick a model, run with the default split |
| T2 Panel nested fit | grouping column, per-group recipe, `fit_nested` with `min_group_size` |
| T3 Recipe | `step_lag`, `step_rolling` and a feature-selection step |
| T4 Multi-model tuning | two or more models, a tuning method, time-series CV |

Evidence came from four streams, and each was checked by a separate reviewer told to refute it:

1. **Parity.** Introspected the library and diffed it against the generated catalogue and the executor.
2. **Task walks.** Ran 16 Playwright probes: 4 tasks × 2 personas × 2 orientations.
3. **Heuristics.** Measured controls, hit targets and type against Apple's HIG at both sizes.
4. **Break.** Tried edge cases: empty data, one row, 320 columns, malformed formulas, rotation mid-edit and double taps.

Of 45 findings, the reviewers rejected 3, marked 6 as likely but not reproduced, and confirmed 36. Where a reviewer corrected a count, this report uses the corrected figure. I also re-read the source lines behind the three top findings.

## 2. Verdict table

Good, mixed or poor, per section and persona. Completeness has one column because it does not depend on who is looking.

| Section | Clarity A | Clarity E | Complete | Ease A | Ease E |
|---|---|---|---|---|---|
| Data | poor | mixed (not tested directly) | good | mixed | mixed |
| Recipe | mixed | poor | mixed | poor | poor |
| Model | poor | mixed | mixed | poor | mixed |
| Split | poor | poor | mixed | poor | mixed |
| Tuning | mixed | mixed | mixed | mixed | mixed |
| Execute | poor | mixed | good | poor | poor |

What drives each poor cell:

- **Data, Clarity A.** The target picks the first numeric column (`x1`), not `y`. An analyst who taps Continue trains `x1 ~ .` without noticing.
- **Recipe, Clarity E.** The formula check passes broken formulas. Exported code calls 17 step methods that do not exist.
- **Recipe, Ease A and E.** T3 takes 16 taps (A) and 17 taps (E).
- **Model, Clarity A.** The first added model shares an id with the seeded one. 21 models cannot run on the Space image, and only 3 say so.
- **Model, Ease A.** The Guided gallery resets its filter to "Recommended (4)" on every open.
- **Split, Clarity A and Ease A.** The default CV needs 450 rows and silently blocks Start on short series. The Guided train slider is 16px tall.
- **Split, Clarity E.** "Sliding Window CV" is really `time_series_cv(cumulative=False)`, and its Expanding toggle does nothing.
- **Execute, Clarity A.** The badge reads "Ready" while Start is disabled. The Fix link goes to Data; it never reaches Split.
- **Execute, Ease A and E.** The run bar is not sticky. Start sits at y=1468 at Guided and y=6106 at Expert on a 1024px-tall viewport.

What works:

- Guided is calm, with 2–4 controls per section and no primary buttons inside sections.
- No input renders below 16px at any depth.
- Double-tapping Start sends one request.
- Removing the only model gives a named reason plus Undo.
- Rotation mid-edit keeps state.
- A 320-column CSV causes no page overflow.
- T2 takes only 5 taps, because grouping and date are detected automatically.

## 3. Library parity

| Area | Library | Reachable in Builder | Notes |
|---|---|---|---|
| Model types | 72 | 72 | 291 of 346 factory params exposed (84%). 48 of 72 models fully covered |
| Recipe steps | 180 | 180 (+19 UI-only ids) | 497 of 833 step params exposed (60%). 54 steps fully covered, 126 partial |
| Split / resample functions | 14 | 8 (2 full, 6 partial) | No `purged_cv`, `combinatorial_purged_cv`, `walk_forward_cv`, `sliding_index`, `sliding_period` or `audit_resamples` |
| Tuning methods | 8 | 8 (3 full, 5 partial) | Search controls for 5 methods hardcoded or absent |
| Fit modes | 3 | 3 | `per_group_prep`, `min_group_size`, `allow_pooled_fallback`, `n_jobs`, conformal all reachable |
| Tuning metrics | 59 yardstick callables | 11 in the tuning selector | No `wape`, `rmsse`, `bias`, `tracking_signal`, `interval_coverage`, `winkler_score` or `weighted_interval_score` |

Reaching a capability by name is not the same as it working. Four gaps hide behind full name coverage:

- **Controls that do nothing.** 14 UI-offered parameters across 12 steps are never read by their backend branch, with no warning. Examples are `step_select_corr` `corr_method`, `step_select_ridge` `top_n` and `step_novel` `novel_label`. The same happens with the Expanding toggle on Sliding Window CV. This is code-traced; no run compared the output.
- **Exported code that will not run.** `codeGenerator.ts` aliases only 2 of the 19 UI-only step ids. The other 17 export as `.step_sma(...)`, `.step_rsi(...)` and similar, which `py_recipes` does not define.
- **Models that cannot run on the Space.** 21 models have no engine whose package is on the Space image. Only `garch_reg`, `neural_forecast_reg` and `survival_reg` warn. The four causal meta-learners do work, because they need only scikit-learn.
- **Outside the six sections.** Vintage backtesting has a UI, but only in the post-fit dashboard. `fit(data_calibration=)` and the Diebold-Mariano route have no UI caller.

## 4. Task walks

Tap counts measured from a loaded dataset to Start, with the run request intercepted:

| Task | A portrait | A landscape | E portrait | E landscape | Budget |
|---|---|---|---|---|---|
| T1 Univariate | 8 | 8 | 9 | 9 | within |
| T2 Panel nested | 5 | 5 | 5 | 5 | within |
| T3 Recipe | 16 | 16 | 17 | 17 | over |
| T4 Multi-model tuning | 22 | 22 | 17 | 17 | over |

- **T1.** Reached Start in every cell, but not "with the default split". On every fixture (19–90 rows) the default CV disabled Start until CV was turned off or "Use rows instead" was tapped. Two of the taps go on correcting the target.
- **T2.** The cheapest task. Grouping and date are detected, fit mode switches to nested by itself, and `min_group_size` is one typed value after Customise. It used a 19-row fixture, because no fixture has groups of 30 or more rows.
- **T3.** Each step is a search, an add, a close and an edit in the inspector. Lag "Group By" is a free-text field rather than a column picker. Even with every avoidable tap removed, T3 still needs about 12–13 taps (an estimate).
- **T4.** Guided pays for the gallery filter reset, which costs 2 extra taps per model. Both personas pay for model cards that open collapsed, and for a separate "Turn on tuning" tap after marking parameters with Quick. All 8 tuning methods are reachable, and Bayesian is the default once tuning is on.

## 5. Ranked findings

Ranked by impact on the four tasks × how sure the evidence is. "Confirmed" means the reviewer reproduced the finding or re-read the code behind it. "Likely" means the evidence holds but was not re-run.

| # | Finding | Sections | Persona | Evidence | Verdict |
|---|---|---|---|---|---|
| 1 | Run bar is not sticky. `.run-config-region .run-action-anchor { position: relative }` (`index.css:1385`, specificity 0,2,0) overrides `.run-bar { position: sticky }` (`:1399`, 0,1,0). Start is off-screen at every Expert section. | Execute | both | measured; cause re-read in source | Confirmed |
| 2 | Default split blocks Start on short series: "needs at least 450 rows" (`cvPreflight.ts:138-150`). The Guided Split row shows no warning. | Split | both, worst for A | measured, 16/16 walks | Confirmed |
| 3 | Execute badge says "Ready · ~5 fits" and the stepper says Required 3/3 while Start is disabled (`UnifiedWorkflowBuilder.tsx:219` checks required inputs only). | Execute | A | measured | Confirmed |
| 4 | First added model reuses id `model-1`. Tuning presets apply to both models, and React logs duplicate-key errors. `nextId()` is one global counter (`ids.ts:11`), and the store seeds `model-1` (`workflowStore.ts:942`). | Model, Tuning | both | measured in localStorage; re-read in source | Confirmed |
| 5 | Formula check passes `y ~ ~ + (`, `y ~` and `y ~ x1 +`. `split('~', 2)` (`formulaValidation.ts:49`) empties the right-hand side. Even "Invalid formula" does not disable Start. | Recipe | both | measured; re-read in source | Confirmed |
| 6 | Target picks the first numeric column unless the name matches `sales\|target\|value\|revenue\|count\|amount` (`DataUploadSection.tsx:796-826`). Expected signs then offers `date` as a signed predictor. | Data, Model | A | measured on 3 fixtures | Confirmed |
| 7 | T3 and T4 exceed the 10-tap budget in all 8 cells. | Recipe, Model, Tuning | both | measured | Confirmed |
| 8 | 6 of 14 split functions are unreachable, including purged and walk-forward CV. `drop_na_target` is never passed. | Split | E | introspected | Confirmed |
| 9 | Fix link for the CV block lands on Data and never reaches Split. `sectionForReason()` matches "data" inside "dataset" (`StickyRunBar.tsx:30-38`). | Execute | A | measured portrait; code-traced | Confirmed |
| 10 | 21 models cannot run on the Space image. Only 3 warn, and there is no availability check in the UI or `models.py`. | Model | A | code-traced; count corrected from 25 | Confirmed |
| 11 | 14 UI-offered step parameters across 12 steps are ignored by their backend branch, with no warning. | Recipe | both | code-traced | Confirmed |
| 12 | Sliding Window CV maps to `time_series_cv(cumulative=False)`, and its Expanding toggle is never read. `nested_cv`/`global_cv` ids are not library names. | Split | E | code-traced | Confirmed |
| 13 | 17 UI-only step ids export as methods `py_recipes` does not have. | Recipe | E | code-traced | Confirmed |
| 14 | Model gallery defaults to "Recommended (4)", which hides Random Forest and Boosted Trees. Guided resets the filter on every open. | Model | A | measured; reset code-traced | Confirmed |
| 15 | A 1-row dataset reaches Start, then fails with "v=5 exceeds number of rows (1)". | Split | A | measured, real run | Confirmed |
| 16 | Portrait stepper overflows: pill labels spill 14–21px past their pills and the strip scrolls (440 vs 419px). Landscape is clean. | all | both | measured | Confirmed |
| 17 | Guided train slider is 16px tall. Expert Model has 11 controls under 44px in portrait, and Execute has 4 (including a 13px checkbox). | Split, Model, Execute | A (slider), E | measured | Confirmed |
| 18 | Tuning controls are hardcoded or absent: `BayesControl(n_iter)` only, `restart_after=10`, `no_improve=10`. Win/loss "Minimum margin" is passed as `RaceControl(alpha=...)`. | Tuning | E | code-traced | Confirmed |
| 19 | Marking parameters with Quick does not turn tuning on, and nothing says so. | Tuning | both | measured | Confirmed |
| 20 | Model cards after the first open collapsed, so Quick/Full needs an extra expand tap. | Tuning, Model | both | code-traced; first card masked by #4 | Confirmed |
| 21 | Tuning metric selector offers 11 of 59 yardstick metrics. Presets exist for 28 of 72 models. | Tuning | E | introspected | Confirmed |
| 22 | 55 model factory parameters are unexposed, for example `neural_prophet_reg` 7/20, Bayes priors and meta-learner `base_model`. | Model | E | introspected | Confirmed |
| 23 | Upload toast covers the Expert depth radio for 7–9s after Continue. | Data | E | measured | Confirmed |
| 24 | Stepper says "Split"/"Tuning" but the section titles say "Split & cross-validation"/"Hyperparameter tuning". CV folds are set in both Split and Tuning. | all | both | source read | Confirmed |
| 25 | Expert labels are friendly rather than rsample/tune names: "Walk-forward validation", "Slices", "Quick check", "No Tune/Quick/Full". | Split, Model | E | label text measured; mapping is judgement | Likely |
| 26 | Grouping and date selects keep the first option's aria-label ("No date column") while they hold a value. | Data | A (screen reader) | date measured; group code-traced | Confirmed |
| 27 | `series_col` and `panel_reg` `slope_var` are free text, so a typo fails at run time. (`treatment_col` does have a column picker.) | Model | A | narrowed from a rejected claim | Confirmed |
| 28 | Expert Recipe shows 15 equal-weight controls with no primary action. "Recipe grid" and "Pairing" have no tidymodels counterpart. | Recipe | E | saved metrics; naming is judgement | Likely |
| 29 | Guided Recipe shows Add step, Recommend steps and Customise at the same visual weight. | Recipe | A | screenshot; judgement | Likely |
| 30 | Guided Add step still lists all 199 steps. This was already known (07 H-P1-24) and was confirmed again. | Recipe | A | screenshot | Likely |

Rejected by the reviewers and left out of the scores:

- "The backtest has no UI." It has one, in the post-fit dashboard.
- "`treatment_col` is free text." It has a column picker at `ModelManager.tsx:691`.
- "Two inputs share the tuning-folds label." One is a button whose accessible name contains the same phrase.

## 6. Not checked

- **Real Safari and iPad.** All of this is Chromium with touch emulation, and WebKit sticky and scroll behaviour can differ.
- **Standard depth.** It was not walked. Only Guided and Expert were.
- **Runtime effect of ignored parameters.** Finding 11 rests on code reading. No run compared output with and without each parameter. Two other candidates, `step_select_shap` and the genetic-algorithm step, were not checked.
- **Library parity test suite.** The parity stream reported "166 passed, 2 skipped". The reviewer could not re-run it, because pytest was missing from its interpreters.
- **R-name search.** Typing `rand_forest` or `step_lag` into the search fields was not tried.
- **Sections in the tuning-on state.** The heuristics stream did not measure them.
- **Long series and large groups.** Every fixture was 1–90 rows, so walks with enough data for the default split were not run.
- **Console error counts for finding 4.** They varied from 4 to 89 between runs, so treat them as showing the errors exist; the number itself is unstable.
- **Minimum tap counts for T3 and T4.** These are estimates, and the T3 estimate removes a CV workaround that the task actually needs.

## Appendix: introspected totals

| Measure | Count |
|---|---|
| Model spec types | 72 (70 default + 2 `py_bayes`) |
| Engines | 81 default, 85 with `py_bayes` |
| Model factory params (excl. `mode`, `engine`) | 346; 291 exposed; 55 missing |
| Models fully covered | 48 of 72 |
| Recipe step methods | 180 |
| UI step ids (`ALL_STEPS`) | 199 (19 UI-only; 2 aliased in codegen) |
| Step params (excl. generic `columns`/`skip`/`id`/`outcome`/`role`) | 833; 497 exposed |
| Steps fully covered (UI params only) | 54; 126 partial |
| `py_rsample` split/resample functions | 14; UI CV ids 7 |
| `py_tune` methods | 8 |
| `py_yardstick` exported callables | 59 |
| Tuning metric selector options | 11 |
| Models with tune presets | 28 of 72 |
| Models with no engine whose package is on the Space image | 21 |
| UI-offered step params ignored by their backend branch | 14 across 12 steps |
