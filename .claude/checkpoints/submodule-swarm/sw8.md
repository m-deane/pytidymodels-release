# SW8 ledger: cross-submodule consolidation

Workstream SW8. Branch `submodule-swarm/sw8-consolidation-analysis`. Base is `origin/main` at `3ae628157`. Read-only against the nine packages. This PR does not edit library code.

Scope: `py_signals`, `py_skills_ai`, `py_mcp`, `py_optimize`, `py_sensitivity`, `py_backtest`, `py_story`, `py_visualize`, `py_interpret`.

Credences, evidence grades, fitness and generations live only in this file. The report, the textbook-impact note, the PR body and the tests do not use them.

Numbers are a working heuristic, not calibrated probabilities. The word next to a credence is confidence in plain language (low / medium / high).

## §0 Status

Phase 0 was committed in `e959bbef5` before any of the nine packages was opened. Phases 1 and 2 were committed in `ec59fd411` before the tests and the report. Phase 4 ran the pin break and restored the library file. No library file stays edited.

Switch values: local validation only; a human merges; evidence is graded for and against each prior; the diff stays inside the ownership list.

Owned paths:

- `docs/reviews/2026-12-submodule-consolidation-report.md`
- `tests/test_architecture/test_consolidation_characterisation.py`
- `scripts/analysis/submodule_overlap.py`
- `.claude/checkpoints/submodule-swarm/sw8.md`
- `docs/reviews/2026-12-submodule-swarm/sw8-textbook-impact.md`

## §1 Prior update summary

| # | Prior | Prior credence | Posterior | Evidence | Disconfirming observation |
|---|---|---|---|---|---|
| P1 | Package-level import cycle `py_story` <-> `py_visualize` that the architecture tests do not catch | 0.55 (medium) | **0.88** | **Strong.** AST graph has an import-time cycle. `tests/test_architecture/test_dependencies.py` `test_no_circular_imports` only imports `py_core` through `py_workflowsets` (lines 339-349). `import py_story` and `import py_visualize` both succeed. | The cycle does not raise `ImportError`. The visualize side is two imports inside `try/except ImportError` at `py_visualize/dash/callbacks/model_comparison_cb.py:15-21`. Importing that module needs `dash`, which is not installed here, so that edge was not executed. |
| P2 | Plot theming and save helpers are the largest duplicated surface | 0.60 (medium) | **0.22** | **Strong.** Same-name functions of at least 12 lines, cross-package, `difflib` ratio >= 0.8: only `clean_value` (1.0, 19 lines) and `_clean_numeric_data` (0.9987, 61 lines). The two `apply_theme` bodies ratio is 0.169 (121 lines and 76). | Searched `def save_figure`, `savefig`, `save_plot`, `write_image`, `to_image` under the nine packages and found no definitions. Plotting volume is large and mostly unshared. |
| P3 | SHAP and partial dependence each have two live implementations that disagree somewhere | 0.50 (medium) | **0.70** | **Strong** for partial dependence. **Moderate** for SHAP. On one `LinearRegression` and seed-0 data, `_brute_partial_dependence` (5th-95th, uncentered) and `_pdp_curve_for_column` (0-100 quantiles, centered) disagree in grid and in level. `DivergenceExplainer` calls `shap.TreeExplainer(self._model)` with no keywords (`shap_explainer.py:365`). `py_interpret` routes tree SHAP through `build_tree_explainer`. | `py_signals` does not import `py_interpret` or `ShapEngine` (search, none). The two explainers fit different objects: a tidymodels fit versus a surrogate on a divergence panel with an as-of cutoff. Shap itself was not executed. |
| P4 | Vintage and point-in-time validation exists in 3 or more places with different rules | 0.55 (medium) | **0.90** | **Strong.** Same frames, opposite decisions. `as_of` after the observation date: `validate_vintage_data` accepts, `_validate_vintage_integrity` raises `VintageIntegrityError`. `as_of` before the observation date: backtest raises `ValueError`, signals accepts. Same calendar day with an earlier as-of timestamp: backtest raises, signals accepts (day normalisation). `pit_leak.check` uses a third pair, `revision_date` against `as_of`. | `blank_after_as_of` is not a third copy of the validator. It calls `create_vintage_data` (2 input rows become 4, 3 of the `y` values become NA, and the kept `y` is noised). |
| P5 | A shared result-object protocol would remove more confusion than code | 0.35 (low) | **0.18** | **Moderate.** `OptimizeResult` has `tidy`, `glance`, `augment`, `path_table`, `to_dict`. `SensitivityResult` has `to_frames` and `plot`. `BacktestResults` has `tidy`, `glance`, and `plot_*`. `ModelStory` has `plot_importance` and `plot_relationships`. | Searched `def to_frame` on those four modules and found none. A `Protocol` would name a surface the objects do not share. |
| P6 | Most large consolidations are not safe in a small PR and should be deferred | 0.70 (medium) | **0.82** | **Strong.** Merging `apply_theme` would change colors (corporate paper `#f8f9fa` versus the dash fallback `#1e293b`). Merging the vintage predicates would reverse a check. Dashboards are 27,260 lines and 531 lines. | One consolidation is already a shim and is safe: `py_story.visualizations.themes.apply_theme` is `py_visualize.themes.apply_theme` (`is` is true). A small guard on the dash copy could be safe later. The large merges are the ones that are not. |
| P7 | The two `fact_sheet.py` modules share a filename and little behaviour | 0.20 (low) | **0.86** | **Strong.** `shap_fact_sheet` returns `n_observations`, `n_features`, `base_value`, `features`, `additivity`. `chart_fact_sheet("residuals", ...)` returns residual moments (`mean` 0, `std` 1, `acf_lag1` -0.5, `durbin_watson` 2.5 on the fixture) plus `alt_text`. | Neither module imports the other (search, none). The public names differ: `shap_fact_sheet` and `chart_fact_sheet`. |
| P8 | `py_mcp` catches errors inside each tool, and `errors.py` is not the single choke point | 0.25 (low) | **0.42** | **Strong** count, mixed direction. 20 of 22 files under `py_mcp/tools` mention `handle_tool_error` (114 mentions). 121 `except Exception` handlers: 9 are a bare `pass`, 70 contain `raise`, 42 do something else. The two files without the decorator are `model_params.py` and `_model_constants.py`. | The decorator is the shared wrapper. Most handlers re-raise, so `errors.py` is the choke point for those paths. |

Moves, same evidence as the table:

- P1: 0.55 -> 0.88. Strong. Static cycle plus the architecture test's module list. The missing `ImportError` is the disconfirm, which is why this stops at 0.88.
- P2: 0.60 -> 0.22. Strong. The ratio table.
- P3: 0.50 -> 0.70. Strong on PDP, moderate on the SHAP call shape. Not higher, because shap was not run.
- P4: 0.55 -> 0.90. Strong. Three executed decisions.
- P5: 0.35 -> 0.18. Moderate. The method lists.
- P6: 0.70 -> 0.82. Strong on the unsafe merges. The existing re-export keeps it under 0.90.
- P7: 0.20 -> 0.86. Strong. Both functions ran.
- P8: 0.25 -> 0.42. Strong count, split verdict.

Not a confirming review. P2 and P5 fell. The brief's line counts were close on `model_comparison_cb.py` (7,038), `backtest_plots.py` (1,878) and `shap_plots.py` (715), and off on `py_signals/visualization` (measured 7,118 Python lines, brief said about 9,600) and `py_visualize/dash` (measured 27,260, brief said about 27,800). `py_visualize` total is 33,789. An extra import-time edge the brief did not list: `py_skills_ai/hooks/pit_leak.py` imports `py_backtest`.

A normalised-AST hash was tried and discarded. It collided `py_story/export/pdf_report.py:_get_pdf_css` (78 lines) with `py_visualize/dash/themes.py:get_default_theme` (15 lines). Name-and-string normalisation erased the differences. `difflib` on the source is the measure used below.

Import-time edges (statement count, file count), from the AST walk. Lazy and `TYPE_CHECKING` are separate and are not in this list:

| src | dst | statements | files |
|---|---|---|---|
| py_mcp | py_optimize | 3 | 1 |
| py_mcp | py_sensitivity | 2 | 1 |
| py_mcp | py_story | 1 | 1 |
| py_sensitivity | py_visualize | 1 | 1 |
| py_skills_ai | py_backtest | 1 | 1 |
| py_story | py_visualize | 1 | 1 |
| py_visualize | py_story | 2 | 1 |

Lazy statement counts that match the brief: `py_story` -> `py_sensitivity` 5 statements in 3 files; `py_backtest` -> `py_story` 10 in 1 file; `py_backtest` -> `py_sensitivity` 3 in 2 files; `py_interpret` -> `py_sensitivity` 1 in 1 file. `py_mcp` reaches every package in the nine except `py_skills_ai`.

Import-time cycle: `py_story` -> `py_visualize` -> `py_story`. With lazy edges included, a second cycle appears: `py_sensitivity` -> `py_visualize` -> `py_story` -> `py_sensitivity`.

## §2 Surviving change set — ranked by fitness

`fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`

Axes 0 to 5. Blast, gap and realised risk 0 to 5. This PR implements pins and the regenerating script. It does not apply the library edits. Those wait for SW9, after the package owners in flight have landed.

### Gen 0 seeds

Eighteen seeds. One line each. Claim, primary axis, seed family.

1. C01 Move the two `py_story` imports in the dash callback into the function that uses them. F2. Prior.
2. C02 Merge the two `apply_theme` functions. F3. Prior.
3. C03 Fold `py_signals/visualization` into `py_visualize`. F3. Prior.
4. C04 Merge `ShapEngine` and `DivergenceExplainer`. F1. Prior.
5. C05 Route signals `TreeExplainer` through `build_tree_explainer`. F1. Prior.
6. C06 One vintage predicate for all three call sites. F2. Prior.
7. C07 A shared result `Protocol`. F3. Prior.
8. C08 Leave the two dashboards unmerged. F3. Prior, deliberate omission.
9. C09 Extend `test_no_circular_imports` to the nine packages. F2. Contract.
10. C10 Pin the two PDP grids. F1. Contract (`relationships.py` already says sensitivity centers).
11. C11-port Point story's XGBoost rename at `sanitize_feature_names`. F1. Lineage (the bracket-only replace is the pre-fix code described in `shap_engine.py`).
12. C11-pin Pin the rename strings and the cleaner outputs. F1. Lineage.
13. C12 Deduplicate `_clean_numeric_data` only. F3. Lineage.
14. C13 Pin the three point-in-time decisions and do not unify them. F2. Absence.
15. C14 Do not merge the fact-sheet modules. F3. Absence.
16. C15 Count MCP `except Exception` and leave the handlers. F2. Absence.
17. C16 Make dash `apply_theme` reject unknown theme names. F1. Contract (the signature's `Literal` is not enforced).
18. C17 Leave signals visualization where it is. F3. Absence.
19. C18 Regenerating overlap script. F1. Absence (no package owns the count).

C11 was split into a port and a pin before selection, because they are different changes. That is 19 scored rows.

Gen 0 fitness, arithmetic:

| id | F1 | F2 | F3 | F4 | blast | gap | realised | fitness |
|---|---|---|---|---|---|---|---|---|
| C03 | 1 | 1 | 2 | 1 | 5 | 0 | 0 | 1.2+1.2+2+0.8 -10 +0 = **-4.8** |
| C04 | 1 | 1 | 2 | 1 | 5 | 1 | 1 | 1.2+1.2+2+0.8 -10 -1 +1.5 = **-4.3** |
| C07 | 1 | 1 | 2 | 2 | 4 | 1 | 1 | 1.2+1.2+2+1.6 -8 -1 +1.5 = **-1.5** |
| C05 | 3 | 2 | 2 | 1 | 3 | 2 | 2 | 3.6+2.4+2+0.8 -6 -2 +3 = **3.8** |
| C06 | 2 | 2 | 3 | 1 | 5 | 0 | 5 | 2.4+2.4+3+0.8 -10 +7.5 = **6.1** |
| C12 | 2 | 3 | 4 | 1 | 3 | 0 | 1 | 2.4+3.6+4+0.8 -6 +1.5 = **6.3** |
| C01 | 4 | 3 | 3 | 1 | 4 | 1 | 3 | 4.8+3.6+3+0.8 -8 -1 +4.5 = **7.7** |
| C17 | 3 | 1 | 4 | 0 | 1 | 0 | 1 | 3.6+1.2+4+0 -2 +1.5 = **8.3** |
| C11-port | 5 | 3 | 2 | 2 | 4 | 1 | 3 | 6+3.6+2+1.6 -8 -1 +4.5 = **8.7** |
| C15 | 2 | 3 | 2 | 1 | 1 | 1 | 2 | 2.4+3.6+2+0.8 -2 -1 +3 = **8.8** |
| C02 | 3 | 2 | 4 | 2 | 5 | 0 | 5 | 3.6+2.4+4+1.6 -10 +7.5 = **9.1** |
| C08 | 3 | 2 | 4 | 0 | 1 | 1 | 2 | 3.6+2.4+4+0 -2 -1 +3 = **10.0** |
| C09 | 4 | 4 | 2 | 1 | 3 | 1 | 4 | 4.8+4.8+2+0.8 -6 -1 +6 = **11.4** |
| C14 | 4 | 2 | 3 | 1 | 1 | 0 | 2 | 4.8+2.4+3+0.8 -2 +3 = **12.0** |
| C16 | 5 | 3 | 2 | 2 | 4 | 0 | 5 | 6+3.6+2+1.6 -8 +7.5 = **12.7** |
| C11-pin | 5 | 3 | 2 | 1 | 1 | 0 | 4 | 6+3.6+2+0.8 -2 +6 = **16.4** |
| C18 | 5 | 3 | 3 | 2 | 1 | 0 | 4 | 6+3.6+3+1.6 -2 +6 = **18.2** |
| C10 | 5 | 4 | 2 | 1 | 1 | 0 | 5 | 6+4.8+2+0.8 -2 +7.5 = **19.1** |
| C13 | 5 | 5 | 2 | 2 | 1 | 0 | 5 | 6+6+2+1.6 -2 +7.5 = **21.1** |

Median of 19 scores is the 10th, **8.8**. Cull strictly below 8.8. Elites: best F1 is C13 (already kept), best F2 is C13, best F3 is C08 (10.0, kept), best F4 is C13. C17 is F3=4 but not the best F3, and it is below the median, so it is culled. Diversity floor is met by C08 and C14, both deliberate omissions on F3.

Culled at gen 0: C03, C04, C07, C05, C06, C12, C01, C17, C11-port.

### Gen 1 mutations

One narrower variant of each gen-0 survivor.

| id | mutation | F1 | F2 | F3 | F4 | blast | gap | realised | fitness |
|---|---|---|---|---|---|---|---|---|---|
| C13a | Name the two inequalities a later shim would have to keep (`as_of >= observation` versus `vintage day <= observation day`) and pin the three frames | 5 | 5 | 3 | 2 | 1 | 0 | 5 | 6+6+3+1.6 -2 +7.5 = **22.1** |
| C10a | Pin grids and centering, and treat story's centering note as the contract rather than a bug | 5 | 5 | 2 | 1 | 1 | 0 | 5 | 6+6+2+0.8 -2 +7.5 = **20.3** |
| C02a | Do not merge. The story name is already the shim. Pin the color split | 5 | 3 | 4 | 1 | 1 | 0 | 5 | 6+3.6+4+0.8 -2 +7.5 = **19.9** |
| C18a | One JSON document, sorted keys, quoted by the report | 5 | 3 | 4 | 2 | 1 | 0 | 4 | 6+3.6+4+1.6 -2 +6 = **19.2** |
| C11a | Pin the cleaner (values match) and the rename strings together. Do not port the sanitiser. Realised 5 because `grp[T.mid age]` already becomes two different strings | 5 | 4 | 3 | 1 | 1 | 0 | 5 | 6+4.8+3+0.8 -2 +7.5 = **20.1** |
| C16a | Pin "anything other than light uses `#1e293b`". Do not raise yet: the theme store also sends `dark` and `bp`, and both currently fall through to that palette | 5 | 3 | 2 | 1 | 1 | 0 | 5 | 6+3.6+2+0.8 -2 +7.5 = **17.9** |
| C09a | Recommend the architecture-test extension. Do not edit `test_dependencies.py` | 4 | 4 | 2 | 1 | 1 | 1 | 4 | 4.8+4.8+2+0.8 -2 -1 +6 = **15.4** |
| C14a | Pin one number from each fact sheet | 5 | 2 | 3 | 1 | 1 | 0 | 3 | 6+2.4+3+0.8 -2 +4.5 = **14.7** |
| C15a | Split the 121 handlers into pass / raise / other (9 / 70 / 42) | 3 | 3 | 2 | 1 | 1 | 1 | 3 | 3.6+3.6+2+0.8 -2 -1 +4.5 = **11.5** |
| C08a | Defer the dashboard merge with the measured line counts. Gap 0 on the sizes. The apps were not launched | 3 | 2 | 4 | 0 | 1 | 0 | 2 | 3.6+2.4+4+0 -2 +3 = **11.0** |

Sorted gen-1 fitness: 11.0, 11.5, 14.7, 15.4, 17.9, 19.2, 19.9, 20.1, 20.3, 22.1. Median of 10 is the average of the 5th and 6th, (17.9+19.2)/2 = **18.55**.

Cull below 18.55: C16a, C09a, C14a, C15a, C08a. Rescue C08a for the diversity floor (deliberate F3 omission; the other F3 omission above the line is C02a). C16a's content is folded into C02a at gen 2, so the cull does not drop the color pin.

Previous best was 21.1. C13a at 22.1 beats it, so gen 2 runs.

### Gen 2 crossover

C02a and C16a are one root cause: two `apply_theme` contracts. Merged.

### C-theme: keep both apply_theme functions, pin the colors

Fitness: 21.9 (F1=5 -> 6; F2=4 -> 4.8; F3=4 -> 4; F4=2 -> 1.6; blast 1 -> -2; gap 0 -> 0; realised 5 -> +7.5). Sum 6+4.8+4+1.6-2+7.5 = 21.9. Axes: F3 primary, F1 tied.

Confidence: 0.9. Evidence: strong. `story_apply is theme_apply` is true. `dash_apply is theme_apply` is false. Corporate paper `#f8f9fa` and plot `#ffffff` from `py_visualize.themes`. Dash `apply_theme(fig, "corporate")` sets paper and plot to `#1e293b` because `get_theme_colors` returns `THEME_EMERALD_DARK` for every name other than `"light"` (`plots.py:132-134`) and the layout uses `colors["background"]` for both. `custom_colors` raises `TypeError` on the dash function. Registry deepcopy holds: a custom paper color does not stick on the next corporate call.

Blast radius: 1 for the pin. A later edit that rejects unknown names is blast 4, because `dark` and `bp` currently select this same dark palette.

Realised risk: 5. The wrong palette is what the function returns today.

Problem: callers of the dash function who pass a `py_visualize.themes` name get emerald dark with no warning.

Change: none in library code. Pin the colors, the identity, and the `TypeError`.

Owns: the new test and the script, when this is implemented. The library files stay untouched.

Depends on: none for the pin. A later behavior change waits on the in-flight owner of `py_visualize` and `py_story`.

Risk if wrong: a pin that freezes the silent fallback makes SW9's guard look like a failure until they update the test. That is the point of the pin.

### C13a: keep the three point-in-time checks, pin the decisions

Fitness: 22.1 (F1=5 -> 6; F2=5 -> 6; F3=3 -> 3; F4=2 -> 1.6; blast 1 -> -2; gap 0 -> 0; realised 5 -> +7.5).

Confidence: 0.9. Evidence: strong. Commands were the three frames in the behaviour script.

Blast radius: 1 for the pin. Unifying the predicates would be blast 5.

Realised risk: 5. The opposite decisions happen on the frames today.

Problem: a shared helper with one inequality would make either backtest or signals wrong.

Change: none in library code. Pin accept versus the exception type on three frames, and pin `pit_leak.check` plus the synthetic blank (`4` rows, `3` NA, kept `y` noised).

Proposed later shim, not built here: two functions with different names, one for "as-of is on or after the observation" (`validate_vintage_data`) and one for "vintage day is not after the observation day" (`_validate_vintage_integrity`). `pit_leak.check` stays a third predicate (`revision_date` versus `as_of`).

Depends on: none for the pin. Any move waits on the owners of `py_backtest`, `py_signals` and `py_skills_ai`.

### C10a: pin both partial-dependence contracts

Fitness: 20.3 (F1=5 -> 6; F2=5 -> 6; F3=2 -> 2; F4=1 -> 0.8; blast 1 -> -2; gap 0 -> 0; realised 5 -> +7.5).

Confidence: 0.86. Evidence: strong on the two private grid helpers. The public `partial_effects` and `sensitivity()` paths were not both driven through a `WorkflowFit`.

On `LinearRegression`, 50 rows, `default_rng(0)`, `grid_resolution=5`:

- interpret brute grid `[-1.139579, 1.219754, 3.579087, 5.93842, 8.297753]`, mean of `y` is not 0
- sensitivity grid `[-2.325031, -0.516183, 0.170195, 1.238628, 8.392052]`, mean of the centered curve is 0

`py_story/analysis/relationships.py:145-149` already says the sensitivity curves are centered and that story uses them for shape. That half is a contract. The 5th-95th versus full-range grid is a separate disagreement and is not excused by that note.

Depends on: a later grid change in `py_sensitivity` waits on textbook-swarm WS2, which owns that package. `py_interpret` waits on its wave A owner.

### C11a: pin the only copied helper, and the rename beside it

Fitness: 20.1 (F1=5 -> 6; F2=4 -> 4.8; F3=3 -> 3; F4=1 -> 0.8; blast 1 -> -2; gap 0 -> 0; realised 5 -> +7.5).

Confidence: 0.84. Evidence: strong on the strings and on the cleaner values. A fitted XGBoost story run was not done, so the claim stops at the column names.

`_clean_numeric_data` ratio 0.9987, 61 lines each, equal values on boxed scientific notation, one-element lists, and plain text. `grp[T.mid age]` becomes `grp_T.mid age_` in `RelationshipAnalyzer._apply_engine_column_renaming` and `grp_T_mid_age_` in `sanitize_feature_names`. The story method also handles only `engine == "xgboost"`, not `catboost`.

Depends on: owners of `py_story` and `py_interpret`. Do not port the sanitiser until someone fits an XGBoost model through the story path and checks `feature_names_in_`.

### C18a: regenerating script

Fitness: 19.2 (F1=5 -> 6; F2=3 -> 3.6; F3=4 -> 4; F4=2 -> 1.6; blast 1 -> -2; gap 0 -> 0; realised 4 -> +6).

Confidence: 0.8. Evidence: the script is the implementation of this row. Phase 4 times it.

Change: `scripts/analysis/submodule_overlap.py` prints one JSON object. The report quotes it. A test checks the quote against a fresh run.

### C08a: do not merge the dashboards

Fitness: 11.0 (F1=3 -> 3.6; F2=2 -> 2.4; F3=4 -> 4; F4=0 -> 0; blast 1 -> -2; gap 0 -> 0; realised 2 -> +3). Retained under the diversity floor after gen 1, and again after gen 2 because it is the deliberate omission.

Confidence: 0.7. Evidence: moderate on size (line counts), weak on behaviour (neither app was launched). Gap for the size claim is 0. The low fitness is the gap on behaviour plus low reach.

`py_visualize/dash` is 27,260 Python lines, of which `model_comparison_cb.py` is 7,038. `py_story/dash` is 531 lines (`interactive_dashboard.py` and its `__init__`).

Depends on: do not start this until both dashboards' owners have merged, and even then the recommendation is to leave them.

### Gen 2 selection

After the theme crossover the set is C13a 22.1, C-theme 21.9, C10a 20.3, C11a 20.1, C18a 19.2, C08a 11.0. Median of 6 is (20.1+19.2)/2 = 19.65. C08a is below it and stays as the required omission. Nothing beats C13a's 22.1, so the loop stops.

### What this PR implements

Pins and the script, in fitness order: C13a, C-theme, C10a, C11a, C18a. C08a is a written decision, not a code change. Library refactors are deferred. A test that already passes is a status-quo pin, which this brief asks for, not a defect fix. No defect is fixed, because no library file changes.

### Dependency order for later edits

| Later change | Wait for |
|---|---|
| Anything in `py_sensitivity` (PDP grid, plots' `apply_theme` import) | textbook swarm WS2 |
| Anything in `py_optimize` (result object) | textbook swarm WS1 |
| `apply_theme` behaviour, dash callback imports | wave A owner of `py_visualize` and of `py_story` |
| vintage predicates, `pit_leak` | wave A owners of `py_backtest`, `py_signals`, `py_skills_ai` |
| `_clean_numeric_data` and the XGBoost rename | wave A owners of `py_story` and `py_interpret` |
| textbook chapters | SW11, using the textbook-impact note |
| extending `test_no_circular_imports` | whoever owns `tests/test_architecture/test_dependencies.py`. Not this PR |

This PR waits on nobody.

## §3 Culled candidates

- C03 Fold signals visualization into `py_visualize`. Fitness -4.8. 7,118 lines and no same-name body with ratio >= 0.8. Size is not duplication.
- C04 Merge the two SHAP explainers. Fitness -4.3. Different objects, no shared import, shap not run.
- C07 Shared result `Protocol`. Fitness -1.5. No `to_frame` on the four objects. Names do not match.
- C05 `build_tree_explainer` on the signals path. Fitness 3.8. Gap 2: the call shape was read, shap was not run. Blast 3 because `DivergenceExplainer` is public.
- C06 One vintage predicate. Fitness 6.1. The executed frames show the inequalities point opposite ways, so one function would break one caller.
- C12 Deduplicate the cleaner without the rename pin. Fitness 6.3. Outputs already match, so the realised risk is drift that has not happened. Folded into the pin C11a instead of a move.
- C01 Move the callback imports now. Fitness 7.7. The static cycle is real and `import py_story` / `import py_visualize` do not raise. The callback module was not imported (`dash` missing). Blast 4 on a 7,038-line callback. Deferred, not done.
- C17 Leave signals visualization (as its own scored row). Fitness 8.3. Below the gen-0 median. The decision stands inside C03's cull: do not fold it.
- C11-port the sanitiser now. Fitness 8.7. Strings differ. No XGBoost fit was run through story, so the port stays deferred. The pin is C11a.
- C15 / C15a MCP handler audit as a code change. Fitness 8.8 then 11.5. 9 `pass`, 70 `raise`, 42 other. Below the gen-1 median. `py_mcp` is not ours. Recorded for that owner.
- C09 / C09a Edit `test_dependencies.py`. Fitness 11.4 then 15.4. The file is not in the ownership list. The new characterisation test pins the cycle instead.
- C14 / C14a Merge or even a dedicated rank row for fact sheets. Fitness 12.0 then 14.7. Below the gen-1 median. Decision stands: do not merge. The test still pins one number from each, because the objective asks for pins on the duplicated filenames' behaviour.
- C16 as a raise-on-unknown-theme change. Fitness 12.7. `dark` and `bp` currently fall through to the dark palette (`theme_presets.py` resolves mode, and `get_theme_colors` treats every non-`light` name as emerald dark). Raising would change that. The pin is inside C-theme.

## §4 Calibration statement

Phase 4 falsifiers were run after the tests existed. The library file touched for the break was reverted. `git diff` on `py_visualize/themes.py` is empty, and the corporate paper string is `#f8f9fa` again.

| Claim | Falsified if |
|---|---|
| Import-time cycle story <-> visualize | The script's cycle list does not contain it, or `themes.py` no longer imports `py_visualize.themes` at module level |
| Architecture tests miss that cycle | `test_no_circular_imports` gains the nine packages, or importing `py_story` raises |
| apply_theme color split | `dash apply_theme(fig, "corporate")` paper background is `#f8f9fa`, or the story re-export is not the same object |
| Vintage inequalities oppose | Both functions accept, or both reject, the as-of-after-observation frame |
| PDP grids differ | The two helpers return allclose grids and the sensitivity curve is not centered |
| Cleaner values match and rename strings differ | The fixture values diverge, or both renames return `grp_T_mid_age_` |
| Fact sheets differ | `shap_fact_sheet` grows an `alt_text` key, or `chart_fact_sheet` returns `features` |
| Script reproduces the report | The fenced JSON in the report differs from a fresh run |
| Pins bite | Changing the corporate paper color in `py_visualize/themes.py` does not fail `test_apply_theme_import_paths_and_colors` |

Seen directly: the edge counts, the color hexes, the vintage exceptions, the PDP grids, the cleaner values, the rename strings, the fact-sheet dicts, the MCP handler split, the line counts, and the pin break below.

Inferred: that a fitted XGBoost story path would fail on `grp[T.mid age]`; that importing the dash callback would not raise a cycle (dash was absent); that the 42 "other" MCP handlers are a mix of logs and fallbacks.

Could not verify: shap numeric agreement; either dashboard actually running; `mkdocs` until Phase 4; whether `dark` from the theme store reaches `apply_theme` as the string `dark` or as `emerald_dark`.

Least confident finding: C08a, the dashboard omission. The line counts are solid. The claim that the apps should stay apart is a judgment from size and from not having launched them.

Priors: two fell (P2, P5), one barely moved (P8), the rest rose on executed checks. The brief's 9,600-line signals visualization figure does not match the tree. That is the surprise that keeps this from being a confirming pass.

Phase 4 result. The corporate paper color in `py_visualize/themes.py` was changed from `#f8f9fa` to `#000000` and the pin was run:

```
FAILED tests/test_architecture/test_consolidation_characterisation.py::test_apply_theme_import_paths_and_colors
E   AssertionError: assert '#000000' == '#f8f9fa'
E     - #f8f9fa
E     + #000000
1 failed, 2 warnings in 1.93s
```

The file was restored with `git checkout -- py_visualize/themes.py`. The same test then passed (`1 passed in 1.80s`). The other characterisation tests had already passed as a set: `9 passed in 7.17s`.

The script's own run took 4.97 seconds and its JSON matches the fence (that test is one of the nine). `dash` was still absent, so the callback import was not executed. Shap was not installed, so the SHAP numeric comparison stays unchecked. Least confident finding remains C08a.
