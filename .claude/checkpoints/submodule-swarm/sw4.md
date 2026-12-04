# SW4 ledger: py_visualize

Workstream: SW4. Package: `py_visualize`. Branch: `submodule-swarm/sw4-visualize`.
Reader boundary: credences, evidence grades, fitness and generation tables stay in this file.

## Status

Phase 0 committed in `9c684115f` before any `py_visualize` source was opened.
Phase 1 and Phase 2 were committed in `3908b9d28` before the first library fix.
Implemented, in fitness order: C-1 (`c97709771`), C-2 (`e96b9f711`), the PACF cap the gallery exposed (`faf00c1bd`), C-3 (`8e22e5d4e`), C-4 (`8167ffe4f`).
Phase 4 falsifiers are recorded at the bottom. Textbook note: `docs/reviews/2026-12-submodule-swarm/sw4-textbook-impact.md`.

Counts measured this run (`find` / `wc -l`):

- 52 Python files under `py_visualize`, 33,789 lines
- `py_visualize/dash`: 27,260 lines (the brief's 27.8k was close, not exact)
- `py_visualize/dash/callbacks/model_comparison_cb.py`: 7,038 lines
- `tests/test_visualize`: 34 `test_*.py` files, 8,440 lines

Ownership is unchanged. No file outside that list will be edited.

## Phase 0 priors

Written before opening `py_visualize` source. Credences are a working heuristic, not calibrated probabilities. Confidence is in plain words beside each number. "This is fine" priors are capped at 0.75. New hypotheses start at 0.25 or lower.

| # | Prior (before reading the code) | Credence | Confidence |
|---|---|---|---|
| P1 | The two `apply_theme` definitions are not equivalent, and one caller may use the wrong one | 0.45 | medium |
| P2 | `model_comparison_cb.py` contains self-contained helpers that can move to a sibling module with no behaviour change | 0.60 | medium |
| P3 | Some top-level plot functions lack a test that checks the returned figure's content, not only that the call did not raise | 0.65 | medium |
| P4 | The fact-sheet helpers in `py_visualize` and `py_interpret` share a schema that is defined twice | 0.50 | medium |
| P5 | Plot functions mutate global matplotlib state (`rcParams`) and do not restore it | 0.35 | low |
| P6 | Dash callbacks that import `py_story` lazily fail with an uncaught import error when the story extras are absent, instead of a callback-level message | 0.25 | low |
| P7 | Public plot functions disagree on `ax=` and on whether they return a figure or the axes | 0.25 | low |

## Prior updates

| # | Claim | Prior | Posterior | Evidence and grade | Disconfirming search |
|---|---|---|---|---|---|
| P1 | two `apply_theme` bodies, and a wrong caller | 0.45 | **0.20** on the conjunction; **0.85** that the bodies differ | **Strong** for the bodies: `themes.py:257` is `(fig, theme="emerald_dark", custom_colors=None)` over `THEMES` (corporate, academic, minimal, dark, emerald_dark, light, bp) and sets `paper_bgcolor` from `colors["paper"]`. `dash/components/plots.py:212` is `(fig, theme: Literal["emerald_dark","light"]="emerald_dark")`, paints paper and plot from `colors["background"]`, and `get_theme_colors` returns the dark dict for every name other than `"light"`. **Moderate** against a wrong caller: every library module, `py_sensitivity/plots.py:18`, and `py_story/visualizations/themes.py` (a re-export of `py_visualize.themes`) use the library function. Dash callbacks import `py_visualize.dash.components.plots.apply_theme`. No cross-wiring. | Searched `def apply_theme` and every `apply_theme(` import. The story module is not a third implementation. |
| P2 | self-contained helpers can move | 0.60 | **0.80** | **Moderate.** `add_hierarchy_columns` (line 74), `transform_model_ids_for_grouped_analysis` (line 111) and `aggregate_by_hierarchy` (line 145) use only pandas and their arguments. They do not close over Dash state. `aggregate_by_hierarchy` has no caller (grep of the name hits the definition only). The transform helper is copied in `model_details_cb.py:29` and the copies already disagree. | Searched for callback `Input`/`Output` use inside those three functions. None. |
| P3 | content tests are missing for some public plots | 0.65 | **0.80** | **Strong.** `plot_quantile_scatter` is in `__all__` and `tests/` has zero matches for the name. `plot_calibration` is only touched by `tests/test_yardstick/test_pit_reliability.py`, which checks `len(fig.data) >= 1`. ACF, correlation, decomposition and several curve plots already assert trace values or titles, so the gap is not universal. | Read `test_acf_pacf.py`, `test_correlation.py`, `test_decomposition.py`, `test_curves_plots.py`. |
| P4 | fact sheets share one schema defined twice | 0.50 | **0.10** | **Strong.** `chart_fact_sheet` returns `plot_type`, `alt_text` and residual or forecast stats. `shap_fact_sheet` returns `n_observations`, `features` and `additivity`. Different inputs, different keys, different tests. | Read both modules end to end looking for a shared key list or helper. None. |
| P5 | plots mutate `rcParams` and leave them | 0.35 | **0.05** | **Strong.** Grep of `matplotlib`, `pyplot`, `plt.`, `seaborn`, `rc_context`, `mpl.rc` under `py_visualize` hits one comment (`model_comparison_cb.py:4134`). The package draws Plotly figures. | Searched for a save/restore of `rcParams`. There is nothing to restore. |
| P6 | missing `py_story` becomes an uncaught import error | 0.25 | **0.10** | **Moderate.** `model_comparison_cb.py:14-21` catches `ImportError` and sets `HAS_STORY`. The PDP branch at lines 4394-4403 returns an `html.Div` whose text is `py_story package not installed...`. Not executed with the import forced to fail yet. | Read every `py_story` import under `py_visualize`. One site, and it is guarded. |
| P7 | `ax=` / `return_fig` disagree across plot functions | 0.25 | **0.08** | **Strong.** Grep of `ax` and `return_fig` under `py_visualize` hits no parameter. Public `plot_*` functions return `plotly.graph_objects.Figure`. | Looked for a matplotlib `ax=` plot to compare. None in this package. |

The priors did not all get stronger. P1's conjunction, P4, P5, P6 and P7 moved down. That is the disconfirming pass.

Extra observation, not a prior: `add_hierarchy_columns` uses `pd.cut` with the label `Winter` twice. On pandas 3.1.2 that call returns `['Winter', 'Spring', 'Summer', 'Fall', 'Winter']` for months 1, 3, 6, 9, 12. Not a defect.

`test_dash/test_theme_presets_parity.py:120` asserts preset `paper_bgcolor == tokens["background"]`. Changing the dash theme's paper colour would fight that test. Left alone.

## Surviving change set ranked by fitness

`fitness = sum(axis score x weight) - 2 x blast_radius - 1 x evidence_gap + 1.5 x realised_risk`

Axes 0 to 5. Weights: F1 x1.2, F2 x1.2, F3 x1.0, F4 x0.8.

### C-1. One stable grouped-id helper. Fitness 13.4

`transform_model_ids_for_grouped_analysis` lives twice. Both copies end in `list(set(...))`.

Reproduced with the comparison copy's algorithm, input `["wflow_b | east | linear_reg", "wflow_a | west | ridge", "wflow_b | west | linear_reg"]`:

- `PYTHONHASHSEED=0` returns `wflow_a` then `wflow_b`
- `PYTHONHASHSEED=2` returns `wflow_b` then `wflow_a`
- a string argument is iterated as characters (`'b', 'w', 'a', ...`)

The details copy already wraps a string and keeps `None` and `"All"`. The comparison copy does not. `model_details_cb.py` then takes `transformed[0]` in the dynamic-table callbacks.

Move one function to `py_visualize/dash/utils/model_ids.py`. Re-export the same name from both callback modules. Keep first-seen order. Treat a string as one id. Return a falsy input unchanged. Keep `None` and `"All"` entries.

F1=4 -> 4.8; F2=4 -> 4.8; F3=4 -> 4.0; F4=1 -> 0.8; blast 3 -> -6; gap 1 -> -1; realised 4 -> +6.0.
4.8 + 4.8 + 4.0 + 0.8 - 6 - 1 + 6.0 = 13.4.

Blast stays at 3 because both names are imported by dashboard callbacks. The filter callers use membership, so a stable order does not change which rows match. `transformed[0]` stops depending on the process hash.

### C-2. `plot_quantile_scatter(group_col=)` actually splits the figure. Fitness 13.0

`residuals.py:876` documents `group_col` as "Optional column to facet/filter by." The body never reads it. There is no test. Default calls stay one panel. A passed column becomes one panel per observed value, quantiles still cut on the whole series, missing column raises `ValueError`.

F1=5 -> 6.0; F2=3 -> 3.6; F3=0 -> 0; F4=3 -> 2.4; blast 2 -> -4; gap 1 -> -1; realised 4 -> +6.0.
6.0 + 3.6 + 0 + 2.4 - 4 - 1 + 6.0 = 13.0.

Blast is 2, not 3: the name is public, and the default (`group_col=None`) path stays. Only a caller who already passed `group_col` sees a change, and today that argument does nothing.

### C-3. Public plot gallery smoke test. Fitness 10.8

No test calls every `plot_*` name in `py_visualize.__all__` on a tiny fixture, checks a `go.Figure`, and checks that matplotlib's figure list stays empty under Agg. This is a missing check, not a library defect. It stays because the workstream requires it, and because P3 is specifically about missing content checks. `plot_calibration` is called from its module so the gallery does not depend on C-4.

F1=2 -> 2.4; F2=4 -> 4.8; F3=1 -> 1.0; F4=2 -> 1.6; blast 0 -> 0; gap 2 -> -2; realised 2 -> +3.0.
2.4 + 4.8 + 1.0 + 1.6 - 0 - 2 + 3.0 = 10.8.

If the gallery fails on unchanged code, that failure becomes its own defect and is fixed in this change. If it passes, the commit is the test only.

### C-4. Export `plot_calibration` from `py_visualize`. Fitness 6.2

`calibration.py:10` defines `plot_calibration(...) -> go.Figure`. `__init__.py` does not import it. `from py_visualize import plot_calibration` fails. `curves.py` already imports `py_yardstick` at package import, and `py_yardstick` does not import `py_visualize`, so the export adds no cycle. Signature and the bare `except Exception` around `apply_theme` stay. The except is culled as its own change (below).

F1=2 -> 2.4; F2=2 -> 2.4; F3=1 -> 1.0; F4=3 -> 2.4; blast 2 -> -4; gap 1 -> -1; realised 2 -> +3.0.
2.4 + 2.4 + 1.0 + 2.4 - 4 - 1 + 3.0 = 6.2.

## Generation log

Gen 0, 17 seeds. One line each. Claim, axis, seed.

1. Dash callers feed library theme names into the dash `apply_theme` and get the wrong palette. F1. Prior P1.
2. Move `add_hierarchy_columns`, `transform_model_ids_for_grouped_analysis` and `aggregate_by_hierarchy` out of the callback file. F3. Prior P2.
3. Public plots lack trace-level tests. F2. Prior P3.
4. Collapse the two fact sheets onto one schema. F3. Prior P4.
5. Save and restore matplotlib `rcParams` around every plot. F1. Prior P5.
6. Catch a missing `py_story` import inside the comparison callbacks. F2. Prior P6.
7. Give every plot `ax=` and `return_fig`. F3. Prior P7.
8. `plot_quantile_scatter`'s `group_col` is documented and unused. F1. Contract (docstring versus body).
9. `plot_calibration`'s `except Exception` hides theme failures. F2. Contract.
10. Pin both `apply_theme` signatures with a test so they cannot be swapped. F2. Contract.
11. The details copy of the id helper handles a string, `None` and `"All"`; the comparison copy does not. F1. Lineage (half-fixed sibling).
12. `list(set(...))` makes grouped ids hash-ordered in both copies. F1. Lineage (the same last line left in both).
13. A gallery smoke test of every public `plot_*` under Agg. F2. Absence.
14. `plot_calibration` is missing from `py_visualize.__all__`. F4. Absence.
15. Add a scale-location plot because `py_story` has one and the storytelling chapter calls it. F4. Absence, textbook.
16. Add the chapter 85 heteroscedasticity bar and Cook's-distance stem as library plots. F4. Absence, `textbook/scripts/generate_ch85_diagnostics_figures.py`.
17. Move `create_summary_stats_table` (lines 207-891, about 684 lines) out of the callback file. F3. File size.

Gen 1, narrower variants. Culled here are listed in the next section. Survivors entering Gen 2: 8 narrowed to "panels, default path unchanged"; 11 and 12 narrowed to the comparison/details pair only; 2 narrowed to the id helper only (`aggregate_by_hierarchy` has no caller, season labels already work); 13 and 14 unchanged; 3 narrowed to `plot_quantile_scatter` plus the gallery, because ACF, correlation and decomposition already assert content.

Gen 2 crossover. 11 + 12 + the narrowed 2 become C-1 (one root: two copies, hash order, uneven guards). 8 + the quantile half of 3 become C-2. 13 stays C-3. 14 stays C-4. Nothing in Gen 2 beat a merge of those four, so the loop stops.

Elitism kept C-2 as the best F1 and C-3 as the best F2. C-1 is the F3 survivor. C-4 is the deliberate smaller F4 survivor. Median fitness of the four is (13.4 + 13.0) / 2 = 13.2. C-3 and C-4 sit below that median and are kept by the F2 elite slot and by the "at least two F3 or deliberate omissions" rule: C-1 is the F3 change, and C-4 is kept on purpose because the export is a few lines and the gallery should be able to import the name from the package.

## Culled candidates

- Merge the two `apply_theme` functions. Bodies differ on purpose. `py_story` and `py_sensitivity` depend on the library signature. Dash presets pin paper to the background token.
- A lock test that only restates today's theme contracts. It would pass on unchanged code. Recorded here instead of shipped as a fix. Library signature stays `(fig, theme="emerald_dark", custom_colors=None) -> Figure`.
- Shared fact-sheet schema. The keys do not overlap.
- Matplotlib `rcParams` guards. No matplotlib calls.
- A new `py_story` import guard. The existing `HAS_STORY` branch already returns a message. Falsifier still to run: import the callback module with `py_story` blocked and call the branch. If that raises, this cull is wrong and the guard comes back.
- `ax=` / `return_fig` across Plotly functions. There is no matplotlib axis API in this package.
- `plot_calibration`'s bare `except Exception`. `apply_theme` warns and falls back on an unknown theme, so the handler does not fire for that case. No observed swallowed error. Left in place.
- Delete `aggregate_by_hierarchy`. It has no caller. Deletion is avoided. Left in the callback module.
- Delete the dead `try: pass` / empty trace loop in `themes.apply_theme`. No behaviour change, no failing test.
- Scale-location plot in `py_visualize`. `py_story.visualizations.residual_plots.plot_scale_location` already draws sqrt of absolute residuals against fitted. The storytelling chapter imports that. Copying it would overlap `py_story`.
- Chapter 85 heteroscedasticity bars and the Cook's stem. Those scripts redraw one chapter's teaching figure. `plot_influence` and `plot_prediction` / `plot_residual_*` already exist and the same script calls them. Not a second use of a missing chart type.
- Move `create_summary_stats_table`. About 684 lines of Dash table markup. Over a small extraction, and close to the 800-line cap. Deferred.
- Change dash `paper_bgcolor` to `colors["paper"]`. An existing parity test asserts the background token.

## Deferred candidates

- Extract `create_summary_stats_table` and `create_metrics_by_aggregation_table` (from line 892) into `dash/components/tables.py`, re-exporting the names from `model_comparison_cb`. Do it only with the existing `test_metrics_table_integration.py` still importing the callback path.
- Teach `themes.apply_theme` to paint `xaxis2` / `yaxis2` explicitly. `update_xaxes` with no selector already updates every x axis in current Plotly. Confirm before touching the shared function.
- Run the PDP callback with `py_story` uninstalled if the import-block falsifier fails.

## Calibration statement

What was run, and failed on the old code: the grouped-id tests (6 failed, 1 passed: the details copy already accepted a string), the quantile tests (3 failed, the one-panel test passed), `plot_pacf` on 36 points (`ValueError: requested nlags 20 must be < 18`), and `from py_visualize import plot_calibration` (`ImportError`). After the changes those tests pass. `PYTHONHASHSEED=0` and `PYTHONHASHSEED=2` both pass the id tests. The gallery call itself took 0.62s. `inspect.signature(apply_theme)` is still `(fig, theme='emerald_dark', custom_colors=None) -> Figure`.

`tests/test_visualize`: 641 passed, 3 skipped (kaleido export, twice in `test_theme_consistency.py`). `tests/test_architecture`: 298 passed, 4 skipped, after installing FastAPI so `test_generated_catalog.py` could import the dashboard route. That install is local only.

`black --check py_visualize` is clean. `ruff check py_visualize` reports 1093 findings under ruff 0.17's default rules. The new `model_ids.py` is clean. `residuals.py` fixable findings are back to 16, the same count as `origin/main`. `mypy py_visualize` reports 337 errors in 41 files, dominated by missing pandas stubs and pre-existing dash annotations. The id-helper return is `Any` so those call sites did not grow a new error.

What was inferred: filter callers use membership, so a stable id order does not change which rows match. No Dash session was clicked through.

Least-confident finding: still C-1's on-screen effect. The hash flip is measured. The UI consequence is inferred from `transformed[0]` and from `filter_data`.

Priors: five of seven moved down. P2 and P3 moved up. The season-label guess (duplicate `Winter` in `pd.cut`) was checked on pandas 3.1.2 and again on 2.3.3 and both returned `['Winter', 'Spring', 'Summer', 'Fall', 'Winter']`. Not a defect.

`py_story` import falsifier: not executed with the package blocked. The source still sets `HAS_STORY = False` and the PDP branch returns the install message. That cull stands on a direct read, grade moderate.

### Falsifiers, after the changes

- C-1: first-seen order, string input, `None`, and `"All"` pass from both callback modules. Hash seeds 0 and 2 agree.
- C-2: two groups produce annotation titles `north` and `south`, and the x values stay in their panel. `group_col=None` has no `xaxis2`. An unknown column raises `ValueError`.
- C-3: gallery returns a figure with at least one trace for every `plot_*` in `__all__` plus `plot_calibration`, and `plt.get_fignums()` is empty. Under 60 seconds.
- C-4: package import works. Reliability figure names are `perfect` and `observed`. The perfect trace is `(0, 0)` to `(1, 1)`.
- `themes.apply_theme` signature unchanged.
- Owned paths only, once `textbook/_site` is restored. MkDocs `build --strict` cleans that directory because `site_dir` is `_site`. Those deletions are not part of the change.
