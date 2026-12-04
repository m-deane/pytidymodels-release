# What the December 2026 consolidation changed

One copied helper moved. The disagreements SW8 pinned were left where they are.

## What moved

`clean_numeric_frame(data)` is in `py_core/numeric_clean.py`. It returns a copy of the frame. A cell `[1.5210751E2]` becomes `152.10751`. A one-element list becomes that element. A column of ordinary words stays text.

`ShapEngine._clean_numeric_data` and `RelationshipAnalyzer._clean_numeric_data` are thin wrappers. Each emits `DeprecationWarning` and calls `clean_numeric_frame`. The methods are still defined on those classes, so their `__module__` strings are unchanged. The calls inside `ShapEngine` and `RelationshipAnalyzer` go straight to `clean_numeric_frame`, and a normal explanation does not warn.

`py_core` does not re-export the function. `import py_core` does not load pandas. Call `py_core.numeric_clean.clean_numeric_frame`.

Pandas 3 stores that text column as `StringDtype`. The old `dtype == "object"` check skipped it, and `[1.5210751E2]` stayed a string. The shared function treats a string dtype the same as object dtype. On pandas 2 those cells are already object, and that check still matches.

## Shims

| Old name | Still works | Warning |
|---|---|---|
| `ShapEngine._clean_numeric_data(data)` | yes, same values | `DeprecationWarning` |
| `RelationshipAnalyzer._clean_numeric_data(data)` | yes, same values | `DeprecationWarning` |
| `py_story.visualizations.themes.apply_theme` | yes, same object as `py_visualize.themes.apply_theme` | no (this re-export was already there) |
| `py_backtest.visualizations.backtest_plots._apply_plot_theme` | yes, calls `py_visualize.themes.apply_theme` | no (already the case) |

No public name was removed. No file was deleted or renamed.

## Left in place

The three point-in-time checks stay separate. On observation `2024-01-10` and as-of `2024-01-15`, backtest accepts and signals raises `VintageIntegrityError`. Swap the dates and the verdicts swap. One predicate would make one of those libraries reject rows it accepts today.

The two `apply_theme` functions stay apart. Story's name is already the visualize function. Dash `apply_theme(fig, "corporate")` sets paper and plot to `#1e293b`. The themes function sets paper `#f8f9fa` and plot `#ffffff`. Pointing the dash function at the themes function would change those colors.

`py_backtest` did not need a new redirect. `_apply_plot_theme` already imports `py_visualize.themes.apply_theme`.

The two partial-dependence grids stay apart. The interpret helper runs from the 5th percentile to the 95th. The sensitivity helper runs from the minimum to the maximum and centers the curve. `py_sensitivity` belongs to the textbook swarm, and this change does not touch it.

The story rename for XGBoost still replaces only `[`, `]`, and `<`. `grp[T.mid age]` stays `grp_T.mid age_` there and `grp_T_mid_age_` from `sanitize_feature_names`. The characterisation test requires both strings.

The two fact-sheet modules stay split. `shap_fact_sheet` and `chart_fact_sheet` answer different questions, and their `__module__` values are pinned.

The two dashboards stay split. `py_visualize/dash` is 27,232 Python lines. `py_story/dash` is the small story app. No same-name body at a high source ratio turned up between them.

The import-time cycle `py_story -> py_visualize -> py_story` stays. `test_import_time_cycle_is_still_at_module_level` requires the two `py_story` imports at module level in `model_comparison_cb.py`. Moving them inside a function would fail that test.

No shared result protocol was added. `OptimizeResult` has `tidy`, `glance`, `augment`, `path_table`, and `to_dict`. `SensitivityResult` has `to_frames` and `plot`. `BacktestResults` has `tidy` and `glance`. `ModelStory` has `plot_importance` and `plot_relationships`.

Three local `clean_value` functions in `model_comparison_cb.py` (lines 3785, 4065, and 5152) stay. Their source ratios against the nested cleaner were 0.602, 0.492, and 0.506. They do not handle a one-element list. Sending them through `clean_numeric_frame` would change the dashboard.

The dead `try/except ImportError` inside `py_visualize.themes.apply_theme` stays. It is one unused branch, not a second copy of a helper.

`tests/test_architecture/test_dependencies.py` was not edited. `test_no_circular_imports` still stops at `py_workflowsets`.

## The overlap fence

`docs/reviews/2026-12-submodule-consolidation-report.md` keeps the SW8 prose. The JSON fence under "Measured counts" was regenerated on 3 Dec 2026. `test_report_fence_matches_a_fresh_script_run` compares that fence with a fresh run of `scripts/analysis/submodule_overlap.py`. The two cleaner copies are gone from the same-name pair lists. Each private method is 9 lines, and their source ratio is 0.9583. Package line counts in that fence also pick up edits that had already landed after SW8 measured them.
