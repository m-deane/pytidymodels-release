# Cross-submodule consolidation, December 2026

Nine packages were read on `main` at `3ae628157`: `py_signals`, `py_skills_ai`, `py_mcp`, `py_optimize`, `py_sensitivity`, `py_backtest`, `py_story`, `py_visualize`, `py_interpret`. Nothing in those packages was edited.

The copied text is small. The contracts that share a name often disagree. The safe move is to pin the disagreements and leave the merges until each package's owner has landed.

`scripts/analysis/submodule_overlap.py` reprints the counts. It finished in 5 seconds, with no network. The JSON fence at the end is that printout. `test_report_fence_matches_a_fresh_script_run` fails if the fence and a new run diverge.

## Ranked recommendations

### 1. Keep the three point-in-time checks separate

`validate_vintage_data` in `py_backtest/vintage_utils.py` accepts a row when `as_of_date` is on or after `date`. `_validate_vintage_integrity` in `py_signals/utils/validation.py` rejects a vintage whose calendar day is after the observation day, and it accepts an earlier clock time on the same day. `check` in `py_skills_ai/hooks/pit_leak.py` refuses a predictor whose `revision_date` is after `as_of`.

On one row, observation `2024-01-10` and as-of `2024-01-15`, backtest accepts and signals raises `VintageIntegrityError`. Swap the two dates and the verdicts swap. Same calendar day, observation `15:00` and as-of `09:00`: backtest raises `ValueError`, signals accepts.

`blank_after_as_of` calls `create_vintage_data`. Two input rows become 4. Three of the four `y` values are missing. The kept `y` is `1.017279` when the input was `1.0` and the seed is 1. That helper builds a synthetic vintage and then blanks it.

A later shared module needs two public names. One keeps the backtest rule (`as_of` on or after the observation). One keeps the signals rule (vintage day not after the observation day). `check` stays a third function. Re-export the old names so callers do not move.

Risk of one predicate: one of the two libraries starts rejecting rows it accepts today. `test_vintage_predicates_disagree` and `test_pit_leak_refuses_a_future_revision_and_synthesises_rows` pin the three frames and the synthetic blank.

### 2. Leave the two `apply_theme` functions apart

`py_story.visualizations.themes.apply_theme` is the same object as `py_visualize.themes.apply_theme`. That re-export is already the shim. Corporate paper is `#f8f9fa` and the plot background is `#ffffff`. The themes.py function is 121 lines. `"dark"` there is paper `#34495e` and plot `#2c3e50`.

`py_visualize.dash.components.plots.apply_theme` is a different function, 76 lines. The source ratio against the themes.py function is 0.169. `"light"` sets paper to `#f8fafc`. Every other name, including `"corporate"` and `"dark"`, sets paper and plot to `#1e293b`. `custom_colors` raises `TypeError`.

`get_theme_colors` in that file returns the emerald-dark palette whenever the name is not `"light"` (`plots.py`). The theme store also uses `dark` and `bp`, and both currently land on that same dark palette.

Do not point the dash function at `themes.apply_theme`. A corporate figure would change color. A later guard that raises on unknown names has to list the strings the theme store actually passes, or `dark` and `bp` start failing.

`test_apply_theme_import_paths_and_colors` pins the identity, the four colors, and the `TypeError`.

### 3. Leave the two partial-dependence grids apart

`_brute_partial_dependence` in `py_interpret/partial_effects.py` places `grid_resolution` points from the 5th percentile to the 95th and returns the average prediction. `_pdp_curve_for_column` in `py_sensitivity/engines/pdp.py` places quantiles from the minimum to the maximum and subtracts the mean.

On a 50-row `LinearRegression`, `default_rng(0)`, resolution 5, the grids are:

- interpret: `-1.139579, 1.219754, 3.579087, 5.93842, 8.297753` (mean of the curve is not 0)
- sensitivity: `-2.325031, -0.516183, 0.170195, 1.238628, 8.392052` (mean of the curve is 0)

`RelationshipAnalyzer._compute_pdp` already says it calls sensitivity and that centering does not change its shape labels (`relationships.py`, the note above the sensitivity call). That path can stay. `partial_effects` returns `y_effect` as a level. Moving it onto the centered grid would change every number.

A later shim is a keyword on one function, defaulting to the grid it uses today, with the other grid opt-in. `py_sensitivity` is owned by textbook swarm WS2, so that keyword waits for WS2.

`test_partial_dependence_grids_differ` pins both grids and the centering flags.

### 4. Pin the copied cleaner, and the rename beside it

`_clean_numeric_data` is 61 lines on `ShapEngine` (`py_interpret/shap_engine.py`) and 61 lines on `RelationshipAnalyzer` (`py_story/analysis/relationships.py`). Source ratio 0.9987. On `"[1.5210751E2]"`, a one-element list `[0.25]`, and the word `keep`, both return `152.10751`, `0.25`, and `keep`. Nested `clean_value` is 19 lines and the ratio is 1.0. Those two pairs are the only same-name functions of at least 12 lines with ratio at least 0.8 across the nine packages.

The rename next to the story copy still replaces only `[`, `]`, and `<`, and only when the engine is `xgboost`. `sanitize_feature_names` in `py_parsnip/utils/gradient_boosting_utils.py` replaces every non-word character, and the interpret path uses it for XGBoost and CatBoost. `grp[T.mid age]` becomes `grp_T.mid age_` on the story method and `grp_T_mid_age_` from the parsnip helper.

The values of the cleaner already match, so merging the bodies removes drift that has not shown up on this fixture. The column names already differ. This run did not fit an XGBoost model through `RelationshipAnalyzer`, so the pin is the strings.

Later: call `sanitize_feature_names` from the story method after a fit shows the trained names, and keep one private cleaner with the other as a one-line wrapper. Both methods are private.

`test_cleaner_matches_and_rename_differs` pins the shared values and the two column lists.

### 5. Keep the overlap script as the count

`scripts/analysis/submodule_overlap.py` is the source for every number in the fence below. It walks imports with `ast`, compares same-name function source with `difflib`, and runs the fixtures in this report. Offline, about 5 seconds on this machine.

`test_report_fence_matches_a_fresh_script_run` runs it and compares the fence. The other tests call the library functions themselves, so editing the script to match a changed fence does not hide a behavior change.

### 6. Leave the two dashboards apart

`py_visualize/dash` is 27,260 Python lines. `dash/callbacks/model_comparison_cb.py` is 7,038. `py_story/dash` is 531. Neither app was launched. The ratio scan found no shared function body between them.

Merging them is a product change. The import-time cycle below is a reason to be careful with the callback, and it is not a reason to fold a 531-line story dashboard into the visualize one.

## Decisions against a merge

| Pair | Measured | Why it stays split |
|---|---|---|
| `py_signals/visualization` and `py_visualize` | 7,118 Python lines in the signals folder. No same-name body with ratio >= 0.8 | Domain plots for divergence panels. Size is not a copy |
| `ShapEngine` and `DivergenceExplainer` | `py_signals` does not mention `py_interpret` or `ShapEngine`. `shap_explainer.py` calls `shap.TreeExplainer(self._model)` with no keyword arguments | One explains a tidymodels fit. The other fits a surrogate on a divergence panel up to an as-of date. shap was not executed, so there is no shared numeric output to reconcile |
| `py_interpret/fact_sheet.py` and `py_visualize/fact_sheet.py` | `shap_fact_sheet` keys are `additivity`, `base_value`, `features`, `n_features`, `n_observations`. On the four-row fixture, feature `a` has mean absolute SHAP 1.0. `chart_fact_sheet("residuals", ...)` on three train residuals returns `n` 3, `mean` 0, `acf_lag1` -0.5, `durbin_watson` 2.5, plus `alt_text` | Same filename, different jobs. `test_fact_sheets_answer_different_questions` pins both |
| Result objects | `OptimizeResult`: `tidy`, `glance`, `augment`, `path_table`, `to_dict`. `SensitivityResult`: `to_frames`, `plot`. `BacktestResults`: `tidy`, `glance`, `plot_*`. `ModelStory`: `plot_importance`, `plot_relationships`. No `to_frame` on these four | A shared `Protocol` would name methods the objects do not share |
| One vintage function | The three verdicts above | The inequalities point at different pairs of columns |
| MCP handlers | 20 of 22 files in `py_mcp/tools` mention `handle_tool_error` (114 mentions). 121 `except Exception` handlers: 9 are a bare `pass`, 70 contain `raise`, 42 do something else. The files without the decorator are `_model_constants.py` and `model_params.py` | `errors.py` is already the wrapper. An audit of the 9 `pass` handlers belongs to the `py_mcp` owner |

## What has to land first

This report waits on no open PR. Later edits do.

| Later change | Wait for |
|---|---|
| PDP grid or the `apply_theme` import in `py_sensitivity/plots.py` | Textbook swarm WS2, which owns `py_sensitivity` |
| `OptimizeResult` | Textbook swarm WS1, which owns `py_optimize` |
| Either `apply_theme`, or moving the two `py_story` imports in `model_comparison_cb.py` | The in-flight owners of `py_visualize` and `py_story` |
| Vintage predicates or `pit_leak` | The in-flight owners of `py_backtest`, `py_signals`, and `py_skills_ai` |
| The cleaner or the XGBoost rename | The in-flight owners of `py_story` and `py_interpret` |
| Textbook chapters | SW11, from `docs/reviews/2026-12-submodule-swarm/sw8-textbook-impact.md` |
| Extending `test_no_circular_imports` | Whoever owns `tests/test_architecture/test_dependencies.py`. This PR does not edit it |

`test_architecture_cycle_check_stops_at_workflowsets` pins today's list: it ends at `py_workflowsets` and does not name `py_story` or `py_visualize`. `test_import_time_cycle_is_still_at_module_level` pins the two edges. `py_story/visualizations/themes.py` imports `py_visualize.themes` at module level. `model_comparison_cb.py` imports `py_story` and `py_story.visualizations` at module level, inside `try/except ImportError`.

`import py_story` and `import py_visualize` both succeed. The callback module was not imported here because `dash` is not installed, so this run did not show whether that import raises. The static cycle is `py_story -> py_visualize -> py_story`. With function-body imports included, a second cycle is `py_sensitivity -> py_visualize -> py_story -> py_sensitivity`.

One import-time edge was not in the starting list: `py_skills_ai/hooks/pit_leak.py` imports `py_backtest`.

## Left for other owners

`py_visualize/themes.py` wraps a `pass` in `try/except ImportError` inside `apply_theme`. Plotly is imported at the top of that module, so the handler never runs. That is a dead branch in one file, and it is outside this consolidation.

`model_comparison_cb.py` at 7,038 lines is a maintainability problem of its own. Moving the two story imports into the callback that uses them would drop the import-time edge. It is a one-function edit with a large blast radius, and the file is not in this PR's ownership.

The starting note said `py_signals/visualization` was about 9,600 lines and `py_visualize/dash` about 27,800. The tree measures 7,118 and 27,260 Python lines. `model_comparison_cb.py` is 7,038, `backtest_plots.py` is 1,878, and `shap_plots.py` is 715, which matches the note. `py_visualize` overall is 33,789. `py_story/visualizations` is 5,516.

A search for `def save_figure`, `savefig`, `save_plot`, `write_image`, and `to_image` under the nine packages found no definitions. There is no shared save helper to merge.

## Measured counts

The paragraphs above are the SW8 measurement. They were written before the package edits that landed after that report, and before the shared cleaner. The JSON fence was regenerated on 3 Dec 2026 so `test_report_fence_matches_a_fresh_script_run` still compares it with a fresh run of `scripts/analysis/submodule_overlap.py`. The two cleaner copies are no longer in `same_name_pairs_ratio_at_least_0_8`. Each private method is 9 lines, and their source ratio is 0.9583. `clean_numeric_frame` holds the body.

```json
{
  "behavior": {
    "apply_theme": {
      "corporate_paper": "#f8f9fa",
      "corporate_plot": "#ffffff",
      "dash_corporate_paper": "#1e293b",
      "dash_corporate_plot": "#1e293b",
      "dash_custom_colors": "TypeError",
      "dash_dark_name_paper": "#1e293b",
      "dash_is_visualize": false,
      "dash_light_paper": "#f8fafc",
      "lines": [
        121,
        76
      ],
      "ratio": 0.169,
      "story_is_visualize": true
    },
    "cleaner": {
      "boxed0": 152.10751,
      "lines": [
        9,
        9
      ],
      "ratio": 0.9583,
      "sanitize_columns": [
        "grp_T_mid_age_",
        "plain"
      ],
      "story_columns": [
        "grp_T.mid age_",
        "plain"
      ],
      "values_equal": true
    },
    "fact_sheets": {
      "chart_acf_lag1": -0.5,
      "chart_durbin_watson": 2.5,
      "chart_keys": [
        "acf_lag1",
        "alt_text",
        "durbin_watson",
        "excess_kurtosis",
        "max",
        "mean",
        "min",
        "n",
        "plot_type",
        "skew",
        "split",
        "std"
      ],
      "chart_mean": 0.0,
      "chart_n": 3,
      "shap_keys": [
        "additivity",
        "base_value",
        "features",
        "n_features",
        "n_observations"
      ],
      "shap_mean_abs_a": 1.0
    },
    "pdp": {
      "grids_equal": false,
      "interpret_centered": false,
      "interpret_grid": [
        -1.139579,
        1.219754,
        3.579087,
        5.93842,
        8.297753
      ],
      "sensitivity_centered": true,
      "sensitivity_grid": [
        -2.325031,
        -0.516183,
        0.170195,
        1.238628,
        8.392052
      ]
    },
    "pit": {
      "blank_kept_y": 1.017279,
      "blank_na": 3,
      "blank_rows": 4,
      "future_allow": false,
      "past_allow": true,
      "random_dated_allow": false
    },
    "signals_imports_interpret": false,
    "vintage": {
      "as_of_after_observation": {
        "backtest": "accept",
        "signals": "VintageIntegrityError"
      },
      "as_of_before_observation": {
        "backtest": "ValueError",
        "signals": "accept"
      },
      "same_day_as_of_earlier": {
        "backtest": "ValueError",
        "signals": "accept"
      }
    }
  },
  "cycles_any": [
    [
      "py_sensitivity",
      "py_visualize",
      "py_story",
      "py_sensitivity"
    ],
    [
      "py_story",
      "py_visualize",
      "py_story"
    ]
  ],
  "cycles_import_time": [
    [
      "py_story",
      "py_visualize",
      "py_story"
    ]
  ],
  "edges": [
    {
      "bucket": "lazy",
      "dst": "py_sensitivity",
      "files": 2,
      "src": "py_backtest",
      "statements": 3
    },
    {
      "bucket": "lazy",
      "dst": "py_visualize",
      "files": 1,
      "src": "py_backtest",
      "statements": 1
    },
    {
      "bucket": "import_time",
      "dst": "py_sensitivity",
      "files": 1,
      "src": "py_interpret",
      "statements": 1
    },
    {
      "bucket": "lazy",
      "dst": "py_sensitivity",
      "files": 1,
      "src": "py_interpret",
      "statements": 1
    },
    {
      "bucket": "lazy",
      "dst": "py_backtest",
      "files": 1,
      "src": "py_mcp",
      "statements": 1
    },
    {
      "bucket": "import_time",
      "dst": "py_interpret",
      "files": 1,
      "src": "py_mcp",
      "statements": 1
    },
    {
      "bucket": "lazy",
      "dst": "py_interpret",
      "files": 1,
      "src": "py_mcp",
      "statements": 1
    },
    {
      "bucket": "import_time",
      "dst": "py_optimize",
      "files": 1,
      "src": "py_mcp",
      "statements": 3
    },
    {
      "bucket": "import_time",
      "dst": "py_sensitivity",
      "files": 1,
      "src": "py_mcp",
      "statements": 2
    },
    {
      "bucket": "lazy",
      "dst": "py_sensitivity",
      "files": 1,
      "src": "py_mcp",
      "statements": 2
    },
    {
      "bucket": "lazy",
      "dst": "py_signals",
      "files": 1,
      "src": "py_mcp",
      "statements": 2
    },
    {
      "bucket": "import_time",
      "dst": "py_skills_ai",
      "files": 1,
      "src": "py_mcp",
      "statements": 1
    },
    {
      "bucket": "import_time",
      "dst": "py_story",
      "files": 1,
      "src": "py_mcp",
      "statements": 1
    },
    {
      "bucket": "lazy",
      "dst": "py_story",
      "files": 2,
      "src": "py_mcp",
      "statements": 2
    },
    {
      "bucket": "lazy",
      "dst": "py_visualize",
      "files": 2,
      "src": "py_mcp",
      "statements": 7
    },
    {
      "bucket": "import_time",
      "dst": "py_visualize",
      "files": 1,
      "src": "py_sensitivity",
      "statements": 1
    },
    {
      "bucket": "import_time",
      "dst": "py_backtest",
      "files": 1,
      "src": "py_skills_ai",
      "statements": 1
    },
    {
      "bucket": "lazy",
      "dst": "py_sensitivity",
      "files": 4,
      "src": "py_story",
      "statements": 6
    },
    {
      "bucket": "import_time",
      "dst": "py_visualize",
      "files": 1,
      "src": "py_story",
      "statements": 1
    },
    {
      "bucket": "import_time",
      "dst": "py_story",
      "files": 1,
      "src": "py_visualize",
      "statements": 2
    }
  ],
  "graph_any": {
    "py_backtest": [
      "py_sensitivity",
      "py_visualize"
    ],
    "py_interpret": [
      "py_sensitivity"
    ],
    "py_mcp": [
      "py_backtest",
      "py_interpret",
      "py_optimize",
      "py_sensitivity",
      "py_signals",
      "py_skills_ai",
      "py_story",
      "py_visualize"
    ],
    "py_sensitivity": [
      "py_visualize"
    ],
    "py_skills_ai": [
      "py_backtest"
    ],
    "py_story": [
      "py_sensitivity",
      "py_visualize"
    ],
    "py_visualize": [
      "py_story"
    ]
  },
  "graph_import_time": {
    "py_interpret": [
      "py_sensitivity"
    ],
    "py_mcp": [
      "py_interpret",
      "py_optimize",
      "py_sensitivity",
      "py_skills_ai",
      "py_story"
    ],
    "py_sensitivity": [
      "py_visualize"
    ],
    "py_skills_ai": [
      "py_backtest"
    ],
    "py_story": [
      "py_visualize"
    ],
    "py_visualize": [
      "py_story"
    ]
  },
  "import_time_sites": [
    {
      "dst": "py_sensitivity",
      "file": "py_interpret/partial_effects.py",
      "lineno": 33,
      "src": "py_interpret"
    },
    {
      "dst": "py_interpret",
      "file": "py_mcp/tools/interpretation.py",
      "lineno": 12,
      "src": "py_mcp"
    },
    {
      "dst": "py_optimize",
      "file": "py_mcp/tools/optimize.py",
      "lineno": 15,
      "src": "py_mcp"
    },
    {
      "dst": "py_optimize",
      "file": "py_mcp/tools/optimize.py",
      "lineno": 16,
      "src": "py_mcp"
    },
    {
      "dst": "py_optimize",
      "file": "py_mcp/tools/optimize.py",
      "lineno": 17,
      "src": "py_mcp"
    },
    {
      "dst": "py_sensitivity",
      "file": "py_mcp/tools/sensitivity.py",
      "lineno": 35,
      "src": "py_mcp"
    },
    {
      "dst": "py_sensitivity",
      "file": "py_mcp/tools/sensitivity.py",
      "lineno": 36,
      "src": "py_mcp"
    },
    {
      "dst": "py_skills_ai",
      "file": "py_mcp/tools/metadata.py",
      "lineno": 13,
      "src": "py_mcp"
    },
    {
      "dst": "py_story",
      "file": "py_mcp/tools/advanced.py",
      "lineno": 17,
      "src": "py_mcp"
    },
    {
      "dst": "py_visualize",
      "file": "py_sensitivity/plots.py",
      "lineno": 18,
      "src": "py_sensitivity"
    },
    {
      "dst": "py_backtest",
      "file": "py_skills_ai/hooks/pit_leak.py",
      "lineno": 5,
      "src": "py_skills_ai"
    },
    {
      "dst": "py_visualize",
      "file": "py_story/visualizations/themes.py",
      "lineno": 16,
      "src": "py_story"
    },
    {
      "dst": "py_story",
      "file": "py_visualize/dash/callbacks/model_comparison_cb.py",
      "lineno": 16,
      "src": "py_visualize"
    },
    {
      "dst": "py_story",
      "file": "py_visualize/dash/callbacks/model_comparison_cb.py",
      "lineno": 17,
      "src": "py_visualize"
    }
  ],
  "loc_python": {
    "py_backtest": 7506,
    "py_backtest/visualizations/backtest_plots.py": 1869,
    "py_interpret": 4447,
    "py_interpret/visualizations/shap_plots.py": 715,
    "py_mcp": 20752,
    "py_optimize": 7905,
    "py_sensitivity": 8240,
    "py_signals": 25161,
    "py_signals/visualization": 7118,
    "py_skills_ai": 869,
    "py_story": 16825,
    "py_story/dash": 531,
    "py_story/visualizations": 5516,
    "py_visualize": 33808,
    "py_visualize/dash": 27232,
    "py_visualize/dash/callbacks/model_comparison_cb.py": 7005
  },
  "mcp": {
    "decorator_mentions": 116,
    "except_exception": 121,
    "except_other": 41,
    "except_pass": 9,
    "except_raise": 71,
    "files_with_decorator": 20,
    "files_without_decorator": [
      "_model_constants.py",
      "model_params.py"
    ],
    "tool_files": 22
  },
  "same_name_pairs_ratio_at_least_0_6": [],
  "same_name_pairs_ratio_at_least_0_8": []
}
```
