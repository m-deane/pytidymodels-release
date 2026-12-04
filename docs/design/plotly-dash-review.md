# Plotly Dash review

Decision memo. 2026-12-02. Inbox `pi6d429f205dc19242d755fc5`.

## Inventory

`py_visualize/dash/` is a Plotly Dash application titled "Model Health Check Dashboard". The public entry points are `create_dashboard` and `run_dashboard` (`py_visualize/dash/__init__.py`). Importing `py_visualize` does not import Dash. The Dash modules load on first use of those entry points or of a Dash component (PEP 562). The optional extra is `[dashboard]` in `pyproject.toml`: `dash>=2.14.0` and `dash-bootstrap-components>=1.5.0`.

`create_dashboard` takes the three frames from `extract_outputs()` (`outputs`, `coefficients`, `stats`) plus optional processed data, CV metrics, and a workflow-results object for SHAP and PDP. It does not fit a model and it does not upload a file. The app built in `py_visualize/dash/app.py` has four tabs:

| Tab | Layout | Callbacks |
| --- | --- | --- |
| Model Details | `layouts/model_details.py` (711 lines) | `callbacks/model_details_cb.py` (766) |
| Model Comparison | `layouts/model_comparison.py` (2,780) | `callbacks/model_comparison_cb.py` (7,038) |
| EDA | `layouts/eda.py` (634), which embeds `layouts/eda_stats.py` (614) | `callbacks/eda_cb.py` (714), `callbacks/eda_stats_cb.py` (391) |
| Data Explorer | `layouts/data_explorer.py` (553) | `callbacks/data_explorer_cb.py` (423) |

`layouts/model_exploration.py` and `callbacks/model_exploration_cb.py` are shims that re-export the comparison layout and callbacks under the old names.

Components, from `components/__init__.py` and the module sizes measured this pass:

| Module | Lines | Role |
| --- | ---: | --- |
| `filters.py` | 495 | filter row, metric sliders |
| `metric_slicers.py` | 1,157 | metric slicers used by the comparison tab |
| `variable_filters.py` | 343 | include and exclude filters |
| `tables.py` | 1,256 | metrics and coefficient tables |
| `traffic_lights.py` | 502 | traffic-light metrics table |
| `eda_plots.py` | 1,337 | EDA figures |
| `plots.py` | 1,766 | time series, residuals, scatter, partial residuals, and the emerald theme helpers |

`plots.py` is the dash-free module. `py_visualize.forecast` reaches the theme helpers through it, which is why the package import must stay light (`components/__init__.py`).

Utilities under `utils/`: `contracts`, `data_processing`, `diagnostics`, `eda_utils`, `fitted_access`, `formula_parsing`, `metrics`, `statistical_tests`. Theme files: `themes.py`, `theme_presets.py`, `assets/`, and the `THEME_TOGGLE_*.md` notes.

Tests that import this tree live under `tests/test_visualize/`, including `test_lazy_dash_import_x2.py` (base install must not import `py_visualize.dash.app`, and a missing extra raises an error that names `create_dashboard`) and callback tests such as `test_metrics_table_integration.py`. This pass did not re-run them.

The footer in `app.py` still links to `https://github.com/your-repo/py-tidymodels`. That URL is a placeholder.

Line counts are `wc -l` on this tree at the commit this branch was cut from (`3d786655`).

## Overlap with the React dashboard

`README.md` calls the interactive dashboard "React + FastAPI Tidymodels Studio". `CLAUDE.md` calls the React app the main UI and lists its tabs: details, comparison, backtest, explain, tuning, forecast, what-if, optimise, reconcile, reports, signals, experiments, plus the workflow, exploration, feature-selection, and recipes pages. This pass did not re-read `react-dashboard/`. The overlap below is Dash's four tabs against that description.

| Job | Dash | React, as documented |
| --- | --- | --- |
| Look at one fitted model's coefficients, fit, and residuals | Model Details, from frames the caller already extracted | Model details, after a workflow run stored by the executor |
| Compare several models on shared metrics | Model Comparison, including metric slicers and traffic lights | Comparison, plus Diebold-Mariano and stacking |
| Exploratory plots on a frame handed to the app | EDA tab | Data exploration page, fed by `/api/data/explore` |
| Browse the output frames | Data Explorer | Data tab and exploration |
| Fit, recipe, tune, forecast, backtest, explain, optimise, signals | Absent. The app starts after `extract_outputs()` | Present |

The two apps meet at "inspect a fit that already exists". They diverge everywhere a run is configured. Dash is an in-process viewer for a notebook or script that already holds the three frames. React is the product that builds the workflow, fits it, and stores the job.

Merging them would mean reimplementing one stack inside the other. The theme helpers in `plots.py` have to stay importable without Dash, so deleting the package is not a file-level delete of `py_visualize/dash/`.

## Recommendation

**Keep, and add no new Dash features.** The optional extra, the lazy import, and the four-tab viewer match a real entry point (`create_dashboard(outputs, coefficients, stats)`) that the React app does not replace for someone who never starts the FastAPI server.

**Do not merge** the Dash layouts into the React dashboard. The comparison callback file is 7,038 lines. Porting it would copy a second interaction model into the main UI, which already has comparison, exploration, and model details.

**Do not retire** the package in this round. Tests and the lazy-import contract exist, and `plots.py` is shared with the forecast plots. Retirement is a later decision, and only after a search of notebooks and external callers shows that `create_dashboard` is unused. That search was not done here.

A small hygiene fix, separate from this decision, is the placeholder footer URL. It is evidence the Dash app is not the surface anyone is currently shipping as the product.

## Decisions needed from the user

1. Accept "keep and freeze" (no new Dash tabs or features), defer the review, or kill the Dash app in a later change.
2. If the answer is kill: confirm that no notebook or external caller uses `create_dashboard`, and accept a follow-up that keeps `plots.py` theme helpers importable without Dash.
3. Whether the placeholder footer URL should be corrected in a small separate change. This memo does not make that edit.
