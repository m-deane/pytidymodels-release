# Studio: new tabs (ST1)

Design note for the handwritten item "Suggest any new tabs". Nothing here has been built. Each section says what exists today, the options, a recommendation and the decision needed from you.

All paths are relative to `react-dashboard/`.

## What the navigation looks like today

- `frontend/src/store/navigationStore.ts` defines four sections (`workflow`, `exploration`, `dashboard`, `featureSelection`), two workflow tabs (`data`, `build`) and eight dashboard tabs (`details`, `comparison`, `tuning`, `forecast`, `whatif`, `reconcile`, `reports`, `signals`).
- `frontend/src/components/layout/Sidebar.tsx` lists the same 12 destinations (lines 67-96).
- Adding a tab touches four coupled places: the `DashboardTab` union and `DASHBOARD_TABS` array in `navigationStore.ts`, the URL mapping in `frontend/src/navigation/routes.ts`, the sidebar entry in `Sidebar.tsx`, and the render switch in `frontend/src/App.tsx` (the `case 'whatif'` / `case 'signals'` block near line 326).
- Several working features have no tab of their own. They sit one or two clicks inside another tab:

| Feature | Where it lives now | Backend |
|---|---|---|
| Backtest | sub-tab of Model Comparison (`frontend/src/features/dashboard/ModelComparisonTabNew.tsx` lines 706-731, component `frontend/src/features/backtest/BacktestTab.tsx`) | `backend/api/routes/backtest.py`: 8 routes incl. `/vintage-cv`, `/run`, `/drift-analysis/{id}`, `/diebold-mariano` |
| Stacking / ensembles | sub-tab of Model Comparison, hidden when `VITE_ENABLE_STACKING=0` (same file, lines 663-665 and 744-753; components in `frontend/src/features/stacks/`) | `backend/api/routes/stacks.py`: 8 routes incl. `/ensemble` |
| SHAP, PDP/ICE/ALE, Story, model diagnostics | views inside Model Details (`frontend/src/features/dashboard/ModelDetailsTab.tsx`, 3527 lines; the `AnalysisView` type on line 87 has 13 views) | `backend/api/routes/story.py` (17 routes) plus the interpret API |
| Optimise | panel inside What-If (`frontend/src/components/dashboard/whatif/OptimisePanel.tsx`, rendered from `WhatIfPanel.tsx` line 715) | `backend/api/routes/optimize.py` (one `POST`) |
| MLflow logging | no frontend caller (a search of `frontend/src` for "mlflow" returned nothing) | `backend/api/routes/mlflow_tracking.py`: one route, `POST /log-job` |
| Causal models | `causal_forest` and the meta-learners are in the model catalogue (`frontend/src/data/modelDefinitions.ts`, `backend/services/workflow_executor.py`); results show in Model Details like any other model, with no treatment-effect view | fitting only |
| Nested tuning, iterative formula search | no dashboard surface (a search of `backend/` outside tests for `nested_tune` and `iterative_search` returned nothing) | none |

The list of candidates below comes from that table. Four of them move panels that already work. Two are new features.

---

## 1. Backtest tab

**Today.** `BacktestTab` is the second sub-tab of Model Comparison. It is lazy-loaded and self-contained. The backend already serves vintage CV, drift analysis, plots and Diebold-Mariano.

**Options.**

- A. Promote to a dashboard tab and remove the sub-tab. One home, short Model Comparison page. Cost: anyone used to the sub-tab has to find it again, and the existing tests that click the Model Comparison sub-tab need updating.
- B. Promote and keep a link in Model Comparison ("Open Backtest") where the sub-tab was. Same code path, one extra line of UI, no dead end for existing habits.
- C. Leave as is.

**Recommendation.** B. Backtesting is a different question from ranking models on one split (it asks how the ranking holds over vintages), and it is the largest hidden feature by backend size.

**Decision.** Promote Backtest to its own tab: yes or no? If yes, keep a link from Model Comparison or drop it?

## 2. Ensembles tab

**Today.** `StackingPanel` and `EnsembleBuilder` (`frontend/src/features/stacks/`) are the third sub-tab of Model Comparison. The comment in `ModelComparisonTabNew.tsx` calls stacking "first-class", with `VITE_ENABLE_STACKING=0` kept as an operations switch.

**Options.**

- A. Promote to a dashboard tab named "Ensembles"; the switch hides the tab instead of the sub-tab.
- B. Keep it in Model Comparison. The argument for staying: you choose ensemble members from the comparison table, so the two belong on one page.
- C. Promote, and add a "Build ensemble from selected" button on the comparison table that opens the tab with the members prefilled. Best flow, most work (the selection has to be passed through the store).

**Recommendation.** B for now. The member-picking link to the comparison table is real, and a ninth and tenth tab at once makes the sidebar long. Revisit if you take option C later.

**Decision.** Leave Ensembles inside Model Comparison, or promote it?

## 3. Explain tab

**Today.** `ModelDetailsTab.tsx` holds 13 views behind one selector: forecast, four residual plots, ACF, scatter, CV folds, two coefficient views, SHAP (with summary / temporal / interactions sub-views), relationships (PDP / ICE / ALE), Story and model diagnostics. Story and diagnostics are already separate lazy-loaded components (`frontend/src/features/story/StoryTab.tsx`, `frontend/src/components/diagnostics/ModelDiagnosticsPanel.tsx`). SHAP and relationships are written inline in the 3527-line file, with their state at the top of the component.

**Options.**

- A. New "Explain" tab holding SHAP, PDP/ICE/ALE and Story; Model Details keeps fit, residuals, coefficients and diagnostics. Cleanest split for the reader ("how good is it" vs "why does it predict that"). Cost: the SHAP and relationships code has to be extracted from `ModelDetailsTab.tsx` first, which is a sizeable refactor of a heavily tested file.
- B. Promote Story only. It is already a standalone component, so this is the same small change as Backtest. SHAP and PDP stay where they are.
- C. Keep one tab, but group the 13-view selector into labelled groups (Fit, Residuals, Coefficients, Explain). No navigation change, small diff, addresses findability without the refactor.

**Recommendation.** C now, A later if the grouped selector is still not enough. A is the right end state but it is the only candidate here that needs a large refactor before any user-visible gain.

**Decision.** Which of A, B, C? If A, accept that it is a multi-step change (extract, then move).

## 4. Optimise tab

**Today.** `OptimisePanel` is rendered inside `WhatIfPanel.tsx`. The backend router is already separate (`/api/optimize`).

**Options.**

- A. Promote to its own tab.
- B. Keep inside What-If. What-If sets a baseline scenario by hand; Optimise searches from that baseline. They share the model and baseline pickers.
- C. Keep it in What-If and give the page two clearly labelled modes ("Explore by hand" / "Search for the best inputs") so the panel is visible on arrival.

**Recommendation.** B or C. The shared baseline is the reason it sits there; splitting means duplicating the pickers or passing state across tabs.

**Decision.** Leave Optimise in What-If (with or without the mode labels), or promote it?

## 5. Experiments tab (run history)

**Today.** There is no run-history view. The only MLflow route is `POST /api/mlflow/log-job` in `backend/api/routes/mlflow_tracking.py`, and the frontend never calls it.

**Options.**

- A. Run history from the dashboard's own stored results (no MLflow): a table of past jobs with data file, models, primary metric and a "reopen" action. Needs a backend list route over `RESULTS_DIR` and a new tab. Works on the Space without extra services.
- B. MLflow-backed: add a "Log to MLflow" button that calls the existing route, plus read routes that list experiments and runs. Needs an MLflow tracking store wherever the backend runs; whether the Space image has one is unverified.
- C. Do nothing, and remove or keep the unused route as a separate clean-up decision.

**Recommendation.** A if you want run history at all. It answers "what did I run last week" without a new dependency. B only if you already use MLflow outside the dashboard.

**Decision.** Do you want a run-history tab? If yes, dashboard-native (A) or MLflow (B)? Separately: keep the unused `/api/mlflow/log-job` route or remove it?

## 6. Causal tab

**Today.** `causal_forest`, `tlearner_reg`, `slearner_reg`, `xlearner_reg` and `rlearner_reg` can be selected and fitted. Their results appear in Model Details as ordinary predictions. Nothing shows treatment effects, their distribution or which rows respond most.

**Options.**

- A. New "Causal" tab, shown only when the run contains a causal model: average effect with interval, effect distribution, effect by segment. Needs new backend routes and a way to name the treatment column in the UI; how the executor passes the treatment today was not traced for this note.
- B. A treatment-effect view inside Model Details that appears for causal models only. Same backend work, no new tab, less visible.
- C. Defer.

**Recommendation.** C unless causal models are part of your regular use. This is the largest piece of new work in the list and the only one with open design questions on the backend.

**Decision.** Is a treatment-effect view wanted now? If yes, tab (A) or Model Details view (B)?

## 7. Nested tuning and formula search (not in the original candidate list)

**Today.** The library has `nested_tune` and `iterative_search`; the dashboard has no route or page for either. The earlier Formula search panel was removed on 2026-07-28 (root `CLAUDE.md`).

**Options.**

- A. Add nested tuning as a mode of the existing Tuning tab (an "outer folds" setting and an unbiased-estimate readout).
- B. Leave both library-only.

**Recommendation.** B. Formula search was removed deliberately, and nested tuning multiplies run time by the number of outer folds, which is a poor fit for an interactive page.

**Decision.** None needed unless you want A.

---

## Suggested order if you say yes to several

1. Backtest tab (item 1, option B): small, moves working code.
2. Grouped view selector in Model Details (item 3, option C): small, no navigation change.
3. What-If mode labels (item 4, option C): small.
4. Run history (item 5, option A): new backend route plus tab.
5. Explain tab (item 3, option A) and Causal (item 6): larger, each needs its own plan.

## One cross-cutting decision

When a panel is promoted, should it leave its current home or stay there as well? Recommendation: move it and leave a one-line link behind. Two live copies of the same panel means two sets of state and two places for tests to cover.

Sidebar length is the limit to watch: the Results group has eight entries today. Items 1, 5 and 6 together would take it to eleven.
