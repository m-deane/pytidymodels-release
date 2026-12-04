# SW5 ledger: py_interpret

Workstream: SW5. Branch: `submodule-swarm/sw5-interpret`. Base: `origin/main` at `3ae628157` (2026-12-03).

Package on that commit: 10 Python files, 4286 lines (`wc -l`). Tests: 16 `test_*.py` files, 3797 lines. `py_interpret` already imports `py_sensitivity.ts_utils.is_raw_path_fit` from `ShapEngine.explain`.

Numbers below are a working heuristic, not calibrated probabilities. The word after each number is how sure the note is.

## Status

Implemented and checked locally. The four survivors landed as separate commits after this ledger's first commit (`460bd3dfc`). Library additions against `origin/main`: 301 lines added, 91 deleted in `py_interpret` (`git diff --numstat`). Under the 600-line stop.

Probes and tests used `/tmp/sw5-venv` (`shap 0.50.0`, `xgboost 3.4.1`, `scikit-learn 1.9.1`). Matplotlib backend `Agg`.

## Phase 0: priors

Written before any `py_interpret` source was opened. The file at that moment held only this table. Credences here are the starting ones.

| # | Prior | Credence | Confidence |
|---|---|---|---|
| P1 | `partial_effects` reimplements partial dependence that `py_sensitivity` already provides, and the two can disagree on the same fit | 0.50 | medium |
| P2 | The raw-path guard in `shap_engine` is not applied by every other entry point that accepts a fit | 0.45 | medium |
| P3 | SHAP sign and base-value handling is untested for multi-output and classification fits | 0.50 | medium |
| P4 | `py_signals/explanation/shap_explainer.py` and `ShapEngine` give different values for the same fit | 0.40 | low |
| P5 | Rule extraction is untested on a single feature, a constant feature, and tiny data | 0.55 | medium |
| P6 | The two fact-sheet modules rank the same fit differently | 0.25 | low |
| P7 | Hybrid SHAP can return an approximation without recording which method produced the values | 0.20 | low |

## Prior updates

| # | Prior | Start | Posterior | Evidence and grade | Disconfirming check |
|---|---|---|---|---|---|
| P1 | Two PDP paths disagree | 0.50 | **0.80** high | **Strong.** On one `linear_reg` fit (`y = 2*x1 - 0.5*x2`, n=80, seed 0, `grid_resolution=8`), native `partial_effects` grid was the 5th-95th percentile line `[-1.279, 1.776]`, mean `y_effect` 0.532, slope 1.9908824102583658. `py_sensitivity` PDP grid was the 0-100 quantile grid `[-2.325, 2.002]`, mean effect 0.0, slope 1.9908824102583653. Grids were not equal. | The slope matched to 1e-15. The disagreement is the grid and the centring, not the linear effect. |
| P2 | Raw-path guard is missing on some entry points | 0.45 | **0.80** high | **Strong.** Real `arima_reg` / `auto_arima` fit, n=40. `ShapEngine.explain_interactions` raised `NotImplementedError` ("tree-based models"), with no raw-path text. `partial_effects` raised `ValueError` ("cannot determine feature names"). `extract_rules` and `active_predictors` raised `ValueError` naming `arima_reg` and the tree list. | `explain` itself is guarded (existing tests, and the source calls `is_raw_path_fit`). Rules already name the model. Hybrid is routed before the guard on purpose. |
| P3 | Classification SHAP sign and base value are untested and wrong | 0.50 | **0.85** high | **Strong.** Binary `decision_tree`: SHAP came back all `>= 0` (min 0.0), one warning called 2 classes "Multi-class" and aggregated mean absolute SHAP, then an additivity warning on every row (62 warnings). 3-class tree: same, 82 warnings, 0 negative values. `logistic_reg`: `LinearExplainer` raised `ValueError: Coefficient shape (1) doesn't match feature shape (2)`. `coef_` shape was `(1, 2)`. A follow-up call with the row raveled matched `decision_function` within 1e-15. Tree SHAP was `(60, 2, 2)`; class 1 plus its base matched `predict_proba[:, 1]` with error 0. | The reducer unit tests cover a 3-class list and a 3-class 3D array, and those contracts hold. What they do not cover is a real binary fit. No multi-output regression fit was probed. |
| P4 | Signals SHAP and `ShapEngine` disagree on one fit | 0.40 | **0.15** low | **Moderate.** `DivergenceExplainer` fits its own sklearn model on a divergence panel. It does not take a `ModelFit`. There is no shared fit to score. | Searched both modules for a shared helper or a parsnip fit argument. None. Did not run both, because they do not accept the same object. |
| P5 | Rules crash on tiny, single-feature, or constant data | 0.55 | **0.10** high | **Strong.** `decision_tree` on 3 rows, on one feature (n=20), and on a constant `x1` plus a varying `x2`. All three returned rules. The constant column was unused (`used == ['x2']`). | None of the three crashed. This prior is dropped. |
| P6 | Fact sheets disagree | 0.25 | **0.05** high | **Moderate.** `shap_fact_sheet` reads a SHAP frame. `py_visualize.fact_sheet.chart_fact_sheet` reads residual and forecast outputs. Different inputs, different keys. | No common ranking to diff. Left both modules alone. |
| P7 | Hybrid fallback hides its method | 0.20 | **0.45** medium | **Moderate** on the label, **Strong** against the trigger. `_explain_booster_tree_shap` catches `Exception` and uses `KernelExplainer`, and the caller always writes `attribution_path="booster_tree_shap"`. On this venv, `shap.TreeExplainer` on an `XGBRegressor` (3.4.1) succeeded, and the helper returned tree SHAP. The fallback did not fire. | The shim in `shap_engine` was not required for this shap/xgboost pair. |

## Phase 2: candidate generations

### Gen 0 (16 seeds)

| Id | Claim | Axis | Seed |
|---|---|---|---|
| G0-1 | Pin the two PDP grids and the centring gap | F1 | prior P1 |
| G0-2 | Put the raw-path guard on `explain_interactions` | F2 | prior P2 |
| G0-3 | Put the raw-path guard on native `partial_effects` | F2 | prior P2 |
| G0-4 | Change `extract_rules` on ARIMA to `NotImplementedError` | F2 | prior P2 |
| G0-5 | Keep class-1 signed SHAP for binary trees | F1 | prior P3 |
| G0-6 | Ravel a `(1, p)` logistic `coef_` before `LinearExplainer` | F1 | prior P3 |
| G0-7 | Route `py_signals` SHAP through `ShapEngine` | F3 | prior P4 |
| G0-8 | Add rule tests for tiny and constant inputs | F2 | prior P5 |
| G0-9 | Alias the two fact sheets | F3 | prior P6 |
| G0-10 | Label the hybrid kernel fallback | F1 | prior P7 |
| G0-11 | Refuse `explain_hybrid(data=...)` when `data` is not the training matrix | F1 | contract: `explain()` says it explains `data`; the helper ignores it |
| G0-12 | Stop the per-row additivity warning when values were aggregated to absolute importances | F2 | contract: the reducer warning says the values are unsigned, then additivity scolds every row |
| G0-13 | Fix `docs/api/interpret.rst`, which imports `explain` from `py_interpret` | F4 | contract: that name is not in `__all__` |
| G0-14 | Attach `sensitivity_caveats` to native PDP results | F2 | lineage: #526 added caveats on the sensitivity side only |
| G0-15 | `partial_effects(engine="sensitivity")` delegates, default stays native | F3 | absence: the brief asked for an additive adapter |
| G0-16 | One result object with global, local, and interaction plus `to_frame()` and `plot()` | F4 | absence |

### Gen 1 (narrower)

- G0-2 and G0-3 become one helper, `refuse_raw_path_explanation`, called from `explain`, `explain_interactions`, and native `partial_effects`. Message text for `explain` stays the one the existing tests match.
- G0-4 dropped: the ValueError already names `model_type='arima_reg'` and the supported trees. Changing the exception type is blast for no new fact.
- G0-5 and G0-6 and G0-12 become one classification change: ravel a single coef row; for exactly 2 classes keep class 1 (signed) and score additivity against `predict_proba[:, 1]`; for 3 or more classes keep mean absolute SHAP and skip the per-row additivity check. The 3-class unit tests stay.
- G0-11 stays. Probe: 5-row `data` still returned 20 training rows; adding 10 to `x1` returned identical SHAP (`altered data returns identical shap True`).
- G0-1, G0-14, G0-15 become one PDP change. Default output stays the native average prediction.
- G0-10 stays separate. Not observed on xgboost 3.4.1.
- G0-7, G0-8, G0-9, G0-13, G0-16 dropped at this step (see culled).

### Gen 2 survivors, ranked by fitness

`fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`

Scores are 0 to 5. Blast for anything in a public `__all__` starts at 3.

| Rank | Change | Arithmetic | Fitness |
|---|---|---|---|
| 1 | Raw-path guard on `explain_interactions` and native `partial_effects`, via one helper. Rules and `explain_hybrid` documented, not re-raised. | F1=3 -> 3.6; F2=5 -> 6.0; F3=2 -> 2.0; F4=2 -> 1.6; blast 2 -> -4; gap 0 -> 0; realised 4 -> +6.0 | **15.2** |
| 2 | Classification SHAP: ravel binary `coef_`; binary tree keeps class 1; 3+ classes stay absolute and stop the additivity spam | F1=5 -> 6.0; F2=4 -> 4.8; F3=2 -> 2.0; F4=3 -> 2.4; blast 4 -> -8; gap 0 -> 0; realised 5 -> +7.5 | **14.7** |
| 3 | PDP: pin slope vs grid/centring; `engine="sensitivity"` adapter; native PDP gets `attrs["caveats"]` | F1=4 -> 4.8; F2=3 -> 3.6; F3=3 -> 3.0; F4=4 -> 3.2; blast 2 -> -4; gap 1 -> -1; realised 3 -> +4.5 | **14.1** |
| 4 | `explain_hybrid` raises when `data` is not the training matrix. `data=None` and the matching training frame stay | F1=5 -> 6.0; F2=4 -> 4.8; F3=0 -> 0; F4=1 -> 0.8; blast 3 -> -6; gap 0 -> 0; realised 5 -> +7.5 | **13.1** |

Median of these four is 14.4. Nothing below it survived. Stop: Gen 2, and the next ideas do not beat 15.2.

Elitism note: best F1 is the classification and hybrid-data pair (5). Best F2 is the raw-path guard (5). Best F3 and F4 is the PDP adapter (3 and 4). Two of the four are consolidation (the shared guard, the adapter).

### Culled candidates

| Candidate | Why it lost |
|---|---|
| Change `extract_rules` to the SHAP `NotImplementedError` | The ValueError already names the model. A second exception type helps nobody. Document the reason in the docstring instead. |
| Rule edge-case tests as a defect | The three cases already return rules. Status quo. |
| Route signals SHAP through `ShapEngine` | Different object. `py_signals` is not this workstream's files. |
| Alias or merge the fact sheets | They read different frames. |
| Edit `docs/api/interpret.rst` | `docs/api/**` is out of scope. Recorded for the textbook-impact note and the PR. |
| `Explanation` object with `to_frame()` and `plot()` | Fitness was negative: F1=1 -> 1.2; F2=1 -> 1.2; F3=2 -> 2; F4=3 -> 2.4; blast 3 -> -6; gap 4 -> -4; realised 0. Total **-3.2**. `shap_fact_sheet` already ranks global importance. |
| Label the hybrid kernel fallback `booster_kernel_shap` | Below the cut. F1=3 -> 3.6; F2=3 -> 3.6; F3=2 -> 2; F4=0; blast 2 -> -4; gap 1 -> -1; realised 2 -> +3. Total **7.2**. The fallback did not fire on shap 0.50 / xgboost 3.4.1. Deferred, not sneaked into the data-check edit. |
| Multi-output regression SHAP | Not probed. Left alone. |

## Calibration statement

Seen directly, before the edits: the PDP slope match and grid mismatch; the logistic `ValueError`; binary and 3-class tree SHAP all non-negative with an additivity warning on every row; class-1 tree SHAP matching `predict_proba`; a raveled logistic coefficient matching `decision_function`; hybrid `data` ignored (5 rows still returned 20, and shifting `x1` by 10 returned identical SHAP); the four raw-path calls and their exception types; the three rule edge cases succeeding; `TreeExplainer` succeeding on xgboost 3.4.1 without the base-score shim.

Falsifiers after the edits, all run:

- P1. A noise-free linear fit (`y = 2*x1 - 0.5*x2`, n=80, seed 0, `grid_resolution=8`) gives native slope 2.0 and sensitivity-engine slope 2.0. Native mean `y_effect` is 0.5386. Sensitivity mean is 0. Grids are `[-1.279 … 1.776]` and `[-2.325 … 2.002]`. A slope gap bigger than 1e-5 would have failed `test_native_pdp_and_sensitivity_engine_share_a_slope`. It passed.
- P2. `test_explain_interactions_raw_path_uses_the_same_guard` and the real `arima_reg` test require the text `raw-path`. Both passed. A return to the tree-only message would fail them.
- P3. The same binary tree now has 62 negative SHAP values out of 120, `shap_fact_sheet` reports additivity `ok` with max error 0, and logistic additivity error is 1.8e-15. The tests require a negative value and error under 1e-6.
- P4. No new shared function. `DivergenceExplainer` still fits its own model. The "same fit, different numbers" claim stays down at 0.15.
- P5. Rule behaviour was not edited. The pre-change probe (3-row tree, one feature, constant column) still stands. A crash there would have been the falsifier. None appeared.
- P7. The kernel label was not changed. The branch still writes `booster_tree_shap` after a kernel fallback. Posterior stays 0.45. This is the least confident finding: the branch is in the source, and it did not run on the booster I built.

Inferred from reading, not from a paired run: the signals explainer and `ShapEngine` cannot be scored on one fit; the two fact sheets read different frames.

Could not verify: multi-output regression SHAP. `pymc`, `pygam`, `prophet`, and `cubist` are not in this venv, so those tests skipped (17 skips). CI was not consulted.

The priors were not all supported. P1 held as a grid and centring gap, and the slope check kept it from becoming "the curves disagree about the effect". P4, P5, and P6 moved down. A review that only strengthened priors would have been a confirming pass. This one was not.

## Deferred candidates

- Hybrid kernel attribution label (`booster_kernel_shap`), fitness 7.2.
- `Explanation` result object, fitness -3.2.
- Multi-output regression SHAP. No probe, no claim.

## Out of scope (do not edit)

- `docs/api/interpret.rst` imports `explain` and `explain_plot` from `py_interpret`. Those names are not exported. Methods live on the fit.
- `py_signals/explanation/shap_explainer.py` explains a divergence panel with its own model.
- `py_visualize/fact_sheet.py` is `chart_fact_sheet` for residual and forecast charts.
- `py_sensitivity` PDP centring and quantile grid stay as they are. The adapter calls them.
- Textbook chapters. 24 chapter files mention SHAP or `py_interpret`. The impact note lists the sentences this work changes.
