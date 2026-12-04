# WS8B proposals (December 2026 refresh)

Checked against `origin/main` at `3ae628157`. A section is listed only when the named function is in the tree. Sections marked **done** are in this branch. The rest are for the structure pass and the maintainer.

`textbook/scripts/run_doc_snippets.py` executes every bare ` ```python ` fence in a changed markdown file, each in a fresh process. Titled fences are skipped. Chapter 35 has 296 bare fences that continue an earlier `df` / `recipe`. Chapter 37 has 44, including PyMC fits with `chains=2, draws=500, tune=500`. Those two files were not edited. The counts below are from `py_core/catalog.json` (184 steps, 77 models) and from `py_mcp/annotations.py` (88 read-only, 15 destructive, 9 other mutating, 112 total).

## Per chapter

### 35 Recipe steps in depth

Opening line says 166 step methods. `py_core.list_steps()` returns 184. Seven catalog names never appear in the file:

- `Recipe.step_arrange` (`py_recipes/front_door/row_ops.py`). Put it with the row operations, after `step_rm`. It sorts during `prep` and again on whatever frame `bake` receives.
- `Recipe.step_cs_rank` (`py_recipes/front_door/normalization.py`, body in `py_recipes/steps/cs_rank.py`). **Done in chapter 39**, because that file has no bare fences. Fold the same section back here, next to `step_percentile`.
- `Recipe.step_predictors_best` / `step_predictor_best` and `step_predictors_desirability` / `step_predictor_desirability` (`py_recipes/front_door/selection_regularized.py`). The singular names call the plural ones. Place them under `step_select_auto`, which they delegate to.
- `Recipe.step_predictor_retain` (same module, `StepPredictorRetain`). Place it beside the filter-score steps. The expression is a boolean over `py_recipes.filter_scores` names.

Also add two sentences next to the existing `step_detect_regime_causal` example: a shorter `bake` repeats the last stored label (`StepDetectRegimeCausal.bake`). The same-length example in the chapter still holds. **The shorter-bake figure and fence are in chapter 39.**

### 37 Submodule deep dives

Three sentences still say 183 step methods (`py_core` section and the `py_recipes` section). The 184th catalog row is `step_detect_regime_causal`, added in the same wave as the chapter 35 regime section. Change 183 to 184 once this file can be edited without re-running its PyMC fences.

**Note for the optimisation and sensitivity chapters.** The `py_optimize` section matches `py_optimize.__all__`: `optimize_inputs`, `optimize_path`, `optimize_desirability`, `optimize_shared`, `opt_spec`, `OptimizeResult.path_table`. The `py_sensitivity` section's `importance_category` rules (`critical` / `undefined` / `minor`) match the prose already there. No contradiction found in that public map. Deeper review of those two packages stays with the workstreams that own chapters 50-69 and 34.

Proposed, small, once the file is editable: one fence that prints `len(list_steps())` from `py_core.catalog`.

### 38 Residual boosting and ranking

No new section. `NestedWorkflowFit.fit_residuals` and `WorkflowSetResults.desirability` / `pareto` are already the subject. Leaderboard custom desirability (merged dashboard work on 3 Dec 2026) does not change those library functions.

### 39 Panel guards and interval metrics

**Done.** `step_cs_rank` and the shorter bake of `step_detect_regime_causal`, with `images/ch39_regime_bake_repeats_last.png`.

### 40 Special TS and sparse models

No new section. `window_reg`, `croston_reg`, `tbats_reg`, `varmax_reg` and `rule_fit` are the specs the chapter already names, and those factories are still in `py_parsnip/models/`.

### 41 Dynamic regression and online Bayes

No new section. The chapter already states that `dynamic_reg` has no `ModelFit.update`. The four PyMC engines that do implement `update` are the `py_bayes` ones named in chapter 37.

### 42 Approval gates

No new section. The 88 / 15 / 9 split in the figure matches `READ_ONLY_TOOLS` and `MUTATING_TOOLS` in `py_mcp/annotations.py` (112 names, no duplicate).

**Rename, do not do it in this branch.** The filename `42-approve-gated-operator-sessions.md` names `OperatorSession`, which the chapter says is gone. A later rename to something like `mcp-tool-approval` needs link updates. Keep the file where it is until that pass.

### 43 Hybrid residual correction

**Done.** `ets_boost` stores the string `"none"` as `None` (`_ets_component` in `py_parsnip/engines/hybrid_ets_xgboost.py`). The chapter used to forbid that string.

No further section. A bare runnable `lm_gam` fence would need `pygam`, which is an extra, and the titled example is already in the chapter.

### 44 MCP for modelers

No new section. The module table still sums to 112. `optimize_inputs` and `list_optimize_engines` are registered with `mcp.tool()` calls at the bottom of `py_mcp/tools/optimize.py`, which is why a decorator count that skips that file comes out at 110.

### 45 Quantile vs conformal

**Done.** The `quantile_levels` error is `ModelSpec.set_mode` in `py_parsnip/spec.py`. The old cite pointed at `py_parsnip/model_spec.py`, which is only a re-export. The new sentence also records that `boost_tree(engine="catboost", quantiles=...)` raises in `catboost_boost_tree.py`, while `set_mode("quantile regression")` on that engine is supported (`py_parsnip/quantile_mode.py`).

### 46 Classification workflows

Proposed section, after the engine table: `glm(family="binomial")` (`py_parsnip/models/glm.py`) keeps `type="numeric"` as the mean probability and also accepts `type="class"` / `type="prob"`. Other GLM families reject `type="class"`. The chapter's table does not mention `glm`. About 40 lines once a self-contained fence is written. Not added here: the file's one bare fence is a fragment (`discrim_linear` with no import), so any edit re-runs it and it fails.

### 47 Feature selection playbook

Proposed section, next to the filter-score bars: `Recipe.step_predictor_retain` (`py_recipes/front_door/selection_regularized.py`). One expression such as `"cor_pearson > 0.3 | roc_auc > 0.6"` keeps columns whose `py_recipes.filter_scores` values pass. Not added here: four of the six bare fences continue an earlier `reg` / `recipe` name.

### 48 Agentic workflows

**Done.** One sentence: a cancelled `iterative_search` sets `convergence_reason="cancelled"` (`py_workflowsets/iterative_search.py`).

No further section. The 112 / 20 module census still matches.

### 49 Evaluating by the decision

No new section. `newsvendor_cost` is `py_yardstick/forecast_eval.py` and the chapter already scores with it. Not edited: several bare fences continue `train` / `preds` from an earlier block.

### 90 Skills repository

No new section in this package. The chapter is a snapshot of `m-deane/pytidymodels-skills-standalone` at `fff94cf`, with a note that later checks reported 333 items, 2,361 calls and 201 examples. Re-run that repository's own checkers before changing those numbers. This branch did not clone it.

### 96 Using the skills

No new section. The four bare fences are self-contained. They were not re-run, because the chapter text was left as the snapshot it states.

### 97 How the skills are built and verified

No new section. Same snapshot boundary as chapter 90. `py_skills_ai.run_evals` is the in-repo checker and is not that external loop.

### 98 Likelihood encodings and embeddings

No new section. `step_lencode_bayes`, `step_lencode_glm`, `step_lencode_mixed` and `step_umap` are the chapter's subject. Not edited: most bare fences continue `train` / `recipe` from the first block.

### 100 Simulating trades from signals

Proposed, not added (12 bare fences share state): a short note that `simulate_trades` (`py_signals/analysis/trading.py`) takes `panel=`, and that `panel_df=` / `df=` are the deprecated aliases. Place it next to the existing trade simulation. `entry_exit_pairs` (`py_signals/tidymodels.py`) is the other reader if the chapter's ledger section never names it.

### 101 Calibrators, forecast comparison, unrankable metrics

No new section spotted from the public names the chapter already teaches (`pinball`, calibration, loss differentials). Not edited, same fence constraint.

### 102 Nested tuning with every tuner

Proposed, not added (14 bare fences): `SelectionRule("desirability")` and `select_by_desirability` (`py_tune`, `DesirabilityGoal`) if the chapter's tuner list stops before that rule. Confirm against the chapter's own tuner table before writing it. `nested_final_fit` is the deployable replay and belongs in the same section if it is only named in passing.

### 103 Multi-series recursion and causal volatility

Proposed, not added: `recursive_reg(engine="skforecast_multiseries", series_col=)` (`py_parsnip/models/recursive_reg.py`, engine `py_parsnip/engines/skforecast_multiseries.py`) if the chapter's multi-series section still stops at `fit_nested`. And `one_step_variance` (`py_parsnip/engines/pymc_stoch_vol.py`) for the in-sample conditional variance of `stoch_vol_reg`, if the chapter only shows the smoothed `log_variance`.

### 104 Model cards, monitoring, overlap

No new section from this pass. The chapter already runs the card and overlap examples. Not edited.

### 105 What the skills can do

No new section. `py_skills_ai.list_items`, `run_workflow("recipe_tune")` and `load_skill` are already executed in the chapter, and the two seeded skills are `vintage_pit_safety` and `mcp_host_usage` (`py_skills_ai/__init__.py`).

## Hand-off for a later structure pass

- Do not renumber 35-49 to absorb the chapter 39 additions. Move the two new sections into chapter 35 when that file's fences can run, and leave a one-line pointer in chapter 39.
- Rename chapter 42 only together with every inbound link (the chapter says the filename is kept so old links resolve).
- Leave 96, 97 and 105 as three files. They answer install, verification and "which skill", and merging them would mix a snapshot of another repository with this package's `py_skills_ai`.
- Chapter 37 should stay one file. Splitting `py_optimize` / `py_sensitivity` out of it would duplicate chapters 50 and 34.
