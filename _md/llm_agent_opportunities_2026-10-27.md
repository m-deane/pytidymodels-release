# LLM / Agent Opportunities in py-tidymodels2 (2026-10-27)

Read-only review of all `py_*` packages. Four parallel agents (clusters A-D) produced the findings; hook points were opened by the agents unless marked "not opened". Not independently re-verified end to end. Scores are 1-5: Value (higher is better), Effort and Risk (higher is worse). **priority = value / (effort + risk).**

Constraints applied: core fit/predict stays deterministic and LLM-free; every LLM feature is an optional, import-guarded extra (the existing `llm` extra, `pyproject.toml:170-173`).

## Key finding

The highest-priority items are **deterministic guardrails, fact sheets and MCP surface gaps**, not LLM calls. Runtime LLM features score about 1.0 or below because validation and hallucination risk raise their cost. The guardrails are also the precondition for any safe LLM feature: the LLM proposes, a deterministic validator accepts or rejects.

## 1. Existing LLM/agent features (audit; not re-proposed)

- **`py_story/llm/`**: `NarrativeEnhancer` (`narrative_enhancer.py:34`), lazy `anthropic`/`openai` import with no-op fallback (`:118-146`), `_guarded` fallback wrapper (`:154`), `_call_llm` (`:358`).
- **`py_story/llm/narrative_guard.py`**: lexical check that no new numbers appear and required headers are kept (`check_enhanced_narrative`, `:76`). It does not check names, direction or rank, and the library has no caller; only `react-dashboard/backend/api/routes/story.py` uses it.
- **`py_mcp`**: ~95 tools across 17 modules, 6 static prompts (`prompts/workflows.py`), 8 catalog resources, 11-pair offline eval (`evals/tool_use_eval.xml`, `run_eval.py` with an optional `llm` mode), deterministic `recommend_engine.py`, tuning limits (`tools/tuning.py` `TUNING_LIMITS`, `MAX_GRID_CONFIGS=500`). No MCP tool calls an LLM; most tools return untyped markdown/JSON strings (`output_schema=None`).
- **Deterministic suggesters**: `py_recipes/auto_recipe.py:53` (`suggest_recipe`), `py_workflowsets/auto_ml.py:168`, `iterative_search.py:22` (`CandidateFn`, an unused LLM-ready hook).
- **Validators**: `py_hardhat/formula_safety.py:72` (`validate_formula`).
- **`py_recipes/rl`** is GA/RL feature selection, not LLM-related.
- Dashboard: `react-dashboard/backend/{api/routes/wizard.py,services/wizard_prompt.py}`.

## 2. Top 10 ranked opportunities

| Rank | Submodule | Use type | Score | Opportunity | Hook | Risk |
|---|---|---|---|---|---|---|
| 1 | py_story | Guardrail | 1.67 | Extend `narrative_guard` into a claim verifier: feature-name whitelist, direction words, rank order, 0.82 vs 82% equivalence | `py_story/llm/narrative_guard.py:76,42` | 1 |
| 2 | py_rsample | Guardrail | 1.67 | `audit_resamples()`: train/test date ordering, purge/embargo vs horizon, row overlap; validates any LLM- or user-proposed scheme | `py_rsample/time_series_cv.py:228`, `purged_cv.py:45`, `split.py:44` | 1 |
| 3 | py_mcp | Prompts | 1.50 | Prompts for missing domains (causal, signals, monitoring, split planning, hierarchy) | `py_mcp/prompts/workflows.py:240-276` | 1 |
| 4 | py_mcp | Resources | 1.50 | `leakage_checklist` / per-package guide resources | `py_mcp/resources/guide.py:74` | 1 |
| 5 | py_tune | Guardrail | 1.50 | Overfit/budget audit of `TuneResults` (best on range edge, one-std-err gap, few folds); also the validator for LLM tuning spaces | `py_tune/tune.py:544,622,658` | 1 |
| 6 | py_optimize | Guardrail | 1.50 | Result plausibility report (optimum on bound, extrapolation, sign violation) | `py_optimize/result.py`, `signs.py` | 1 |
| 7 | py_reconcile | Prompt/resource | 1.50 | `hierarchical_forecast` prompt and method-selection resource | `py_mcp/prompts/workflows.py:152-198`, `tools/advanced.py:426` | 1 |
| 8 | py_hardhat | Guardrail | 1.33 | Structured (non-raising) result from `validate_formula`; adversarial LLM red-team corpus; gate `generate_formula` | `py_hardhat/formula_safety.py:72,207` | 1 |
| 9 | py_parsnip | Tool surface | 1.33 | Machine-readable engine/param capability manifest | `py_parsnip/engine_capabilities.py:26,33,63`, `engine_registry.py:450` | 1 |
| 10 | py_interpret | Tool surface | 1.33 | Structured JSON fact sheet next to `explain_with_shap` markdown (prerequisite for SHAP narration) | `py_mcp/tools/interpretation.py:20`, `py_interpret/shap_engine.py:134` | 1 |

Tied at 1.33 and just outside the cut: `plan_resamples` MCP tool (py_rsample 1.3), metric-misuse lint (py_yardstick 1), eval-set expansion (py_mcp 6.1). Recipe/pipeline leakage linter (py_recipes 1) scores 1.25.

**Best runtime-LLM candidates** (score about 1.0, each depends on a guardrail above): `candidate_fn` for `iterative_search` (py_workflowsets W1), tuning-space proposer (py_tune T1), model-card drafting (py_mlflow 5.1), `WorkflowFit.explain_diagnostics` (py_workflows 1).

## 3. Per-submodule opportunities

Format: id, type (1 runtime, 2 tool surface, 3 dev-time, 4 guardrail), description, hook, V/E/R, score. Verdict "culled" means not recommended.

### py_parsnip
- P1 (2) Engine/param capability manifest. `engine_capabilities.py:26,33,63`; `engine_registry.py:450`. 4/2/1, 1.33
- P2 (3) Parity-audit agent over 74 model files, report only. `engine_registry.py:130,244,325`. 3/3/1, 0.75
- P3 (1) LLM engine selection. 2/3/3, 0.33. **Culled**: rule-based `recommend_engine.py` is better; keep fit deterministic.

### py_recipes
- R1 (4) Pipeline leakage/validity linter (`py_recipes/guard.py`): outcome in predictors or `step_mutate`, future-looking `step_lag`/`step_diff`, group-fit steps without `fold_context`, unresolved columns. `recipe.py:483,866,927`; `fold_context.py`; `quality.py:41`. 5/3/1, 1.25
- R2 (1) LLM-reranked recipe suggestions from a `DataProfile` (no raw rows), closed step schema, gated by R1 and `preview()`. `auto_recipe.py:19,36,53`. 3/3/3, 0.50
- R3 (3) Audit agent over 91 step files (docstring/signature/test parity, leaky `bake`). 2/2/1, 0.67

### py_hardhat
- H1 (4) see rank 8. 4/2/1, 1.33
- H2 (2) Expose `snapshot_dataset`/`list_snapshots`/`load_snapshot` as MCP tools (dataset lineage). `lineage.py:59,133,174`. 3/2/1, 1.00
- mold/forge: no credible LLM opportunity (`mold.py:115`, `forge.py:75,240,285`).

### py_core
- No credible opportunity: 14-line `__init__` plus `immutable.py` freeze helpers (153 lines); adding LLM types here pollutes the base layer.

### py_workflows
- WF1 (1) `WorkflowFit.explain_diagnostics(llm=...)`: input is only the stats/metrics frames, output goes through a `narrative_guard`-style check. `workflow.py:2666,2805`. 4/2/2, 1.00
- WF2 (2) Canonical workflow spec to/from JSON (validated with R1 and `validate_formula`), replacing ad-hoc dicts in `validate_workflow`/`build_recipe`. `workflow.py:94,114,201`; `tools/recipes.py:73,307`. 4/3/2, 0.80
- WF3 (4) `Workflow.audit()` aggregating R1, formula validator, CV/`fold_context` check, target-in-predictors; surface existing leak messages as structured findings. `workflow.py:534,949,1270,1565`. 4/3/1, 1.00

### py_tune
- T1 (1+4) Tuning-space proposer: LLM returns `param_info`, deterministic validator checks names against `_discover_tunables_from_workflow`, finite ranges, integer params, `MAX_GRID_CONFIGS`. New `py_tune/llm_space.py`. `tune.py:300,954,422`; `bayes.py:448`. 4/2/2, 1.00
- T2 (4) see rank 5. 3/1/1, 1.50
- T3 (1) LLM-steered algorithm/budget choice. 2/2/3, 0.40. **Culled**: the calling MCP agent already chooses (`tools/tuning.py:210`). Inner-loop steering (`bayes.py:371`, `genetic.py:610`) also culled: latency and nondeterminism in a hot loop.

### py_workflowsets
- W1 (1+4) LLM `candidate_fn` for `iterative_search`: sees `IterationState`, proposes formulas; code checks terms resolve to allowed predictors, de-duplicates, caps, scores on identical folds, reports `n_near_ties`. `iterative_search.py:22,190,257`; `iteration_state.py:385`. 4/2/2, 1.00
- W2 (1) NL intent to schema-constrained `step_options` for `generate_recipe_combinations`, gated by `count_recipe_combinations`. `recipe_generator.py:209,294,592`; `auto_ml.py:168`. 3/3/3, 0.50
- W3 (3) Agent drafts eval pairs / docstring examples for ~25 workflowset tools. 2/2/1, 0.67
- LLM-chosen `auto_ml` preset: culled (cheap heuristic exists).

### py_stacks
- S1 (2) Expose stacking over MCP (`add_candidates`, `blend_predictions`, `get_model_weights`, `compare_to_candidates`). `stacks.py:70,163,571,665`. 3/2/1, 1.00
- S2 (4) Degenerate-stack guard (single member holds all weight, collinear members, no gain over best candidate). `stacks.py:665`. 2/1/1, 1.00
- No runtime LLM use: the meta-learner is a small elastic net.

### py_optimize
- O1 (1+4) NL goal to `decision_vars`/`constraints`/`fixed`/`expected_signs`, parsed by `parse_decision_vars`, `parse_constraints`, `assert_known_columns`; never accept callables from an LLM; show signs back to the user. `space.py:51`; `constraints.py:22,88`; `tools/optimize.py:132`. 3/2/3, 0.60
- O2 (4) see rank 6. 3/1/1, 1.50
- The objective evaluator (`search.py:123`) stays deterministic.

### py_bayes
- B1 (1+4) Prior elicitation to prior strings, gated by `parse_prior` and a mandatory prior-sensitivity run vs `get_default_priors()`. `priors/prior_spec.py:21`; `analysis/prior_sensitivity.py:16,196,300`. 4/2/3, 0.80
- B2 (3) Convergence diagnostics narrator (R-hat/ESS/divergences) with the numeric guard. `diagnostics/convergence.py` (not opened). 2/2/2, 0.50

### py_yardstick
- Y1 (4) Metric-misuse lint (MAPE on zeros, accuracy on imbalance, `mase` without `train`, `roc_auc` on labels, direction mismatch). `metrics.py:1977`; `directions.py:15-29`. 4/2/1, 1.33
- Y2 (1/2) `advise_metrics(task, target_summary, goal)`: rules rank, optional LLM phrases. New `advice.py`. 3/3/2, 0.60
- Y3 (4) Narrate `AssertionSet.check` failures by template (no LLM needed). `subpopulation.py:302-357`. 2/1/1, 1.00

### py_interpret
- I1 (2) see rank 10. 4/2/1, 1.33
- I2 (1) `explain_shap_in_words` from a deterministic fact sheet, guarded by the extended claim verifier. `shap_engine.py:134,1086,1141`. 4/3/3, 0.67
- I3 (1) Narrate PDP/ALE shape descriptors. `partial_effects.py:81`. 2/3/3, 0.33

### py_sensitivity
- SE1 (2) Typed outputs plus a `caveats` list for sensitivity MCP tools (current `_result_to_json` caps at 500 rows, untyped). `tools/sensitivity.py:168,223`. 3/2/1, 1.00
- SE2 (4) Method-suitability warnings (PFI on collinear features, PDP with strong interactions, small ALE bins) into `metadata['warnings']`. `result.py:54`; `h_statistic.py`. 3/2/1, 1.00
- SE3 (1) `SensitivityResult.explain()` narrative; narrator must repeat the warnings. `result.py:54,98,148`; `stability.py:34`. 4/3/3, 0.67

### py_visualize
- V1 (2) Chart fact sheet / alt text in `py_mcp/tools/visualization.py` results. 3/2/1, 1.00
- V2 (1) `describe_figure` from underlying numbers and residual-test results (not pixels). `residuals.py:15,530`; `forecast.py:15`; `py_story/analysis/diagnostics.py:68,608`. 3/3/3, 0.50
- Dash layers (5,673-line callbacks): culled, UI plumbing with poor payoff.

### py_story
- ST1 (4) see rank 1. 5/2/1, 1.67
- ST2 (1) `ModelStory.enhance(enhancer=...)` so notebook users get guarded rewrites (library has no caller). `story.py:562`, ~`:1005-1050`. 4/2/2, 1.00
- ST3 (3) Golden-fact eval: rejection rate per model/prompt and mutation test (inject a wrong number, assert the guard catches it). `tests/test_story/test_narrative_guard.py`. 3/2/1, 1.00

### py_backtest
- BT1 (1) `BacktestResults.summarize()` retrain-or-not note from deterministic dicts. `backtest_results.py:268,1016,1250,1375`. 4/2/3, 0.80
- BT2 (4) Backtest sanity lint (too few vintages, significance on few folds, horizon mismatch, `vintage_date` not before target). `backtest_results.py:873,1016`; `vintage_cv.py:19`. 3/2/1, 1.00
- BT3 (2) `backtest_summary` MCP tool with typed fact sheet. 3/3/2, 0.60

### py_rsample
- RS1 (4) see rank 2. 5/2/1, 1.67
- RS2 (1) CV-scheme advisor replacing the hard-coded 50%/10% heuristic; accepted only if it passes RS1. `tools/workflowsets.py:567-596`; `period_parser.py:13`. 3/3/3, 0.50
- RS3 (2) `plan_resamples` MCP tool exposing `purged_cv`, nested and global CV, returning the RS1 audit. 4/2/1, 1.33

### py_signals
- SG1 (1) Plain-English signal/validation note via `narrative_guard`. `assessment/reporting.py:65,165`; `signal_assessor.py:296,334`. 3/2/2, 0.75
- SG2 (4) Point-in-time / look-ahead audit for vintaged forecasts. `tidymodels.py:37,130`; `analysis/validation.py:900`. 4/3/1, 1.00 (signature-level hooks only)
- SG3 (2) MCP tool wrapping `signals_from_workflow` (zero signals tools today). 2/3/2, 0.40
- Free-form LLM trade recommendations: **culled** (liability; `Recommendation`/`TradeAction` enums at `signal_assessor.py:58-84` must stay deterministic).

### py_reconcile
- RC1 (1) Hierarchy inference: ship a deterministic functional-dependency/cardinality nesting detector first, LLM proposal optional, both verified by `coherence_check`. `hierarchy.py:70,269`; `tools/advanced.py:406`. 3/2/2, 0.75 (hooks signature-level)
- RC2 (2) see rank 7. 3/1/1, 1.50

### py_causal
- C1 (4) Causal-assumption checklist (outcome in covariates, collider/mediator by name or time order, non-binary treatment, overlap, SMD > 0.1, placebo); optional LLM memo that cannot alter results. `diagnostics.py:22,68,103`; `aipw.py:188`; `effects.py:83`. 4/3/2, 0.80
- C2 (1) DAG/confounder elicitation as "hypothesis, not evidence", routed through C1. 2/3/4, 0.29. **Culled**: hallucinated causal structure; defer.
- C3 (2) MCP tools for `estimate_ate`/`aipw_ate`/diagnostics (zero causal tools today), always returning the C1 checklist. 3/3/3, 0.50

### py_mlflow
- M1 (1) Model card prose drafting (intended use, limitations), labelled "LLM-drafted, needs human review", numeric guard applied. `model_card.py:17,58,93,131,149`. 4/2/2, 1.00
- M2 (1) Drift/monitoring digest, deterministic template fallback first. `monitoring.py:176,315,428`. 3/2/2, 0.75
- M3 (2) MCP tools for `ModelCard.from_workflow_fit` and `detect_data_drift`; add `annotations.py` entry. `tools/governance.py:128`. 3/2/1, 1.00

### py_mcp
- MC1 (3) Expand the eval set from 11 pairs (data, modeling, metadata) to reconcile, backtest, conformal, vintage backtest, stacks, governance; record with `--record` and human-check. `evals/tool_use_eval.xml`; `run_eval.py:198,358-367`. 4/2/1, 1.33
- MC2 (2) see rank 3. 3/1/1, 1.50
- MC3 (2) richer structured fields (reasons, alternatives) in `recommend_engine` output; keep the server LLM-free, since the host model already reasons over them. `recommend_engine.py:174`; `tools/recipes.py:806,862`. 2/2/2, 0.50
- MC4 (2) see rank 4. 3/1/1, 1.50

## 4. Cross-cutting recommendations

1. **Shared guard module** with `validate_param_info`, `validate_formulas`, `validate_prior_str`, `validate_resample_scheme`. All deterministic and testable without an API key; reused by T1, W1, W2, B1, O1, RS2.
2. **Generalise `narrative_guard`** into a claim verifier (ST1) and have every narrator (interpret, sensitivity, backtest, mlflow, signals, workflows, bayes) reuse it; each package exposes a deterministic `fact_sheet()`/`warnings()` that narrators must repeat.
3. **Shared LLM client**: move `_call_llm` out of `NarrativeEnhancer` (`narrative_enhancer.py:358`) into a provider-agnostic helper so other packages don't copy the Anthropic/OpenAI call shapes. Keep the existing `llm` extra and the lazy-import-with-no-op-fallback pattern.
4. **Leakage rule for every LLM feature**: send schema, column names and summary statistics only, never raw rows or test-fold scores; reject any LLM output that references a non-allowed column.
5. **Eval harness**: reuse `py_mcp/evals/run_eval.py`; add a hallucination-rate report per model and prompt (ST3) and expand MCP pairs (MC1).
6. **Build order**: guardrails (ST1, RS1, T2, R1, Y1, BT2) → MCP surface and fact sheets (I1, RS3, S1, parsnip manifest, prompts/resources) → optional LLM features (W1, T1, WF1, M1, SE3).

## 5. Risks and open questions

- Hook points are agent-verified; a few are signature-level only or "not opened" (`py_bayes/diagnostics/convergence.py`, `py_optimize/result.py`, `py_signals/core/vintaged_forecast.py`, `py_reconcile/reconciler.py`). Re-check before implementing.
- Value/effort/risk scores are the reviewing agents' estimates, not measurements.
- The numeric guard is lexical; until ST1 lands it won't catch sign flips, wrong feature names or rank errors.
- `pyproject.toml` `llm` extra lists both `anthropic` and `openai`; decide whether new features must support both. Sub-agents disagreed on whether the extra is one or two lines (`:170-173`).
- Whether `tests/test_mcp/test_tool_use_eval.py` and `test_annotations_and_counts.py` cover new tools was not checked; new MCP tools may need `annotations.py` entries and tool-count test updates.
- Several MCP gaps (causal, signals, stacks, backtest, mlflow cards, resample planning) are plain gaps in agent access, independent of any LLM feature.
