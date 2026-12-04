nestedtune @ 5fd7284 — 32 exports, 32 rows

# nestedtune vs py-tidymodels2: gap review

R reference: tidymodels/nestedtune at commit 5fd72843e1f3e27e12d05cfc5cb106f44c8ab08d, version 0.0.0.9000, not on CRAN. Python side: py-tidymodels2 v1.1.0.
In nestedtune, "nested" means nested cross-validation: an inner loop tunes the model and an outer loop scores the tuned procedure (Varma & Simon 2006).
In py-tidymodels2, "nested" means fitting each panel group separately (`fit_nested`, `fit_nested_resamples`, `time_series_nested_cv`). These are different features that share a name. A same-named py feature never earns PRESENT here.

How each finding was established:
- **confirmed by running**: a probe script or grep was run, or an existing test covers it.
- **read in code**: the code was read but not run.
- **inferred**: reasoned from other facts; no code seen.

## 1. Summary

- **py-tidymodels2 has no nested CV feature.** No function runs inner tuning and then outer scoring. Every `nested_*` export in nestedtune is ABSENT as an API.
- **The pooled case can be written by hand, and it works.** The loop is: outer rset, then an inner rset on `training(split)`, then `tune_*`, `select_best`, `finalize_workflow` and `last_fit(final, outer_split)`. This was confirmed by running it with all 7 py tuners. That includes outer `time_series_cv` x inner `time_series_cv`, which gave outer rmse 1.027/0.788/0.949 over 3 folds. The gap is therefore ergonomics and safety: no design object, no leak checks, no per-fold record, no seeds. Capability is not the gap.
- **"Nested" in py means per-group panel fitting, which is a name collision.** It covers `Workflow.fit_nested`, `WorkflowSet.fit_nested_resamples`, `time_series_nested_cv`, MCP `plan_resamples` scheme `time_series_nested_cv`, and the dashboard's **"Nested Time Series CV"** label (`react-dashboard/frontend/src/data/cvDefinitions.ts:206-216`). Users who expect Varma-Simon nested CV will be misled.
- **Nested tuning per panel group does not exist.** `grep -nE "group_col|group_by|per_group|fit_nested" py_tune/*.py` returns nothing, so py_tune has no group handling at all.
- **MCP `tune_hyperparameters` reports an optimistic score.** See `py_mcp/tools/tuning.py:212`. It builds a test split, but `test_df` is used only in row-count strings (l.551, 571). The reported number is therefore the inner-CV best, the bias that nested CV exists to remove. The dashboard does score the winner on one holdout, which amounts to nested CV with a single outer fold.
- **The textbook mislabels single-level tuning as nested CV.** `textbook/textbook/quickstart/RESAMPLING_GUIDE.md:829-853` calls `tune_grid(wf, resamples=outer_folds)` "Nested Cross-Validation" and calls the result "unbiased". That is single-level CV, and its selection is biased upward.
- The R package is a 0.0.0.9000 development version and is not on CRAN, so parity targets may move.

## 2. Inventory: one row per NAMESPACE export (32)

The generic re-exports (augment, autoplot, collect_*, extract_*, outcome_names) are graded on their methods for nestedtune's own objects: `nested_results` and `nested_final_fit`.

| export | what it does in nestedtune | pooled verdict | panel verdict | py evidence | how established | TS-relevant? |
|---|---|---|---|---|---|---|
| agreement | Counts each selected parameter combination across completed outer folds, most frequent first (stability of the tuning procedure) | ABSENT | ABSENT | `grep -rn "def agreement" --include=*.py py_*/` returns 0. The nearest analogue is `py_recipes/steps/ts_stability_selection.py:20,373`, which computes the same frequency shape but over features, not hyperparameters | confirmed by running (grep) | yes |
| augment | Returns the original data rows plus out-of-fold predictions. It errors when the design does not hold out every row (e.g. TS) | ABSENT | ABSENT | `grep -rnE "def augment"` finds only model-level new_data versions: `py_parsnip/fit.py:525,1201`, `py_parsnip/broom.py:87`, `workflow_fit.py:1052`. None is out-of-fold | read in code | yes (R refuses TS designs) |
| autoplot | `type="parameters"` plots selected values per outer fold. `type="performance"` plots outer metrics per fold | PARTIAL (performance only; parameters ABSENT) | PARTIAL (performance only) | `WorkflowSetResults.autoplot` `py_workflowsets/workflow_set_results.py:740` (test `tests/test_workflowsets/test_w7w9_alignment_autoplot.py`). Panel: `WorkflowSetNestedResamples.autoplot` :208. Probe: `hasattr(TuneResults, 'autoplot')` is False | confirmed by running / read in code | yes |
| collect_extracts | Per-fold value of a user `extract` function (NULL plus a note on failure) | ABSENT | ABSENT | `grep -rn "def collect_extracts" --include=*.py py_*/` returns 0. `grep -rnE "extract=\|extract_fn\|control_grid\|control_resamples"` returns 0 | confirmed by running (grep) | no |
| collect_inner_metrics | Every candidate scored by each outer fold's inner tuning, with fold labels first | ABSENT | ABSENT | `grep -rn "def collect_inner_metrics" --include=*.py py_*/` returns 0. Workaround: concatenate per-fold `TuneResults.collect_metrics()` by hand | confirmed by running (workaround probe) | yes |
| collect_metrics | Outer metrics per fold summarised to mean/n/std_err, with optional fold weights; NA folds dropped | PARTIAL | PARTIAL | `TuneResults.collect_metrics` `py_tune/tune.py:566` returns per-fold rows only. `WorkflowSetResults.collect_metrics(summarize=True)` `workflow_set_results.py:70` gives mean/std/n. Panel: `workflow_set_nested_resamples.py:35`. `grep -n "resample_weight\|fold_weight"` returns 0 | confirmed by running (pooled) / read in code (panel) | yes |
| collect_notes | Notes from every outer fold, including failed folds | PARTIAL | ABSENT | `LastFitResults.collect_notes` `py_tune/last_fit.py:121` (test `tests/test_tune/test_last_fit.py:100`) covers a single split. `TuneResults` lacks it (probe) | confirmed by running | yes |
| collect_predictions | Held-out predictions from the outer fits. `summarize=` averages a row held out by more than one fold | PARTIAL | PARTIAL | `TuneResults.collect_predictions` `tune.py:575`, `LastFitResults.collect_predictions` `last_fit.py:117`, `WorkflowSetResults.collect_predictions` `workflow_set_results.py:151`. None averages per row across folds | read in code | yes (averaging matters less for TS: each row is held out once) |
| collect_selections | One row per completed outer fold: the tuned params and `.config` that the inner tuning selected | ABSENT | ABSENT | `grep -rn "def collect_selections" --include=*.py py_*/` returns 0. Workaround: `TuneResults.select_best` `tune.py:622` per fold | confirmed by running (grep + workaround) | yes |
| compute_metrics | Rescores saved outer predictions with a new metric set, per fold, without refitting | ABSENT | ABSENT | `grep -rn "def compute_metrics" --include=*.py py_*/` returns 0. An analogous pattern exists outside tuning: `py_backtest/backtest_results.py:482 compute_horizon_metrics` | confirmed by running (grep) | yes |
| extract_fit_engine | On `nested_final_fit`: the engine fit | PARTIAL | PARTIAL | WorkflowFit has its own extractors (Layer 4), but no `nested_final_fit` object exists to call them on | read in code | no |
| extract_fit_parsnip | On `nested_final_fit`: the parsnip fit | PARTIAL | PARTIAL | as extract_fit_engine | read in code | no |
| extract_mold | On `nested_final_fit`: the mold | PARTIAL | PARTIAL | as extract_fit_engine | read in code | no |
| extract_parameter_set_dials | On `nested_final_fit`: the parameter set | PARTIAL | PARTIAL | as extract_fit_engine | read in code | no |
| extract_preprocessor | On `nested_final_fit`: the preprocessor | PARTIAL | PARTIAL | as extract_fit_engine | read in code | no |
| extract_procedure | The recorded tuner, args, selection rule, control and workflow, replayed by `nested_final_fit` | ABSENT | ABSENT | `grep -rn "extract_procedure" --include=*.py py_*/` returns 0. `TuneResults.method/.grid/.workflow` (`tune.py:559-564`) record part of this, but not the rule or the control | confirmed by running (grep) | yes |
| extract_recipe | On `nested_final_fit`: the recipe | PARTIAL | PARTIAL | as extract_fit_engine | read in code | no |
| extract_scored_candidates | On `nested_final_fit`: the candidates scored by the full-data tuning run | ABSENT | ABSENT | `grep -rn "def extract_tune_results\|def extract_scored_candidates" --include=*.py py_*/` returns 0 | confirmed by running (grep) | yes |
| extract_spec_parsnip | On `nested_final_fit`: the model spec | PARTIAL | PARTIAL | as extract_fit_engine | read in code | no |
| extract_tune_results | On `nested_final_fit`: the full-data tuning run | ABSENT | ABSENT | same grep as extract_scored_candidates, returns 0 | confirmed by running (grep) | yes |
| extract_workflow | On a nested results set: the workflow by id | PARTIAL | PARTIAL | `WorkflowSetResults.get_fit(wflow_id)` `workflow_set_results.py:45`. `LastFitResults.extract_workflow` `last_fit.py:125`. Panel: `WorkflowSetNestedResamples.extract_best_workflow` :180 | read in code | no |
| nested_final_fit | Rebuilds the inner design on ALL data, re-tunes with the same tuner and rule, and fits on all rows. Checks that the workflow matches the nested run | PARTIAL (manual) | ABSENT | No replay function. Manual equivalent: `tune_*` on `vfold_cv(all_data)`, then `select_*`, `finalize_workflow`, `wf.fit(all_data)`. `last_fit` (`py_tune/last_fit.py:143`) fits on one split's analysis set, not on all data | read in code | yes |
| nested_fit_resamples | Scores a fixed (untuned) workflow on the outer folds, with outer-fit seeds paired to a tuned run | PARTIAL | PARTIAL | Pooled: `fit_resamples` `py_tune/tune.py:739` on an outer `time_series_cv` (probe gave per-fold rmse/mae/r2). Panel: `WorkflowSet.fit_nested_resamples` `py_workflowsets/workflow_set.py:2591` (per-group fit/score, no tuning; test `tests/test_workflowsets/test_fit_nested_resamples.py`). No seed pairing and no results record | confirmed by running (pooled) / read in code (panel) | yes |
| nested_resamples | Builds an outer rset plus an `inner_resamples` column. The inner spec is evaluated on each outer analysis set and its indices are remapped onto `data` | ABSENT | ABSENT | `grep -rnE "inner_resamples\|outside=\|inside=" --include=*.py py_rsample py_tune py_workflows py_workflowsets py_backtest py_mcp` gives only an unrelated hit (`py_workflows/export/sql_extra.py:52`). Probe: `hasattr(time_series_cv(...), "inner_resamples")` is False. Manual inner `in_id` indexes the analysis frame, not `data` | confirmed by running | yes |
| nested_tune_bayes | Inner `tune_bayes` per outer fold, then `last_fit` on the outer split. The fold's tuning seed is injected into `control$seed` | ABSENT (API); manual loop works | ABSENT | `grep -rnE "nested_tune\|nested_cv\|nested_final_fit\|inner_resamples\|outer_fold\|outer_split" --include=*.py py_*/` finds only per-group text. Manual: `tune_bayes(..., seed=1)` (`py_tune/bayes.py:431`) then `last_fit` gave rmse 1.1405 | confirmed by running | yes |
| nested_tune_grid | Inner `tune_grid` per outer fold, then select, then `last_fit` on the outer split. Returns `nested_results` | ABSENT (API); manual loop works | ABSENT | Same grep. Manual: `tune_grid` (`tune.py:954`) + `select_best` (:622) + `finalize_workflow` (:2042) + `last_fit` (`last_fit.py:143`) gave outer rmse 1.140/1.003/0.912 over 3 vfolds | confirmed by running | yes |
| nested_tune_race_anova | Inner ANOVA racing per outer fold | ABSENT (API); manual loop works with 6 inner folds | ABSENT | `tune_race_anova` `py_tune/tune_race_anova.py:22` works with 6 inner folds. With 3 inner folds it raises `ValueError: Number of resamples (3) must be greater than burn_in (3)` (`tune_race_anova.py:105`; `tune_race_win_loss.py:112` has the same guard) | confirmed by running | yes |
| nested_tune_race_win_loss | Inner win/loss racing per outer fold | ABSENT (API); manual loop works | ABSENT | `tune_race_win_loss` `py_tune/tune_race_win_loss.py:22` with 6 inner folds, then `last_fit`, ran OK | confirmed by running | yes |
| nested_tune_sim_anneal | Inner simulated annealing per outer fold | ABSENT (API); manual loop works | ABSENT | `tune_sim_anneal(..., seed=1)` `py_tune/sim_anneal.py:294` then `last_fit` gave rmse 1.1474. R `initial` is a count; py `initial` is a dict | confirmed by running | yes |
| nested_workflow_map | Runs every workflow of a set through one nested design. Untuned workflows are routed to `nested_fit_resamples`; the RNG is restored so all workflows share fold seeds | ABSENT | ABSENT | `grep -rn "def nested_workflow_map" --include=*.py py_*/` returns 0. Nearest: `workflow_map` `py_workflowsets/workflow_set.py:635`, which is single-level only | read in code | yes |
| outcome_names | On `nested_final_fit`: the outcome column names | PARTIAL | PARTIAL | as extract_fit_engine (WorkflowFit-level only) | read in code | no |
| selection_rule | A serialisable rule: `best`, `one_std_err` with user orderings, `pct_loss`, or `desirability`. It is recorded and replayed by the final fit | PARTIAL (`best` PRESENT: `select_best` `tune.py:622`, test `tests/test_tune/test_tune.py`; `one_std_err` PARTIAL: `tune.py:658`, orders by the first param ascending only, `tune.py:717,726`; `pct_loss` ABSENT; per-candidate desirability ABSENT) | NOT-APPLICABLE | `grep -rnE "pct_loss\|percent_loss" --include=*.py py_*/` returns 0. `WorkflowSetResults.desirability` (`workflow_set_results.py:416`) ranks workflows, not the candidates of one tuning run | confirmed by running | no |

## 3. Extra rows (not exports)

| feature | pooled verdict | panel verdict | py evidence | how established | TS-relevant? |
|---|---|---|---|---|---|
| Design validation rules (refuse an outer bootstrap/loo/apparent/permutations; refuse an `outside` built on other data; inner-split overlap; id checks; index checks) | Refusal rules NOT-APPLICABLE: G1 `grep -rnE "def (bootstraps\|loo_cv\|apparent\|permutations\|rolling_origin\|nested_cv\|nested_resamples\|manual_rset\|validation_set\|mc_cv)\b"` returns 0, so py cannot build those designs. Outer leakage: PARTIAL (`audit_resamples`, `py_rsample/audit.py:12` `train_test_overlap`, reports findings and does not raise on a leaky design (it raises only on invalid arguments, `audit.py:134,136,176`); test `tests/test_rsample/test_audit.py`). Inner overlap and duplicate-row rule: ABSENT. Id checks: ABSENT (two splits both with id "F" give findings `[]`). Index checks: PARTIAL (only `empty_test`; a NaN index is not flagged) | same | `py_rsample/audit.py:165-169` intersects in_id/out_id of one split only. Split fields at `py_rsample/split.py:38-41` | confirmed by running | yes |
| Time-series outer x inner pairings (rolling_origin/sliding_* outer x inner; `lag>0` refusal) | PARTIAL: hand-composed outer `time_series_cv` x inner `time_series_cv` ran (`py_rsample/time_series_cv.py:228`, `cumulative=True`). The sliding blocks exist (`py_rsample/sliding.py:92,155,213`) but no pairing does. `lag>0` refusal NOT-APPLICABLE: py `lag` is a forward gap (`time_series_cv.py:131-165`), leak-safe by construction | PARTIAL: `time_series_nested_cv` (`time_series_cv.py:312`) gives single-level folds per group, not outer x inner | probes: analysis sizes 100/140/180; lag=3 gives in_id max 29, out_id min 33 | confirmed by running | yes |
| Per-fold seeds (`.tuning_seed`, `.outer_fit_seed`, pinned RNG kind, caller RNG restored) | ABSENT | ABSENT | `grep -rn "tuning_seed\|outer_fit_seed" --include=*.py py_*/` returns 0. py tuners take one `seed=`, and `tune_grid` takes none. The per-fold seeding pattern exists only in feature selection (`py_recipes/steps/block_permutation.py:502`) | confirmed by running (grep, signatures) | yes |
| Parallel outer folds | PARTIAL: loky `parallel_map` (`py_workflows/parallel_utils.py:295`) runs inner folds, groups or workflows. There is no outer-fold task, worker preflight or cancellation | PARTIAL: per-group fan-out in `fit_nested_resamples(n_jobs, flatten_folds)` (`workflow_set.py:2591`) | tests `tests/test_tune/test_parallel_utils.py` | read in code | yes |
| MCP surface | ABSENT. `tune_hyperparameters` (`py_mcp/tools/tuning.py:212`) is the inner loop only, with zero outer folds, and reports the optimistic inner best. `plan_resamples` (`py_mcp/tools/planning.py:59-84`) plans one rset. Its `time_series_nested_cv` is per-group (collision) | ABSENT | `select_best` is hard-coded at `tuning.py:559`. `compare_workflows` (`tuning.py:593`) is single-level | read in code | yes |
| Dashboard surface | PARTIAL (one outer split): the tune branches at `react-dashboard/backend/services/executor/tune_dispatch.py:1095-1421` lead to `_finalize_tuned_workflows` (`workflow_executor.py:2095`, called at `tune_dispatch.py:1465`), which scores the finalized winner on the holdout (`workflow_executor.py:2204-2223`). No outer mean/std_err. The final fit is on train_data, not re-tuned on all data (`workflow_executor.py:2149`) | ABSENT (collision): "Nested Time Series CV" (`cvDefinitions.ts:206-216`) maps to `time_series_nested_cv` (`workflow_executor.py:2465-2483`) | aria-label "parallel nested CV" at `AdvancedConfigSection.tsx:222` is per-group too | read in code | yes |
| Per-group (panel) nested CV | ABSENT | ABSENT | `grep -nE "group_col\|group_by\|per_group\|fit_nested" py_tune/*.py` returns 0. `grep -nE "def (tune_nested\|tune_grid_nested\|tune_per_group)" py_workflowsets py_tune` returns 0 | confirmed by running (grep) | yes |

## 4. What the evidence changed

| # | starting expectation | what was found | outcome |
|---|---|---|---|
| P1 | No nested design constructor exists | None exists; no `inner_resamples` slot anywhere (grep and probe) | held |
| P2 | The five nested tuners are absent as functions but can be built by hand | Absent as functions; a hand loop ran with all 7 py tuners, including TS x TS. Racing needs more than 3 inner folds | held |
| P3 | `nested_fit_resamples` is partly covered, because `fit_resamples` on outer folds equals it for untuned models | Confirmed. There is no seed pairing or results record. The panel analogue is per-group `fit_nested_resamples` | held |
| P4 | No nested workflow-set map | `workflow_map` (`workflow_set.py:635`) is single-level only | held |
| P5 | `nested_final_fit` is partly covered by a tune + finalize + fit chain | The manual chain works. No function records and replays the procedure, and nothing checks workflow identity | held |
| P6 | All the results readers (collect_selections, collect_inner_metrics, agreement, extract_scored_candidates, extract_procedure, extract_tune_results) are absent | All absent. `collect_notes` exists only for a single `last_fit` split | held |
| P7 | Selection rules partly present (low confidence) | `best` present. `one_std_err` partial, with a wrong ordering assumption. `pct_loss` and per-candidate desirability absent | held |
| P8 | Time-series outer x inner designs absent | A hand-composed `time_series_cv` x `time_series_cv` loop runs end to end. Only a first-class pairing and its validation are missing | changed (ABSENT to PARTIAL) |
| P9 | Panel nested CV absent | Absent; py_tune has no group handling | held |
| P10 | MCP and dashboard expose nothing | MCP: absent, and it reports an optimistic score. Dashboard: in effect nested CV with one outer fold (tune, then score one holdout). Both use "nested" for per-group CV | changed (dashboard is PARTIAL; naming hazard found) |
| P11 | Parallel outer folds partly covered via inner-level `n_jobs` | Parallelism exists across inner folds, groups and workflows. There is no outer-fold task | held |
| P12 | Design validation absent | `audit_resamples` reports outer train/test overlap and empty tests (it does not raise on a leaky design; it raises only on invalid arguments). Refusals of bootstrap/loo designs do not apply because py cannot build those designs. Inner-overlap and id checks are absent | changed (slightly: ABSENT to PARTIAL for overlap reporting) |

## 5. Ranked gaps

Score = impact (1-5, a judgement) x time-series premium (1.5 if the gap bites on TS designs, otherwise 1.0). Ties are broken by dependency: foundations rank first.

| rank | gap | impact | TS premium | score |
|---|---|---|---|---|
| 1 | Nested design object (`nested_resamples`) with inner-index remap and leak validation, including TS pairings | 5 | 1.5 | 7.5 |
| 2 | Nested tuner API (`nested_tune_grid/bayes/race_*/sim_anneal`, plus py-only random/genetic) | 5 | 1.5 | 7.5 |
| 3 | MCP `tune_hyperparameters` reports the optimistic inner score | 4 | 1.5 | 6.0 |
| 4 | Nested results record and readers (`collect_metrics` outer mean/std_err, `collect_selections`, `agreement`, `collect_inner_metrics`, notes for failed folds) | 4 | 1.5 | 6.0 |
| 5 | Per-group (panel) nested tuning | 4 | 1.5 | 6.0 |
| 6 | `nested_workflow_map` (a workflow set through one nested design with shared fold seeds) | 3 | 1.5 | 4.5 |
| 7 | `nested_final_fit` plus `extract_procedure` (record and replay the tuning procedure on all data; workflow identity check) | 3 | 1.5 | 4.5 |
| 8 | Per-fold seeds (`.tuning_seed` / `.outer_fit_seed`, RNG restore) | 3 | 1.5 | 4.5 |
| 9 | Selection rules: one-SE user ordering, `pct_loss`, per-candidate desirability | 3 | 1.0 | 3.0 |
| 10 | Naming and docs: dashboard "Nested Time Series CV" label; textbook nested-CV mislabel | 3 | 1.0 | 3.0 |

### 1. Nested design object with leak validation
- **Where a fix would live:** py_rsample, in a new constructor beside `time_series_cv.py` and `sliding.py`. It would store inner indices remapped onto the parent rows (the Split fields are at `py_rsample/split.py:38-41`) and reuse `audit.py` for overlap checks.
- **Evidence:** The `inner_resamples` slot is absent (grep and probe, confirmed by running). Manual nesting works, but inner `in_id` indexes the analysis copy, so the user has to remap it by hand. R does the remap at `R/nested-resamples.R:385`. There is no check for inner/outer overlap or for duplicate split ids.
- **Strongest case against:** The manual loop already runs, including TS x TS. Several R refusal rules do not port: py has no bootstraps or loo, and py `lag` means a gap rather than an overlap. Many nestedtune checks would therefore guard designs py cannot build. The R package is 0.0.0.9000, so its design contract may change.

### 2. Nested tuner API
- **Where a fix would live:** py_tune, in a new module that wraps `tune_grid` (`tune.py:954`), `select_best` (:622), `finalize_workflow` (:2042) and `last_fit` (`last_fit.py:143`) for each outer split. It would also need an entry check for racing (more inner folds than `burn_in`).
- **Evidence:** No API exists (grep). The hand loop was confirmed by running with all 7 tuners on pooled data, using both vfold and TS outer designs.
- **Strongest case against:** The building blocks already compose in roughly a dozen lines of user code. The value lies in safety and bookkeeping, not new capability. A wrapper means 7 tuner signatures to keep in sync (`initial` already differs between R and py for sim_anneal). It is effort spent tracking a dev-version R API.

### 3. MCP optimistic score
- **Where a fix would live:** `py_mcp/tools/tuning.py`, in `tune_hyperparameters` (l.212). The winner chosen at l.559 should be scored on the `test_df` that is already split at l.388.
- **Evidence:** Read in code: `test_df` appears only in row-count strings (l.551, 571). The reported metric is the inner-CV best.
- **Strongest case against:** This is a reporting fix, not nestedtune parity, and it gives one holdout, not a nested estimate. MCP clients that call the tool may already compare its number against other tools' numbers, so changing what is reported can break their comparisons (inferred).

### 4. Nested results record and readers
- **Where a fix would live:** py_tune, in a results container beside `TuneResults` (`tune.py:544`) and `LastFitResults` (`last_fit.py:83`). `agreement` could reuse the frequency logic in `py_recipes/steps/ts_stability_selection.py:373`.
- **Evidence:** No container records per-fold selections, completion status or seeds (grep, read in code). `TuneResults.collect_metrics` returns unsummarised rows and has no `collect_notes` or `autoplot` (probe). py reports `std` where R reports std_err, and there are no fold weights.
- **Strongest case against:** It is only useful once gap 2 exists. In the meantime users can `pd.concat` per-fold `TuneResults`. A `.config` label identifies a candidate only within one fold's inner run, so naive concatenation misleads in R too; the hard part is the contract, not the code.

### 5. Per-group (panel) nested tuning
- **Where a fix would live:** py_workflowsets, beside `WorkflowSet.fit_nested_resamples` (`workflow_set.py:2591`), together with group handling in py_tune, which has none today.
- **Evidence:** `grep -nE "group_col|group_by|per_group|fit_nested" py_tune/*.py` returns 0 (confirmed by running). Per-group CV construction exists (`time_series_nested_cv`), but only single-level and untuned.
- **Strongest case against:** It needs gaps 1 and 2 first, then a per-group layer on top of them. Compute multiplies by groups x outer folds x inner folds x candidates. Short series may not support both inner and outer TS folds (inferred). A hand loop over `df[df[g]==k]` with the pooled recipe is the obvious workaround (inferred, not run).

## 6. Small correctness defects found along the way (not nestedtune parity)

- **One-SE ordering:** `select_by_one_std_err` assumes the first parameter measures complexity and sorts it ascending only (`py_tune/tune.py:717,726`). It can pick the wrong "simplest" model, for example when a larger penalty is the simpler model. Read in code; the lines were checked verbatim.
- **Racing fails with 3 or fewer inner folds:** `tune_race_anova` (`py_tune/tune_race_anova.py:105`) and `tune_race_win_loss` (`py_tune/tune_race_win_loss.py:112`) share the guard; `tune_race_anova` raises `ValueError: Number of resamples (3) must be greater than burn_in (3)` with 3 folds. Confirmed by running.
- **`audit_resamples` does not refuse leaky designs:** it raises only on invalid arguments (`py_rsample/audit.py:134,136,176`). It returns findings for overlap and empty tests but does not refuse a leaky design. It does not flag NaN indices or duplicate split ids. Confirmed by running.
- **MCP optimistic score:** `tune_hyperparameters` (`py_mcp/tools/tuning.py:212`) reports the inner-CV best and never scores the held-out split it creates (l.388, 551, 571). Read in code.
- **Textbook mislabel:** `textbook/textbook/quickstart/RESAMPLING_GUIDE.md:829-853` presents single-level `tune_grid` on outer folds as nested CV with "unbiased" estimates. Read in code.
- **MCP tool count:** a grep finds 106 `@mcp.tool` decorators, while CLAUDE.md says 105. This is grep only; it was not checked at runtime because fastmcp was not installed.

## 7. Limits

- The project venv path (`py-tidymodels2/bin/activate`) does not exist in this container. Runnable checks used system python (`/usr/local/bin/python`) or throwaway venvs outside the repo with `PYTHONPATH=/home/user/py-tidymodels2`. Results could differ under the project's pinned dependencies.
- The py_backtest probe failed (`ModuleNotFoundError: scipy` under system python), so the backtest findings are read in code only.
- nestedtune is not on CRAN and is version 0.0.0.9000 (development), so its exports and behaviour may change.
- The earlier planning notes cite 31 exports. A count of `export(` lines in NAMESPACE at 5fd7284 gives 32, and this review uses 32.
- The panel-axis findings for extract_* and predict-style rows are read in code or inferred, not run.
