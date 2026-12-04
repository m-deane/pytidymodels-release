# SW6 ledger: py_mcp review

Workstream SW6. Branch `submodule-swarm/sw6-mcp`. Base `origin/main` at `3ae628157`. Held back for SW10: `py_mcp/tools/optimize.py`, `py_mcp/tools/sensitivity.py`, and `tests/test_mcp/test_optimize_tool.py`.

Reader boundary: credences, evidence grades, fitness and generation tables stay in this file.

Counts run on this tree before any edit: 46 `py_mcp/**/*.py` files, 20,590 lines; 39 `tests/test_mcp/test_*.py` files, 15,680 lines. AST decorator count on `py_mcp/tools/*.py` is 110, plus 2 `mcp.tool()(fn)` registrations in `optimize.py` (112). `docs/api/mcp.rst` says 112 tools across 20 modules. Prompts: 10. Resources: 12. `tool_use_eval.xml` has 13 `qa_pair` elements. `ANTHROPIC_API_KEY` is unset.

## Status

| Item | State |
|---|---|
| Phase 0 priors | written before any `py_mcp` source was opened |
| Phase 1 evidence | done |
| Phase 2 change-set search | done, stopped at generation 2 |
| Phase 3 implementation | done, after the ledger commit `3f90b5b5c` |
| Phase 4 falsifiers | done. See the calibration statement. |

Implementation order is fitness order below. Stop if library diff would pass about 600 lines.

## Prior updates

Confidence words sit next to the numbers. The numbers are a working heuristic, not a calibrated probability.

| # | Prior | Prior credence | Posterior | Grade | Deciding evidence | Disconfirming observation |
|---|---|---|---|---|---|---|
| P1 | Some public capabilities of backtest, story and interpret are not reachable through any MCP tool | 0.65 medium | **0.90** medium | **Moderate.** Name scan of `py_mcp/**/*.py` except `optimize.py` and `sensitivity.py`. `py_backtest` `__all__` 22 names, 1 referenced (`VintageCV`), 21 absent including `BacktestResults`. `py_story` 6 names, 3 referenced, `FeatureNarrator`, `ModelNarrator`, `variable_reports` absent. `py_interpret` 18 names, 1 referenced (`shap_fact_sheet`), `partial_effects` absent. | `run_vintage_backtest` does call `VintageCV`. `generate_model_story` constructs `ModelStory`. `explain_with_shap` calls `shap_fact_sheet`. The gap is real and it is not total. |
| P2 | Tool annotations disagree with behaviour for at least one tool | 0.40 low | **0.15** low | **Moderate.** Registry writes (`.register`, `workflows[id] =`) sit on tools listed in `MUTATING_TOOLS`. `results.store` inside `export_results` and `extract_outputs` matches the rule in `annotations.py` that a memo of `extract_outputs` stays read-only. | Searched tool modules for file writes and model replacement on read-only names. The only writes on read-only tools are that results cache. No file write on a read-only tool. |
| P3 | Some tool errors return an untyped string instead of `MCPToolError` | 0.45 low | **0.75** medium | **Moderate.** `generate_storyset` catches `compare_importance` and returns `f"StorySet built for {list(stories)}. compare_importance failed: {exc}\n{consensus}"` (`py_mcp/tools/governance.py`, the return in that except). `handle_tool_error` never sees it. | `RateLimitMiddleware.on_call_tool` raises `ToolError` with a `RATE_LIMITED:` prefix. The string return in `rate_limiter.py` is a docstring example, not the live path. Visualization helpers return "prediction failed" only as a text fallback after the plot path already failed. |
| P4 | Tool descriptions are the main cause of wrong-tool selection in the eval cases | 0.40 low | **0.15** low | **Moderate.** `run_eval.py` offline mode replays the `<reference>` tool sequence. It does not ask a model to choose a tool. LLM mode is documented to need `ANTHROPIC_API_KEY`, `anthropic`, and `--model`. The key is unset. 13 qa pairs, each with a reference. | Searched the XML for a recorded wrong tool. There is none. Offline replay cannot rank a description edit. |
| P5 | Serialization of large frames or figures has no size guard in at least one tool | 0.45 low | **0.85** high | **Strong.** `/tmp/sw6-mini` pandas: `DataFrame({"a": range(5)}).head(-1)` has 4 rows, `.head(0)` has 0, `.head(100)` has 5. `export_results` passes client `max_rows` to `df.head` with no bound (`evaluation.py`). `image_result` returns the PNG bytes with no length check (`serialization.py`). `get_plot` passes client `width` and `height` to `fig.to_image`. | `dataframe_to_markdown` uses `settings.max_dataframe_rows` (default 200) when `max_rows` is omitted. `augment_model` already rejects values outside 1..500. The hole is the client-supplied `max_rows` and the image helper. |
| P6 | `coverage_audit.json` disagrees with the live tool registry on at least one count | 0.25 low | **0.15** low | **Moderate.** The file is 5 shortlist rows (`augment`, `glance`, `multi_predict`, `tidy`, `forecast_table`), method `sprint-m-shortlist-1`. No count field. Repo search for `coverage_audit` and `sprint-m-shortlist` hits only that file. No generator. | Each of the 5 function names has a tool (`augment_model`, `glance_model`, `multi_predict_model`, `tidy_model`, `forecast_table_model`). The grounding note of 36 audited entries does not match this file. |
| P7 | Rate-limit or timeout wrappers exist but are not applied on at least one long fit | 0.20 low | **0.50** medium | **Moderate.** `run_with_timeout` is called from `tools/tuning.py` and `tools/search.py` only. `run_backtest`, `run_vintage_backtest`, `build_and_fit_workflow`, `explain_with_shap`, `fit_stacks` do not call it. | `server.py` adds `RateLimitMiddleware` and `on_call_tool` checks the limiter before every tool. Rate limiting is applied. The gap is the computation timeout. |
| H1 | `compare_models_diebold_mariano` does not use `py_yardstick.dm_test`, and its `metric` argument does not change the loss | 0.25 low (opened during reading) | **0.85** high | **Strong.** Loaded `py_yardstick/forecast_eval.py` via `importlib` and ran the tool's formula beside `dm_test` on 80 paired errors (`default_rng(1)`, N(0,1) vs N(0,1.4)). Tool normal p-value 0.001739. `dm_test` HLN p-value 0.002439. Absolute-loss p-value 0.001939. The tool always squares residuals and prints `metric` only as "{metric} proxy". | The point statistics rounded to the same 6 decimals on this draw (`-3.131483`). The p-values do not. `h=1` Newey-West has no extra lags, so the gap here is the HLN factor and the t reference, which is what the library documents. |

P2, P4 and P6 moved down. The review did not strengthen every prior.

## Surviving change set ranked by fitness

Generation 0 seeded 18 one-line candidates (prior, contract, lineage, absence). Generation 1 narrowed each survivor. Generation 2 merged shared causes. Selection kept elites plus two deliberate omissions. Fitness:

`fitness = 1.2*F1 + 1.2*F2 + 1.0*F3 + 0.8*F4 - 2*blast - 1*gap + 1.5*realised`

### C-1: Route the Diebold-Mariano tool through `dm_test`

Fitness: 13.4 (F1=5 -> 6.0; F2=3 -> 3.6; F3=2 -> 2.0; F4=1 -> 0.8; blast 2 -> -4; gap 1 -> -1; realised 4 -> +6.0)  |  Axes: F1 primary

6.0 + 3.6 + 2.0 + 0.8 = 12.4; 12.4 - 4 - 1 + 6.0 = 13.4

Confidence: 0.85  |  Evidence: strong. The p-values above.
Blast radius: 2. The tool's printed p-value changes. No other package imports this function.
Realised risk: 4. The tool accepts `metric` and ignores it today.
Problem: Hosts get a normal approximation labelled Diebold-Mariano. `metric="mae"` still squares the residuals.
Change: In `py_mcp/tools/governance.py`, call `py_yardstick.forecast_eval.dm_test`. Map `rmse`/`mse` to squared loss and `mae` to absolute. Add `h` (default 1). Refuse a non-positive `h`, a bool, unequal residual lengths, and an unknown metric. Keep the words `Diebold-Mariano` and `p=` so the existing test still matches.
Owns: `py_mcp/tools/governance.py`, `tests/test_mcp/test_governance.py`
Verification: a test that fails on unchanged code because the printed p-value is not `dm_test`'s p-value.
Depends on: none

### C-2: Refuse unbounded frame and image payloads

Fitness: 14.6 (F1=4 -> 4.8; F2=5 -> 6.0; F3=2 -> 2.0; F4=1 -> 0.8; blast 2 -> -4; gap 1 -> -1; realised 4 -> +6.0)  |  Axes: F2 primary

4.8 + 6.0 + 2.0 + 0.8 - 4 - 1 + 6.0 = 14.6

Confidence: 0.85  |  Evidence: strong. pandas `head(-1)` output above, read against `export_results`.
Blast radius: 2. Calls that passed a negative or huge `max_rows` start failing. Defaults stay legal.
Realised risk: 4. Negative `max_rows` currently returns rows.
Problem: `export_results`, `juice_recipe`, `extract_preprocessed_data` and `collect_predictions_workflowset` take a client `max_rows` and pass it to `DataFrame.head`. `get_plot` takes unbounded `width` and `height`. `image_result` attaches any PNG.
Change: `check_max_rows` (1..2000) and `check_plot_edge` (64..1600) in `py_mcp/serialization.py`. Call them from those four tools and `get_plot`. `image_result` omits the image and says so when the PNG is over 2_000_000 bytes, returning the text instead.
Owns: `py_mcp/serialization.py`, `py_mcp/tools/evaluation.py`, `py_mcp/tools/recipes.py`, `py_mcp/tools/composition.py`, `py_mcp/tools/workflowsets.py`, `py_mcp/tools/visualization.py`, `tests/test_mcp/test_serialization.py`, `tests/test_mcp/test_evaluation.py`
Verification: `export_results(..., max_rows=-1)` raises before the fix is applied and raises `MCPToolError` after. `image_result` with a 2_000_001 byte payload returns text and no image block after the fix.
Depends on: none

### C-3: Raise `MCPToolError` when a StorySet comparison fails

Fitness: 10.9 (F1=4 -> 4.8; F2=3 -> 3.6; F3=1 -> 1.0; F4=0 -> 0; blast 1 -> -2; gap 1 -> -1; realised 3 -> +4.5)  |  Axes: F1 primary

4.8 + 3.6 + 1.0 + 0 - 2 - 1 + 4.5 = 10.9

Confidence: 0.75  |  Evidence: moderate until the failing test runs, then strong.
Blast radius: 1. Only the failure path changes. A successful comparison still returns the markdown table.
Realised risk: 3. The except branch returns a string today.
Problem: A failed comparison looks like a successful tool call, and the exception text is handed back as the answer.
Change: Raise `MCPToolError` from that except. Drop the consensus-string fallback.
Owns: `py_mcp/tools/governance.py`, `tests/test_mcp/test_governance.py`
Verification: monkeypatch `StorySet.compare_importance` to raise and assert `MCPToolError`. On unchanged code the call returns a string.
Depends on: C-1 only because both edit `governance.py`. Land C-1 first.

### C-4: List seeded skills, and correct the testing guide counts

Fitness: 9.0 (F1=2 -> 2.4; F2=2 -> 2.4; F3=3 -> 3.0; F4=4 -> 3.2; blast 2 -> -4; gap 1 -> -1; realised 2 -> +3.0)  |  Axes: F4 primary

2.4 + 2.4 = 4.8; + 3.0 = 7.8; + 3.2 = 11.0; - 4 = 7.0; - 1 = 6.0; + 3.0 = 9.0.

Confidence: 0.80  |  Evidence: moderate for the missing import (name scan found zero `py_skills_ai` references), strong for the TESTING.md sentence once the file is read: "Verify all 63 tools". Live registration is 112. Resources in that file: 7, counted 12. Prompts: 6, counted 10.
Blast radius: 2. New public tool. `docs/api/mcp.rst` is outside this workstream, so the count test must record a lag of the new names rather than edit that file.
Realised risk: 2. The skills package is unreachable, and the testing guide is wrong, today.
Problem: A host cannot discover `list_items` / `load_skill`. The testing guide advertises 63 tools.
Change: Add read-only `list_skills` on `py_mcp/tools/metadata.py`. No `name` lists `list_items()`. A skill name returns `load_skill` frontmatter and body. Do not call `run_workflow`, `run_hook`, or `run_evals`. Add it to `READ_ONLY_TOOLS`. Mention it in `guide://coverage` and, if the instruction string stays at or under 2048 characters, in `SERVER_INSTRUCTIONS`. Update `py_mcp/TESTING.md` to  the live counts after the new tools. Teach `test_annotations_and_counts.py` that `docs/api/mcp.rst` lags by exactly the new tool names (`list_skills`, and `explain_partial_effects` from C-5).
Owns: `py_mcp/tools/metadata.py`, `py_mcp/annotations.py`, `py_mcp/resources/guide.py`, `py_mcp/server.py`, `py_mcp/TESTING.md`, `tests/test_mcp/test_metadata.py`, `tests/test_mcp/test_annotations_and_counts.py`
Verification: `list_skills()` output contains `vintage_pit_safety` and `mcp_host_usage`. On unchanged code the name `list_skills` is absent from the server.
Depends on: C-5 for the shared docs-lag set. Implement C-5 before the lag assertion, or land the assertion with both names in this change.

### C-5: Expose partial effects

Fitness: 7.2 (F1=3 -> 3.6; F2=2 -> 2.4; F3=1 -> 1.0; F4=4 -> 3.2; blast 2 -> -4; gap 2 -> -2; realised 2 -> +3.0)  |  Axes: F4 primary

3.6 + 2.4 + 1.0 + 3.2 - 4 - 2 + 3.0 = 7.2

Confidence: 0.70  |  Evidence: moderate. `partial_effects` is in `py_interpret/__all__` and is not named anywhere under `py_mcp`. The function accepts a `WorkflowFit` and falls back to sklearn PDP for non-GAM fits. Not executed yet (gap 2).
Blast radius: 2. New public tool. Same rst lag as C-4.
Realised risk: 2. The capability exists in the library and no tool calls it.
Problem: SHAP is the only interpret tool. GAM smooths and PDP curves are unreachable.
Change: `explain_partial_effects(ctx, model_id, feature="", grid_resolution=50)` in `py_mcp/tools/interpretation.py`. Empty `feature` means all numeric predictors. Cap `grid_resolution` at 20..100. Return `dataframe_to_markdown` with `check_max_rows`. Read-only annotation. One sentence in the coverage guide.
Owns: `py_mcp/tools/interpretation.py`, `py_mcp/annotations.py`, `py_mcp/resources/guide.py`, `tests/test_mcp/test_interpretation.py`
Verification: fit `linear_reg` through the existing test helper, call the tool, assert columns `feature`, `x_grid`, `y_effect` appear. On unchanged code the attribute does not exist.
Depends on: C-2 for `check_max_rows`. C-4 shares `annotations.py` and `guide.py`.

### C-6: Do not reclassify the results-cache tools

Fitness of the rejected edit: 0.4 (F1=1 -> 1.2; F2=1 -> 1.2; F3=0 -> 0; F4=0 -> 0; blast 3 -> -6; gap 3 -> -3; realised 0 -> 0)

1.2 + 1.2 - 6 - 3 = -3.6. The omission is the survivor.

**Change:** None.
Reason: `annotations.py` already says filling the `extract_outputs` cache is read-only. `export_results` and `extract_outputs` do that and nothing else to the model registry. Flipping them to destructive would fight the module's own rule and the tests that lock the table.
Primary axis: F3, deliberate omission.

### C-7: Do not add a tool per visualize, signals, or story class

Fitness of the rejected edit: negative. blast 5 (dozens of public names, dashboard entry points, signals types SW7 and the signals package own), gap 3, realised 1.

**Change:** None.
Reason: `get_plot` already calls `plot_forecast`, `plot_residuals`, `plot_acf`, `plot_pacf`, `plot_model_comparison`, and `chart_fact_sheet`. `run_signal_workflow` is the supported signals entry. `generate_model_story`, `generate_storyset`, and `variable_report` cover the story objects a host asks for. The remaining public names are plot variants, exception classes, and narrators. They go in the not-exposed list in the textbook-impact note, with that reason.
Primary axis: F3, deliberate omission.

Rank by the corrected fitness: C-2 (14.6), C-1 (13.4), C-3 (10.9), C-4 (9.0), C-5 (7.2), then the two omissions.

## Culled candidates

- Wrap `run_backtest` and `run_vintage_backtest` in `run_with_timeout`. Fitness about 8 before blast. Culled: the worker must pickle a module-level function, and a wrong spawn boundary breaks every backtest call. P7 stays open as deferred.
- New tool over `BacktestResults.detect_performance_degradation` / `diebold_mariano_test`. Culled: `run_vintage_backtest` is a fold RMSE table on purpose (`future_predictors="first_release"`, tested). Replacing it with `fit_backtests` changes numbers and the PIT policy. Names go to the not-exposed list.
- Regenerate `coverage_audit.json`. Culled: no generator exists, hand-editing was refused, and nothing reads the file. The five shortlist rows already match tools.
- GEPA over tool descriptions. Culled: offline mode does not score tool choice. LLM mode needs a key that is unset. Faking a pass count was refused. Trace: 0 rounds run. Incumbent descriptions kept.
- Expose `assess_signal`, `simulate_trades`, and the signals classes. Culled: `run_signal_workflow` is the host entry. Lower-level types are SW7/signals surface. Not-exposed list.
- Expose `FeatureNarrator` and `ModelNarrator`. Culled: story tools already construct `ModelStory` and `StorySet`.
- Flip `run_vintage_backtest` to `future_predictors="unavailable"`. Culled: the docstring states why it uses `first_release` (numeric fold RMSE). Changing it is a behaviour change with a warning, not a defect.
- Add one MCP tool per `py_visualize` plot. Culled with C-7.
- Fix `rate_limiter.py` docstring example that returns a string. Culled: the live path raises `ToolError`. A docstring-only edit does not clear the "failing test first" bar.

## Calibration statement

Seen by running code: the normal p-value 0.001739 versus `dm_test` 0.002439 on one seeded draw, and `head(-1)` returning 4 rows. Counted by script: 112 tools, 10 prompts, 12 resources, 13 qa pairs, public-name gaps, timeout call sites limited to tuning and search.

Inferred from reading, not from a failing test yet: the StorySet except branch, the missing `py_skills_ai` import, and `partial_effects` being absent. Those become strong only when the new tests fail on unchanged code.

Could not verify before the implementation commit: `partial_effects` on a live `WorkflowFit`, and the 13-pair offline replay. Phase 4 ran both. `explain_partial_effects` on a 40-row `linear_reg` fit returned a `pdp` table (`x1` at -1.3608 had `y_effect` -1.9323). `pytest tests/test_mcp` includes `test_tool_use_eval.py` and passed, so the offline replay of the 13 reference sequences still matches the recorded answers. Descriptions were not edited. GEPA stayed at 0 rounds because the offline harness does not score tool choice and `ANTHROPIC_API_KEY` is unset.

Least-confident finding at ledger time was C-5. It is no longer the weak one: the PDP table came back. The least-confident remaining claim is that the 21 skipped MCP tests are only optional-dependency skips (shap, mlflow, kaleido). The run reported 21 skipped and did not print each reason.

Priors: not all supported. P1 and P5 and H1 were supported. P2, P4 and P6 moved down. P3 was supported on one branch, not as a package-wide pattern. P7 was half right: timeout, not rate limit.

### Falsifiers to run in Phase 4

| Claim | Falsified if |
|---|---|
| H1 / C-1 | After the change, the tool p-value still differs from `dm_test` on the governance fixture at 4 decimal places, or `metric="mae"` still matches squared loss. |
| C-2 | `export_results(..., max_rows=-1)` still returns a CSV, or a PNG under 2_000_000 bytes is dropped. |
| C-3 | A raised `compare_importance` still returns a string. |
| C-4 | `list_skills` is missing from the live tool list, or it calls `run_workflow`. |
| C-5 | `explain_partial_effects` on a linear workflow fit does not return `y_effect`, or it imports `py_sensitivity`. |
| P2 posterior | A read-only tool writes a file or replaces a stored model. Re-open if Phase 3 finds one. |
| Architecture | `pytest tests/test_architecture -q` fails. The new imports must not create that failure. |

Phase 4 results, after the fixes:

| Claim | Result |
|---|---|
| H1 / C-1 | Held. `test_diebold_mariano_p_value_matches_dm_test` passed for `rmse` and `mae`. Before the fix the same test printed `0.687` against `dm_test` `0.6880423528253801`. |
| C-2 | Held. Before the fix, `image_result` returned a list containing an `Image`, and `export_results(..., max_rows=-1)` plus `get_plot(..., width=10)` did not raise. After the fix those three tests passed, and a 32-byte PNG is still attached. |
| C-3 | Held. With `generate_consensus_story` stubbed to return text, the old path did not raise. After the fix it raises `MCPToolError` matching `compare_importance failed`. |
| C-4 | Held. `list_skills` is registered, read-only, and its catalogue text does not contain `run_workflow`. |
| C-5 | Held. The linear workflow fit returned `y_effect` and `pdp`. `grid_resolution=5` raises. |
| P2 | Not re-opened. No new read-only tool writes a file. |
| Architecture | `298 passed, 4 skipped` in 57.83s. The first attempt failed collection until `fastapi` was installed in the local venv. That install is not a project change. |
