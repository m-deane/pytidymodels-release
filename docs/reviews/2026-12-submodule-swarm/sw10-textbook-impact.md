# SW10 textbook impact

What the library grew, and which pages still describe the older surface. Nothing in the textbook trees was edited here.

## What changed

New public names, read from the modules on this branch. Import them from `py_optimize.decision_stability` and `py_optimize.result_access`. They are not in `py_optimize.__all__`. Every name in that list has to appear in `docs/api/optimisation.rst`, and that page is outside this change.

`decision_stability(fit, baseline, decision_vars, data, *, context=None, sensitivity_method="oat", shock_grid=None, shock_pct=0.10, shock_type="proportional", objective="maximize", target=None, constraints=None, fixed=None, method="auto", n_starts=8, max_evals=200, seed=None, group=None, expected_signs=None)` returns a `DecisionStability`. It calls `optimize_inputs`, then `py_sensitivity.sensitivity` on one row at the chosen point, then `optimize_inputs` again for each non-zero shock of each context column. `sensitivity_method` is `"oat"` or `"tornado"`. A nested fit with no `group` raises `ValueError` and names `group`.

`DecisionStability` holds `chosen`, `at_choice`, `shifts` and `sensitivity_method`. `to_frame()` copies `shifts`. Columns are `context`, `shock`, `variable`, `chosen`, `shocked`, `delta`. `shocked` is the decision after the shock. `to_dict()` carries `best_inputs`, `method`, `sensitivity_method`, `predicted`, `shifts` and `at_choice`.

`to_frame(result)` is `OptimizeResult.tidy()` plus `delta` (`recommended` minus `baseline`). `result_summary(result)` is `to_dict()` plus `baseline_inputs`. `to_dict()` itself still omits that key. `decision_note(result)` returns one paragraph.

Nothing was deprecated. No public name was removed.

The MCP tool `optimize_inputs` gained `group: str = ""` and `history: str = ""`. Both are sent only when the caller fills them. A path (`new_data`, or `horizon` greater than 1) still rejects `method="milp"`, and the tool docstring says so. The rendered JSON is `result_summary`, so `baseline_inputs` is in the payload.

`sensitivity_run` gained `history_buffer: str = ""` (JSON rows), `exclude_features: str = ""`, `random_state: int = 42`, `n_jobs: int = 1` and `caveats: bool = True`. Its method list is the 11 names in `SUPPORTED_METHODS`, including `pdp_2d`, `ale_2d` and `h_statistic`.

`optimize_desirability` and `optimize_shared` still have no MCP tool.

## Chapters, quickstarts and API pages

`textbook/textbook/chapters/50-prescriptive-optimisation.md`, the section "Reading a result as tables", says: "Two readers cut it down. `tidy()` gives one row per decision variable, with the baseline beside the recommended value. `glance()` gives one row for the run." `to_frame()` adds `delta`. `result_summary()` is the JSON view that includes `baseline_inputs`. `decision_note()` is the paragraph. `decision_stability()` is absent from the chapter.

`docs/api/optimisation.rst` autofunctions stop at `optimize_inputs`, `optimize_path`, `optimize_desirability`, `optimize_shared`, `opt_spec`, `OptSpec` and `OptimizeResult`. The five new names are missing.

`docs/user_guide/optimisation.rst`, "Dashboard and MCP", says the tools are `optimize_inputs` and `list_optimize_engines`, and that a `new_data` list or `horizon` greater than 1 calls `optimize_path`. It does not mention `group`, `history`, or `baseline_inputs` in the JSON.

`textbook/textbook/chapters/44-mcp-for-modelers.md` lists ``optimize | 2 | optimize_inputs, list_optimize_engines``. The count is still 2. The row does not say the tool now takes `group` and `history`.

`textbook/textbook/quickstart/MCP_SERVER_GUIDE.md` row for `optimize_inputs` lists key params `model_id`, `decision_vars`, `baseline`, `objective`, `target`, `new_data`, `horizon`, `reduce`, `scorer`. `group` and `history` belong on that list. The `sensitivity_run` row says "Run PFI / PDP / ICE / ALE / Morris / scenario" and lists `model_id`, `method`, `dataset_id`, `variables`. The tool also takes `history_buffer`, `exclude_features`, `random_state`, `n_jobs` and `caveats`, and `method` includes `pdp_2d`, `ale_2d` and `h_statistic`.

`textbook/textbook/chapters/37-submodule-deep-dives.md` says ``sensitivity_run` wraps `py_sensitivity.sensitivity()`.`` That sentence is still true. The same chapter's method list already includes `pdp_2d`, `ale_2d` and `h_statistic` (around the sensitivity catalogue). Leave that list alone.

`textbook/textbook/chapters/58-optimisation-exact-vs-search.md` says `method` takes 9 names and "The last 5 run on a scalar `optimize_inputs` search." A horizon call also rejects `method="milp"`. The chapter does not say that.

`ModelStory` on an `OptimizeResult` stores the object and then `generate_executive_summary()` raises `AttributeError: 'OptimizeResult' object has no attribute 'extract_outputs'`. No chapter should show that call. `decision_note(result)` is the text to put beside a story of the fit.

A `BacktestResults.collect_predictions()` frame is already legal `new_data` for `optimize_path`. On a 36-row monthly series the first vintage had columns `.pred`, `actual`, `residual`, `date`, `wflow_id`, `vintage_date`, and `optimize_path(..., method="linprog", objective="minimize")` set `x[t=0]`, `x[t=1]` and `x[t=2]` to 0. No new adapter was added. A chapter can show that call as it stands.

## New sections worth writing

**When the chosen decision moves.** One short section after the result tables in chapter 50. Fit `y ~ x + z` with `y = x + z` on 40 independent normal draws. Search `x` in `[0, 10]` to hit a prediction of 5, with baseline `x=1`, `z=2`, `method="slsqp"`. Call `decision_stability` with `shock_grid=(-0.2, 0.0, 0.2)`. The unshocked choice is `x = 3`. A proportional shock of `+0.2` moves `z` from 2 to 2.4 and the choice from 3 to 2.6. Shock `-0.2` moves it to 3.4. OAT on that chosen row, shock `+0.2` on `x`, changes the prediction by about 0.6.

This is the run from this branch, printed and rounded to 4 decimals:

```text
context  shock variable  chosen  shocked  delta
      z   -0.2        x     3.0      3.4    0.4
      z    0.2        x     3.0      2.6   -0.4
```

The OAT effect at shock 0.2 was 0.600. `decision_note` on the same result printed: "The search used slsqp and scored 4.999987576074675. x moves from 1.0 to 2.999987576074675 (delta 1.999987576074675)."

## Figures that would help

A two-column sketch is enough. Left, the shift table above, shock against chosen `x`. Right, the OAT effect of `x` at the chosen point, three shocks, a straight line through 0 with slope about 3 (effect 0.6 at shock 0.2, because `x` itself is 3 and the coefficient is 1). Title it with the target, 5, so a reader can see the decision sliding along `x + z = 5`.
