# SW11 textbook impact

What this pass put on the pages, read from the runs on 3 Dec 2026. No library name was added or removed here. The pages now describe names the earlier reviews already shipped.

## What the pages now show

`partial_effects(fit, feature=None, grid_resolution=50, *, engine="native")` is in chapter 130 and the interpret quickstart. `engine="sensitivity"` is the centred curve. On `y = 2*x1 - 0.5*x2`, 80 rows, seed 0, `grid_resolution=8`, both slopes were 2.0. The native mean was 0.5386. The sensitivity mean was 0.

`ShapEngine.explain(fit, data)` on a two-class tree (seed 1, 60 rows, depth 3) returned 120 rows, 62 of them negative, with `prediction` in `[0, 1]` and additivity status `ok`. The same frame through `logistic_reg` had a minimum SHAP value of -8.475 and an additivity error of 1.8e-15. `prediction` there is log-odds.

`partial_effects` on `naive_reg` raised `NotImplementedError` and the first line named `model_type='naive_reg'`.

`half_life_by_target` on 24 business days, `ci=False`, printed Brent 0.459834 alone and again inside a stack with WTI. WTI was 0.201509. `convergence_by_quantile` on that stack raised `ConfigurationError` and named `brent` and `wti`.

`audit_point_in_time` on a two-group fold with `outcome_col` set printed five `ok` checks. The same builder without `outcome_col` printed `outcome_col_set` False. `compute_horizon_metrics(by_vintage=True)` on one prediction (actual 1.0, `.pred` 1.5) returned RMSE 0.5 at `1M ahead`. The pooled call was empty and warned `fewer than 2`.

`VintageCV(..., group_col="regoin")` raised `group_col column(s) ['regoin'] not found in data`.

`optimize_path` on the first vintage of a 36-row monthly backtest set `x[t=0]`, `x[t=1]` and `x[t=2]` to 0 with `method="linprog"`. The same call with `method="milp"` raised `method='milp' does not apply to optimize_path`.

`optimize_inputs` toward a prediction of 5, baseline `x=1`, `z=2`, `method="slsqp"`, chose `x` at 3. `decision_stability` with shocks -0.2 and +0.2 on `z` moved that choice to 3.4 and 2.6. OAT importance at the chosen row was 0.600. `decision_note` printed the unrounded score 4.999987576068747.

`list_items()` printed eval 20, skill 5, hook 3, workflow 2. `run_evals()` printed 20 passed and 0 failed. The five skill names are `backtest_pit`, `interpret_shap_guard`, `mcp_host_usage`, `story_safety` and `vintage_pit_safety`. The hooks are `host_guard`, `pit_leak` and `prep_leak`.

`check_enhanced_narrative` refused `1.25` rewritten as `1.25e3`, refused `0.82` rewritten as `.99`, refused `0.82` rewritten as `82%`, and kept `1250` rewritten as `1.25e3` and `1_250` rewritten as `1250`.

`story_to_dict` on 40 rows of `y = 2x + 1` returned target `y`, `linear_reg`, coefficient 2.0.

A decorator walk of `py_mcp/tools` counted 114 tools in 20 files.

`apply_theme(fig, "corporate")` from `py_visualize.themes` set the paper to `#f8f9fa`. The dash helper set `"corporate"` paper to `#1e293b`.

## Pages

New: chapter 130, chapter 131, `INTERPRET_QUICKSTART.md`, `POINT_IN_TIME_BACKTEST_QUICKSTART.md`, `SKILLS_AI_QUICKSTART.md`. Both MkDocs nav files list them. The site copies match the canonical chapters byte for byte.

Edited in place: chapters 30, 44, 48, 50, 58, 93 and 105, and the signals, workflow, MCP and storytelling guides.

Chapters 75, 77 and 78 were not edited. Their code blocks continue names from earlier cells. Touching the file makes `run_doc_snippets.py` execute those blocks alone, and they raise `NameError`. The stacked half-life, the stacked quantile refusal, the number-guard table and `export_json` are in chapter 131 and the guides.

Chapter 37 was not edited. Its blocks import PyMC, pygam, mlflow and fastmcp. The partial-effect signature and the two scales are in chapter 130.

`docs/api/mcp.rst` still says 112 in the two phrases `tests/test_mcp/test_readers.py` requires. The module lines now name `list_skills` and `explain_partial_effects`. Chapter 44 states the live count, 114.

## Figures

`textbook/scripts/generate_sw11_figures.py` writes three new files: `sw11_two_pdp_curves.png`, `sw11_mcp_tool_groups.png`, `sw11_signal_to_decision.png`. The old tool-map png is still on disk.

## Left for someone else

`docs/user_guide/backtesting.rst`, `docs/user_guide/optimisation.rst`, `textbook/textbook/sphinx/user_guide/storytelling.md`, `textbook/textbook/sphinx/user_guide/visualization.md`, the repo-root `quickstart/MCP_SERVER_GUIDE.md`, `CLAUDE.md`, and the MCP count tests. Those files are outside this pass. The user-guide pages still omit `by_vintage`, `group` and `history`.
