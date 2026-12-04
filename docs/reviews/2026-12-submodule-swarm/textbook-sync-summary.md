# Textbook sync, 3 Dec 2026

What the nine submodule reviews asked the textbook to carry, and what this pass did with each item. Examples cited here were run on this checkout the same day.

## Status

| Note | Item | Page | Action | Status |
|---|---|---|---|---|
| SW1 | Stacked `half_life_by_target` gains a `group` column | Chapter 78, chapter 131, signals guide | Chapter 78 was left as it stands. Its code blocks continue earlier cells (`panel` is not defined when a block runs alone), so an edit re-runs 22 blocks that raise `NameError`. The stacked pair is in chapter 131 and the signals guide | Blocked on chapter 78. Done in chapter 131 |
| SW1 | Single-series copper `z_score` | `chapters/54-commodity-signals-grains-metals-and-spreads.md` | Left as written. The call is one series | Answered, no edit |
| SW1 | Stacked `convergence_by_quantile` raises | Chapter 77 and chapter 131 | Chapter 77 was left as it stands, for the same isolated-block reason as chapter 78. Chapter 131 prints the `ConfigurationError` | Blocked on chapter 77. Done in chapter 131 |
| SW1 | Signals guide never named `half_life_by_target` | `quickstart/SIGNALS_GUIDE.md` | New section on stacked series | Done |
| SW1 | Two-row half-life table | Chapter 131 | Printed from a run: Brent 0.459834 alone and inside the stack, WTI 0.201509 | Done |
| SW2 | `group_by column(s)` error string | `chapters/93-point-in-time-backtests.md` | Now `group_col column(s) ['regoin'] not found in data`. Re-ran that call | Done |
| SW2 | `by_vintage` missing from the user guide | `docs/user_guide/backtesting.rst` | Outside this pass | Out of scope |
| SW2 | API page omits `audit_point_in_time` and `by_vintage` | `docs/api/backtest.rst` and `sphinx/api/backtest.md` | Both name them | Done |
| SW2 | Quickstart had no point-in-time page | `quickstart/POINT_IN_TIME_BACKTEST_QUICKSTART.md` | New. Audit table and the 0.5 RMSE row were run | Done |
| SW3 | Number spellings and JSON export | Chapter 75 and the storytelling guide | Chapter 75 was left as it stands. Its export blocks use `fits`, `story` and `tempfile` from earlier cells, so an edit makes the isolated runner raise `NameError`. The five-row table and `export_json` are in the storytelling guide. The five checks were run | Blocked on chapter 75. Done in the guide |
| SW3 | Storytelling user guide | `sphinx/user_guide/storytelling.md` | Outside this pass | Out of scope |
| SW3 | API page | `sphinx/api/story.md` | December 2026 section | Done |
| SW3 | Storytelling quickstart | `quickstart/MODEL_STORYTELLING_GUIDE.md` | Short section on the JSON record and the guard | Done |
| SW3 | Chapter 27 | `chapters/27-model-storytelling-and-reporting.md` | No `check_enhanced_narrative` there. Left alone | Answered, no edit |
| SW4 | `group_col` pitfall is the old bug | `chapters/30-interactive-visualizations-and-dashboards.md` | Fence now builds `region`, facets, and catches the unknown-name `ValueError` | Done |
| SW4 | `plot_pacf` lag cap and `plot_calibration` | Same chapter, `docs/api/visualize.rst`, `sphinx/api/visualize.md` | Short fences and signatures. 36 observations gave 18 bars. Reliability traces were `perfect` and `observed` | Done |
| SW4 | Visualization user guide | `sphinx/user_guide/visualization.md` | Outside this pass | Out of scope |
| SW4 | MLflow guide imports statsmodels PACF | `quickstart/MLFLOW_INTEGRATION_QUICK_START.md` | Different function. Left alone | Answered, no edit |
| SW4 | Chapter 85 diagnostic redraws | `chapters/85-diagnostic-plots-and-residual-tests.md` | Calls still valid. Left alone | Answered, no edit |
| SW5 | `partial_effects` signature and `explain_hybrid` data | Chapter 37 and chapter 130 | Chapter 37 was left as it stands. Editing it re-runs fences that import PyMC, pygam, mlflow and fastmcp. On this machine PyMC and the installed ArviZ do not import together. Chapter 130 has the signature, both scales, and the raw-path refusal | Blocked on chapter 37. Done in chapter 130 |
| SW5 | Chapter 18 column name | `chapters/18-explaining-models-and-predictions.md` | The printed header is already `observation_id`. Classifier `prediction` is in chapter 130 | Answered. Chapter 18 not edited |
| SW5 | Workflow reference | `quickstart/COMPLETE_WORKFLOW_REFERENCE.md` | Says `partial_effects` on a raw-path fit raises and names `engine='sensitivity'`. Ran on `naive_reg` | Done |
| SW5 | `docs/api/interpret.rst` imports `explain` | That file | Usage block now calls `fit.explain` and `partial_effects` | Done |
| SW5 | No interpret quickstart | `quickstart/INTERPRET_QUICKSTART.md` and chapter 130 | New | Done |
| SW5 | Chapter 69 `explain` refusal | `chapters/69-sensitivity-recipes-time-series-limits.md` | Text unchanged by the swarm. Left alone | Answered, no edit |
| SW5 | Chapter 81 rule readers | `chapters/81-rule-models-and-readable-rules.md` | Left alone | Answered, no edit |
| SW6 | Tool counts 112, interpretation 1, metadata 11 | `chapters/44-mcp-for-modelers.md`, `chapters/48-agentic-workflows.md` | Table is 114, interpretation 2, metadata 12. Chapter 48 prose matches | Done |
| SW6 | `docs/api/mcp.rst` headline | That file | Names `list_skills` and `explain_partial_effects`. The two "112" phrases stay, because `tests/test_mcp/test_readers.py` and `DOCS_LAG_TOOLS` lock them and those tests are outside this pass | Blocked |
| SW6 | MCP guide rows | `quickstart/MCP_SERVER_GUIDE.md` | 114 on a running server. `h`, `alpha`, `group`, `history`, the sensitivity extras, and the two new tools | Done |
| SW6 | Root `quickstart/MCP_SERVER_GUIDE.md` | Repo root | Drifted copy. Outside this pass | Out of scope |
| SW6 | New tool-map figure | `images/sw11_mcp_tool_groups.png` | 35 + 40 + 8 + 31 = 114. Old `ch44_mcp_tool_map.png` kept | Done |
| SW7 | Inventory in chapter 105 and chapter 37 | Those chapters, plus `quickstart/SKILLS_AI_QUICKSTART.md` | Counter is eval 20, skill 5, hook 3, workflow 2. `run_evals` printed `20 0` | Done |
| SW7 | `sphinx/api/skills_ai.md` | That page | December 2026 section | Done |
| SW7 | Chapters 90, 96, 97 | Those files | They do not inventory this package. Left alone | Answered, no edit |
| SW8 | Two `apply_theme` functions | Chapter 30 | Corporate paper `#f8f9fa`. Dash helper on `"corporate"` is `#1e293b` | Done |
| SW8 | Three point-in-time checks | Chapter 131's audit section, and the point-in-time quickstart | The three rules stay separate. The audit table was run | Done |
| SW8 | Chapter 63 `chart_fact_sheet` | `chapters/63-sensitivity-effect-curves.md` | SW8 re-ran it and it matched. Left alone | Answered, no edit |
| SW8 | `sphinx/api/tidysignals.md` | That page | SW8 called it accurate. Left alone | Answered, no edit |
| SW9 | `clean_numeric_frame` | No chapter names it | No section. A reader fitting a model does not call it | Answered, no edit |
| SW10 | `decision_stability`, `to_frame`, `decision_note` | Chapter 50 paragraph, chapter 131, `docs/api/optimisation.rst`, `sphinx/api/optimize.md` | Ran the target-5 search. Unshocked `x` is 3. Shocks -0.2 and +0.2 move it to 3.4 and 2.6 | Done |
| SW10 | `method="milp"` on a horizon | `chapters/58-optimisation-exact-vs-search.md` and chapter 131 | The horizon call raises and names `linprog`. Printed from `optimize_path` | Done |
| SW10 | MCP `optimize_inputs` and `sensitivity_run` parameters | Chapter 44 row and the MCP guide | `group`, `history`, and the extra sensitivity arguments | Done |
| SW10 | `ModelStory` on an `OptimizeResult` | Chapter 50 and chapter 131 | Told not to. The story is built on the fit | Done |
| Cross | One chain from signal to decision | `chapters/131-from-a-signal-to-a-decision.md` | Four standalone blocks. The backtest frame is legal `new_data` for `optimize_path` (`x[t=0..2]` all 0) | Done |

## Counts that were run

Decorator and `mcp.tool()` walk of `py_mcp/tools`: 114 registrations, 20 files. Interpretation 2. Metadata 12. Group sums 35, 40, 8 and 31.

`list_items()`: `Counter({'eval': 20, 'skill': 5, 'hook': 3, 'workflow': 2})`. `run_evals()`: 20 passed, 0 failed.

`partial_effects` on the seed-0 line: native mean 0.5386, sensitivity mean 0, both slopes 2.0.

Binary tree, seed 1: 120 SHAP rows, 62 negative, `prediction` in `[0, 1]`, additivity `ok`.
