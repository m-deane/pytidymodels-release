# Structure decisions, December 2026

The chapter files keep their numbers and their paths. A link to `chapters/42-approve-gated-operator-sessions.md` still lands. The sidebar is what changed: which part a chapter sits in, and the order you meet it.

Old slot means `textbook/mkdocs.yml` on `origin/main` at `51ef9aaa3` (PR #614). `textbook-site/mkdocs.yml` matched that file except in Part II, where the site already listed encoding (chapters 17 and 98) before dimensionality reduction (chapter 16). Both sidebars now use the New part column. 117 chapter files are in the table. None of them moved on disk.

## Why this order

Part XI was chapter 50, then 99, then 56-62, then the horizon chapters, with the named solvers (106) after the case studies. Chapter 99 says chapters 56 to 62 already added the arguments to `optimize_inputs`. Chapter 106 says chapter 58 is the dispatch, and chapter 107 says chapter 58 showed it. Chapter 109 says chapter 99 is the happy path. The sidebar now follows those sentences: concepts, input types, constraints, the exact-versus-search dispatch, the surface label, the named solvers, signs, nested groups, desirability, limits, how to read a result, the horizon, the refinery case, the two gas cases, `opt_spec`, the grammar guards, the entry-point cookbook, then the MCP tools.

Part XII opened on chapter 34 and chapters 63-69, and left the method map (112) until after the limits chapter. The map is the second page now. You pick a method, then read the curve, shock, Morris, interaction, stability, comparison, and limit chapters. Caveats (113) stay after those methods. Chapter 112 says the correlated pair comes back in 113, and 113 points on to the stored-fit chapter (114). Survival, the story and MCP tools, and the winter stock draw close the part.

Chapter 41 opens with "Chapter 22 teaches `linear_reg(engine="pymc")`". The old Part V listed 41 before 22. Bayesian modeling now comes first. The multi-series recursive forecaster (103) sits directly after time series forecasting (21), which is the chapter it continues.

Chapter 94 is tuning controls (`control_race`, `control_bayes`, `finalize_recipe`, `last_fit`) plus `StepSelectIV` and `StepSelectGES`. It was filed under signals. It now sits after iterative search (14). That chapter names the searches these controls belong to.

Chapter 93 is the vintage fill policy, the panel guard, and the stored-fit readers. Chapter 28 builds the vintage split. They stay two files. 93 sits directly after 28.

Chapter 46 is the classification workflow. The home page already called it a Part II chapter while the sidebar kept it with explanations. It now follows Fitting Models with parsnip.

The Part VI label is now "Explaining and causality". Storytelling is Part XIII. Classification is Part II. What remains is explanations, rule models, and causal inference.

Feature selection opens on the playbook (47). Chapter 25 calls itself the method catalog and points at 47 for when to use a step. The genetic-algorithm chapter (33) and the filter-score chapter (86) follow the catalog.

Operating the stack runs production patterns, the studio, model cards, MLflow, the MCP host, the approval gate on that host, then the agentic map. Chapter 42 points ahead to chapter 48. The host chapter (44) now comes before the gate, because the gate is the host's prompt.

The skills reference reads as use them (96), which skill (105), how they are checked (97), then the external snapshot (90).

## Renames

| What | Old | New |
|---|---|---|
| File path | no file renamed | no file renamed |
| Nav label, chapter 42 | 42. Approve-Gated Operator Sessions | 42. Approval gates: what exists |
| Part VI title | Part VI - Explaining, causality and reporting | Part VI - Explaining and causality |

The H1 of chapter 42 is already "Chapter 42: Approval Gates: What Exists". The filename stays. The chapter says it is kept so existing links resolve. `OperatorSession` is gone. The page teaches MCP tool annotations, `plan_resamples`, and `IterationState`.

Every other nav label is unchanged. H1 lines are unchanged.

## Consolidations refused

No chapter was merged and none was split.

- Chapters 96, 97, and 105 stay three files. They answer using the skills, which skill, and how the skills are checked. WS8B asked to leave them split. Merging them would mix this repo's `py_skills_ai` with a snapshot of another repository.
- Chapter 37 stays one file. Pulling `py_optimize` and `py_sensitivity` out of it would repeat chapters 50 and 34.
- Chapters 28 and 93 stay two files. 28 is the vintage split. 93 is the fill policy on that split.
- Chapters 35 and 39 stay two files. The `step_cs_rank` section WS8B added is in chapter 39. Chapter 35 has 296 fences that continue an earlier name, so moving text into it is a content edit.
- Chapter 30 stays one file. Plotly Dash and the React studio share the visualization chapter. A second page would be new prose.
- Chapters 88 and 89 stay their own case studies. They are listed after the refinery horizon (87).

## New sections from WS8

A proposal that needs a new fence is refused. This pass changes order and two labels. It does not add runnable sections. The notes below stay in the WS8 files for a later content pass.

| Source | Proposal | Decision |
|---|---|---|
| WS8A, chapters 01-33 | Worked sections for `list_models`, backtick formulas, `initial_time_split`, `drop_na_target`, `multi_predict`, `fold_context`, `inplace=False`, target-valued metrics, nested versus per-group CV, long `rank_results`, `tune_random(size=)`, `select_by_pct_loss`, search fingerprints, `pareto`, hybrid `explain`, raw-path conformal plus sensitivity, stack half-width, `temporal_hierarchy`, `ModelFit.update`, reconcile warnings, `min_group_size`, `step_select_grouped`, causal versus predictive importance, `relationships_to_dataframe`, `known_in_advance`, an MLflow `ImportError`, GARCH interval width, the `n_jobs` cap, and the RL-GA skip rule | Refused. Each one is new prose and a fence. |
| WS8A | Rename chapter 9's "Scale sensitivity" heading to "Scale of the metric" | Refused. The heading is already "Comparing Metrics on Different Scales", and the paragraph under it sends input sensitivity to chapter 34. Editing the file would re-run its fences. |
| WS8A | Split chapter 30 into Plotly Dash and the React studio | Refused. One file still matches both topics. |
| WS8A | `chronos_reg` missing from the dashboard catalog | Refused. Dashboard code is outside this pass. |
| WS8B | Fold the chapter 39 `step_cs_rank` section back into chapter 35 | Refused. Same fence constraint as above. |
| WS8B | Rename `42-approve-gated-operator-sessions.md` | Refused for the file. The nav label now matches the H1. The chapter keeps the filename so old links resolve. |
| WS8B | Leave 96, 97, 105 and chapter 37 unmerged | Accepted. |
| WS8B, per chapter | `glm` binomial `type`, `step_predictor_retain`, `simulate_trades(panel=)`, desirability selection inside chapter 102, `skforecast_multiseries`, `one_step_variance` | Refused. New fences. |
| WS8C | New fences for `alignment_report`, `entry_exit_pairs`, `align(group_col=)`, `signal_ic(inference=True)`, `BlendedStack.calibrate`, `optimize_path(method="slsqp")`, `diebold_mariano_test`, an ECE diagram, and the racing `seed=` note | Refused. New fences. |
| WS8C | Do not renumber files. Keep 76-78 as the continuation of 51-55. Leave 88 and 89 as filenames. Keep 93 separate from 28 | Accepted. 76 follows 55. 88 and 89 follow 87. 93 follows 28 and stays its own file. |
| WS8C | A new Part X intro page that points at chapter 76 | Refused. The sidebar already places 76 after 55. A new page would be a new file. |

## Inbound links

No path changed, so no chapter link was rewritten. Grep for the old filenames still resolves, including `streamlit_docs/app.py`, the Sphinx pages, the notebooks, and the quickstarts.

`streamlit_docs/app.py` keeps a second sidebar in an `OrderedDict`. It reads chapter files by the paths in that dict. Those paths still exist. The dict does not read `mkdocs.yml`, and it already disagreed with the MkDocs order before this pass (chapters 98-104 were still under its Part IX, and chapter 100 was absent). Updating it is outside this change. The checkpoint records the slots it would need.

## Deleted files

None.

## Old slot to new slot

| File | H1 | Old nav label | New nav label | Old part (slot) | New part (slot) |
|---|---|---|---|---|---|
| `chapters/01-software-for-modeling.md` | Chapter 1: Software for Modeling | 1. Software for Modeling | same | Part I - Foundations and data (1) | Part I - Foundations and data (1) |
| `chapters/02-a-python-data-science-primer.md` | Chapter 2: A Python Data Science Primer | 2. A Python Data Science Primer | same | Part I - Foundations and data (2) | Part I - Foundations and data (2) |
| `chapters/03-review-of-python-modeling-fundamentals.md` | Chapter 3: Review of Python Modeling Fundamentals | 3. Review of Python Modeling Fundamentals | same | Part I - Foundations and data (3) | Part I - Foundations and data (3) |
| `chapters/04-the-ames-housing-data.md` | Chapter 4: The Gas-Demand Panel (and a Contrast with Ames Housing) | 4. The Ames Housing Data | same | Part I - Foundations and data (4) | Part I - Foundations and data (4) |
| `chapters/05-spending-our-data.md` | Chapter 5: Spending Our Data | 5. Spending Our Data | same | Part I - Foundations and data (5) | Part I - Foundations and data (5) |
| `chapters/06-fitting-models-with-parsnip.md` | Chapter 6: Fitting Models with parsnip | 6. Fitting Models with Parsnip | same | Part II - Building a model (1) | Part II - Building a model (1) |
| `chapters/46-classification-workflows.md` | Chapter 46: Classification with parsnip and yardstick | 46. Classification with parsnip and yardstick | same | Part VI - Explaining, causality and reporting (4) | Part II - Building a model (2) |
| `chapters/07-a-model-workflow.md` | Chapter 7: A Model Workflow | 7. A Model Workflow | same | Part II - Building a model (2) | Part II - Building a model (3) |
| `chapters/08-feature-engineering-with-recipes.md` | Chapter 8: Feature Engineering with Recipes | 8. Feature Engineering with Recipes | same | Part II - Building a model (3) | Part II - Building a model (4) |
| `chapters/17-encoding-categorical-data.md` | Chapter 17: Encoding Categorical Data | 17. Encoding Categorical Data | same | Part II - Building a model (5) | Part II - Building a model (5) |
| `chapters/98-likelihood-encodings-and-embeddings.md` | Chapter 98: Likelihood encodings, sparse PCA and UMAP | 98. Likelihood encodings, sparse PCA and UMAP | same | Part II - Building a model (6) | Part II - Building a model (6) |
| `chapters/16-dimensionality-reduction.md` | Chapter 16: Dimensionality Reduction | 16. Dimensionality Reduction | same | Part II - Building a model (4) | Part II - Building a model (7) |
| `chapters/09-judging-model-effectiveness.md` | Chapter 9: Judging Model Effectiveness | 9. Judging Model Effectiveness | same | Part III - Judging, resampling and tuning (1) | Part III - Judging, resampling and tuning (1) |
| `chapters/79-curves-for-judging-a-regression.md` | Chapter 79: Curves for judging a regression | 79. Curves for judging a regression | same | Part III - Judging, resampling and tuning (2) | Part III - Judging, resampling and tuning (2) |
| `chapters/85-diagnostic-plots-and-residual-tests.md` | Chapter 85: Diagnostic plots and residual tests | 85. Diagnostic plots and residual tests | same | Part III - Judging, resampling and tuning (3) | Part III - Judging, resampling and tuning (3) |
| `chapters/95-wape-gini-calibration-and-shared-residuals.md` | Chapter 95: WAPE, Gini, calibration and shared residuals | 95. WAPE, Gini, calibration and shared residuals | same | Part III - Judging, resampling and tuning (4) | Part III - Judging, resampling and tuning (4) |
| `chapters/101-calibrators-forecast-comparison-and-unrankable-metrics.md` | Chapter 101: Calibrators, the Diebold-Mariano test and metrics you cannot rank by | 101. Calibrators, the Diebold-Mariano test and metrics you cannot rank by | same | Part III - Judging, resampling and tuning (5) | Part III - Judging, resampling and tuning (5) |
| `chapters/10-resampling-for-evaluating-performance.md` | Chapter 10: Resampling for Evaluating Performance | 10. Resampling for Evaluating Performance | same | Part III - Judging, resampling and tuning (6) | Part III - Judging, resampling and tuning (6) |
| `chapters/11-comparing-models-with-resampling.md` | Chapter 11: Comparing Models with Resampling | 11. Comparing Models with Resampling | same | Part III - Judging, resampling and tuning (7) | Part III - Judging, resampling and tuning (7) |
| `chapters/12-model-tuning-and-overfitting.md` | Chapter 12: Model Tuning and Overfitting | 12. Model Tuning and Overfitting | same | Part III - Judging, resampling and tuning (8) | Part III - Judging, resampling and tuning (8) |
| `chapters/13-grid-search.md` | Chapter 13: Grid Search | 13. Grid Search | same | Part III - Judging, resampling and tuning (9) | Part III - Judging, resampling and tuning (9) |
| `chapters/14-iterative-search.md` | Chapter 14: Iterative Search | 14. Iterative Search | same | Part III - Judging, resampling and tuning (10) | Part III - Judging, resampling and tuning (10) |
| `chapters/94-tuning-controls-and-selection-steps.md` | Chapter 94: Tuning controls and selection steps | 94. Tuning controls and selection steps | same | Part X - Signals (12) | Part III - Judging, resampling and tuning (11) |
| `chapters/15-screening-many-models.md` | Chapter 15: Screening Many Models | 15. Screening Many Models | same | Part III - Judging, resampling and tuning (11) | Part III - Judging, resampling and tuning (12) |
| `chapters/82-nested-cross-validation.md` | Chapter 82: Nested cross-validation | 82. Nested cross-validation | same | Part III - Judging, resampling and tuning (12) | Part III - Judging, resampling and tuning (13) |
| `chapters/102-nested-tuning-with-every-tuner.md` | Chapter 102: Nested tuning with the genetic, racing and annealing tuners | 102. Nested tuning with the genetic, racing and annealing tuners | same | Part III - Judging, resampling and tuning (13) | Part III - Judging, resampling and tuning (14) |
| `chapters/83-predicting-sub-models-with-multi-predict.md` | Chapter 83: Predicting sub-models with multi_predict | 83. Predicting sub-models with multi_predict | same | Part III - Judging, resampling and tuning (14) | Part III - Judging, resampling and tuning (15) |
| `chapters/91-purged-and-combinatorial-cv.md` | Chapter 91: Purged, combinatorial and walk-forward resampling for panels | 91. Purged, combinatorial and walk-forward resampling for panels | same | Part III - Judging, resampling and tuning (15) | Part III - Judging, resampling and tuning (16) |
| `chapters/19-when-should-you-trust-predictions.md` | Chapter 19: When Should You Trust Predictions | 19. When Should You Trust Predictions? | same | Part IV - Uncertainty and combining forecasts (1) | Part IV - Uncertainty and combining forecasts (1) |
| `chapters/45-quantile-vs-conformal.md` | Chapter 45: Quantile Intervals vs Conformal Prediction | 45. Quantile Intervals vs Conformal Prediction | same | Part IV - Uncertainty and combining forecasts (2) | Part IV - Uncertainty and combining forecasts (2) |
| `chapters/39-panel-guards-and-interval-metrics.md` | Chapter 39: Panel Recipe Guards and Interval Metrics | 39. Panel Recipe Guards and Interval Metrics | same | Part IV - Uncertainty and combining forecasts (3) | Part IV - Uncertainty and combining forecasts (3) |
| `chapters/43-hybrid-residual-correction.md` | Chapter 43: The Hybrid Residual-Correction Family | 43. The Hybrid Residual-Correction Family | same | Part IV - Uncertainty and combining forecasts (4) | Part IV - Uncertainty and combining forecasts (4) |
| `chapters/38-residual-boosting-and-ranking.md` | Chapter 38: Residual Boosting and Multi-Objective Ranking | 38. Residual Boosting and Multi-Objective Ranking | same | Part IV - Uncertainty and combining forecasts (5) | Part IV - Uncertainty and combining forecasts (5) |
| `chapters/49-evaluating-by-the-decision.md` | Chapter 49: Evaluating a Forecast by the Decision It Drives | 49. Evaluating a Forecast by the Decision It Drives | same | Part IV - Uncertainty and combining forecasts (6) | Part IV - Uncertainty and combining forecasts (6) |
| `chapters/21-time-series-forecasting.md` | Chapter 21: Time Series Forecasting | 21. Time Series Forecasting | same | Part V - Time series, panels and hierarchy (1) | Part V - Time series, panels and hierarchy (1) |
| `chapters/103-multi-series-recursion-and-causal-volatility.md` | Chapter 103: One recursive forecaster for many series, and causal one-step volatility | 103. One recursive forecaster for many series, and causal one-step volatility | same | Part V - Time series, panels and hierarchy (2) | Part V - Time series, panels and hierarchy (2) |
| `chapters/40-special-ts-and-sparse-models.md` | Chapter 40: Special Time Series and Sparse Models | 40. Special Time Series and Sparse Models | same | Part V - Time series, panels and hierarchy (3) | Part V - Time series, panels and hierarchy (3) |
| `chapters/22-bayesian-modeling.md` | Chapter 22: Bayesian Modeling | 22. Bayesian Modeling | same | Part V - Time series, panels and hierarchy (5) | Part V - Time series, panels and hierarchy (4) |
| `chapters/41-dynamic-reg-and-online-bayes.md` | Chapter 41: Time-Varying Regression and Sequential Bayes Update | 41. Time-Varying Regression and Sequential Bayes Update | same | Part V - Time series, panels and hierarchy (4) | Part V - Time series, panels and hierarchy (5) |
| `chapters/24-panel-data-and-nested-modeling.md` | Chapter 24: Panel Data and Nested Modeling | 24. Panel Data and Nested Modeling | same | Part V - Time series, panels and hierarchy (6) | Part V - Time series, panels and hierarchy (6) |
| `chapters/23-hierarchical-reconciliation.md` | Chapter 23: Hierarchical Reconciliation | 23. Hierarchical Reconciliation | same | Part V - Time series, panels and hierarchy (7) | Part V - Time series, panels and hierarchy (7) |
| `chapters/28-vintage-backtesting.md` | Chapter 28: Vintage Backtesting | 28. Vintage Backtesting | same | Part V - Time series, panels and hierarchy (8) | Part V - Time series, panels and hierarchy (8) |
| `chapters/93-point-in-time-backtests.md` | Chapter 93: Point-in-time backtests: unpublished predictors, fills and panel guards | 93. Point-in-time backtests: unpublished predictors, fills and panel guards | same | Part X - Signals (11) | Part V - Time series, panels and hierarchy (9) |
| `chapters/31-financial-time-series-analysis.md` | Chapter 31: Financial Time Series Analysis | 31. Financial Time Series Analysis | same | Part V - Time series, panels and hierarchy (9) | Part V - Time series, panels and hierarchy (10) |
| `chapters/80-volatility-and-cross-commodity-correlation.md` | Chapter 80: Volatility and cross-commodity correlation | 80. Volatility and cross-commodity correlation | same | Part V - Time series, panels and hierarchy (10) | Part V - Time series, panels and hierarchy (11) |
| `chapters/18-explaining-models-and-predictions.md` | Chapter 18: Explaining Models and Predictions | 18. Explaining Models and Predictions | same | Part VI - Explaining, causality and reporting (1) | Part VI - Explaining and causality (1) |
| `chapters/81-rule-models-and-readable-rules.md` | Chapter 81: Rule models and readable rules | 81. Rule models and readable rules | same | Part VI - Explaining, causality and reporting (2) | Part VI - Explaining and causality (2) |
| `chapters/26-causal-inference.md` | Chapter 26: Causal Inference | 26. Causal Inference | same | Part VI - Explaining, causality and reporting (3) | Part VI - Explaining and causality (3) |
| `chapters/47-feature-selection-playbook.md` | Chapter 47: Feature Selection Playbook | 47. Feature Selection Playbook | same | Part VII - Feature selection (3) | Part VII - Feature selection (1) |
| `chapters/25-advanced-feature-selection.md` | Chapter 25: Advanced Feature Selection | 25. Advanced Feature Selection | same | Part VII - Feature selection (1) | Part VII - Feature selection (2) |
| `chapters/33-genetic-algorithm-feature-selection.md` | Chapter 33: Genetic Algorithm Feature Selection | 33. Genetic Algorithm Feature Selection | same | Part VII - Feature selection (2) | Part VII - Feature selection (3) |
| `chapters/86-filter-scores-and-supervised-step-safety.md` | Chapter 86: Filter scores, retained predictors and supervised-step safety | 86. Filter scores, retained predictors and supervised-step safety | same | Part VII - Feature selection (4) | Part VII - Feature selection (4) |
| `chapters/32-production-workflows.md` | Chapter 32: Production Workflows | 32. Production Workflows | same | Part VIII - Operating the stack (1) | Part VIII - Operating the stack (1) |
| `chapters/30-interactive-visualizations-and-dashboards.md` | Chapter 30: Interactive Visualizations and Dashboards | 30. Interactive Visualizations and Dashboards | same | Part VIII - Operating the stack (4) | Part VIII - Operating the stack (2) |
| `chapters/104-model-cards-monitoring-data-and-overlap.md` | Chapter 104: Model cards, monitoring data and the overlap plot | 104. Model cards, monitoring data and the overlap plot | same | Part VIII - Operating the stack (2) | Part VIII - Operating the stack (3) |
| `chapters/29-experiment-tracking-with-mlflow.md` | Chapter 29: Experiment Tracking with MLflow | 29. Experiment Tracking with MLflow | same | Part VIII - Operating the stack (3) | Part VIII - Operating the stack (4) |
| `chapters/44-mcp-for-modelers.md` | Chapter 44: Driving the Stack from an MCP Host | 44. Driving the Stack from an MCP Host | same | Part VIII - Operating the stack (6) | Part VIII - Operating the stack (5) |
| `chapters/42-approve-gated-operator-sessions.md` | Chapter 42: Approval Gates: What Exists | 42. Approve-Gated Operator Sessions | 42. Approval gates: what exists | Part VIII - Operating the stack (5) | Part VIII - Operating the stack (6) |
| `chapters/48-agentic-workflows.md` | Chapter 48: Agentic Workflows | 48. Agentic Workflows | same | Part VIII - Operating the stack (7) | Part VIII - Operating the stack (7) |
| `chapters/35-recipe-steps-in-depth.md` | Chapter 35: The Recipe Step Reference In Depth | 35. The Recipe Step Reference In Depth | same | Part IX - Reference (1) | Part IX - Reference (1) |
| `chapters/36-the-model-catalog-in-depth.md` | Chapter 36: The Model Catalog In Depth | 36. The Model Catalog In Depth | same | Part IX - Reference (2) | Part IX - Reference (2) |
| `chapters/37-submodule-deep-dives.md` | Chapter 37: Submodule Deep Dives | 37. Submodule Deep Dives | same | Part IX - Reference (3) | Part IX - Reference (3) |
| `chapters/96-using-the-skills.md` | Chapter 96: Using the py-tidymodels skills | 96. Using the py-tidymodels skills | same | Part IX - Reference (5) | Part IX - Reference (4) |
| `chapters/105-what-the-skills-can-do.md` | Chapter 105: What the skills can do, and when to use them | 105. What the skills can do, and when to use them | same | Part IX - Reference (7) | Part IX - Reference (5) |
| `chapters/97-how-the-skills-are-built-and-verified.md` | Chapter 97: How the skills are built and verified | 97. How the skills are built and verified | same | Part IX - Reference (6) | Part IX - Reference (6) |
| `chapters/90-pytidymodels-skills-standalone.md` | Chapter 90: The py-tidymodels skills repository | 90. The py-tidymodels skills repository | same | Part IX - Reference (4) | Part IX - Reference (7) |
| `chapters/51-signals-core-concepts.md` | Chapter 51: Signals: Core Concepts | 51. Signals: Core Concepts | same | Part X - Signals (1) | Part X - Signals (1) |
| `chapters/52-signal-assessment-timing-and-vintage.md` | Chapter 52: Assessing Signals: Timing and Vintage | 52. Assessing Signals: Timing and Vintage | same | Part X - Signals (2) | Part X - Signals (2) |
| `chapters/53-commodity-signals-refinery-and-gas.md` | Chapter 53: Commodity Signals: Refinery Margins and Natural Gas | 53. Commodity Signals: Refinery Margins and Natural Gas | same | Part X - Signals (3) | Part X - Signals (3) |
| `chapters/54-commodity-signals-grains-metals-and-spreads.md` | Chapter 54: Commodity Signals: Corn, Copper and the PSV-TTF Spread | 54. Commodity Signals: Corn, Copper and the PSV-TTF Spread | same | Part X - Signals (4) | Part X - Signals (4) |
| `chapters/55-bayesian-convergence-and-panel-operations.md` | Chapter 55: Bayesian Convergence Probability and Panel Operations | 55. Bayesian Convergence Probability and Panel Operations | same | Part X - Signals (5) | Part X - Signals (5) |
| `chapters/76-signals-from-a-workflow.md` | Chapter 76: Signals from a workflow | 76. Signals from a workflow | same | Part X - Signals (6) | Part X - Signals (6) |
| `chapters/77-signals-plots-and-plot-config.md` | Chapter 77: Pictures of a signal panel | 77. Pictures of a signal panel | same | Part X - Signals (7) | Part X - Signals (7) |
| `chapters/78-signals-carry-half-life-and-inference.md` | Chapter 78: Carry, half-life and overlapping horizons | 78. Carry, half-life and overlapping horizons | same | Part X - Signals (8) | Part X - Signals (8) |
| `chapters/92-ranking-signals-and-scoring-strategies.md` | Chapter 92: Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics | 92. Cross-Sectional Ranks, Rank IC and Strategy-Return Metrics | same | Part X - Signals (9) | Part X - Signals (9) |
| `chapters/100-simulating-trades-from-signals.md` | Chapter 100: Simulating trades from a signal panel | 100. Simulating trades from a signal panel | same | Part X - Signals (10) | Part X - Signals (10) |
| `chapters/50-prescriptive-optimisation.md` | Chapter 50: Choosing inputs for a fitted model | 50. Choosing inputs for a fitted model | same | Part XI - Prescriptive optimisation (1) | Part XI - Prescriptive optimisation (1) |
| `chapters/56-optimisation-input-types.md` | Chapter 56: Integer, categorical and fixed inputs | 56. Integer, categorical and fixed inputs | same | Part XI - Prescriptive optimisation (3) | Part XI - Prescriptive optimisation (2) |
| `chapters/57-optimisation-constraints.md` | Chapter 57: Linear and callable constraints | 57. Linear and callable constraints | same | Part XI - Prescriptive optimisation (4) | Part XI - Prescriptive optimisation (3) |
| `chapters/58-optimisation-exact-vs-search.md` | Chapter 58: Exact solvers and search | 58. Exact solvers and search | same | Part XI - Prescriptive optimisation (5) | Part XI - Prescriptive optimisation (4) |
| `chapters/107-surface-kind-trees-and-gams.md` | Chapter 107: What kind of surface the fit has | 107. What kind of surface the fit has | same | Part XI - Prescriptive optimisation (15) | Part XI - Prescriptive optimisation (5) |
| `chapters/106-choosing-a-solver.md` | Chapter 106: Choosing slsqp, tree_milp, optuna or cma | 106. Choosing slsqp, tree_milp, optuna or cma | same | Part XI - Prescriptive optimisation (14) | Part XI - Prescriptive optimisation (6) |
| `chapters/59-optimisation-expected-signs.md` | Chapter 59: Expected signs and sign checks | 59. Expected signs and sign checks | same | Part XI - Prescriptive optimisation (6) | Part XI - Prescriptive optimisation (7) |
| `chapters/60-optimisation-nested-groups.md` | Chapter 60: Per-refinery decisions with nested fits | 60. Per-refinery decisions with nested fits | same | Part XI - Prescriptive optimisation (7) | Part XI - Prescriptive optimisation (8) |
| `chapters/61-optimisation-desirability.md` | Chapter 61: Margin against sulphur with desirability | 61. Margin against sulphur with desirability | same | Part XI - Prescriptive optimisation (8) | Part XI - Prescriptive optimisation (9) |
| `chapters/62-optimisation-refusals-and-limits.md` | Chapter 62: Refusals, extrapolation and what an optimum means | 62. Refusals, extrapolation and what an optimum means | same | Part XI - Prescriptive optimisation (9) | Part XI - Prescriptive optimisation (10) |
| `chapters/108-reading-an-optimise-result.md` | Chapter 108: Reading an optimise result | 108. Reading an optimise result | same | Part XI - Prescriptive optimisation (16) | Part XI - Prescriptive optimisation (11) |
| `chapters/84-optimising-a-decision-path.md` | Chapter 84: Planning a decision path over a horizon and sharing a budget | 84. Planning a decision path over a horizon and sharing a budget | same | Part XI - Prescriptive optimisation (10) | Part XI - Prescriptive optimisation (12) |
| `chapters/87-optimising-a-refinery-over-a-horizon.md` | Chapter 87: Planning a refinery over a horizon | 87. Planning a refinery over a horizon | same | Part XI - Prescriptive optimisation (11) | Part XI - Prescriptive optimisation (13) |
| `chapters/88-gas-pipeline-location-spreads.md` | Chapter 88: Gas pipeline location spreads | 88. Gas pipeline location spreads | same | Part XI - Prescriptive optimisation (12) | Part XI - Prescriptive optimisation (14) |
| `chapters/89-gas-storage-injection-and-withdrawal.md` | Chapter 89: Gas storage injection and withdrawal | 89. Gas storage injection and withdrawal | same | Part XI - Prescriptive optimisation (13) | Part XI - Prescriptive optimisation (15) |
| `chapters/99-the-opt-spec-verb-api.md` | Chapter 99: Building an optimisation step by step with opt_spec | 99. Building an optimisation step by step with opt_spec | same | Part XI - Prescriptive optimisation (2) | Part XI - Prescriptive optimisation (16) |
| `chapters/109-opt-spec-guards.md` | Chapter 109: Guards on the opt_spec grammar | 109. Guards on the opt_spec grammar | same | Part XI - Prescriptive optimisation (17) | Part XI - Prescriptive optimisation (17) |
| `chapters/111-which-optimise-entry-point.md` | Chapter 111: Which entry point to call | 111. Which entry point to call | same | Part XI - Prescriptive optimisation (19) | Part XI - Prescriptive optimisation (18) |
| `chapters/110-mcp-optimisation-tools.md` | Chapter 110: Optimisation tools on the MCP server | 110. Optimisation tools on the MCP server | same | Part XI - Prescriptive optimisation (18) | Part XI - Prescriptive optimisation (19) |
| `chapters/34-sensitivity-analysis.md` | Chapter 34: Sensitivity analysis: how a fitted model responds to its inputs | 34. Sensitivity analysis: how a fitted model responds to its inputs | same | Part XII - Sensitivity analysis (1) | Part XII - Sensitivity analysis (1) |
| `chapters/112-sensitivity-which-method.md` | Chapter 112: Which question, which method | 112. Which question, which method | same | Part XII - Sensitivity analysis (9) | Part XII - Sensitivity analysis (2) |
| `chapters/63-sensitivity-effect-curves.md` | Chapter 63: Effect curves: partial dependence, ICE and ALE | 63. Effect curves: partial dependence, ICE and ALE | same | Part XII - Sensitivity analysis (2) | Part XII - Sensitivity analysis (3) |
| `chapters/64-sensitivity-shocks-and-scenarios.md` | Chapter 64: Shocks, tornadoes and elasticities | 64. Shocks, tornadoes and elasticities | same | Part XII - Sensitivity analysis (3) | Part XII - Sensitivity analysis (4) |
| `chapters/65-sensitivity-morris-screening.md` | Chapter 65: Screening every input with Morris elementary effects | 65. Screening every input with Morris elementary effects | same | Part XII - Sensitivity analysis (4) | Part XII - Sensitivity analysis (5) |
| `chapters/66-sensitivity-interactions.md` | Chapter 66: Finding interactions: 2-D PDP, 2-D ALE and the H-statistic | 66. Finding interactions: 2-D PDP, 2-D ALE and the H-statistic | same | Part XII - Sensitivity analysis (5) | Part XII - Sensitivity analysis (6) |
| `chapters/67-sensitivity-stability.md` | Chapter 67: How much to trust an importance ranking | 67. How much to trust an importance ranking | same | Part XII - Sensitivity analysis (6) | Part XII - Sensitivity analysis (7) |
| `chapters/68-sensitivity-comparing-models.md` | Chapter 68: Comparing sensitivity across models, workflow sets and groups | 68. Comparing sensitivity across models, workflow sets and groups | same | Part XII - Sensitivity analysis (7) | Part XII - Sensitivity analysis (8) |
| `chapters/69-sensitivity-recipes-time-series-limits.md` | Chapter 69: Recipes, time series and the limits of sensitivity | 69. Recipes, time series and the limits of sensitivity | same | Part XII - Sensitivity analysis (8) | Part XII - Sensitivity analysis (9) |
| `chapters/113-sensitivity-reading-caveats.md` | Chapter 113: Reading the caveat list | 113. Reading the caveat list | same | Part XII - Sensitivity analysis (10) | Part XII - Sensitivity analysis (10) |
| `chapters/114-sensitivity-backtest-stored-fits.md` | Chapter 114: Sensitivity on the fits a backtest kept | 114. Sensitivity on the fits a backtest kept | same | Part XII - Sensitivity analysis (11) | Part XII - Sensitivity analysis (11) |
| `chapters/115-sensitivity-survival.md` | Chapter 115: Permutation importance on a survival model | 115. Permutation importance on a survival model | same | Part XII - Sensitivity analysis (12) | Part XII - Sensitivity analysis (12) |
| `chapters/116-sensitivity-story-dashboard-mcp.md` | Chapter 116: Stories, the dashboard, and the MCP tools | 116. Stories, the dashboard, and the MCP tools | same | Part XII - Sensitivity analysis (13) | Part XII - Sensitivity analysis (13) |
| `chapters/117-sensitivity-winter-plan.md` | Chapter 117: One winter stock draw | 117. One winter stock draw | same | Part XII - Sensitivity analysis (14) | Part XII - Sensitivity analysis (14) |
| `chapters/20-ensembles-of-models.md` | Chapter 20: Ensembles of models | 20. Ensembles of models | same | Part XIII - Ensembles and model storytelling (1) | Part XIII - Ensembles and model storytelling (1) |
| `chapters/70-stacking-out-of-fold.md` | Chapter 70: Stacking with out-of-fold predictions | 70. Stacking with out-of-fold predictions | same | Part XIII - Ensembles and model storytelling (2) | Part XIII - Ensembles and model storytelling (2) |
| `chapters/71-stack-uncertainty-and-limits.md` | Chapter 71: Blending, uncertainty and when a stack loses | 71. Blending, uncertainty and when a stack loses | same | Part XIII - Ensembles and model storytelling (3) | Part XIII - Ensembles and model storytelling (3) |
| `chapters/27-model-storytelling-and-reporting.md` | Chapter 27: Model storytelling and reporting | 27. Model storytelling and reporting | same | Part XIII - Ensembles and model storytelling (4) | Part XIII - Ensembles and model storytelling (4) |
| `chapters/72-story-importance-relationships.md` | Chapter 72: Importance and relationships for stakeholders | 72. Importance and relationships for stakeholders | same | Part XIII - Ensembles and model storytelling (5) | Part XIII - Ensembles and model storytelling (5) |
| `chapters/73-story-diagnostics-counterfactuals.md` | Chapter 73: Diagnostics, counterfactuals and time-varying stories | 73. Diagnostics, counterfactuals and time-varying stories | same | Part XIII - Ensembles and model storytelling (6) | Part XIII - Ensembles and model storytelling (6) |
| `chapters/74-storyset-variable-reports.md` | Chapter 74: Comparing models with StorySet and variable reports | 74. Comparing models with StorySet and variable reports | same | Part XIII - Ensembles and model storytelling (7) | Part XIII - Ensembles and model storytelling (7) |
| `chapters/75-story-reports-narrative-safety.md` | Chapter 75: Reports and narrative safety | 75. Reports and narrative safety | same | Part XIII - Ensembles and model storytelling (8) | Part XIII - Ensembles and model storytelling (8) |
