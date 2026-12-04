# Wave 3 J — dashboard surfaces after #304 and #305

Read on 2026-10-23 after squash-merges `344f693c` (#305, R14) and `cb95089e` (#304, R17). Actions is on a billing hold. The local touch-sets for those PRs were green (18 predictor-score tests, 16 SQL tests, flake8 `E9,F63,F7,F82` = 0).

## Already wired by H

| Surface | Status |
| --- | --- |
| `ScoreResult`, `score_corr`, `score_variance`, `score_mutual_info` | Library, #305. Training rows only. |
| `step_predictors_best` / `step_predictors_desirability` and the singular spellings | Library aliases of `step_select_auto`. Not a second selector. |
| Recipe Studio definitions | `recipeSteps.ts` lists the two plural names with `scores`, `prop_terms`, and `top_n`. |
| Run path | `workflow_executor.py` dispatches all four names. A comma-separated `scores` string is split. Desirability with no scores uses all three. |
| MCP step catalogue | `STEP_CATEGORIES` lists all four names. |
| SQL engines and steps | `to_sql` scores `linear_reg`, gaussian / binomial / poisson `glm`, and sklearn `decision_tree`, plus the steps named in #304. Spark is not offered. |
| SQL download panel | `CodeExport.tsx` `sql-support` lists that set. `POST /api/export/sql` returns `NotImplementedError` text as HTTP 400 `detail`, and the panel shows that message. |
| Postprocessor | `PostprocessorEditor` edits calibrate, calibration proportion, and buffer. `postprocessorBody` sends them. `postprocessor_kwargs` builds `add_postprocessor` arguments. MCP `add_postprocessor` has the same fields. |
| Quantile mode in the dashboard | `modelDefinitions.ts` offers mode `quantile regression` and `quantile_levels` on `boost_tree` and `quantile_reg`. The executor pops those keys and calls `set_mode`. |
| Grouped PFI | `SensitivityRequest.groups` and the What-If panel from #293. This pass does not redesign them. |

## Still needed after those merges

| Surface | Gap |
| --- | --- |
| Feature-selection catalogue | Closed on the catalogue PR. `docs/reviews/feature-selection-catalogue.md` lists `step_predictors_best` and `step_predictors_desirability`. Singular spellings stay MCP-only. |
| MCP model construction | Closed here. `add_model` and `build_and_fit_workflow` take `mode` and `quantile_levels`. Every user-param splat pops those keys and calls `set_mode`. The tune-marker path is unchanged. |
| Gap-review delta rows for R16 | Closed here. The parsnip row records `set_mode("quantile regression")`. The tailor rows record `calibrate` and `buffer`. |

## Left out on purpose

Spark scoring. `step_predictors_retain` and censored retention. TabPFN, DeepAR, recipe JSON, a BP palette, Ask Omega, and any new MCP server.
