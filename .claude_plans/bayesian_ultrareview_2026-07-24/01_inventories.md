# Inventories — Bayesian ultrareview 2026-07-24

## Library ledger (static)
- Models: 57 (`py_parsnip/models/`, incl. `dynamic_reg`)
- `@register_engine`: 67
- `Recipe.step_*`: 164
- `WorkflowSet.tune_*`: tune_grid, tune_bayes, tune_random, tune_race_anova, tune_race_win_loss, tune_sim_anneal, tune_genetic
- `update()` engines: pymc_linear_reg, pymc_hierarchical, pymc_poisson, pymc_logistic (NOT dynamic_reg)

## Dashboard registries
- backend models.py / MODEL_FACTORIES / modelDefinitions.ts / MCP constants: **57 / equal**
- `ENGINE_EXTRA_ARGS["dynamic_reg"]` = draws, chains, tune, target_accept

## C1–C11
All FIXED (see main report §5)

## New defects
N1–N10 in `_md/bayesian_ultrareview_2026-07-24.md`
