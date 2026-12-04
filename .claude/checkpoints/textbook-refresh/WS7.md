# WS7 checkpoint: model reference, user guide, examples

Status: ready for PR. Branch `textbook-refresh/ws7-model-reference-examples` off `3ae628157`.

## Validation (local)

- `python textbook/scripts/run_doc_snippets.py --changed origin/main` after the new markdown is tracked: see the PR body. A pre-commit run of the new fences alone was 12 passed, 0 failed.
- `python3 -m pytest tests/test_textbook tests/test_docs -q`: 149 passed, 1 warning, 5.45s.
- `cd docs && make html` (with `~/.local/bin` on `PATH`): `build succeeded, 133 warnings` on the incremental build. Exit 0. The warnings are existing autodoc docstring issues.
- `mkdocs build --strict -f textbook/mkdocs.yml`: exit 0, built in 23.07s.
- `cd textbook-site && mkdocs build --strict`: exit 0, built in 23.51s.
- Coverage script: 0 models and 0 engines missing from `docs/models/*.rst`. Remaining gaps are chapter 36 and `COMPLETE_MODEL_REFERENCE.md`, listed above. `lm_gam(select_splines)` and `neural_forecast_reg` `n_pool_kernel_size` / `n_freq_downsample` were the last `docs/models` argument gaps and are now named.

## What landed

New Sphinx pages and textbook mirrors: classification and rules, count/GLM/robust, volatility and regimes, further time series. New examples: classification workflow, quantile versus conformal, panel guards, stacking intervals, rule models. Each example saves a plot under `textbook/textbook/images/ex_ws7_*.png`.

Fixes: `panel_reg(effects=)` replaced with `random_effects` and `fit_global`; `boost_tree` / `rand_forest` no longer pass `mode=` into the factory; `naive_bayes` documents `smoothness`; reconciliation quick start uses `reconcile(base_forecasts, hierarchy, "ols")` and `coherence_check()`; quantile boosting in the time series guide uses `quantile=`; concepts and quickstart counts are 78 spec files.

The `.rst` and `.md` mirrors were kept in step by hand. `textbook/scripts/sync_sphinx_to_mkdocs.py` is not in the repo.

## Plan

1. Coverage script at `/tmp/model_coverage.py` (not committed). Counts come from AST of `py_parsnip/models` and `@register_engine`, plus the dashboard `MODEL_DEFINITIONS` keys.
2. Fill Sphinx `docs/models` and the textbook mirrors for every model or engine the script marks missing.
3. Fix reference snippets whose arguments do not exist on the live factories (`panel_reg(effects=)`, `boost_tree(..., mode=)`, `naive_bayes(var_smoothing=)`, `reconcile(..., method="mint_ols")`).
4. Add focused example pages that fit, print a result, and save a plot.
5. Leave chapter 36 and `COMPLETE_MODEL_REFERENCE.md` unedited. Reasons are below.

## Derived counts (script, not copied from prose)

- 78 model files under `py_parsnip/models/` (excluding `__init__.py`): 77 active, plus deprecated `sarimax_reg`.
- 79 public factories: those 78, plus `proportional_hazards()` in `survival_reg.py` (it returns a `survival_reg` spec).
- 99 `@register_engine` decorators in `py_parsnip/engines`.
- 4 more in `py_bayes/engines`: `linear_reg`/`pymc`, `linear_reg`/`pymc_hierarchical`, `poisson_bayes`/`pymc`, `logistic_bayes`/`pymc`.
- Dashboard `MODEL_DEFINITIONS`: 77 keys. `chronos_reg` is the factory that is not in the dashboard. `proportional_hazards` is not a separate key.

## Models absent from `docs/models/*.rst` before this pass

`C5_rules`, `adam_reg`, `arfima_reg`, `auto_ces`, `auto_theta`, `bayesian_ridge`, `chronos_reg`, `cubist_rules`, `discrim_linear`, `discrim_quad`, `dynamic_factor_reg`, `dynamic_reg`, `garch_multivariate_reg`, `garch_reg`, `glm`, `huber_reg`, `hurdle_reg`, `lm_gam`, `logistic_reg`, `markov_switch_reg`, `neural_forecast_reg`, `nnetar_reg`, `quantile_reg`, `rlearner_reg`, `robust_reg`, `sarimax_reg`, `slearner_reg`, `stoch_vol_reg`, `survival_reg`, `proportional_hazards`, `temporal_hierarchy`, `tlearner_reg`, `unobs_comp_reg`, `vecm_reg`, `xlearner_reg`, `zero_inflated_reg`.

Engines absent as strings from that same tree: `hist_gradient`, the LightGBM and CatBoost hybrid boosters, `xrf`, `smooth`, `mle`, `mgarch`, `brulee_chronos`, `nhits`, `py_causal`, `lifelines`, `c5`, `cubist`, `skforecast_direct`, `skforecast_multiseries`.

## Chapter 36 (not edited)

Missing as headings: `C5_rules`, `cubist_rules`, `arfima_reg`, `garch_multivariate_reg`, `stoch_vol_reg`. Missing engine strings: `hist_gradient`, `xrf`, and the non-XGBoost hybrid boosters.

Reason: the file has 123 `python` fences. 54 of them are excerpts (type-annotated signatures, `elif` fragments, calls that use names from an earlier fence). `run_doc_snippets.py --changed` executes every fence in a changed markdown file on its own. Editing the chapter would fail that gate unless those excerpts were rewritten into standalone scripts and every printed output was re-recorded. The model reference is the surface this workstream is bringing to 0 missing models.

## COMPLETE_MODEL_REFERENCE.md (WS5, not edited)

Same missing models as chapter 36, plus `chronos_reg`, `dynamic_factor_reg`, `hurdle_reg`, `logistic_reg`, `nnetar_reg`, `proportional_hazards`, `temporal_hierarchy`, `vecm_reg`, `zero_inflated_reg`. Needed changes: add those entries, and name `hist_gradient`, `xrf`, `ma_order` on `garch_reg`, `with_intercept` on `arima_reg` / `sarimax_reg`, `series_col` on `recursive_reg`, `season_length` on `auto_ces` / `auto_theta`.

## Out of scope

- `docs/index.rst` still says 55 active models and version 1.0.2. Not in the ownership list. New model and example pages are pulled in through a hidden toctree on an owned page so Sphinx still sees them.
- `docs/api/*` and `docs/complete_api_reference.rst` still show `boost_tree(..., mode=)` and `panel_reg(effects=)`.
- `py_*` code. Observed while probing: `markov_switch_reg` on a smooth random walk raised `numpy.linalg.LinAlgError: SVD did not converge` inside statsmodels EM. A two-mean regime series of 120 rows fits. Not fixed.
- Chapter 36 and the quickstart complete reference, as above.
