# Wave-3 integration (W3-A..D) — 2026-11-03

All requests in integration_requests.md applied. Not committed (orchestrator commits).

## Applied
- py_parsnip/__init__.py: cubist_rules, C5_rules, garch_multivariate_reg, stoch_vol_reg, arfima_reg (+ __all__).
- py_parsnip/engines/__init__.py: cubist_rules_engine, c5_rules_engine, mgarch_dcc, arfima_mle, pymc_arima, pymc_garch, pymc_stoch_vol, pymc_exp_smoothing, pymc_gam, pymc_bart.
- py_core/catalog.json: 5 new model rows; "pymc" engine on arima_reg/garch_reg/exp_smoothing/mars/gen_additive_mod. `scripts/generate_catalog.py` regenerated catalog.json + generatedCatalog.ts (77 models). py_mcp/tools/_model_constants.py is derived from the catalog at import (no edit needed).
- py_bayes/utils/backend.py restored verbatim from 231c5039; tests/test_bayes/test_sampling_backend.py restored from the same commit, minus `test_linear_reg_fit_records_backend_and_is_fast` (py_bayes' own linear_reg engine no longer records `sampling_backend` on this branch; only dynamic_reg + the new pymc TS engines use the helper). The dynamic_reg pymc fit test in that file passes.
- py_interpret/rules.py: `rule_table` kind for cubist_rules/C5_rules; extract_rules returns `fit_data["rules"]` minus `terms` (copy); active_predictors supported too. 2 tests added in tests/test_interpret/test_extract_rules.py.
- Dashboard: models.py (5 new ModelDefinitions, pymc on 5 models, EngineInfo for mgarch/mle/cubist/c5); modelDefinitions.ts (same); catalog_params.py ENGINE_EXTRA_ARGS (MCMC knobs for stoch_vol_reg + the 5 pymc-engine models, garch_in_mean, trend_type); workflow_executor.py classification_only_models += C5_rules.
- TS sets (+garch_multivariate_reg, stoch_vol_reg, arfima_reg, next to vecm_reg): py_optimize/predict.py, routes/workflow.py, routes/whatif.py ts_types, tests/test_architecture/test_dashboard_new_model_gates.py.
- Test fixes: test_model_registry_parity.py frontend regex now accepts upper-case model types (C5_rules); test_models_availability.py missing-package case moved from gen_additive_mod (now has a pymc engine) to rule_fit.
- New react-dashboard/tests/test_w3_new_models_executor.py: real WorkflowExecutor.execute() runs for cubist_rules, arfima_reg, garch_multivariate_reg (r1 + r2 ~ date), stoch_vol_reg, arima_reg[pymc]; C5_rules via executor `_create_model` (mode override) + real fit.
- CHANGELOG [Unreleased] Added entries; CLAUDE.md model table / spec counts.
- No new top-level py_* package -> Dockerfile unchanged. Untracked react-dashboard/uploads/* deleted.

## Known gap (pre-existing, not fixed)
The dashboard standard fit path (executor/tune_dispatch.py `wf_fit.predict(test_data)`) always predicts `type="numeric"`; class/prob-only engines reject it. C5_rules, discrim_linear, discrim_quad and naive_bayes all end `completed_with_errors` via execute(). Needs a classification predict path in tune_dispatch.

## Results
- generate_catalog.py --check: ok (77 models, 181 steps)
- tests/test_architecture: 301 passed, 3 skipped
- new-model parsnip tests + extract_rules + sampling_backend: 88 passed
- tests/test_bayes -m "not slow" -n 3: 68 passed
- tests/test_mcp metadata/hardening/catalog drift: 169 passed (fastmcp 4.0.x installed into venv)
- react-dashboard -k model|registry|catalog|availability|parity|w3: 721 passed, 7 skipped
- frontend: tsc --noEmit clean; vitest 236 files / 2358 tests passed
