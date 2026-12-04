# rules (tidymodels) → py-tidymodels2 gap review (agent A5)

- Upstream: tidymodels/rules @ 97996608dfb5aa2be189ae9c14302d5392662a8e, 12 exports
- Exports: c5_fit, c5_pred, committees, cubist_fit, get_neighbors, max_rules, mtry_prop, multi_predict, tidy, tunable, xrf_fit, xrf_pred
- S3 methods: multi_predict._cubist, multi_predict._xrf, tidy.C5.0, tidy.cubist, tidy.xrf, tunable.C5_rules, tunable.cubist_rules, tunable.rule_fit
- Model specs registered by rules (`*_data.R`): `cubist_rules` (regression, Cubist), `C5_rules` (classification, C5.0), `rule_fit` (regression and classification, xrf). The `cubist_rules()`/`C5_rules()`/`rule_fit()` constructors live in parsnip; rules supplies the engines.
- Reconciliation: **12 exports → 9 rows covering 12 names**

| export(s) | upstream capability (R/file.R) | status | py-tidymodels2 evidence (file:line or null grep) | gap detail | evidence grade | dashboard |
|---|---|---|---|---|---|---|
| cubist_fit, get_neighbors | Cubist engine for `cubist_rules`: rule-based model trees with a linear model per rule, committees (boosting-like), and instance-based neighbour correction at predict time (R/cubist_rules.R:42, :80, :96) | MISSING | null grep `cubist` in py_*/ (only hit is a string literal at py_interpret/shap_engine.py:423 and :1225, a tree-model list with no backing spec); `ls py_parsnip/models \| grep -i cubist` gives nothing; `pip show cubist` says not found; `cubist` is not in pyproject.toml | No Cubist-style model in Python: no rule-conditioned linear models, committees, or neighbour adjustment. Nearest alternatives are `rule_fit` (rules plus a linear model, but lasso on rule indicators, not a model tree) and `mars` | strong (code grep + pip) | no |
| c5_fit, c5_pred | C5.0 rule-based classifier engine for `C5_rules` (trials boosting, min_n, rule-set output) (R/C5_rules.R; C5_rules_data.R:2) | MISSING | null grep `C5\.0\|c5_rules` in py_*/; no model file. Classification itself works: `logistic_reg`, `decision_tree`, `rand_forest`, `boost_tree`, and `rule_fit` classification (py_parsnip/engines/imodels_rule_fit.py:128-129) | There is no C5.0 rule-set classifier. Classification rule sets are available only through `rule_fit(mode="classification")` (imodels RuleFitClassifier). C5's boosted rule sets (`trials`) have no equivalent | strong | no |
| xrf_fit, xrf_pred | RuleFit engine (xrf: XGBoost-generated rules plus glmnet), regression and classification, with penalty path (R/rule_fit.R:190; rule_fit_data.R:2-3) | PARTIAL | py_parsnip/models/rule_fit.py:17-22 (`max_rules`, `tree_depth`, `penalty`, `tree_generator`, engine `imodels`); py_parsnip/engines/imodels_rule_fit.py:17 `@register_engine("rule_fit","imodels")`, :127-129 Regressor/Classifier; exported at py_parsnip/__init__.py:49, :150; engines/__init__.py:46; `imodels>=1.4.0,<2.0.0` is a core dependency (pyproject.toml:70); tests at tests/test_parsnip/test_rule_fit.py | Missing compared with xrf: (a) no XGBoost rule generator (imodels uses sklearn tree ensembles); (b) no xrf args `trees`, `learn_rate`, `min_n`, `loss_reduction`, `sample_size`, `stop_iter`, `mtry`; (c) one fixed penalty, no lambda path to predict along (see multi_predict row). Live fit not confirmed (probe OPEN) | moderate (code read + tests; probe blocked) | yes: api/routes/models.py:1574 (`max_rules`, `tree_depth`, `penalty` tunable), frontend/src/data/modelDefinitions.ts:1205, workflow_executor.py:1105 via catalog `_factories_from_catalog` |
| tidy (tidy.xrf) | Rule table for a RuleFit fit: rule text, coefficient per term, penalty (R/tidy_xrf.R) | PARTIAL | imodels_rule_fit.py:249 `_extract_rules` (from `model.rules_`), :450-466 places the rules in the `coefficients` frame (`variable`=rule text, `coefficient`, `importance`); py_parsnip/tidy.py:77 `tidy(fit)` maps the coefficient frame to `term`/`estimate`; py_parsnip/fit.py:510 | You can get the rules back, but only as flat text. There is no `unit=` choice (rules vs columns, i.e. per-variable importance aggregated over rules) and no parsed rule conditions. Probe not run (OPEN) | moderate (code read) | partial: generic coefficient display only |
| tidy (tidy.cubist, tidy.C5.0) | Parsed rule tables for Cubist (committee, rule_num, rule, estimate per rule) and C5.0 (trial, rule, class stats) (R/tidy_cubist.R:15; R/tidy_C5.0.R) | MISSING | no backing model (see rows 1-2) | Depends on the Cubist and C5 models; adding those models closes this too | strong | no |
| multi_predict (multi_predict._cubist, ._xrf) | Predict over a grid of a sub-model parameter from one fit (Cubist `neighbors` 0-9; xrf `penalty` path) (R/cubist_rules.R; R/rule_fit.R:265, :345) | MISSING | null grep `multi_predict` in py_*/ | No multi_predict / submodel trick anywhere in py_parsnip. Tuning `penalty` refits once per grid point. This affects efficiency, not correctness | strong | no |
| committees, max_rules | dials-style tunable params: committees in [1,100], max_rules in [1,500] (R/cubist_rules.R:148, :164) | PARTIAL | `max_rules` is a known tunable name at py_tune/tune.py:134; dashboard max_rules range 10-1000 (api/routes/models.py:1583). `committees`: null grep in py_*/ | The param objects themselves are R-backend plumbing (NOT-APPLICABLE). `max_rules` is covered. `committees` is missing because its model (Cubist) is missing, so it is not a separate gap | moderate | max_rules yes; committees no |
| mtry_prop | Proportion-scaled mtry (re-exported from dials) used by xrf `colsample_bytree` (R/rule_fit.R:84 process_mtry) | NOT-APPLICABLE | null grep `mtry_prop` in py_*/ | R/dials plumbing. The underlying capability (column subsampling in the rule-generating ensemble) is part of the xrf-args gap in the xrf_fit row, not a separate gap | moderate | n/a |
| tunable (tunable.C5_rules/.cubist_rules/.rule_fit) | Default tuning-parameter declarations per spec (R/C5_rules.R, cubist_rules.R:181, rule_fit.R:400) | NOT-APPLICABLE | Python equivalent: tune auto-discovery name/range tables at py_tune/tune.py:98-193 (rule_fit's `max_rules` at :134) | S3 generic plumbing. Covered for rule_fit. Nothing to tune for the missing C5/Cubist specs | moderate | n/a |

Status counts (9 rows): COVERED 0, PARTIAL 3, MISSING 4, NOT-APPLICABLE 2.

## lorax supported-model-classes cross-check

The pkgdown site was not fetched (to save context). This section comes from lorax/NAMESPACE S3method entries in the local clone. These are S3 methods, not exports, so A4 does not own them.

- `extract_rules.*`, `active_predictors.*`, `num_ensemble_members.*` cover: C5.0, cubist, ObliqueForest, bagger, bart, catboost.Model, cforest, grf, lgb.Booster, randomForest, ranger, rpart, party, xgb.Booster, model_fit, workflow.
- `var_imp.*` covers: ObliqueForest, catboost.Model, cforest, grf, lgb.Booster, model_fit, party, randomForest, ranger, rpart, workflow, xgb.Booster.
- `as.party.*` covers: C5.0, bagger, bart, catboost.Model, grf, lgb.Booster, randomForest, ranger, xgb.Booster, model_fit, workflow.
- Python side: there is no generic rule extraction from tree or boosting fits. Null grep for `extract_rules|export_text` in py_*/; the only rule extraction is imodels_rule_fit.py:249. lorax's tree-to-rules capability for decision_tree/rand_forest/boost_tree/bag_tree is a gap A4 should rate. Two classes have no Python model at all: cubist and C5.0.

## Capability gaps

1. **Cubist rule-based model trees (`cubist_rules`)**, size M-L. There is no maintained, numpy-2-safe Python `cubist` package to wrap; the PyPI `cubist` wrapper exists but is not installed or declared. The 6-file new-model checklist in CLAUDE.md applies in full: model spec, engine, two `__init__` files, `_model_constants.py`, and the dashboard. tidy, committees and neighbours come with it.
2. **C5.0 rule classifier (`C5_rules`)**, size L. No mature Python C5.0 port exists. A substitute engine is possible (imodels `RuleSetClassifier`/skope-rules style, or boosted `decision_tree`→rules), but it would not match C5.0. The full 6-file checklist applies. Relevance is moderate: the library is regression/time-series-first, though classification is supported.
3. **rule_fit parity with xrf**, size S-M. Add an XGBoost tree generator and the boosting args, and a `unit="columns"` aggregated rule importance in tidy. This is engine/spec work on existing files, so the new-model checklist does not apply.
4. **multi_predict submodel prediction**, size M, cross-cutting (glmnet penalty path, Cubist neighbours, boosting trees). Efficiency only.
5. A side finding: `rule_fit` is absent from `py_mcp/tools/_model_constants.py` (null grep `rule_fit` in py_mcp/). Checklist item 5 is unmet for an existing model (S, 2 lines).

## Counter-cases

- Cubist MISSING: `rule_fit` and `mars` already give interpretable piecewise-linear and rule models, and boosted trees often beat Cubist on accuracy. So the gap matters for interpretability parity more than for predictive power. `cubist_rules` appears in shap_engine.py's tree list, which suggests someone planned it. It is not evidence that it exists.
- C5 MISSING: `rule_fit(mode="classification")` already produces classification rule sets with probabilities (imodels_rule_fit.py:128, :210 `type="prob"`). For most users that is the practical substitute.
- multi_predict MISSING: tune_grid with n_jobs parallelism makes refitting cheap at typical data sizes, so this hardly affects results.

## Prior → posterior

Prior was "material gap: yes, Cubist and C5 rule models likely absent; rule_fit exists" (medium). The posterior is the same direction with higher confidence: material gap yes. Cubist and C5 are confirmed absent by spec-file listing, grep and pip, which is strong evidence. rule_fit exists and is wired into the dashboard and tune, but it is a different engine (imodels, not xrf) and lacks the xrf boosting args and a penalty path. One extra finding moved my view down slightly on wiring quality: rule_fit is missing from the MCP constants.

## OPEN items

- Probe `A5_rule_fit.py` could not run. Command: `python /tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/probes/A5_rule_fit.py` (cwd /home/user/py-tidymodels2). Errors: `ModuleNotFoundError: No module named 'py_parsnip'`, then on direct import `ModuleNotFoundError: No module named 'formulaic'`. The repo venv `py-tidymodels2/bin/activate` is absent and system python lacks the dependencies (formulaic, imodels). Rule retrieval via extract_outputs/tidy and classification probabilities are therefore code-read only.
- The lorax pkgdown reference/articles pages were not fetched. Documented-but-unexported capabilities beyond the NAMESPACE S3 methods are unverified.

## Probes run

- `pip show cubist imodels` gave "Package(s) not found: cubist, imodels" (system python).
- `python -c "import py_parsnip"` gave ModuleNotFoundError formulaic (environment lacks core dependencies).
- A5_rule_fit.py was written (seeded synthetic regression and classification; prints the rule coefficients, tidy output and probabilities) but blocked as above.

## Probe re-run (synthesis agent, 2026-11-03)

Re-ran with the scratch venv (imodels 1.4.6, formulaic, statsmodels 0.15) from /home/user/py-tidymodels2 with `PYTHONPATH=.`.

- `A5_rule_fit.py` (original): the regression part runs. The classification part fails with `ValueError: y should be a 1d array, got an array of shape (200, 2)`. **Cause: a library bug, not a probe bug.** The probe used a string outcome (`"True"/"False"`). `mold()` one-hot encodes a string outcome into 2 columns, and `py_parsnip/engines/imodels_rule_fit.py:63-66` only flattens a 1-column `y`. `logistic_reg` and `decision_tree` fit the same string outcome without error (probe v2, part c). `tests/test_parsnip/test_rule_fit.py:171-181` only uses a 0/1 integer outcome, so the test suite does not catch this.
- `A5_rule_fit_v2.py` (`/tmp/claude-0/-home-user-py-tidymodels2/77467dd3-28ef-4f3d-b37f-d1dfae6d6d6c/scratchpad/probes/A5_rule_fit_v2.py`) separates the three cases. (a) Regression: rule text can be retrieved through public API: `extract_outputs()[1]` (`variable` = rule text) and `py_parsnip.tidy(fit)` (`term`). (b) Classification with a 0/1 int outcome works and `type="prob"` returns `.pred_0`/`.pred_1`. (c) A string outcome fails for rule_fit only.
- **Second library bug found: rule coefficients are always reported as 0.0.** `imodels_rule_fit.py:276-279` reads `model.coef_`, which imodels 1.4.6 `RuleFitRegressor` does not have (`hasattr(m, "coef_")` is False). So every rule's `coefficient`/`estimate` is 0.0. The real coefficients are in `model._get_rules()`, for example `x1 <= -0.00037` has coef -2.716. Linear terms such as `x2` (coef 0.529) are left out of the frame entirely. Holdout fit quality is unaffected (train RMSE 0.22 with `penalty=0.01`), so the bug only affects reporting.
- **Third library bug found: `max_rules` has no effect by default.** The engine always passes `alpha` (`imodels_rule_fit.py:110-116`), and imodels then warns `Ignoring max_rules parameter since alpha passed explicitly`. Probe: `max_rules=2` and `max_rules=30` both give 2 rules, with imodels alpha 0.3. The dashboard exposes `max_rules` as a tunable (api/routes/models.py:1583), so tuning it does nothing.
- Effect on rows: no status changes. `xrf_fit, xrf_pred` stays PARTIAL. The live fit is now confirmed, but `max_rules` is inert. `tidy (tidy.xrf)` stays PARTIAL with a stronger gap: rules can be retrieved as text, but their coefficients are wrong (all 0) until the extraction bug is fixed. The evidence grade for both rows goes from moderate to strong (probe run).
