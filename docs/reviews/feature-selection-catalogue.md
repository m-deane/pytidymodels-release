# Feature-selection catalogue

Date of code read: 2026-10-17. Base commit at the time of writing: `13fc85a`.
`tests/test_recipes/test_feature_selection_catalogue.py` re-reads the tree and
fails if a row below drifts.

## How to read this

A step is in scope when it is a `Recipe` method that chooses or drops
predictors: every `step_select_*`, every `step_filter_*`, and the named
selectors `step_boruta`, `step_rfe`, `step_vip`, `step_pvalue`, `step_vif`,
`step_mrmr`, `step_sir`, `step_safe`, `step_safe_v2`, `step_eix`,
`step_splitwise`, `step_best_lag`, `step_h_stat`, `step_zv`, `step_nzv`,
and `step_lincomb`. `step_predictors_best` and `step_predictors_desirability`
are the R names for that blend: they delegate to `step_select_auto` and
construct `StepSelectAuto`. The singular spellings are MCP aliases and are
not separate rows. `step_select` (keep named columns) and `step_rm` are
column edits and are not listed.

Columns:

- **Needs outcome** — `outcome` is a required argument of the `Recipe` method.
- **Allowlist** — the constructed step class is in
  `_SUPERVISED_STEP_TYPE_NAMES` (`py_workflows/supervised_steps.py`). A step
  that declares `is_supervised` on the class is still recorded here against
  the allowlist, which is the fallback the workflow uses when the attribute
  is absent.
- **Studio** — `yes` when `react-dashboard/frontend/src/data/recipeSteps.ts`
  offers the step and it is not `disabled`. `disabled` when the palette lists
  it and a JSON workflow must not add it.
- **MCP** — category key in `STEP_CATEGORIES`
  (`py_mcp/tools/_model_constants.py`).
- **Test** — a file under `tests/` that calls the method.
- **Textbook** — a chapter that names the method, or the complete recipe
  reference when no chapter does.
- **Status** `exposed` means the step has a library method, an implementation
  file, a test call, a Recipe Studio entry, an MCP row, and a textbook
  mention. No exposure gap was open on this read.

Every step that requires `outcome` is on the supervised allowlist. Two
wrappers are allowlisted even though `outcome` is not their own argument
(`step_select_two_stage`, `step_select_genetic_rl`): the inner selector
needs the outcome. `step_select_domain_constraints` takes no outcome and is
intentionally absent from the allowlist (the constraint lists are optional).

## SAFE v2

`step_safe_v2` is this library's unfitted-surrogate variant of Surrogate
Assisted Feature Extraction. The module docstring in
`py_recipes/steps/feature_extraction.py` cites the SAFE library at
<https://github.com/ModelOriented/SAFE>. `StepSafeV2` fits the surrogate
during `prep()` and adds `max_thresholds`. `Recipe.step_safe` is deprecated
and constructs `StepSafeV2` (`py_recipes/recipe.py`, the warning text
`step_safe() is deprecated and now uses step_safe_v2() internally`).

A search of that GitHub project and of the feature-selection literature did
not find a published algorithm whose name is "SAFE v2". The catalogue row is
the in-tree step. No second method was added.

## BA

BA is **unverified — needs the user's confirmation**. Nothing in the
repository matches `bat algorithm`, `bees algorithm`, or a step named BA
(`rg` over the tree). Three readings were checked and none was implemented:

1. **Bat Algorithm** feature selection (Yang's BA, including binary-bat
   variants). Papers use that abbreviation — for example Yasaswini and
   Baskaran, 2021, *An optimization of feature selection for classification
   using modified bat algorithm*
   (<https://link.springer.com/chapter/10.1007/978-981-16-2164-2_31>) — but
   this repository has no reference implementation to test against, and the
   abbreviation is not unique.
2. **Bees Algorithm** feature selection (Pham's Bees Algorithm). Also
   published, also absent from this tree.
3. **Backward elimination.** Already covered by
   `step_select_stepwise(direction="backward")` and by `step_rfe`. A new
   step under the name BA would duplicate those.

| Item | Status |
| --- | --- |
| BA | unverified — needs the user's confirmation |

## Rows

<!-- catalogue-rows:start -->
### Unsupervised filters

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_zv` | Remove zero variance columns. | `StepZv` | `py_recipes/steps/filters.py` | no | no | `tests/test_recipes/test_filters.py` | yes | `filtering` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_nzv` | Remove near-zero variance columns. | `StepNzv` | `py_recipes/steps/filters.py` | no | no | `tests/test_recipes/test_filters.py` | yes | `filtering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_lincomb` | Remove linearly dependent columns. | `StepLinComb` | `py_recipes/steps/filters.py` | no | no | `tests/test_recipes/test_filters.py` | yes | `filtering` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_filter_missing` | Remove columns with high proportion of missing values. | `StepFilterMissing` | `py_recipes/steps/filters.py` | no | no | `tests/test_recipes/test_filters.py` | yes | `filtering` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_vif` | Remove features with high Variance Inflation Factor (VIF). | `StepVif` | `py_recipes/steps/advanced_selection.py` | no | no | `tests/test_recipes/test_advanced_selection.py` | yes | `filtering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_psi` | Remove features with high Population Stability Index (PSI). | `StepSelectPsi` | `py_recipes/steps/feature_engine_steps.py` | no | no | `tests/test_recipes/test_feature_engine_steps.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_variance_threshold` | Remove low-variance features. | `StepSelectVarianceThreshold` | `py_recipes/steps/practical_selection.py` | no | no | `tests/test_recipes/test_practical_selection.py` | yes | `filtering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_stationary` | Select stationary time series features using ADF test. | `StepSelectStationary` | `py_recipes/steps/practical_selection.py` | no | no | `tests/test_recipes/test_practical_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_seasonal` | Select features with significant seasonal patterns. | `StepSelectSeasonal` | `py_recipes/steps/practical_selection.py` | no | no | `tests/test_recipes/test_practical_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_domain_constraints` | Enforce domain constraints as a final gate on the feature set. | `StepSelectDomainConstraints` | `py_recipes/steps/domain_constraints.py` | no | no | `tests/test_recipes/test_step_select_method_wrappers.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed; outcome is optional and the step is intentionally not allowlisted |

### Supervised filters

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_select_corr` | Select features based on correlation. | `StepSelectCorr` | `py_recipes/steps/feature_selection.py` | yes | yes | `tests/test_recipes/test_feature_selection.py` | yes | `filtering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_corr_cluster` | Order-independent correlation-cluster feature selection. | `StepSelectCorrCluster` | `py_recipes/steps/corr_cluster_selection.py` | yes | yes | `tests/test_recipes/test_step_select_corr_cluster.py` | yes | `filtering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_smart_corr` | Select features using smart correlation selection. | `StepSelectSmartCorr` | `py_recipes/steps/feature_engine_steps.py` | yes | yes | `tests/test_recipes/test_feature_engine_steps.py` | yes | `filtering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_filter_anova` | Filter features using ANOVA F-test. | `StepFilterAnova` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_filter_supervised.py` | yes | `filter_supervised` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_filter_rf_importance` | Filter features using Random Forest feature importance. | `StepFilterRfImportance` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_filter_supervised.py` | yes | `filter_supervised` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_filter_mutual_info` | Filter features using mutual information (information gain). | `StepFilterMutualInfo` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_filter_supervised.py` | yes | `filter_supervised` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_filter_roc_auc` | Filter features using ROC AUC scores (classification only). | `StepFilterRocAuc` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_filter_supervised.py` | yes | `filter_supervised` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_filter_chisq` | Filter features using chi-squared or Fisher exact test. | `StepFilterChisq` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_filter_supervised.py` | yes | `filter_supervised` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_pvalue` | Select features based on p-values from statistical models. | `StepPvalue` | `py_recipes/steps/advanced_selection.py` | yes | yes | `tests/test_recipes/test_advanced_selection.py` | yes | `selection` | `textbook/textbook/chapters/25-advanced-feature-selection.md` | exposed |
| `step_select_univariate` | Select features using univariate statistical tests. | `StepSelectUnivariate` | `py_recipes/steps/practical_selection.py` | yes | yes | `tests/test_recipes/test_practical_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_auto` | Blend training-only column scores and keep the highest. | `StepSelectAuto` | `py_recipes/steps/select_auto.py` | no | yes | `tests/test_recipes/test_select_auto.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_predictors_best` | Keep the highest-scoring predictors. | `StepSelectAuto` | `py_recipes/steps/select_auto.py` | no | yes | `tests/test_recipes/test_predictor_scores.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_predictors_desirability` | Blend predictor scores with Derringer desirability. | `StepSelectAuto` | `py_recipes/steps/select_auto.py` | no | yes | `tests/test_recipes/test_predictor_scores.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_probe` | Probe feature selection using random features. | `StepSelectProbe` | `py_recipes/steps/advanced_selection.py` | yes | yes | `tests/test_recipes/test_advanced_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_mrmr` | Minimum Redundancy Maximum Relevance feature selection. | `StepMRMR` | `py_recipes/steps/mrmr.py` | yes | yes | `tests/test_recipes/test_mrmr.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_hsic_lasso` | Nonlinear joint relevance-redundancy feature selection via HSIC Lasso. | `StepSelectHsicLasso` | `py_recipes/steps/hsic_lasso_selection.py` | yes | yes | `tests/test_recipes/test_step_select_hsic_lasso.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |

### Importance and wrappers

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_select_shap` | Filter features using SHAP (SHapley Additive exPlanations) values. | `StepSelectShap` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_step_tscv_options.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_permutation` | Filter features using permutation importance with time series CV. | `StepSelectPermutation` | `py_recipes/steps/filter_supervised.py` | yes | yes | `tests/test_recipes/test_step_tscv_options.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_lofo` | Leave-One-Feature-Out (LOFO) importance for feature selection. | `StepSelectLofo` | `py_recipes/steps/advanced_selection.py` | yes | yes | `tests/test_recipes/test_step_tscv_options.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_boruta` | Boruta all-relevant feature selection. | `StepBoruta` | `py_recipes/steps/feature_selection_advanced.py` | yes | yes | `tests/test_recipes/test_feature_selection_advanced.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_rfe` | Recursive Feature Elimination (RFE) feature selection. | `StepRfe` | `py_recipes/steps/feature_selection_advanced.py` | yes | yes | `tests/test_recipes/test_feature_selection_advanced.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_vip` | Variable Importance in Projection (VIP) feature selection. | `StepVip` | `py_recipes/steps/feature_selection_advanced.py` | yes | yes | `tests/test_recipes/test_feature_selection_advanced.py` | yes | `selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_select_powershap` | PowerSHAP feature selection using bootstrap SHAP hypothesis testing. | `StepSelectPowershap` | `py_recipes/steps/powershap_selection.py` | yes | yes | `tests/test_recipes/test_powershap_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_shaprfecv` | SHAP-based Recursive Feature Elimination with Cross-Validation. | `StepSelectShapRFECV` | `py_recipes/steps/shaprfecv_selection.py` | yes | yes | `tests/test_recipes/test_step_tscv_options.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_sage` | Select features using SAGE (Shapley Additive Global importancE). | `StepSelectSAGE` | `py_recipes/steps/sage_selection.py` | yes | yes | `tests/test_recipes/test_feature_selection_workflow_integration.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_purged_background_shap` | Select features using SHAP with a per-fold purged background dataset. | `StepSelectPurgedBackgroundSHAP` | `py_recipes/steps/purged_background_shap.py` | yes | yes | `tests/test_recipes/test_gap_untested_steps.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_block_permutation` | Select features using block permutation importance (time-series aware). | `StepSelectBlockPermutation` | `py_recipes/steps/block_permutation.py` | yes | yes | `tests/test_recipes/test_step_select_block_permutation.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_fold_aware_importance` | Leakage-safe feature selection using fold-aware importance computation. | `StepSelectFoldAwareImportance` | `py_recipes/steps/fold_aware_selection.py` | yes | yes | `tests/test_recipes/test_step_tscv_options.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_knockoff` | Model-X knockoff filter for FDR-controlled feature selection. | `StepSelectKnockoff` | `py_recipes/steps/knockoff_selection.py` | yes | yes | `tests/test_recipes/test_gap_untested_steps.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_stability` | Stability selection for robust feature selection. | `StepSelectStability` | `py_recipes/steps/advanced_selection.py` | yes | yes | `tests/test_recipes/test_advanced_selection.py` | yes | `selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_select_ts_stability` | Wrap any supervised selection step and keep only features that are consistently selected across rolling tim... | `StepSelectTsStability` | `py_recipes/steps/ts_stability_selection.py` | yes | yes | `tests/test_recipes/test_step_select_ts_stability.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_ts_cv` | Feature selection aligned to an external time-series CV object. | `StepSelectTsCv` | `py_recipes/steps/ts_cv_selection.py` | yes | yes | `tests/test_recipes/test_step_select_ts_cv.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_consensus_boruta` | Multi-run Boruta with bootstrap aggregation for robust feature selection. | `StepSelectConsensusBoruta` | `py_recipes/steps/ensemble_selection.py` | yes | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |

### Embedded and search

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_select_lasso` | Select features using Lasso (L1 regularization) with automatic alpha selection. | `StepSelectLasso` | `py_recipes/steps/lasso_selection.py` | yes | yes | `tests/test_recipes/test_lasso_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_ridge` | Select features using Ridge (L2 regularization) regression. | `StepSelectRidge` | `py_recipes/steps/practical_selection.py` | yes | yes | `tests/test_recipes/test_practical_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_elastic_net` | Select features using Elastic Net (L1 + L2 regularization). | `StepSelectElasticNet` | `py_recipes/steps/practical_selection.py` | yes | yes | `tests/test_recipes/test_practical_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_sgl` | Sparse Group LASSO feature selection. | `StepSelectSGL` | `py_recipes/steps/sparse_group_lasso.py` | yes | yes | `tests/test_recipes/test_sparse_group_lasso.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_stepwise` | Stepwise feature selection based on AIC/BIC. | `StepSelectStepwise` | `py_recipes/steps/advanced_selection.py` | yes | yes | `tests/test_recipes/test_advanced_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_genetic_algorithm` | Select features using genetic algorithm optimization. | `StepSelectGeneticAlgorithm` | `py_recipes/steps/genetic_selection.py` | yes | yes | `tests/test_recipes/test_genetic_coverage.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_genetic_rl` | GA+RL hybrid feature selection (learned RL mutation policy over a GA). | `StepSelectGeneticRL` | `py_recipes/steps/genetic_rl_selection.py` | no | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed; allowlisted because the wrapped GA step needs an outcome |

### Time series and causal

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_select_granger` | Select features using Granger causality test. | `StepSelectGranger` | `py_recipes/steps/advanced_selection.py` | yes | yes | `tests/test_recipes/test_advanced_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_pcmci` | Select features using PCMCI causal discovery algorithm. | `StepSelectPCMCI` | `py_recipes/steps/causal_selection.py` | yes | yes | `tests/test_recipes/test_causal_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_varlingam` | Select features using VARLiNGAM causal discovery algorithm. | `StepSelectVARLiNGAM` | `py_recipes/steps/causal_selection.py` | yes | yes | `tests/test_recipes/test_causal_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_transfer_entropy` | Select features using Transfer Entropy for nonlinear causal detection. | `StepSelectTransferEntropy` | `py_recipes/steps/causal_selection_extended.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_causal_impact` | Select features using Causal Impact analysis for intervention effects. | `StepSelectCausalImpact` | `py_recipes/steps/causal_selection_extended.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_ccm` | Select features using Convergent Cross Mapping for nonlinear dynamical systems. | `StepSelectCCM` | `py_recipes/steps/causal_selection_extended.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_ci_tests` | Select features using multiple Conditional Independence tests. | `StepSelectCITests` | `py_recipes/steps/causal_selection_advanced.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_ges` | Select features using Greedy Equivalence Search (GES/GIES) algorithm. | `StepSelectGES` | `py_recipes/steps/causal_selection_advanced.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_dynotears` | Select features using DYNOTEARS algorithm for DAG learning. | `StepSelectDYNOTEARS` | `py_recipes/steps/causal_selection_advanced.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_dowhy` | Select features using DoWhy causal inference framework. | `StepSelectDoWhy` | `py_recipes/steps/causal_selection_advanced.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_iv` | Select features using Instrumental Variables for causal inference. | `StepSelectIV` | `py_recipes/steps/causal_selection_advanced.py` | yes | yes | `tests/test_recipes/test_causal_selection_extended_smoke.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_cointegration` | Select features cointegrated with outcome (time series). | `StepSelectCointegration` | `py_recipes/steps/practical_selection.py` | yes | yes | `tests/test_recipes/test_practical_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_best_lag` | Select optimal lags using Granger causality test. | `StepBestLag` | `py_recipes/steps/timeseries_transformations.py` | yes | yes | `tests/test_recipes/test_timeseries_transformations.py` | yes | `ensemble_selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_select_autocorr_filter` | Remove features whose correlation with the target is purely autocorrelation-confounded. | `StepSelectAutocorrFilter` | `py_recipes/steps/autocorr_filter.py` | yes | yes | `tests/test_recipes/test_step_select_autocorr_filter.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |

### Extraction and interactions

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_safe` | Surrogate Assisted Feature Extraction (SAFE) for interpretable models. | `StepSafeV2` | `py_recipes/steps/feature_extraction.py` | yes | yes | `tests/test_recipes/test_safe.py` | yes | `feature_engineering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed; deprecated wrapper that constructs StepSafeV2 |
| `step_safe_v2` | SAFE v2: Surrogate Assisted Feature Extraction with UNFITTED model. | `StepSafeV2` | `py_recipes/steps/feature_extraction.py` | yes | yes | `tests/test_recipes/test_safe_v2.py` | yes | `feature_engineering` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_eix` | EIX - Explain Interactions in XGBoost/LightGBM for feature selection. | `StepEIX` | `py_recipes/steps/interaction_detection.py` | yes | yes | `tests/test_recipes/test_eix.py` | yes | `feature_engineering` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed; studio fits an internal booster on the training rows in prep |
| `step_splitwise` | Adaptive dummy encoding for numeric predictors using shallow decision trees. | `StepSplitwise` | `py_recipes/steps/splitwise.py` | yes | yes | `tests/test_recipes/test_splitwise.py` | yes | `encoding` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_sir` | Sliced Inverse Regression for supervised dimension reduction. | `StepSIR` | `py_recipes/steps/sir.py` | yes | yes | `tests/test_recipes/test_sir.py` | yes | `feature_engineering` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_h_stat` | Detect interactions using Friedman's H-statistic. | `StepHStat` | `py_recipes/steps/timeseries_transformations.py` | yes | yes | `tests/test_recipes/test_timeseries_transformations.py` | yes | `feature_engineering` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |

### Meta selectors

| Step | Role | Class | Implementation | Needs outcome | Allowlist | Test | Studio | MCP | Textbook | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `step_select_two_stage` | Run selector ``first`` then selector ``second`` on the remainder. | `StepSelectTwoStage` | `py_recipes/steps/two_stage_selection.py` | no | yes | `tests/test_recipes/test_two_stage_selection.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed; allowlisted because the inner selectors need an outcome |
| `step_select_aggregator` | Aggregate results from multiple already-prepared selection steps. | `StepSelectAggregator` | `py_recipes/steps/ensemble_selection.py` | yes | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_select_ensemble` | Combine multiple feature-selection methods via voting or rank aggregation. | `StepSelectEnsemble` | `py_recipes/steps/ensemble_selection.py` | yes | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
| `step_select_screening` | Two-stage feature selection: fast screening then refined selection. | `StepSelectScreening` | `py_recipes/steps/ensemble_selection.py` | yes | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_for_model` | Model-type-aware automatic feature selection routing. | `StepSelectForModel` | `py_recipes/steps/model_coupling.py` | yes | yes | `tests/test_recipes/test_step_groupby_parity.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_grouped` | Two-phase grouped feature selection for panel/hierarchical data. | `StepSelectGrouped` | `py_recipes/steps/grouped_selection.py` | yes | yes | `tests/test_recipes/test_step_select_method_wrappers.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_monotonic` | Select features with a monotonic relationship to the outcome. | `StepSelectMonotonic` | `py_recipes/steps/ensemble_selection.py` | yes | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/47-feature-selection-playbook.md` | exposed |
| `step_select_regime_aware` | Regime-switching feature selection for time series. | `StepSelectRegimeAware` | `py_recipes/steps/ensemble_selection.py` | yes | yes | `tests/test_recipes/test_wired_orphan_steps.py` | yes | `selection` | `textbook/textbook/chapters/35-recipe-steps-in-depth.md` | exposed |
<!-- catalogue-rows:end -->
