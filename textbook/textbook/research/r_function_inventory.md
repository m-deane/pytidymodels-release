# R tidymodels Function Inventory

Complete inventory of every unique R tidymodels function referenced across all 21 chapters of *Tidy Modeling with R* (https://www.tmwr.org), grouped by package.

---

## parsnip — Model Specifications and Fitting

### Model Specifications
| Function | Description |
|---|---|
| `linear_reg()` | Linear regression (lm, glmnet, stan, spark, keras) |
| `logistic_reg()` | Logistic regression (glm, glmnet, stan, spark, keras) |
| `multinomial_reg()` | Multinomial regression |
| `decision_tree()` | Decision tree (rpart, C5.0, party) |
| `rand_forest()` | Random forest (ranger, randomForest, spark) |
| `boost_tree()` | Gradient boosted trees (xgboost, lightgbm, C5.0) |
| `bag_tree()` | Bagged decision trees (baguette) |
| `mlp()` | Multilayer perceptron / neural network (nnet, keras) |
| `svm_rbf()` | SVM with radial basis function kernel (kernlab, liquidSVM) |
| `svm_linear()` | SVM with linear kernel (kernlab, LiblineaR) |
| `svm_poly()` | SVM with polynomial kernel (kernlab) |
| `nearest_neighbor()` | k-nearest neighbors (kknn) |
| `naive_Bayes()` | Naive Bayes classifier (klaR, naivebayes) |
| `mars()` | MARS / earth (earth) |
| `gen_additive_mod()` | Generalized additive model (mgcv) |
| `pls()` | Partial least squares (mixOmics) |
| `rule_fit()` | Rule-based model (xrf) |
| `null_model()` | Null/baseline model |
| `poisson_reg()` | Poisson GLM (stats, glmnet, stan) |
| `discrim_linear()` | Linear discriminant analysis (MASS, mda) |
| `discrim_regularized()` | Regularized discriminant analysis (klaR) |
| `discrim_flexible()` | Flexible discriminant analysis (mda) |
| `discrim_quad()` | Quadratic discriminant analysis (MASS) |
| `survival_reg()` | Parametric survival regression (survival, flexsurv) |
| `bag_mars()` | Bagged MARS |
| `C5_rules()` | C5.0 rule-based model |
| `cubist_rules()` | Cubist rule-based regression |
| `xgb_tree()` | XGBoost trees (alias) |

### Engine and Mode Setting
| Function | Description |
|---|---|
| `set_engine()` | Specify the computational backend package |
| `set_mode()` | Declare "regression" or "classification" |
| `set_args()` | Modify model arguments |
| `translate()` | Show translated call for given engine |

### Fitting
| Function | Description |
|---|---|
| `fit()` | Fit model using formula or workflow interface |
| `fit_xy()` | Fit model using X matrix and y vector directly |
| `last_fit()` | Fit on training set and evaluate on test set |

### Prediction
| Function | Description |
|---|---|
| `predict()` | Generate predictions from fitted model |
| `augment()` | Add predictions and residuals to data |

### Extraction
| Function | Description |
|---|---|
| `extract_fit_engine()` | Access the underlying fitted model object |
| `extract_fit_parsnip()` | Extract the parsnip fit from a workflow |
| `extract_parameter_set_dials()` | List all tunable parameters |
| `extract_parameter_dials()` | Get a single parameter object |

---

## recipes — Feature Engineering

### Recipe Creation
| Function | Description |
|---|---|
| `recipe()` | Define preprocessing specification |
| `prep()` | Estimate recipe parameters on training data |
| `bake()` | Apply recipe transformations to new data |
| `tidy()` | Summarize recipe steps |
| `juice()` | Apply recipe to training data (shortcut for bake with training) |

### Column Role Management
| Function | Description |
|---|---|
| `add_role()` | Assign additional roles to columns |
| `update_role()` | Change existing column roles |
| `remove_role()` | Remove a role from columns |
| `has_role()` | Selector: columns with a specific role |

### Imputation Steps
| Function | Description |
|---|---|
| `step_impute_mean()` | Impute with column mean |
| `step_impute_median()` | Impute with column median |
| `step_impute_mode()` | Impute with column mode |
| `step_impute_knn()` | Impute with k-nearest neighbors |
| `step_impute_bag()` | Impute using bagged trees |
| `step_impute_linear()` | Impute via linear model |
| `step_impute_roll()` | Impute with rolling statistics |

### Transformation Steps
| Function | Description |
|---|---|
| `step_log()` | Apply log transformation |
| `step_sqrt()` | Apply square root transformation |
| `step_BoxCox()` | Box-Cox power transformation |
| `step_YeoJohnson()` | Yeo-Johnson power transformation |
| `step_normalize()` | Center and scale to zero mean, unit variance |
| `step_center()` | Subtract mean from predictors |
| `step_scale()` | Divide predictors by standard deviation |
| `step_range()` | Normalize to [0, 1] range |
| `step_mutate()` | Apply arbitrary dplyr mutate transformations |
| `step_relu()` | Apply rectified linear unit transformation |
| `step_logit()` | Apply logit transformation |
| `step_inverse()` | Apply inverse (1/x) transformation |
| `step_invlogit()` | Apply inverse logit transformation |
| `step_hyperbolic()` | Apply hyperbolic transformation |

### Encoding Steps
| Function | Description |
|---|---|
| `step_dummy()` | Create dummy/indicator variables from factors |
| `step_other()` | Collapse infrequent factor levels into "other" |
| `step_novel()` | Handle novel factor levels at prediction time |
| `step_unknown()` | Replace missing factor levels with "unknown" |
| `step_unorder()` | Convert ordered factors to unordered |
| `step_ordinalscore()` | Map ordered factor to numeric score |
| `step_integer()` | Convert factors to integer codes |
| `step_bin2factor()` | Convert binary indicator to factor |
| `step_lencode_glm()` | GLM-based effect encoding (embed) |
| `step_lencode_mixed()` | Mixed-effects effect encoding with partial pooling (embed) |
| `step_lencode_bayes()` | Bayesian hierarchical effect encoding (embed) |
| `step_dummy_hash()` | Feature hashing for high-cardinality variables (textrecipes) |
| `step_embed()` | Entity embeddings via neural networks (embed) |
| `step_woe()` | Weight of evidence encoding (embed) |

### Feature Engineering Steps
| Function | Description |
|---|---|
| `step_poly()` | Polynomial basis expansion |
| `step_ns()` | Natural splines (using splines::ns) |
| `step_bs()` | B-splines |
| `step_interact()` | Add interaction terms |
| `step_ratio()` | Compute ratios between columns |
| `step_lag()` | Add time series lag features |
| `step_diff()` | Add differenced features |
| `step_date()` | Extract date components (year, month, dow, etc.) |
| `step_holiday()` | Indicator variables for holidays |
| `step_fourier()` | Fourier terms for seasonality |
| `step_window()` | Rolling window statistics |
| `step_rolling_impute()` | Rolling imputation |

### Dimensionality Reduction Steps
| Function | Description |
|---|---|
| `step_pca()` | Principal component analysis |
| `step_pls()` | Partial least squares |
| `step_ica()` | Independent component analysis |
| `step_umap()` | UMAP nonlinear reduction (embed) |
| `step_kpca_rbf()` | Kernel PCA with RBF kernel |
| `step_kpca_poly()` | Kernel PCA with polynomial kernel |
| `step_isomap()` | Isomap dimensionality reduction |
| `step_nnmf()` | Non-negative matrix factorization |
| `step_nnmf_sparse()` | Sparse NNMF |

### Filtering Steps
| Function | Description |
|---|---|
| `step_zv()` | Remove zero-variance predictors |
| `step_nzv()` | Remove near-zero-variance predictors |
| `step_corr()` | Remove highly correlated predictors |
| `step_lincomb()` | Remove linear combinations |
| `step_filter()` | Row-based filtering |
| `step_naomit()` | Remove rows with NA values |
| `step_rm()` | Remove specified columns |
| `step_select()` | Select columns to keep |
| `step_rename()` | Rename columns |
| `step_rename_at()` | Rename columns with a function |

### Column Selectors
| Function | Description |
|---|---|
| `all_predictors()` | All predictor columns |
| `all_outcomes()` | All outcome columns |
| `all_numeric_predictors()` | Numeric predictor columns |
| `all_nominal_predictors()` | Nominal/factor predictor columns |
| `all_numeric()` | All numeric columns |
| `all_nominal()` | All nominal/factor columns |
| `has_type()` | Columns with specific data type |

### Subsampling Steps (themis package)
| Function | Description |
|---|---|
| `step_downsample()` | Randomly down-sample the majority class |
| `step_upsample()` | Randomly up-sample the minority class |
| `step_smote()` | SMOTE oversampling |
| `step_rose()` | ROSE oversampling |
| `step_bsmote()` | Borderline SMOTE |
| `step_nearmiss()` | NearMiss under-sampling |
| `step_adasyn()` | ADASYN oversampling |
| `step_tomek()` | Tomek link under-sampling |

---

## rsample — Data Splitting and Resampling

### Initial Splits
| Function | Description |
|---|---|
| `initial_split()` | Create train/test split |
| `initial_time_split()` | Time-aware chronological train/test split |
| `initial_validation_split()` | Three-way split (train/validation/test) |
| `initial_validation_time_split()` | Time-aware three-way split |
| `training()` | Extract training set from split |
| `testing()` | Extract testing set from split |
| `validation()` | Extract validation set from split |

### Cross-Validation
| Function | Description |
|---|---|
| `vfold_cv()` | V-fold (k-fold) cross-validation |
| `mc_cv()` | Monte Carlo cross-validation |
| `loo_cv()` | Leave-one-out cross-validation |
| `group_vfold_cv()` | Group-based k-fold CV |
| `nested_cv()` | Nested (inner + outer) cross-validation |
| `apparent()` | Resampling using the full training set |
| `validation_set()` | Create a single validation split as rsample object |
| `analysis()` | Extract analysis (training) portion from resample |
| `assessment()` | Extract assessment (validation) portion from resample |

### Bootstrap
| Function | Description |
|---|---|
| `bootstraps()` | Bootstrap resamples (with replacement) |
| `reg_intervals()` | Bootstrap confidence intervals for regression |
| `int_pctl()` | Percentile bootstrap intervals |
| `int_t()` | t-based bootstrap intervals |
| `int_bca()` | Bias-corrected and accelerated bootstrap intervals |

### Time Series
| Function | Description |
|---|---|
| `rolling_origin()` | Rolling origin forecasting resamples |
| `sliding_window()` | Sliding window resamples |
| `sliding_index()` | Sliding index-based resamples |
| `sliding_period()` | Sliding period-based resamples |

---

## workflows — Model Pipelines

### Workflow Creation
| Function | Description |
|---|---|
| `workflow()` | Create an empty workflow object |
| `add_model()` | Add a model specification to a workflow |
| `add_formula()` | Add a formula to a workflow |
| `add_recipe()` | Add a recipe to a workflow |
| `add_variables()` | Add outcome/predictor specification |
| `add_case_weights()` | Add case weights to a workflow |
| `add_tailor()` | Add post-processing to a workflow (tailor package) |

### Workflow Modification
| Function | Description |
|---|---|
| `update_model()` | Replace the model in a workflow |
| `update_formula()` | Replace the formula in a workflow |
| `update_recipe()` | Replace the recipe in a workflow |
| `remove_model()` | Remove the model from a workflow |
| `remove_formula()` | Remove the formula from a workflow |
| `remove_recipe()` | Remove the recipe from a workflow |
| `remove_variables()` | Remove variable specification |

### Workflow Fitting
| Function | Description |
|---|---|
| `fit()` | Fit a workflow to training data |
| `fit_resamples()` | Evaluate a workflow across resamples |
| `last_fit()` | Fit on training set and evaluate on test set |
| `predict()` | Generate predictions from a fitted workflow |
| `augment()` | Add predictions to data frame |

### Extraction
| Function | Description |
|---|---|
| `extract_fit_parsnip()` | Extract the parsnip model fit |
| `extract_fit_engine()` | Extract the underlying engine fit |
| `extract_recipe()` | Extract the trained recipe |
| `extract_preprocessor()` | Extract the preprocessor (formula or recipe) |
| `extract_spec_parsnip()` | Extract the model specification |
| `extract_workflow()` | Extract workflow from workflow set results |
| `extract_mold()` | Extract the data mold (hardhat object) |
| `extract_parameter_set_dials()` | List all tunable parameters |

---

## workflowsets — Multi-Workflow Comparison

### Creation
| Function | Description |
|---|---|
| `workflow_set()` | Create a set of workflows from preprocessors and models |
| `as_workflow_set()` | Convert existing results to workflow set |
| `cross_validate()` | Create all combinations (alias approach) |

### Execution
| Function | Description |
|---|---|
| `workflow_map()` | Apply a function (fit_resamples, tune_grid, etc.) to all workflows |
| `option_add()` | Add options/parameters to specific workflows in the set |
| `option_remove()` | Remove options from specific workflows |

### Results
| Function | Description |
|---|---|
| `collect_metrics()` | Aggregate performance metrics |
| `collect_predictions()` | Collect out-of-sample predictions |
| `rank_results()` | Rank workflows by performance metric |
| `autoplot()` | Visualize workflow set comparisons |
| `extract_workflow()` | Get a single workflow from the set |
| `extract_workflow_set_result()` | Get results for a specific workflow |

---

## tune / finetune — Hyperparameter Tuning

### Core Tuning
| Function | Description |
|---|---|
| `tune()` | Placeholder tag for parameters to be optimized |
| `tune_grid()` | Grid search over hyperparameter combinations |
| `tune_bayes()` | Bayesian optimization with Gaussian processes |
| `tune_sim_anneal()` | Simulated annealing search (finetune) |
| `tune_race_anova()` | ANOVA-based racing for efficient grid search (finetune) |
| `tune_race_win_loss()` | Win/loss racing (finetune) |
| `fit_resamples()` | Evaluate without tuning (fixed hyperparameters) |

### Control Objects
| Function | Description |
|---|---|
| `control_grid()` | Configuration for tune_grid() |
| `control_resamples()` | Configuration for fit_resamples() |
| `control_bayes()` | Configuration for tune_bayes() |
| `control_sim_anneal()` | Configuration for tune_sim_anneal() |
| `control_race()` | Configuration for racing methods |

### Results Analysis
| Function | Description |
|---|---|
| `show_best()` | Display top parameter combinations |
| `select_best()` | Select the best parameter combination |
| `select_by_one_std_err()` | Select simplest model within 1 SE of best |
| `select_by_pct_loss()` | Select simplest model within a % loss of best |
| `collect_metrics()` | Extract performance metrics from tuning results |
| `collect_predictions()` | Extract out-of-sample predictions |
| `autoplot()` | Visualize tuning results |

### Finalization
| Function | Description |
|---|---|
| `finalize_workflow()` | Replace tune() placeholders with final values |
| `finalize_model()` | Finalize model spec with best parameters |
| `finalize_recipe()` | Finalize recipe with best parameters |

---

## yardstick — Performance Metrics

### Regression Metrics
| Function | Description |
|---|---|
| `rmse()` | Root mean squared error |
| `mae()` | Mean absolute error |
| `mape()` | Mean absolute percentage error |
| `smape()` | Symmetric MAPE |
| `mase()` | Mean absolute scaled error |
| `rsq()` | R-squared (correlation-based) |
| `rsq_trad()` | R-squared (traditional sum of squares) |
| `huber_loss()` | Huber loss |
| `huber_loss_pseudo()` | Pseudo-Huber loss |
| `iic()` | Index of ideality of correlation |
| `rpiq()` | Ratio of performance to interquartile range |
| `rpd()` | Ratio of performance to deviation |
| `ccc()` | Concordance correlation coefficient |
| `msd()` | Mean signed deviation |
| `poisson_log_loss()` | Poisson log loss |
| `rpd()` | Ratio of performance to deviation |

### Binary Classification Metrics
| Function | Description |
|---|---|
| `accuracy()` | Proportion correct |
| `bal_accuracy()` | Balanced accuracy |
| `kap()` | Cohen's kappa |
| `mcc()` | Matthews correlation coefficient |
| `f_meas()` | F-measure (F1 by default) |
| `precision()` | Precision / PPV |
| `recall()` | Recall / sensitivity |
| `sensitivity()` | Sensitivity / recall |
| `specificity()` | Specificity / TNR |
| `ppv()` | Positive predictive value |
| `npv()` | Negative predictive value |
| `j_index()` | Youden's J statistic |
| `detection_prevalence()` | Detection prevalence |
| `roc_auc()` | Area under ROC curve |
| `roc_curve()` | ROC curve data |
| `pr_auc()` | Area under precision-recall curve |
| `pr_curve()` | Precision-recall curve data |
| `gain_curve()` | Gain curve data |
| `gain_capture()` | Gain capture |
| `lift_curve()` | Lift curve data |
| `average_precision()` | Average precision |
| `mn_log_loss()` | Mean log loss |
| `brier_class()` | Brier score for classification |

### Multiclass Metrics
| Function | Description |
|---|---|
| `conf_mat()` | Confusion matrix |
| `accuracy()` | Accuracy (works for multiclass) |
| `roc_auc()` | Multiclass ROC AUC (Hand & Till method) |
| `roc_curve()` | One-vs-all ROC curves |
| `sensitivity()` | Per-class or averaged sensitivity |
| `specificity()` | Per-class or averaged specificity |
| `f_meas()` | Per-class or averaged F-measure |
| `macro_agg()` | Macro averaging helper |

### Metric Sets
| Function | Description |
|---|---|
| `metric_set()` | Combine multiple metrics into a single function |

### Visualization
| Function | Description |
|---|---|
| `autoplot()` | Plot ROC, PR, lift, gain curves |

---

## dials — Parameter Objects and Grids

### Parameter Specifications
| Function | Description |
|---|---|
| `penalty()` | Regularization penalty (glmnet, etc.) |
| `mixture()` | Elastic net mixture ratio |
| `hidden_units()` | Number of hidden units in neural network |
| `epochs()` | Number of training epochs |
| `trees()` | Number of trees |
| `min_n()` | Minimum node size |
| `mtry()` | Number of randomly sampled predictors |
| `tree_depth()` | Maximum tree depth |
| `learn_rate()` | Learning rate |
| `loss_reduction()` | Minimum loss reduction for splits |
| `sample_size()` | Row subsampling fraction |
| `stop_iter()` | Early stopping iterations |
| `cost()` | SVM cost parameter |
| `rbf_sigma()` | SVM RBF kernel bandwidth |
| `svm_margin()` | SVM margin parameter |
| `cost_complexity()` | Tree cost-complexity (Cp) |
| `num_comp()` | Number of components |
| `deg_free()` | Degrees of freedom for splines |
| `scale_factor()` | Scaling factor for neighbor weighting |
| `neighbors()` | Number of neighbors |
| `activation()` | Neural network activation function |
| `dropout()` | Dropout rate |
| `batch_size()` | Mini-batch size |
| `momentum()` | SGD momentum |
| `weight_decay()` | Weight decay / L2 regularization |
| `threshold()` | Probability threshold |
| `prior()` | Bayesian prior standard deviation |
| `Laplace()` | Laplace smoothing |
| `smoothness()` | SVM polynomial degree |
| `degree()` | Polynomial degree |
| `prod_degree()` | Degree of interactions in MARS |
| `prune_method()` | MARS pruning method |
| `num_rules()` | Number of rules |

### Grid Creation
| Function | Description |
|---|---|
| `grid_regular()` | Factorial combination of parameter values |
| `grid_random()` | Random sampling over parameter ranges |
| `grid_latin_hypercube()` | Space-filling Latin hypercube design |
| `grid_max_entropy()` | Maximum entropy space-filling design |
| `parameters()` | Create a parameter set |
| `update()` | Modify parameter ranges |
| `finalize()` | Resolve data-dependent parameter bounds |
| `value_seq()` | Sequence of values for a parameter |
| `value_set()` | Set of discrete values for a parameter |

---

## stacks — Model Ensembling

| Function | Description |
|---|---|
| `stacks()` | Initialize an empty model stack |
| `add_candidates()` | Add candidate member models to the stack |
| `blend_predictions()` | Fit meta-learning model (regularized regression) |
| `fit_members()` | Fit the selected ensemble member models |
| `predict()` | Generate predictions from ensemble |
| `autoplot()` | Visualize blending penalty and member weights |

---

## broom — Model Tidying

| Function | Description |
|---|---|
| `tidy()` | Convert model output to standardized tibble (coefficients, etc.) |
| `glance()` | Get model-level summary statistics |
| `augment()` | Add predictions and residuals to original data |

---

## tidyposterior — Bayesian Model Comparison

| Function | Description |
|---|---|
| `perf_mod()` | Fit Bayesian model to resampled performance data |
| `contrast_models()` | Compare posterior distributions between models |
| `tidy()` | Extract posterior samples |
| `autoplot()` | Visualize posterior distributions and credible intervals |

---

## probably — Prediction Calibration and Equivocal Zones

| Function | Description |
|---|---|
| `make_two_class_pred()` | Create predictions with equivocal zone buffer |
| `is_equivocal()` | Identify equivocal predictions |
| `reportable_rate()` | Fraction of non-equivocal predictions |
| `cal_estimate_logistic()` | Logistic calibration |
| `cal_estimate_isotonic()` | Isotonic regression calibration |
| `cal_apply()` | Apply calibration to new predictions |
| `cal_plot_breaks()` | Calibration plot with breaks |
| `cal_plot_logistic()` | Logistic calibration plot |
| `threshold_perf()` | Compute metrics across probability thresholds |

---

## applicable — Applicability Domains

| Function | Description |
|---|---|
| `apd_pca()` | PCA-based applicability domain model |
| `apd_similarity()` | Similarity-based applicability domain |
| `score()` | Compute applicability scores for new data |
| `autoplot()` | Visualize reference distributions |

---

## infer — Hypothesis Testing

| Function | Description |
|---|---|
| `specify()` | Specify the variables and relationship |
| `hypothesize()` | Declare the null hypothesis |
| `generate()` | Generate resamples under the null |
| `calculate()` | Compute test statistic |
| `get_p_value()` | Compute p-value |
| `get_confidence_interval()` | Compute confidence interval |
| `visualize()` | Plot null distribution |
| `shade_p_value()` | Shade p-value region on plot |

---

## DALEXtra / DALEX — Explainability

| Function | Description |
|---|---|
| `explain_tidymodels()` | Create explainer for tidymodels model |
| `predict_parts()` | Compute break-down or SHAP values for one observation |
| `model_parts()` | Compute permutation-based global feature importance |
| `model_profile()` | Compute partial dependence or ICE profiles |
| `model_performance()` | Compute overall model performance metrics |

---

## Utility Functions (base tidyverse / tidymodels)

| Function | Package | Description |
|---|---|---|
| `tidymodels_prefer()` | tidymodels | Resolve namespace conflicts |
| `usemodels::use_ranger()` | usemodels | Generate starter code for ranger model |
| `usemodels::use_xgboost()` | usemodels | Generate starter code for XGBoost |
| `correlate()` | corrr | Compute correlation matrix as tibble |
| `stretch()` | corrr | Convert correlation matrix to long format |
| `perf_mod()` | tidyposterior | Bayesian performance modeling |
| `tidy()` | broom | Standardize model output |
| `glance()` | broom | Model-level summary stats |
| `augment()` | broom | Add predictions/residuals to data |
| `crossing()` | tidyr | Create all combinations of values |
| `unnest()` | tidyr | Unnest list columns |
| `pivot_longer()` | tidyr | Reshape wide to long |
| `pivot_wider()` | tidyr | Reshape long to wide |

---

## Summary Count by Package

| Package | Function Count |
|---|---|
| parsnip | ~50 |
| recipes | ~80 |
| rsample | ~25 |
| workflows | ~25 |
| workflowsets | ~12 |
| tune / finetune | ~20 |
| yardstick | ~45 |
| dials | ~50 |
| stacks | ~7 |
| broom | 3 |
| tidyposterior | 4 |
| probably | ~10 |
| applicable | 4 |
| infer | ~8 |
| DALEXtra / DALEX | 5 |
| **Total** | **~350** |
