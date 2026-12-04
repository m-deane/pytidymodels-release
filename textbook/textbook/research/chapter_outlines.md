# Tidy Modeling with R — Chapter Outlines

Source: https://www.tmwr.org (Kuhn & Silge)

---

## Part I: Introduction

### Chapter 1: Software for Modeling

**Key Concepts:**
- Three model types: descriptive, inferential, predictive
- "Pit of Success" design philosophy — ease of correct use
- Supervised vs. unsupervised learning
- Regression vs. classification
- Outcomes vs. predictors terminology
- Full data analysis workflow: cleaning → EDA → feature engineering → tuning → evaluation

**R Packages Used:**
- `tidyverse`, `tidymodels`

**Key R Functions:**
- None demonstrated (conceptual chapter)

**Code Examples:**
- None

**Datasets:**
- Ames Housing Data (referenced for later chapters)
- Chicago train ridership (hypothetical scenario)

---

### Chapter 2: A Tidyverse Primer

**Key Concepts:**
- Tidyverse design philosophy (design for humans, reuse data structures, functional programming)
- Pipe operator `%>%` for sequential workflows
- Tibbles vs. data frames (stricter behavior, no partial matching)
- List columns for complex data
- `map()` family for functional iteration

**R Packages Used:**
- `dplyr`, `readr`, `lubridate`, `purrr`, `ggplot2`, `tibble`, `rsample`

**Key R Functions:**
- `arrange()`, `select()`, `mutate()`, `group_by()`, `summarize()`
- `read_csv()`, `mdy()`
- `map()`, `map_dbl()`, `map2_dbl()`
- `slice()`

**Code Examples:**
```r
# Pipe workflow
mtcars %>% arrange(gear) %>% slice(1:10)

# Map functional programming
map2_dbl(mtcars$mpg, mtcars$wt, ~ log(.x/.y))

# Chicago ridership pipeline
all_stations <- read_csv(url) %>%
  select(station = stationname, date, rides) %>%
  mutate(date = mdy(date), rides = rides / 1000) %>%
  group_by(date, station) %>%
  summarize(rides = max(rides), .groups = "drop")
```

**Datasets:**
- `mtcars` (demonstration)
- Chicago Elevated Train Ridership Data

---

### Chapter 3: A Review of R Modeling Fundamentals

**Key Concepts:**
- R formula syntax (`rate ~ temp + species`)
- Indicator/dummy variable encoding
- Model fitting, residual diagnostics, hypothesis testing
- `predict()` inconsistency across base R APIs
- Tidiness principles: consistency, sensible defaults
- Nested model fitting with `group_nest()` + `map()`

**R Packages Used:**
- `tidyverse` (ggplot2, dplyr, purrr, tidyr)
- `modeldata`, `MASS`, `stats`, `broom`, `tidymodels`, `conflicted`

**Key R Functions:**
- `lm()`, `anova()`, `summary()`, `predict()`, `plot()`
- `broom::tidy()`
- `dplyr::group_nest()`
- `purrr::map()`
- `tidymodels::tidymodels_prefer()`

**Code Examples:**
```r
# Interactions
interaction_fit <- lm(rate ~ (temp + species)^2, data = crickets)

# Model comparison
anova(main_effect_fit, interaction_fit)

# Nested model fitting
split_by_species <- crickets %>% group_nest(species)
model_by_species <- split_by_species %>%
  mutate(model = map(data, ~ lm(rate ~ temp, data = .x)))

# Tidy output
model_by_species %>%
  mutate(coef = map(model, tidy)) %>%
  select(species, coef) %>%
  unnest(cols = c(coef))
```

**Datasets:**
- `crickets` (31 obs, temperature/chirp rate/species)
- `mtcars`

---

## Part II: Modeling Basics

### Chapter 4: The Ames Housing Data

**Key Concepts:**
- Exploratory data analysis before modeling
- Log-transformation of skewed outcome variables
- Spatial analysis and neighborhood characteristics
- Data quality issues (unreliable labels, geographic inconsistencies)
- Outcome variable analysis and distribution patterns

**R Packages Used:**
- `modeldata`, `tidymodels`, `ggplot2`

**Key R Functions:**
- `data()`, `dim()`
- `ggplot()` + `geom_histogram()`, `scale_x_log10()`
- `mutate()`

**Code Examples:**
```r
library(tidymodels)
data(ames)
ames <- ames %>% mutate(Sale_Price = log10(Sale_Price))
```

**Datasets:**
- **Ames Housing Data**: 2,930 properties in Ames, Iowa with 74 features

---

### Chapter 5: Spending our Data

**Key Concepts:**
- Data budgeting: allocating data across modeling tasks
- Training vs. test set partitioning
- Stratified sampling to maintain outcome distribution
- Time-based splitting for sequential data
- Validation sets (three-way splits)
- Information leakage prevention
- Multilevel data: split at experimental unit level

**R Packages Used:**
- `tidymodels`, `rsample`

**Key R Functions:**
- `initial_split()`, `training()`, `testing()`
- `initial_validation_split()`, `validation()`
- `initial_time_split()`

**Code Examples:**
```r
# 80/20 split
set.seed(501)
ames_split <- initial_split(ames, prop = 0.80)
ames_train <- training(ames_split)
ames_test  <- testing(ames_split)

# Stratified sampling
ames_split <- initial_split(ames, prop = 0.80, strata = Sale_Price)

# Three-way split (60/20/20)
ames_val_split <- initial_validation_split(ames, prop = c(0.6, 0.2))
```

**Datasets:**
- Ames Housing Data (2,930 properties, 74 variables)

---

### Chapter 6: Fitting Models with parsnip

**Key Concepts:**
- Unified model interface across different R packages
- Model specification: type + engine + mode
- Standardized argument names for consistency
- Main arguments vs. engine-specific arguments
- Predictable prediction output format (`.pred` column)
- Converting results to tidy structures

**R Packages Used:**
- `parsnip`, `tidymodels`, `broom`
- Supporting: `stats`, `rstanarm`, `glmnet`, `ranger`, `rpart`

**Key R Functions:**
- `linear_reg()`, `decision_tree()`, `rand_forest()` — model specs
- `set_engine()` — specify computational backend
- `set_mode()` — declare regression or classification
- `fit()`, `fit_xy()` — estimate model parameters
- `predict()` — generate predictions
- `translate()` — show underlying package syntax
- `extract_fit_engine()` — access fitted model object
- `tidy()` — convert results to tibble

**Code Examples:**
```r
# Multiple engine options
linear_reg() %>% set_engine("lm")
linear_reg() %>% set_engine("glmnet")
linear_reg() %>% set_engine("stan")

# Fit and predict
lm_model <- linear_reg() %>% set_engine("lm")
lm_form_fit <- lm_model %>%
  fit(Sale_Price ~ Longitude + Latitude, data = ames_train)
predict(lm_form_fit, new_data = ames_test_small)
```

**Datasets:**
- Ames Housing Data (predicting sale prices)

---

### Chapter 7: A Model Workflow

**Key Concepts:**
- Workflow as a unified preprocessing + model + postprocessing container
- Formula processing options (add_formula, add_variables, add_recipe)
- Workflow sets for multiple workflow combinations
- Test set evaluation with `last_fit()`

**R Packages Used:**
- `tidymodels`, `workflows`, `workflowsets`, `parsnip`
- `lme4`, `multilevelmod`, `censored`

**Key R Functions:**
- `workflow()`, `add_model()`, `add_formula()`, `add_variables()`
- `fit()`, `predict()`
- `update_formula()`, `remove_formula()`
- `workflow_set()`, `extract_workflow()`
- `last_fit()`, `collect_metrics()`, `collect_predictions()`

**Code Examples:**
```r
# Basic workflow
lm_wflow <- workflow() %>%
  add_model(linear_reg() %>% set_engine("lm")) %>%
  add_formula(Sale_Price ~ Longitude + Latitude)
lm_fit <- fit(lm_wflow, ames_train)

# Variable specification
lm_wflow %>%
  add_variables(outcome = Sale_Price, predictors = c(Longitude, Latitude))

# Workflow sets
location <- list(
  longitude = Sale_Price ~ Longitude,
  coords    = Sale_Price ~ Longitude + Latitude
)
location_models <- workflow_set(preproc = location, models = list(lm = lm_model))

# Final model evaluation
final_lm_res <- last_fit(lm_wflow, ames_split)
collect_metrics(final_lm_res)
```

**Datasets:**
- Ames Housing Data

---

### Chapter 8: Feature Engineering with recipes

**Key Concepts:**
- Feature engineering fundamentals and transformations
- Recipe specification and workflow integration
- Encoding categorical variables (dummy/indicator)
- Interaction terms, spline functions for nonlinear relationships
- Feature extraction: PCA, ICA, UMAP
- Row sampling for class imbalance
- NLP preprocessing with textrecipes
- Information leakage prevention
- Column roles in recipes

**R Packages Used:**
- `tidymodels`, `recipes`, `workflows`
- `themis` (subsampling), `textrecipes` (NLP)
- `splines`, `ggplot2`, `patchwork`

**Key R Functions:**
- `recipe()`, `step_log()`, `step_dummy()`, `step_other()`
- `step_interact()`, `step_ns()` (natural splines)
- `step_pca()`, `step_normalize()`
- `step_downsample()`, `step_upsample()`
- `step_mutate()`
- `fit()`, `predict()`, `tidy()`
- `add_role()`, `update_role()`
- `extract_recipe()`, `extract_fit_parsnip()`

**Code Examples:**
```r
# Simple recipe
simple_ames <- recipe(Sale_Price ~ Neighborhood + Gr_Liv_Area + Year_Built + Bldg_Type,
                      data = ames_train) %>%
  step_log(Gr_Liv_Area, base = 10) %>%
  step_dummy(all_nominal_predictors())

# Add recipe to workflow
lm_wflow <- lm_wflow %>%
  remove_variables() %>%
  add_recipe(simple_ames)

# Extended recipe
ames_rec <- recipe(Sale_Price ~ Neighborhood + Gr_Liv_Area + Year_Built +
                     Bldg_Type + Latitude + Longitude, data = ames_train) %>%
  step_log(Gr_Liv_Area, base = 10) %>%
  step_other(Neighborhood, threshold = 0.01) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(~ Gr_Liv_Area:starts_with("Bldg_Type_")) %>%
  step_ns(Latitude, Longitude, deg_free = 20)
```

**Datasets:**
- Ames Housing Data

---

### Chapter 9: Judging Model Effectiveness

**Key Concepts:**
- Empirical validation with performance metrics
- Accuracy (RMSE) vs. correlation (R²) distinction
- Binary and multiclass classification metrics
- ROC curves and AUC
- Macro / macro-weighted / micro averaging for multiclass

**R Packages Used:**
- `yardstick`, `modeldata`, `ggplot2`, `dplyr`

**Key R Functions:**
- Regression: `rmse()`, `rsq()`, `mae()`, `metric_set()`
- Binary: `conf_mat()`, `accuracy()`, `mcc()`, `f_meas()`, `roc_curve()`, `roc_auc()`
- Multiclass: `sensitivity()` with estimator options
- Visualization: `autoplot()`

**Code Examples:**
```r
# Metric set for regression
ames_metrics <- metric_set(rmse, rsq, mae)
ames_metrics(ames_test_res, truth = Sale_Price, estimate = .pred)

# Binary classification
f_meas(two_class_example, truth, predicted, event_level = "second")

# Multiclass ROC
roc_auc(hpc_cv, obs, VF, F, M, L)

# Grouped metrics
hpc_cv %>% group_by(Resample) %>% accuracy(obs, pred)
```

**Datasets:**
- `ames_test_res` — housing price predictions
- `two_class_example` — 500 obs binary classification
- `hpc_cv` — 3,467 obs multiclass (4 classes, 10-fold CV)

---

## Part III: Tools for Creating Effective Models

### Chapter 10: Resampling for Evaluating Performance

**Key Concepts:**
- Resubstitution problem: training performance is optimistic
- Resampling methods: analysis vs. assessment set splits
- Cross-validation variants: V-fold, repeated, LOOCV, Monte Carlo
- Bootstrap resampling (low variance, pessimistic bias)
- Validation sets as single partitions
- Rolling forecasting origin for time series
- Averaging metrics across resamples

**R Packages Used:**
- `tidymodels`, `tune`, `rsample`, `foreach`, `doMC` / `doParallel`, `workflows`, `parsnip`

**Key R Functions:**
- `vfold_cv()`, `mc_cv()`, `bootstraps()`, `rolling_origin()`, `validation_set()`
- `fit_resamples()`, `collect_metrics()`, `collect_predictions()`
- `control_resamples()`
- `analysis()`, `assessment()`

**Code Examples:**
```r
# 10-fold CV
set.seed(1001)
ames_folds <- vfold_cv(ames_train, v = 10)

# Fit across resamples
rf_res <- rf_wflow %>%
  fit_resamples(resamples = ames_folds, control = keep_pred)

# Extract metrics
collect_metrics(rf_res)

# Repeated CV
vfold_cv(ames_train, v = 10, repeats = 5)

# Bootstrap
bootstraps(ames_train, times = 5)
```

**Datasets:**
- Ames Housing Data (2,342 train / 588 test)

---

### Chapter 11: Comparing Models with Resampling

**Key Concepts:**
- Workflow sets for fitting multiple models simultaneously
- Within-resample correlation and resample-to-resample variation
- Practical vs. statistical significance
- ANOVA-based hypothesis testing for model comparison
- Bayesian random intercept models via `tidyposterior`
- ROPE (Region of Practical Equivalence)

**R Packages Used:**
- `tidymodels`, `ggrepel`, `corrr`, `tidyposterior`, `rstanarm`

**Key R Functions:**
- `workflow_set()`, `workflow_map()`, `collect_metrics()`
- `as_workflow_set()`
- `perf_mod()`, `contrast_models()`, `tidy()`, `autoplot()`

**Code Examples:**
```r
# Workflow set with map
workflow_map("fit_resamples", resamples = ames_folds)

# Bayesian model comparison
perf_mod(four_models, prior_intercept = rstanarm::student_t(df = 1))
contrast_models(rsamples, list_1 = "with_splines", list_2 = "no_splines")
```

**Datasets:**
- Ames Housing Data (`ames_train` + 10-fold CV)

---

### Chapter 12: Model Tuning and the Dangers of Overfitting

**Key Concepts:**
- Tuning parameters vs. model parameters
- Overfitting: adapts to training noise
- Metric selection: statistical vs. accuracy-oriented
- Grid search vs. iterative search strategies
- Parameter finalization for data-dependent parameters (e.g., `mtry`)

**R Packages Used:**
- `tidymodels`, `parsnip`, `recipes`, `dials`, `yardstick`, `broom`

**Key R Functions:**
- `tune()` — tags parameters for optimization
- `extract_parameter_set_dials()` — enumerate tuning parameters
- `mlp()`, `logistic_reg()` — model specs
- `step_ns()`, `step_other()` — recipe steps with tunable params
- `finalize()` — resolve data-dependent parameter ranges
- `penalty()`, `hidden_units()` — parameter spec functions
- `fit_resamples()`

**Datasets:**
- Two-class synthetic data (593 training points)
- Ames Housing Data (workflow/recipe examples)

---

### Chapter 13: Grid Search

**Key Concepts:**
- Regular grids: factorial combinations via `grid_regular()`
- Irregular/nonregular grids: random sampling and space-filling designs
- Latin hypercube and maximum entropy for better coverage
- `tune_grid()` with resampling
- Model finalization from tuning results
- Submodel predictions, parallel processing, racing methods

**R Packages Used:**
- `tidymodels`, `dials`, `tune`, `recipes`, `parsnip`, `finetune`, `usemodels`, `ggforce`

**Key R Functions:**
- `grid_regular()`, `grid_random()`, `grid_latin_hypercube()`
- `tune_grid()`, `tune_race_anova()`
- `extract_parameter_set_dials()`, `extract_parameter_dials()`
- `show_best()`, `select_best()`, `finalize_workflow()`
- `crossing()`, `control_grid()`, `control_race()`

**Code Examples:**
```r
# Regular grid
mlp_param %>% grid_regular(levels = c(hidden_units = 3, penalty = 2, epochs = 2))

# Tune with grid
mlp_wflow %>% tune_grid(
  cell_folds,
  grid = mlp_param %>% grid_regular(levels = 3),
  metrics = roc_res
)

# Finalize
final_mlp_wflow <- mlp_wflow %>% finalize_workflow(logistic_param)
```

**Datasets:**
- **Cells**: Breast cancer imaging (2,019 samples, 56 predictors)
- Ames Housing Data (xgboost example)

---

### Chapter 14: Iterative Search

**Key Concepts:**
- Bayesian optimization with Gaussian process models
- Acquisition functions (expected improvement, confidence bounds)
- Simulated annealing as a global search method
- Exploration vs. exploitation trade-offs
- Parameter perturbation and acceptance probability

**R Packages Used:**
- `tidymodels`, `kernlab`, `finetune`

**Key R Functions:**
- `tune_bayes()` — Bayesian optimization
- `tune_sim_anneal()` — simulated annealing
- `control_bayes()`, `control_sim_anneal()`
- `show_best()`, `autoplot()`

**Datasets:**
- Cell segmentation data (from Chapter 13)

---

### Chapter 15: Screening Many Models

**Key Concepts:**
- Workflow sets for managing many model/preprocessor combinations
- Racing methods for efficient evaluation (`tune_race_anova`)
- Model selection and finalization from large candidate sets
- Parameter tuning across multiple workflows

**R Packages Used:**
- `tidymodels`, `rules`, `baguette`, `finetune`, `ggrepel`

**Key R Functions:**
- `workflow_set()`, `workflow_map()`, `extract_workflow()`
- `option_add()`, `rank_results()`, `autoplot()`
- `tune_race_anova()`, `finalize_workflow()`, `last_fit()`

**Datasets:**
- **Concrete Mixture Data**: 992 formulations, 8 predictors, compressive strength outcome

---

## Part IV: Beyond the Basics

### Chapter 16: Dimensionality Reduction

**Key Concepts:**
- Feature extraction vs. feature selection
- Linear and nonlinear dimensionality reduction
- Using recipes independently from workflows (prep/bake)
- Model comparison across reduction techniques

**R Packages Used:**
- `tidymodels`, `recipes`, `embed` (UMAP), `bestNormalize`, `corrplot`, `ggforce`
- `baguette`, `discrim`, `klaR`, `learntidymodels`

**Key R Functions:**
- `prep()`, `bake()`
- `step_pca()`, `step_pls()`, `step_ica()`, `step_umap()`
- `workflow_set()`, `workflow_map()`, `rank_results()`

**Code Examples:**
```r
# Prepare and bake
bean_rec_trained <- prep(bean_rec)
bean_val_processed <- bake(bean_rec_trained, new_data = bean_validation)

# Workflow set with multiple reductions
bean_res <- workflow_set(
  preproc = list(basic = class ~., pls = pls_rec, umap = umap_rec),
  models  = list(bayes = bayes_spec, fda = fda_spec, rda = rda_spec)
) %>%
  workflow_map(seed = 1603, resamples = bean_val, grid = 10)
```

**Datasets:**
- **Beans Dataset**: 13,611 images of dried beans, 16 morphological features, 7 varieties

---

### Chapter 17: Encoding Categorical Data

**Key Concepts:**
- Factor representation and categorical transformation
- Dummy/indicator encoding limitations for high cardinality
- Ordinal predictor encoding with polynomial expansions
- Effect/likelihood encodings using outcome information
- Partial pooling with mixed-effects models
- Feature hashing for high-cardinality variables
- Entity embeddings via neural networks
- Weight of evidence (WoE) transformations

**R Packages Used:**
- `embed`, `textrecipes`, `recipes`, `rlang`, `tidymodels`

**Key R Functions:**
- `step_lencode_glm()`, `step_lencode_mixed()`, `step_lencode_bayes()`
- `step_dummy_hash()`, `step_embed()`, `step_woe()`
- `prep()`, `tidy()`

**Datasets:**
- Ames Housing Dataset (neighborhood encoding examples)

---

### Chapter 18: Explaining Models and Predictions

**Key Concepts:**
- Global vs. local explanations
- Model-agnostic methods
- Feature importance via permutation
- SHAP (Shapley Additive Explanations)
- Partial Dependence Profiles (PDP)
- Individual Conditional Expectation (ICE) profiles

**R Packages Used:**
- `DALEXtra`, `DALEX`, `vip`, `lime`, `ggplot2`, `dplyr`, `forcats`

**Key R Functions:**
- `explain_tidymodels()` — creates explainer objects
- `predict_parts()` — break-down and SHAP explanations
- `model_parts()` — permutation-based feature importance
- `model_profile()` — partial dependence and ICE profiles

**Datasets:**
- Ames Housing Data
- Bean Morphology Data

---

### Chapter 19: When Should You Trust Your Predictions?

**Key Concepts:**
- Equivocal zones: ranges of uncertain predictions
- Applicability domains: measuring extrapolation
- Standard error of prediction via Bayesian models
- PCA for flagging extreme predictor values
- Model applicability assessment

**R Packages Used:**
- `tidymodels`, `probably`, `yardstick`, `applicable`, `MASS`

**Key R Functions:**
- `make_two_class_pred()`, `is_equivocal()`, `reportable_rate()`
- `apd_pca()`, `score()`, `autoplot()`

**Code Examples:**
```r
# Equivocal zone
test_pred <- test_pred %>%
  mutate(.pred_with_eqz = make_two_class_pred(.pred_class_1, lvls, buffer = 0.15))

# Applicability domain
pca_stat <- apd_pca(~ ., data = Chicago_train, threshold = 0.99)
score(pca_stat, new_data) %>% select(starts_with("distance"))
```

**Datasets:**
- Simulated two-class data (200 train, 50 test)
- Chicago Train Ridership Data (Jan 2001 – Aug 2016)

---

### Chapter 20: Ensembles of Models

**Key Concepts:**
- Model stacking: combining predictions from multiple learners
- Meta-learning with regularized (Lasso) linear regression
- Assessment set predictions and out-of-sample averaging
- Blending coefficients and member weighting

**R Packages Used:**
- `tidymodels`, `stacks`

**Key R Functions:**
- `stacks()`, `add_candidates()`, `blend_predictions()`
- `autoplot()`, `fit_members()`
- `predict()`, `metric_set()`

**Datasets:**
- Concrete compressive strength data (from Chapter 15)

---

### Chapter 21: Inferential Analysis

**Key Concepts:**
- Inferential vs. predictive vs. descriptive models
- Hypothesis testing and confidence intervals
- Two-sample tests for count data
- Generalized linear models (Poisson regression)
- Zero-inflated Poisson for excess zeros
- Likelihood ratio tests and AIC
- Bootstrap parameter estimation
- Permutation testing

**R Packages Used:**
- `tidymodels`, `broom`, `infer`, `poissonreg`, `rsample`, `ggplot2`

**Key R Functions:**
- `poisson_reg()`, `tidy()`, `fit()`
- `specify()`, `calculate()`, `generate()` (infer workflow)
- `reg_intervals()`, `int_pctl()`, `int_t()`
- `extract_fit_engine()`, `anova()`

**Datasets:**
- **bioChemists**: 915 Ph.D. biochemistry graduates, publication counts, gender, marital status, children, department prestige, mentor productivity

---

## Appendix

### Appendix A: Recommended Preprocessing

A reference table mapping model types to recommended recipe preprocessing steps:
- Which steps are required vs. optional for tree-based, linear, distance-based, and neural network models
- Encoding, normalization, and imputation recommendations by model class
