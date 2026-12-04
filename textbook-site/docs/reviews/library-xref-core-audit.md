# Core Library Cross-Reference Audit Report

**Date:** 2026-03-06
**Auditor:** library-core-audit agent
**Scope:** py_yardstick, py_recipes, py_tune, py_parsnip, py_rsample

## References Used

| Ref ID | Source | Focus Area |
|--------|--------|-----------|
| FPP | Forecasting: Principles and Practice (Hyndman & Athanasopoulos, 2nd ed) | TS metrics, models, CV |
| FE-BOOK | Python Feature Engineering Cookbook (3rd ed) | Imputation, encoding, transforms |
| FS-BOOK | Feature Selection in Machine Learning | Filter, wrapper, embedded, advanced FS |
| XGB-BOOK | XGBoost for Regression and Time Series | Gradient boosting, HPO |
| IML-BOOK | Interpretable Machine Learning (Molnar) | SHAP, PDP, ICE, ALE |
| RMS-BOOK | Regression Modeling Strategies (Harrell) | Splines, validation, calibration |
| FE-COURSE | Feature Engineering for ML (Soledad Galli) | 19 sections: imputation through scaling |
| FS-COURSE | Feature Selection for ML (Soledad Galli) | 11 sections: constant/corr through hybrid |
| HPO-COURSE | Hyperparameter Optimization (Soledad Galli) | 12 sections: grid through Optuna |
| FC-COURSE | Forecasting with ML (Soledad Galli) | 5 sections: regression, multistep, backtesting |

---

## Summary Table

| Package | Missing Features | Incorrect Implementations | Doc Discrepancies | Total Findings |
|---------|-----------------|--------------------------|-------------------|---------------|
| py_yardstick | 6 | 1 | 0 | 7 |
| py_recipes | 12 | 1 | 1 | 14 |
| py_tune | 4 | 0 | 0 | 4 |
| py_parsnip | 2 | 0 | 1 | 3 |
| py_rsample | 2 | 0 | 0 | 2 |
| **Total** | **26** | **2** | **2** | **30** |

---

## Package: py_yardstick

### Missing Features

1. **[HIGH]** [FPP Ch3, FC-COURSE Sec5] describes **RMSSE (Root Mean Squared Scaled Error)** -- the M5 competition's primary metric. Not in py-tidymodels. Suggestion: Add `rmsse()` alongside `mase()` using the same scaling denominator but with squared errors: `sqrt(mean(e_j^2) / (1/(T-m) * sum((y_t - y_{t-m})^2)))`. File: `py_yardstick/metrics.py`.

2. **[HIGH]** [FPP Ch3, FC-COURSE Sec5] describes **WAPE (Weighted Absolute Percentage Error)** aka weighted MAPE -- `sum(|e_i|) / sum(|y_i|)`. Used widely in retail/supply chain. Not in py-tidymodels. Suggestion: Add `wape()` function. File: `py_yardstick/metrics.py`.

3. **[MEDIUM]** [RMS-BOOK Ch10] describes **calibration metrics** for probabilistic forecasts (reliability diagrams, calibration slope/intercept). py_yardstick has `crps` and `pinball_loss` for probabilistic scoring but no calibration-specific metrics. Suggestion: Add `calibration_error()` (Expected Calibration Error, ECE) for classification and `coverage_probability()` for regression intervals.

4. **[MEDIUM]** [RMS-BOOK Ch10] describes **Brier Skill Score** (`1 - brier_score / brier_reference`). py_yardstick has `brier_score()` but not the skill score variant. Suggestion: Add `brier_skill_score()` with climatological reference.

5. **[LOW]** [FPP Ch3] describes **RMSE variants** for time series: specifically **out-of-sample RMSE by horizon** (per-horizon accuracy). The current `rmse()` computes a single aggregate. Suggestion: Consider a `per_horizon_metrics()` utility that groups errors by forecast step and computes metrics per horizon.

6. **[LOW]** [IML-BOOK] describes **calibration plot** as essential for classification model evaluation. While this is more of a visualization concern (py_visualize), the lack of a calibration metric in yardstick means no numeric counterpart exists.

### Incorrect Implementations

7. **[LOW]** `smape()` function: The formula used is the Makridakis/Armstrong variant: `|F-A| / ((|A|+|F|)/2) * 100`, giving values 0-200%. This is a valid variant, but [FPP Ch3] **explicitly recommends against using sMAPE** ("The sMAPE measure is explicitly not recommended due to instability near zero values"). The docstring does not mention this controversy or that Hyndman recommends MASE instead. File: `py_yardstick/metrics.py:159-201`. Fix: Add a note to the docstring warning that FPP/Hyndman discourages sMAPE and recommends MASE as the primary scaled metric.

### Documentation Discrepancies

None found. CLAUDE.md accurately lists all 25 metrics + 4 diagnostic tests.

---

## Package: py_recipes

### Missing Features

8. **[HIGH]** [FE-BOOK Ch2, FE-COURSE Sec8-9] describes **target encoding** (mean encoding, smoothed target encoding). Not in py_recipes. This is one of the most commonly used encoding techniques in practice, especially for high-cardinality categoricals. Suggestion: Add `step_target_encode()` wrapping `sklearn.preprocessing.TargetEncoder` (available since sklearn 1.3) or `category_encoders.TargetEncoder` with smoothing/regularization.

9. **[HIGH]** [FE-BOOK Ch2, FE-COURSE Sec9] describes **Weight of Evidence (WoE) encoding** -- log odds ratio encoding heavily used in credit scoring/finance. Not in py_recipes. Suggestion: Add `step_woe()` wrapping `category_encoders.WOEEncoder`.

10. **[HIGH]** [FE-BOOK Ch1, FE-COURSE Sec7] describes **MICE / Iterative Imputation** -- multivariate chained equations imputation. Not in py_recipes (only mean, median, mode, KNN, bag, linear, roll). This is a critical gap for datasets with complex inter-variable relationships. Suggestion: Add `step_impute_mice()` wrapping `sklearn.impute.IterativeImputer`.

11. **[MEDIUM]** [FE-BOOK Ch2, FE-COURSE Sec8] describes **count/frequency encoding** -- replacing categories with their count or frequency in the dataset. Not in py_recipes. Suggestion: Add `step_count_encode()` and/or `step_frequency_encode()`.

12. **[MEDIUM]** [FE-COURSE Sec18] describes **Robust Scaling** (using median and IQR) and **Max Absolute Scaling**. py_recipes has `step_normalize` (standardization), `step_range` (min-max), `step_center`, `step_scale`, but NOT robust scaling or max-abs scaling. Suggestion: Add `step_robust_scale()` wrapping `sklearn.preprocessing.RobustScaler` and `step_max_abs_scale()` wrapping `sklearn.preprocessing.MaxAbsScaler`.

13. **[MEDIUM]** [FS-BOOK Ch7, FS-COURSE Sec11] describes **mRMR (Minimum Redundancy Maximum Relevance)** feature selection. Not in py_recipes. This is a widely-cited filter method that balances feature relevance and redundancy. Suggestion: Add `step_select_mrmr()` using mutual information for relevance/redundancy.

14. **[MEDIUM]** [FS-BOOK Ch7, FS-COURSE Sec11] describes **Recursive Feature Addition (RFA)** -- the forward counterpart to RFE. Not in py_recipes. FS-COURSE Section 11.3 covers this explicitly. Suggestion: Add `step_rfa()` implementing greedy forward feature addition with cross-validation.

15. **[MEDIUM]** [FS-COURSE Sec3] describes **constant feature removal** and **quasi-constant feature removal** as foundational preprocessing. py_recipes has `step_zv` (zero variance) and `step_nzv` (near-zero variance) which cover this. However, `step_nzv` uses a ratio-based criterion, while the FS-COURSE also covers **duplicated feature removal**. Suggestion: Add `step_deduplicate()` to remove columns with identical values.

16. **[MEDIUM]** [FS-COURSE Sec6] describes **single-feature ROC-AUC / single-feature model performance** as a filter method. py_recipes has `StepFilterRocAuc` which covers this. **No gap** -- this is covered.

17. **[LOW]** [FE-BOOK Ch2] describes **probability ratio encoding** -- ratio of probability of target=1 to target=0 per category. Niche but used in credit scoring. Suggestion: Could be added as a variant of `step_woe()`.

18. **[LOW]** [FE-BOOK Ch2] describes **binary encoding** -- converts categories to binary representation, reducing dimensionality vs one-hot. Not in py_recipes. Suggestion: Add `step_binary_encode()` wrapping `category_encoders.BinaryEncoder`.

19. **[LOW]** [FE-COURSE Sec16] describes **mixed variable handling** -- variables containing both numeric and categorical values. py_recipes has `step_mutate` which can handle this ad-hoc but no dedicated mixed-variable step. Suggestion: Low priority; `step_mutate` is sufficient for most cases.

### Incorrect Implementations

20. **[LOW]** `step_nzv` (near-zero variance): The implementation uses a frequency ratio criterion which is correct per the caret/tidymodels approach. However, [FS-COURSE Sec3] also recommends a simpler variance threshold approach (variance < threshold). py_recipes has `StepSelectVarianceThreshold` in practical_selection.py which covers this. The `step_nzv` approach is not incorrect, but different from the sklearn `VarianceThreshold`. No fix needed -- both approaches are available.

### Documentation Discrepancies

21. **[LOW]** CLAUDE.md states "120 Preprocessing Steps across 39 step files" but the actual step file count is 41 (including `__init__.py` and `tsfresh_integration.py`). The 39 count likely excludes `__init__.py` and `tsfresh_integration.py` which is reasonable but could be clearer.

---

## Package: py_tune

### Missing Features

22. **[HIGH]** [HPO-COURSE Sec7, Sec11] describes **TPE (Tree-structured Parzen Estimator)** -- the default search algorithm in Hyperopt/Optuna, often more efficient than GP-based Bayesian optimization for high-dimensional spaces. Not in py_tune. py_tune has GP-based `tune_bayes()` but no TPE. Suggestion: Add `tune_tpe()` wrapping `optuna.samplers.TPESampler` or implementing the TPE algorithm directly (split observations into l(x) and g(x) distributions, maximize l(x)/g(x)).

23. **[HIGH]** [HPO-COURSE Sec8, Sec12] describes **Successive Halving / Hyperband** -- multi-fidelity optimization that early-stops poor configurations using progressively larger budgets. Not in py_tune. This is the state-of-the-art for efficient HPO when training cost scales with a fidelity parameter (epochs, data fraction). Suggestion: Add `tune_hyperband()` wrapping `sklearn.model_selection.HalvingGridSearchCV` or Optuna's pruning mechanism.

24. **[MEDIUM]** [HPO-COURSE Sec7] describes **SMAC (Sequential Model-based Algorithm Configuration)** -- uses random forests instead of GP for surrogate model. Not in py_tune. Suggestion: Lower priority than TPE/Hyperband but could add `tune_smac()` using `SMAC3` library.

25. **[LOW]** [HPO-COURSE Sec4] describes **Nested Cross-Validation** for unbiased HPO evaluation. py_tune does not have explicit nested CV support (inner loop for HPO, outer loop for evaluation). Suggestion: Could add `nested_cv()` utility or document the pattern using `fit_resamples()` with tuned models.

### Incorrect Implementations

None found. The `_expected_improvement` acquisition function in `py_tune/bayes.py` correctly implements the EI formula: `EI = (mu - f_best - xi) * Phi(Z) + sigma * phi(Z)` where `Z = (mu - f_best - xi) / sigma`. The simulated annealing cooling schedule and acceptance probability are also correct. The racing methods (ANOVA and Bradley-Terry) use appropriate statistical tests.

### Documentation Discrepancies

None found. CLAUDE.md accurately lists all 7 tuning methods.

---

## Package: py_parsnip

### Missing Features

26. **[MEDIUM]** [FPP Ch11] describes **NNAR (Neural Network AutoRegression)** models -- feedforward NNs with lagged inputs. py_parsnip has `neural_prophet_reg` (NeuralProphet) and `mlp` (sklearn MLP) but not a dedicated NNAR model that automatically selects p lagged inputs and k hidden units like R's `nnetar()`. Suggestion: Could add an `nnar_reg` model that wraps sklearn MLP with automatic lag selection, or document how to achieve this with `mlp` + recipe lags.

27. **[LOW]** [FPP Ch9] describes **dynamic regression** (ARIMA errors with exogenous regressors). This is partially covered by `arima_reg` with `xreg` support. The gap is mainly in automatic differencing of predictors to match the ARIMA order -- users must handle this manually. Suggestion: Document the pattern for dynamic regression with `arima_reg`.

### Incorrect Implementations

None found. Model default parameters are sensible. The gradient boosting engines (XGBoost, LightGBM, CatBoost) have correct default hyperparameters. Time series engines correctly implement the raw path.

### Documentation Discrepancies

28. **[LOW]** CLAUDE.md lists "40 Production Models with 43 engine implementations." Counting the model files in `py_parsnip/models/` yields 41 files (excluding `__init__.py`), which includes `sarimax_reg` (deprecated). The "40 models" count likely excludes the deprecated model, which is correct. The engine count of 43 matches the files in `py_parsnip/engines/` (excluding `__init__.py`, `base_ts_engine.py`, `custom_engine.py`, `sklearn_wrapper.py`). Minor inconsistency but not materially wrong.

---

## Package: py_rsample

### Missing Features

29. **[MEDIUM]** [HPO-COURSE Sec4] describes **Group K-Fold Cross-Validation** -- ensures all samples from one group are in the same fold. py_rsample has `vfold_cv` with `strata` for stratification but no `group` parameter for group-aware splitting. The `time_series_nested_cv` and `time_series_global_cv` handle groups in a time-series context, but there is no general-purpose `group_vfold_cv()`. Suggestion: Add `group_vfold_cv()` wrapping `sklearn.model_selection.GroupKFold`.

30. **[LOW]** [FC-COURSE Sec4] describes **backtesting with intermittent refitting** -- not every fold triggers model refitting. py_rsample's `time_series_cv` creates all folds but the refitting frequency is controlled at the workflow level, not the CV level. This is not truly missing since `skip` + `slice_limit` parameters can approximate it. Suggestion: Document the pattern for intermittent refitting using existing parameters.

### Incorrect Implementations

None found. The `time_series_cv` function correctly supports:
- Expanding window (`cumulative=True`) -- matches FC-COURSE Sec4.02
- Rolling window (`cumulative=False`) -- matches FC-COURSE Sec4.03
- Gap/lag between train and test (`lag` parameter) -- matches FC-COURSE Sec4.05
- Skip between folds (`skip` parameter) -- correct

### Documentation Discrepancies

None found.

---

## Cross-Cutting Findings

### Strengths vs References

1. **Metrics completeness**: py_yardstick covers the core metrics well. MASE implementation is correct per Hyndman (FPP) with proper seasonal period support. CRPS implementation supports both Gaussian and ensemble forms. Classification metrics correctly delegate to sklearn.

2. **Feature selection depth**: py_recipes has exceptional feature selection coverage (Boruta, SHAP, permutation, Lasso, RFE, VIF, p-value, stability, LOFO, Granger, genetic algorithm, ensemble, screening, regime-aware, aggregator). This exceeds what most references cover.

3. **Time series steps**: Excellent coverage of lag, diff, rolling, expanding, EWM, Fourier, holiday, date, seasonal, stationary, cointegration, financial indicators. Matches or exceeds FE-COURSE and FC-COURSE coverage.

4. **Tuning variety**: 7 methods (grid, random, fit_resamples, race_anova, race_win_loss, sim_anneal, bayes) is good coverage. The racing methods are a distinctive strength not commonly found in other frameworks.

5. **Model breadth**: 40 models across statistical, ML, and time series families is comprehensive. The hybrid models (arima_boost, prophet_boost) are a distinctive feature.

### Priority Rankings

**P0 -- High-impact, commonly needed:**
- Target encoding (step_target_encode) -- #8
- MICE imputation (step_impute_mice) -- #10
- TPE tuning (tune_tpe) -- #22
- Hyperband/Successive Halving (tune_hyperband) -- #23

**P1 -- Valuable additions:**
- WoE encoding (step_woe) -- #9
- RMSSE metric -- #1
- WAPE metric -- #2
- mRMR selection (step_select_mrmr) -- #13
- Robust/MaxAbs scaling -- #12
- Group K-Fold CV -- #29

**P2 -- Nice to have:**
- Count/frequency encoding -- #11
- Recursive Feature Addition -- #14
- Calibration metrics -- #3, #4
- SMAC tuning -- #24
- NNAR model -- #26
- Binary encoding -- #18
- Deduplication step -- #15

**P3 -- Documentation/docstring only:**
- sMAPE docstring warning -- #7
- Per-horizon metrics utility -- #5
- Dynamic regression documentation -- #27
- Step count clarification -- #21
- Model count clarification -- #28
- Intermittent refitting docs -- #30
