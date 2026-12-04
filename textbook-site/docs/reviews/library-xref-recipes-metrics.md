# Library Cross-Reference: Chapters 8, 9, 17, 25

**Auditor:** textbook-recipes-metrics agent
**Date:** 2026-03-06
**Scope:** Feature engineering, metrics, encoding, and feature selection chapters cross-referenced against professional courses and reference books.

## Reference Materials Used

| Reference | Abbreviation | Relevance |
|-----------|-------------|-----------|
| Feature Engineering for ML Course (Soledad Galli, 15 sections) | FE-COURSE | Ch8, Ch17 |
| Feature Engineering for Time Series Forecasting Course (12 sections) | TS-FE-COURSE | Ch8 |
| Feature Selection for ML Course (Soledad Galli, 11 sections) | FS-COURSE | Ch25 |
| Python Feature Engineering Cookbook, 3rd Ed | FE-BOOK | Ch8, Ch17 |
| Feature Selection in Machine Learning (book) | FS-BOOK | Ch25 |
| Forecasting: Principles and Practice, 2nd Ed (Hyndman & Athanasopoulos) | FPP | Ch9 |
| Interpretable ML (Molnar) | IML | Ch9 (SHAP context) |

---

## Summary Table

| ID | Chapter | Type | Severity | Finding |
|----|---------|------|----------|---------|
| R1 | Ch9 | Factual Issue | HIGH | sMAPE formula not shown; FPP explicitly recommends *against* sMAPE |
| R2 | Ch9 | Missing Depth | HIGH | No MASE formula or seasonal MASE definition provided |
| R3 | Ch9 | Missing Depth | HIGH | No discussion of proper vs improper scoring rules |
| R4 | Ch17 | Missing Depth | HIGH | Target encoding (mean encoding) absent despite being critical for high-cardinality |
| R5 | Ch17 | Missing Depth | HIGH | Weight of Evidence (WoE) encoding completely absent |
| R6 | Ch8 | Missing Depth | MEDIUM | MICE / IterativeImputer not mentioned as imputation method |
| R7 | Ch8 | Missing Depth | MEDIUM | Missing data mechanisms (MCAR/MAR/MNAR) not discussed |
| R8 | Ch8 | Missing Depth | MEDIUM | Arbitrary value imputation and end-of-tail imputation absent |
| R9 | Ch8 | Missing Depth | MEDIUM | Random sample imputation absent |
| R10 | Ch8 | Missing Depth | MEDIUM | Robust scaling and MaxAbsScaling not mentioned in normalization |
| R11 | Ch8 | Missing Depth | MEDIUM | Variable transformations (log, Box-Cox, Yeo-Johnson) absent from recipe steps |
| R12 | Ch8 | Missing Depth | MEDIUM | Discretization methods (equal-width, equal-freq, k-means, decision tree) absent |
| R13 | Ch8 | Missing Depth | MEDIUM | Outlier engineering (capping/winsorization, trimming) not shown |
| R14 | Ch17 | Missing Depth | MEDIUM | Count/frequency encoding absent |
| R15 | Ch17 | Missing Depth | MEDIUM | Binary encoding absent |
| R16 | Ch17 | Missing Depth | MEDIUM | Probability ratio encoding absent |
| R17 | Ch17 | Factual Issue | LOW | `step_integer()` described as "sorted order" but no discussion of ordinal vs arbitrary mapping |
| R18 | Ch9 | Missing Depth | MEDIUM | No discussion of when MAPE is inappropriate (intermittent demand, near-zero values) |
| R19 | Ch9 | Missing Depth | MEDIUM | Adjusted R-squared mentioned in CLAUDE.md but absent from chapter text |
| R20 | Ch9 | Missing Depth | MEDIUM | MDA (Mean Directional Accuracy) listed in CLAUDE.md but absent from chapter |
| R21 | Ch25 | Missing Depth | MEDIUM | Univariate ROC-AUC / single-feature performance method absent |
| R22 | Ch25 | Missing Depth | MEDIUM | Recursive Feature Addition (RFA) absent despite being in FS-COURSE |
| R23 | Ch25 | Missing Depth | MEDIUM | Spearman/Kendall correlation for feature selection not discussed |
| R24 | Ch25 | Missing Depth | LOW | Feature shuffling as hybrid method not explicitly shown |
| R25 | Ch25 | Missing Depth | LOW | Lasso embedded selection (L1 coefficient shrinkage) not discussed as selection method |
| R26 | Ch25 | Missing Depth | LOW | KDD competition target-mean-as-proxy method absent |
| R27 | Ch8 | Missing Depth | LOW | TS-FE course covers piecewise linear trend and changepoints; textbook only mentions step_detect_regime |
| R28 | Ch8 | Missing Depth | LOW | TS-FE course covers cross-correlation function for lag selection; textbook does not |
| R29 | Ch9 | Enhancement | LOW | No mention of time series cross-validation (rolling origin) for metric evaluation |
| R30 | Ch9 | Enhancement | LOW | Residual diagnostic section could show ACF/PACF plots per FPP Ch3 guidance |
| R31 | Ch17 | Enhancement | LOW | Gap Note already mentions target encoding absence -- could cross-reference FE-COURSE for implementation |

---

## Chapter 8: Feature Engineering with Recipes

### Factual Issues

No factual errors found. The descriptions of step_normalize, step_dummy, step_lag, step_rolling, step_pca, etc. are accurate. The data leakage prevention defaults (closed='left' for rolling, exclude_current=True for expanding) are correctly documented. The step ordering guidance (impute -> encode -> engineer -> filter -> normalize) aligns with FE-COURSE recommendations.

### Missing Theory / Depth

**R6 - MICE / Iterative Imputation (MEDIUM)**
The FE-COURSE dedicates an entire section (Section-07) to multivariate imputation including MICE (IterativeImputer) and KNN imputation. The FE-BOOK Ch1 covers MICE extensively as the gold standard for complex missing data. The textbook Ch8 only covers univariate imputation (median, mean, mode, KNN, bag, linear, roll). While `step_impute_knn` is listed, the more powerful MICE/iterative approach is absent. For datasets where variables are correlated, MICE produces significantly better imputations than univariate methods.

**R7 - Missing Data Mechanisms (MEDIUM)**
The FE-BOOK Ch1 emphasizes that understanding MCAR/MAR/MNAR is "crucial for selecting appropriate handling strategies." The FE-COURSE Section-05 opens with this theory. Ch8 jumps straight to imputation methods without discussing *why* data is missing and how that affects method choice. A brief discussion of missing data mechanisms would help readers choose between mean imputation (adequate for MCAR) and more sophisticated methods (needed for MAR/MNAR).

**R8 - Arbitrary Value and End-of-Tail Imputation (MEDIUM)**
FE-COURSE Section-05 covers arbitrary value imputation (replacing NaN with a value like -999 or 99999) and end-of-tail imputation (replacing with values at distribution extremes). These are common in production ML systems. The textbook's `step_impute_*` inventory does not include these strategies.

**R9 - Random Sample Imputation (MEDIUM)**
FE-COURSE covers random sample imputation (replacing each NaN with a randomly selected observed value), which preserves the original distribution better than mean/median. Not mentioned in Ch8.

**R10 - Robust Scaling and MaxAbsScaling (MEDIUM)**
FE-COURSE Section-18 covers 6 scaling methods: standardization, MinMax, mean normalization, MaxAbsolute, Robust (using median/IQR instead of mean/std), and unit-length scaling. Ch8 only covers step_normalize (standardization), step_range (MinMax), step_center, and step_scale. Robust scaling (which is resistant to outliers) and MaxAbsScaling (which preserves sparsity) are absent. Robust scaling is particularly important when data contains outliers, as standard normalization's mean/std are heavily influenced by extreme values.

**R11 - Variable Transformations (MEDIUM)**
FE-COURSE Section-11 covers log, reciprocal, square root, power, Box-Cox, and Yeo-Johnson transformations. FE-BOOK Ch3 covers these extensively. Ch8 does not mention any mathematical transformations as recipe steps. While py-tidymodels may not have dedicated step classes for these (the user can apply them manually), the absence from Ch8's comprehensive step reference is a gap given how frequently log transforms and Box-Cox are used in practice.

**R12 - Discretization Methods (MEDIUM)**
FE-COURSE Section-12/13 covers equal-width, equal-frequency, arbitrary, k-means, and decision-tree-based discretization. FE-BOOK Ch3 covers these extensively. Ch8 does not mention discretization at all. Discretization is important for creating bins from continuous variables (e.g., age groups, income brackets), particularly for tree-based models and when creating monotonic relationships.

**R13 - Outlier Engineering (MEDIUM)**
FE-COURSE Section-14 covers outlier capping (winsorization), trimming, and arbitrary capping. Ch8 lists `step_outliers` in the complete reference table but provides no usage example or discussion. The FE-COURSE dedicates a full section to this topic.

**R27 - Trend and Changepoint Features (LOW)**
TS-FE-COURSE Section-09 covers piecewise linear trends, changepoint detection, and how tree-based models handle trends differently from linear models. Ch8 mentions `step_detect_regime` in the reference table but does not discuss trend feature engineering concepts from the TS course.

**R28 - Cross-Correlation for Lag Selection (LOW)**
TS-FE-COURSE Section-07 includes cross-correlation function (CCF) notebooks for selecting appropriate lag orders between predictor and target. Ch8 shows `step_lag` with hardcoded lag values but does not discuss how to choose lag orders using ACF/PACF/CCF.

### Enhancement Opportunities

1. **Imputation section could be expanded** with a brief taxonomy: univariate (mean, median, mode, arbitrary) vs. multivariate (KNN, MICE) vs. time-series (forward fill, interpolation, rolling), with guidance on when to use each.

2. **Add a "Variable Transformations" subsection** covering log transforms and Box-Cox/Yeo-Johnson, even if as manual preprocessing before recipe steps. These are foundational FE techniques.

3. **Outlier handling deserves an example**, not just a table entry. FE-COURSE covers IQR-based capping and percentile-based winsorization as standard production techniques.

4. **Time series section could reference ACF/PACF** for lag selection, pointing to Ch9's diagnostic tools or Ch21's time series chapter for how to choose lag orders systematically rather than by guesswork.

---

## Chapter 9: Judging Model Effectiveness

### Factual Issues

**R1 - sMAPE Formula Missing + FPP Recommendation (HIGH)**
Ch9 says SMAPE is "An improved version of MAPE that handles near-zero actuals more gracefully" and recommends it "Forecasting competitions and situations where MAPE is unstable." However:
- No formula for sMAPE is provided (unlike RMSE, MAE, MAPE, R-squared which all have formulas)
- FPP Ch3 **explicitly recommends against sMAPE**: "The sMAPE measure is explicitly not recommended due to instability near zero values." The textbook says the opposite -- that sMAPE "handles near-zero actuals more gracefully." While sMAPE does have a larger denominator that reduces the zero-division issue, Hyndman's recommendation is that MASE is the preferred scale-free metric, not sMAPE. The textbook should at minimum present the formula and note the controversy, and should recommend MASE as the preferred alternative per FPP.

**R2 - MASE Formula and Seasonal Definition (HIGH)**
Ch9 defines MASE as scaling "errors relative to a naive baseline" and shows usage with `mase(actuals, predictions, train=train_y)`, but:
- No formula is provided (unlike other metrics which have LaTeX formulas)
- The seasonal MASE variant (using seasonal naive as denominator for seasonal data) is not mentioned
- FPP provides the precise formula: MASE = mean(|q_j|) where q_j = e_j / (1/(T-1) * sum|y_t - y_{t-1}|) for non-seasonal data, with seasonal naive denominator for seasonal data
- The interpretation "Below 1.0 is better than naive" is correct but incomplete without the formula

### Missing Theory / Depth

**R3 - Proper vs Improper Scoring Rules (HIGH)**
The chapter discusses CRPS and pinball loss as "probabilistic metrics" but does not discuss the concept of proper scoring rules (a scoring rule where the best expected score is achieved by the true distribution) vs. improper scoring rules. This is a fundamental concept in probabilistic forecasting:
- CRPS is a proper scoring rule
- Log loss is a proper scoring rule
- MAPE is not a proper scoring rule (it favors biased forecasts)
- The FPP framework and probability forecasting literature emphasize this distinction

This matters because a proper scoring rule incentivizes honest probability assessments, while improper rules can incentivize hedging or biased forecasts. The CRPS section is the natural place to introduce this concept.

**R18 - MAPE Limitations (MEDIUM)**
Ch9 notes "Be cautious when actuals are near zero (MAPE explodes)" but does not discuss:
- MAPE is asymmetric: it penalizes over-prediction more than under-prediction (since the denominator is the actual value, under-predictions create larger percentages)
- MAPE is undefined when any actual value is exactly zero
- MAPE is inappropriate for intermittent demand series (many zeros)
- FPP recommends MASE over MAPE for exactly these reasons

**R19 - Adjusted R-squared (MEDIUM)**
CLAUDE.md lists "adjusted R-squared" as an available metric in py-yardstick, but Ch9 does not mention it. Adjusted R-squared penalizes model complexity, making it useful for comparing models with different numbers of predictors. This is a standard metric that should appear alongside R-squared.

**R20 - Mean Directional Accuracy (MEDIUM)**
CLAUDE.md lists MDA as an available metric. MDA measures the percentage of times the model correctly predicts the direction of change (up or down). This is important for financial forecasting and trading applications where direction matters more than magnitude. Not mentioned in Ch9.

**R29 - Time Series Cross-Validation for Metrics (LOW)**
FPP Ch3 covers time series cross-validation (rolling origin evaluation) extensively as superior to simple train/test splitting for evaluating forecast accuracy. Ch9 mentions evaluating on test data but does not discuss rolling-origin CV, which is covered later in Ch11/Ch13 for tuning but should be referenced here as the gold standard for forecast evaluation per FPP.

**R30 - ACF/PACF for Residual Diagnostics (LOW)**
FPP Ch3 emphasizes ACF plots of residuals as a core diagnostic tool, along with the Ljung-Box test. Ch9 mentions Durbin-Watson and Ljung-Box for autocorrelation but does not show or reference ACF/PACF residual plots, which py-visualize provides via `plot_acf()` and `plot_pacf()`.

### Enhancement Opportunities

1. **Add sMAPE formula** and note the Hyndman/FPP criticism. Present MASE as the recommended scale-free metric for time series, with sMAPE as a secondary option with known limitations.

2. **Add MASE formula** with both non-seasonal and seasonal variants. This is the most important time series metric and deserves the same treatment as RMSE/MAE.

3. **Add a "Proper Scoring Rules" subsection** in the probabilistic metrics section, explaining why CRPS and log loss are proper while MAPE is not.

4. **Expand the "Choosing the Right Metric" section** to include a decision tree or table mapping data characteristics to recommended metrics (e.g., intermittent demand -> MASE, directional accuracy -> MDA, probabilistic forecasts -> CRPS).

---

## Chapter 17: Encoding Categorical Data

### Factual Issues

**R17 - step_integer() Description (LOW)**
Ch17 states: "`step_integer()` maps categories to integers based on their sorted order. For this to be meaningful, the categories must have a genuine ordering." The FE-COURSE Section-09 distinguishes between:
- **Ordered ordinal encoding**: Assigns integers based on the monotonic relationship between category and target (e.g., by target mean per category)
- **Arbitrary ordinal encoding**: Assigns integers alphabetically or in appearance order

The textbook's description of "sorted order" is ambiguous -- it could mean alphabetical sort (arbitrary) or target-informed sort (monotonic). The FE-COURSE emphasizes that arbitrary integer encoding for nominal variables introduces a false ordinal relationship that can mislead distance-based models. This caveat should be more explicit.

### Missing Theory / Depth

**R4 - Target Encoding / Mean Encoding (HIGH)**
FE-COURSE Section-09 dedicates a full notebook to target mean encoding (replacing each category with the mean of the target variable for that category). The FE-BOOK Ch2 covers it as a key technique. This is one of the most powerful encoding methods for high-cardinality categoricals because:
- It creates a single numeric column (no dimensionality explosion)
- It captures the relationship between category and target directly
- It works well with any model type

Ch17 has a "Gap Note" acknowledging this absence: "py-tidymodels does not currently include target encoding (also called effect encoding or `step_lencode_*` in R's embed package)." However, the Gap Note does not explain the technique or its variants (smoothed target encoding, leave-one-out encoding). Even without an implementation, the textbook should explain the concept, its overfitting risks, and regularization strategies (Bayesian smoothing, cross-validated encoding).

**R5 - Weight of Evidence (WoE) Encoding (HIGH)**
FE-COURSE Section-09 includes a full notebook on Weight of Evidence encoding, which is:
- Standard in credit risk modeling and financial applications
- Defined as WoE = ln(P(Events) / P(Non-Events)) per category
- Naturally handles rare categories (produces finite values)
- Provides interpretable encoding with direct probabilistic meaning

This encoding method is completely absent from Ch17 and is not mentioned anywhere in the textbook. For readers in financial services, this is a critical gap.

**R14 - Count/Frequency Encoding (MEDIUM)**
FE-BOOK Ch2 covers count encoding (replacing categories with their observation count) and frequency encoding (replacing with proportion). FE-COURSE covers these as simple but effective encoding strategies. These are absent from Ch17. Count encoding is particularly useful as a quick baseline encoding that captures category prevalence without target leakage.

**R15 - Binary Encoding (MEDIUM)**
FE-BOOK Ch2 covers binary encoding (representing each category as a binary number, creating log2(k) columns instead of k columns from one-hot). This is a practical middle ground between one-hot (too many columns for high cardinality) and integer encoding (imposes false ordering). Not mentioned in Ch17.

**R16 - Probability Ratio Encoding (MEDIUM)**
FE-BOOK Ch2 covers probability ratio encoding (P(target=1|category) / P(target=0|category)). This is related to WoE but uses a different formulation. Not mentioned in Ch17.

**R31 - Implementation Guidance for Missing Methods (LOW)**
The Gap Note in Ch17 could be expanded to reference the FE-COURSE for implementation patterns. For example, even without native py-tidymodels steps, readers could implement target encoding using pandas groupby + transform, or use the `category_encoders` library (which the FE-COURSE demonstrates).

### Enhancement Opportunities

1. **Add a "Target-Based Encoding Methods" section** covering target mean encoding, WoE, and leave-one-out encoding conceptually, with a note that these require manual implementation or external libraries.

2. **Add count/frequency encoding** as a simple alternative to one-hot for high cardinality. This can be implemented trivially with pandas value_counts().

3. **Add a cardinality decision guide**: Low cardinality (< 10) -> one-hot; moderate (10-50) -> one-hot with step_other or integer; high (50+) -> target encoding, count encoding, or binary encoding. The FE-COURSE provides this kind of decision framework.

4. **Expand ordinal encoding caveats**: Explain that `step_integer()` imposes a linear relationship assumption. For tree-based models this is benign (they can learn any split pattern), but for linear models and SVMs it can introduce bias if the true relationship between ordinal levels and target is not linear.

---

## Chapter 25: Advanced Feature Selection

### Factual Issues

No factual errors found. The filter/wrapper/embedded/hybrid taxonomy is consistent with FS-COURSE and FS-BOOK. The descriptions of Boruta, SHAP, permutation importance, RFE, VIF, and p-value filtering are accurate. The genetic algorithm section correctly describes chromosomes, crossover, mutation, and NSGA-II.

### Missing Theory / Depth

**R21 - Univariate ROC-AUC / Single-Feature Performance (MEDIUM)**
FS-COURSE Section-06 covers "Univariate roc-auc, mse, etc." as a filter method -- evaluating each feature individually by training a simple model on just that feature and measuring ROC-AUC (for classification) or MSE (for regression). This provides a model-performance-based filter that is more informative than correlation or mutual information alone. Ch25 does not mention this approach. It is computationally cheap (one model per feature) and provides directly interpretable results.

**R22 - Recursive Feature Addition (MEDIUM)**
FS-COURSE Section-11 includes Recursive Feature Addition (RFA) as a hybrid method alongside RFE and feature shuffling. RFA starts with zero features and iteratively adds the one that most improves model performance -- essentially the opposite of RFE. Ch25 covers RFE but not RFA. The forward-selection approach (RFA) is sometimes preferred over backward-elimination (RFE) because:
- It starts from a clean slate (no initial multicollinearity)
- It is faster when the optimal subset is small relative to total features
- It naturally produces a ranked ordering of feature importance

**R23 - Spearman/Kendall Correlation for Selection (MEDIUM)**
FS-COURSE Section-04 and FS-BOOK Ch3 discuss Pearson, Spearman, and Kendall correlation for feature selection, emphasizing that:
- Pearson captures only linear relationships
- Spearman captures monotonic relationships (better for ordinal data and nonlinear monotonic patterns)
- Kendall is more robust to outliers and preferred for small samples

Ch25 mentions `step_select_corr` for removing correlated features but does not discuss the choice of correlation metric. For time series data with potentially nonlinear relationships, Spearman or Kendall may be more appropriate than Pearson.

**R24 - Feature Shuffling (LOW)**
FS-COURSE Section-11 covers feature shuffling (permuting a feature and measuring performance drop) as a distinct hybrid method. While Ch25 covers `step_select_permutation`, it does not explicitly discuss the conceptual framework of feature shuffling as separate from sklearn's permutation importance. The FS-COURSE treats these as related but distinct approaches.

**R25 - Lasso / L1 Embedded Selection (LOW)**
FS-COURSE Sections 08-09 cover Lasso (L1 regularization) as an embedded feature selection method -- features whose coefficients shrink to exactly zero are automatically eliminated. Ch25 does not discuss Lasso as a selection strategy, though it is one of the most widely used embedded methods. While py-tidymodels provides `linear_reg(penalty=1.0, mixture=1.0)` for Lasso, the chapter does not connect this to feature selection.

**R26 - KDD Competition Target-Mean Method (LOW)**
FS-COURSE Section-06 covers the target-mean-as-performance-proxy method used in a KDD 2009 competition. This method:
1. Replaces categories with target means
2. Discretizes numerical variables
3. Replaces bins with target means
4. Computes ROC-AUC on these simplified features
5. Ranks features by this proxy metric

This is a practical, competition-proven technique not covered in Ch25.

### Enhancement Opportunities

1. **Add a "Forward Selection / Recursive Feature Addition" subsection** to complement the existing RFE discussion. Present both as directional wrappers: RFE removes from full set, RFA builds from empty set.

2. **Add Lasso as embedded selection** -- even a brief note that setting `mixture=1.0` (L1 penalty) in `linear_reg()` naturally performs feature selection by shrinking coefficients to zero. This connects the model chapter to the selection chapter.

3. **Mention univariate ROC-AUC / single-feature performance** as a quick screening method. It fits naturally in the "Statistical Filter Methods" section alongside VIF and p-value.

4. **Expand correlation discussion** to note that Spearman rank correlation is often preferred over Pearson for feature selection in non-normal or nonlinear data, and for time series data where monotonic relationships are common.

5. **Add a method comparison table** showing which methods handle feature interactions (wrapper/embedded methods do; filter methods do not), which require a model (wrapper/embedded), and typical use cases for each. The FS-COURSE provides this kind of systematic comparison.

---

## Cross-Chapter Observations

### Consistency Between Ch8 and Ch17
Ch8 references encoding in the step reference table and briefly shows `step_dummy` and `step_integer`. Ch17 provides the deep dive. This division is clean and well-structured. However, Ch8's complete step reference table lists 6 encoding steps while Ch17 only discusses 5 of them (step_unknown is covered in Ch17 but step_indicate_na is placed in Ch17 under missingness indicators, which is appropriate).

### Consistency Between Ch8 and Ch25
Ch8 includes a "Feature Selection Steps" subsection and a "Choosing Between Selection Methods" guide. Ch25 is the detailed treatment. The Ch8 guide correctly directs readers to Ch25 for advanced methods. No inconsistencies found.

### Gap: Ch9 Metric Coverage vs CLAUDE.md
CLAUDE.md lists 25 predictive metrics + 4 diagnostic tests. Ch9 explicitly covers: RMSE, MAE, MAPE, SMAPE, R-squared, MASE, AIC, BIC, HQIC, accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, AUC-ROC, log loss, brier score, CRPS, pinball loss, Durbin-Watson, Ljung-Box, Shapiro-Wilk, ADF. This is comprehensive but the following from CLAUDE.md are absent:
- RSE (Residual Standard Error)
- R-squared traditional (vs standard R-squared)
- Adjusted R-squared
- MDA (Mean Directional Accuracy)

### FE-COURSE Coverage Not in Any Chapter
The following FE-COURSE topics are not covered in Ch8 or any other textbook chapter:
- **Section-16: Mixed Variables** (variables containing both strings and numbers)
- **Section-11: Variable Transformation** (log, Box-Cox, Yeo-Johnson as preprocessing)
- **Section-12/13: Discretization** (equal-width, equal-frequency, k-means, decision tree)
- **Section-14: Outlier Engineering** (capping, trimming, winsorization)
- **Section-06/07: Multivariate Imputation** (MICE, KNN as iterative)

These are all standard feature engineering topics covered in professional ML courses. While some may be intentionally out of scope for a tidymodels-focused textbook, the absence of variable transformations and discretization is notable since these are among the most commonly used preprocessing techniques.
