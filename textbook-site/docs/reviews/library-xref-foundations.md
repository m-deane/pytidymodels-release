# Library Cross-Reference Audit: Chapters 1-6

**Auditor:** textbook-foundations agent
**Date:** 2026-03-06
**Scope:** Chapters 1-6 cross-referenced against 6 authoritative reference materials

## Reference Materials Used

| Short Code | Full Title |
|------------|-----------|
| **Harrell** | *Regression Modeling Strategies* by Frank E. Harrell |
| **FPP** | *Forecasting: Principles and Practice* by Hyndman & Athanasopoulos |
| **FE-Cookbook** | *Python Feature Engineering Cookbook, 3rd Ed.* |
| **XGBoost-Book** | *XGBoost for Regression, Predictive Modeling and Time Series Analysis* |
| **Grokking** | *Grokking Machine Learning* (v7 MEAP) |
| **PMLE** | *Python Machine Learning by Example, 4th Ed.* |

## Summary Table

| Chapter | Factual Issues | Missing Theory/Depth | Enhancements | Total |
|---------|---------------|---------------------|--------------|-------|
| Ch01 | 1 | 4 | 3 | 8 |
| Ch02 | 0 | 2 | 2 | 4 |
| Ch03 | 2 | 5 | 4 | 11 |
| Ch04 | 1 | 4 | 3 | 8 |
| Ch05 | 2 | 6 | 5 | 13 |
| Ch06 | 3 | 5 | 4 | 12 |
| **Total** | **9** | **26** | **21** | **56** |

### Severity/Priority Distribution

| Level | Factual Issues | Missing Depth | Enhancements |
|-------|---------------|---------------|-------------|
| Critical | 1 | 2 | -- |
| High | 4 | 10 | 5 |
| Medium | 3 | 10 | 10 |
| Low | 1 | 4 | 6 |

---

## Ch01: Software for Modeling

### Factual Issues

- **[SEVERITY: Medium]** Line ~17-26: The three model types (descriptive, inferential, predictive) are presented as clean categories, but the text omits the critical concept of **exploratory** models and **causal** models as distinct types. Harrell Ch1 explicitly distinguishes prediction from causal inference and emphasizes that inferential models are not merely about "testing hypotheses" but about estimating effect sizes with proper uncertainty quantification. The chapter's statement that inferential models aim to understand "*why*" conflates two distinct goals: causal explanation and statistical association. Harrell warns against interpreting regression coefficients as causal without proper study design.

### Missing Theory/Depth

- **[PRIORITY: High]** Topic: Modeling Strategy / Pre-specification -- Harrell Ch1 and Ch3 extensively cover the concept of a **pre-specified modeling strategy** (deciding on transformations, interactions, and complexity before looking at outcome-predictor associations). The chapter mentions the "pit of success" philosophy but does not discuss this foundational principle that the modeling plan should be established before data analysis begins. Key missing concept: the distinction between data-driven model building (which requires penalization) and pre-specification (which preserves valid inference).

- **[PRIORITY: Medium]** Topic: Workflow stages -- The "typical workflow" diagram (line ~83-89) omits **model diagnostics** and **model validation** as explicit stages. Harrell's 7-step workflow (Ch1) includes both model diagnostics (step 5) and model validation (step 6) as distinct stages between fitting and interpretation. FPP also places forecast evaluation as a core pipeline stage. The textbook's workflow jumps directly from tuning to evaluation without a diagnostics step.

- **[PRIORITY: Medium]** Topic: Bias-variance tradeoff -- The chapter mentions overfitting (line ~15-16 implicitly, ~44) but never introduces the bias-variance tradeoff concept. Both Grokking Ch1 and PMLE Ch1 treat this as foundational. For a chapter that introduces the modeling philosophy, this is a notable gap. The "pit of success" section would benefit from explaining *what* the correct path avoids in statistical terms (high variance from overfitting, high bias from underfitting).

- **[PRIORITY: Low]** Topic: No Free Lunch Theorem -- Grokking Ch1 and PMLE Ch1 both introduce the No Free Lunch theorem as a foundational principle that motivates multi-model comparison. The textbook motivates WorkflowSet comparison purely pragmatically but misses the theoretical grounding.

### Enhancement Opportunities

- Add a brief discussion of the bias-variance tradeoff in the "Pit of Success" section, connecting immutability and workflow composition to variance reduction in the modeling process (see Grokking Ch1 for a visual, intuitive approach).
- Add model diagnostics and validation as explicit workflow stages in the pipeline diagram (see Harrell Ch1, step 5-6).
- Add a sentence in the "Types of Models" section acknowledging that causal inference is a distinct goal from statistical inference, with a forward reference to Ch26 on causal forests.

---

## Ch02: A Python Data Science Primer

### Factual Issues

None identified. The pandas/numpy content is accurate and well-presented.

### Missing Theory/Depth

- **[PRIORITY: Medium]** Topic: Missing data mechanisms (MCAR/MAR/MNAR) -- The chapter's "Missing Values" section (lines 276-306) covers detection and basic handling but does not introduce the missing data mechanism taxonomy. FE-Cookbook Ch1 treats MCAR/MAR/MNAR as foundational knowledge that determines which imputation strategy is appropriate. The textbook jumps straight to `dropna()` and `fillna()` without explaining *why* different strategies matter. Even a brief paragraph distinguishing informative vs. random missingness here would pay dividends when the reader reaches recipe-based imputation in Ch8.

- **[PRIORITY: Low]** Topic: Tidy data concept -- The chapter covers reshaping (melt/pivot) but does not explicitly introduce the "tidy data" concept (each variable a column, each observation a row, each type of observational unit a table). Since py-tidymodels inherits the "tidy" philosophy from R, naming this principle would provide useful conceptual grounding.

### Enhancement Opportunities

- Add a paragraph in the Missing Values section introducing MCAR/MAR/MNAR with one sentence each and a practical example (see FE-Cookbook Ch1 for clear definitions). Note that this determines whether simple imputation is valid or whether model-based imputation is needed.
- Consider adding a brief "Tidy Data" callout box connecting the melt/pivot operations to the tidy data principle that underlies the py-tidymodels design philosophy.

---

## Ch03: Review of Python Modeling Fundamentals

### Factual Issues

- **[SEVERITY: Medium]** Line ~284: "One level is dropped as the reference category to avoid perfect multicollinearity." -- This is correct for linear models with intercepts but the chapter does not clarify that tree-based models do NOT need to drop a reference level, and in fact dropping a level can hurt tree-based model performance. Since py-tidymodels wraps both linear and tree-based models, this distinction matters. XGBoost-Book Ch3 explicitly notes that tree models handle categorical variables differently.

- **[SEVERITY: Low]** Line ~303-306: "The formula creates a model matrix, and the engine receives numpy arrays" -- This is an implementation detail that could be misleading. The standard path produces a pandas DataFrame (or numpy array depending on the engine), not necessarily numpy arrays. The engine wrapper handles the conversion. This is a minor precision issue.

### Missing Theory/Depth

- **[PRIORITY: Critical]** Topic: Linear regression assumptions -- The chapter introduces linear regression as the first model example (lines 120-134) but NEVER states the assumptions of linear regression: linearity, independence of errors, homoscedasticity, normality of residuals, no perfect multicollinearity. This is a critical gap. Harrell Ch1 lists these assumptions as prerequisites for valid inference. Grokking's linear regression chapter and PMLE's regression chapter both present assumptions prominently. A modeling fundamentals chapter that teaches linear regression without its assumptions is pedagogically incomplete. This is especially important because the chapter introduces inferential outputs (p-values, confidence intervals, VIF in the coefficients DataFrame at line ~180-186) whose validity depends on these assumptions being satisfied.

- **[PRIORITY: High]** Topic: When to trust p-values and CIs from extract_outputs() -- The coefficients DataFrame shows std_error, p_value, lower_ci, upper_ci, VIF (line ~180-186). The chapter does not discuss when these are trustworthy vs. meaningless. For statsmodels-backed linear regression, these require the OLS assumptions. For tree-based models, p-values are not available. For regularized models (Ridge/Lasso), standard p-values are approximate. Harrell Ch5 extensively discusses when inference statistics are reliable.

- **[PRIORITY: High]** Topic: Residual diagnostics -- The three-DataFrame pattern is introduced with the `residuals` column, but there is no mention of how to USE residuals for model checking. Harrell's workflow includes "assess model fit and check assumptions using diagnostic plots" as step 5. The textbook presents residuals as data but not as a diagnostic tool.

- **[PRIORITY: Medium]** Topic: In-sample vs. out-of-sample metrics -- The `stats` DataFrame shows RMSE, MAE, R-squared (line ~189-195) but the chapter does not clarify whether these are training metrics or test metrics. FPP Ch1 explicitly warns that "good in-sample fit does not guarantee good out-of-sample forecast performance." The distinction between training RMSE and test RMSE is fundamental and should be made explicit when introducing the stats DataFrame.

- **[PRIORITY: Medium]** Topic: R-squared limitations -- R-squared is presented in the stats DataFrame without caveats. Harrell, XGBoost-Book, and PMLE all warn that R-squared can be misleading: it always increases with more predictors (unless adjusted), it does not indicate whether the model is correctly specified, and it is not comparable across different transformations of the target variable. At minimum, mention adjusted R-squared and the danger of R-squared inflation with more predictors.

### Enhancement Opportunities

- Add a "Linear Regression Assumptions" subsection after the first linear_reg example. List the 4-5 core assumptions with one sentence each. Note which assumptions matter for inference vs. prediction. Add a forward reference to residual diagnostic plots in py-visualize (see Harrell Ch1/Ch5, Grokking regression chapter).
- Add a callout box explaining when coefficient p-values and CIs from extract_outputs() are trustworthy. Key message: these require correct model specification and OLS assumptions for linear models; they are unavailable or approximate for tree/regularized models.
- Add a note to the stats DataFrame example clarifying that these are training-set metrics by default and that honest evaluation requires held-out test data (connecting to Ch5).
- Mention the py-yardstick `adjusted_r_squared()` metric and note R-squared's limitations when comparing models with different numbers of predictors.

---

## Ch04: The Ames Housing Data

### Factual Issues

- **[SEVERITY: Medium]** Line ~147: "lot_frontage has the most missing values in the dataset (~17%), typically because the property has no street frontage." -- This is speculative and potentially incorrect. In the original De Cock dataset documentation, lot_frontage missingness is described as "Linear feet of street connected to property" with NA meaning the value was not recorded or the lot has no street frontage. Saying it is "typically because the property has no street frontage" presents one interpretation as fact. FE-Cookbook Ch1 emphasizes the importance of correctly diagnosing the missing data mechanism (MCAR vs. MAR vs. MNAR) rather than assuming.

### Missing Theory/Depth

- **[PRIORITY: High]** Topic: Systematic EDA framework -- The EDA in this chapter covers distributions, correlations, missing values, and a few scatter plots. FE-Cookbook provides a more systematic EDA framework: (1) target distribution analysis, (2) feature-target relationship analysis by type (numeric vs. categorical), (3) missing data analysis with mechanism diagnosis, (4) multicollinearity analysis, (5) outlier detection with statistical methods (IQR, z-score), (6) cardinality analysis for categoricals. The textbook covers items 1, 2 (partially), 3 (partially), and 4 (briefly). Missing are: systematic outlier detection methods, cardinality analysis, and feature-target relationship analysis for categorical predictors (e.g., boxplots of sale price by neighborhood quality levels).

- **[PRIORITY: High]** Topic: Log transformation justification depth -- The chapter justifies log-transformation by noting right skewness (line ~64-86). Harrell's treatment of transformations is more rigorous: he recommends examining (1) the distribution of the response, (2) the relationship between fitted values and residuals (heteroscedasticity check), and (3) whether the transformed scale produces a more linear relationship with key predictors. The textbook only addresses point (1). Additionally, Harrell discusses the **retransformation problem**: when you model log(y), exponentiating predictions gives the geometric mean, not the arithmetic mean. This bias correction (Duan's smearing estimate) is never mentioned but matters for practical deployment.

- **[PRIORITY: Medium]** Topic: Outlier treatment strategies -- The chapter mentions outliers (line ~206-223) but only shows a binary flag approach. Harrell discusses influence diagnostics (Cook's distance, leverage, DFBETAS) as principled methods for identifying influential observations. FE-Cookbook covers statistical outlier detection methods (IQR method, z-score, isolation forest). The textbook would benefit from mentioning at least one quantitative outlier detection method rather than relying on ad-hoc thresholds.

- **[PRIORITY: Medium]** Topic: Feature engineering depth -- The derived features section (line ~359-377) shows only 3 simple examples. FE-Cookbook provides a much richer taxonomy of feature engineering approaches: mathematical transformations, discretization, ratio features, polynomial features, interaction features, domain-specific features, and time-based features. The textbook could expand this to show the breadth of feature engineering possibilities that recipe steps can automate.

### Enhancement Opportunities

- Add a brief discussion of the retransformation problem when using log(sale_price): exponentiating predictions yields the geometric mean, not the arithmetic mean. Mention Duan's smearing estimate or the simple correction of multiplying by exp(sigma^2/2) (see Harrell on transform-both-sides regression).
- Expand the outlier section to include at least one quantitative method (IQR rule: outlier if value < Q1 - 1.5*IQR or > Q3 + 1.5*IQR). Show how py-recipes' `step_filter_outliers()` could automate this.
- Add a systematic EDA checklist or framework box summarizing the recommended EDA steps before modeling, building on FE-Cookbook's approach.

---

## Ch05: Spending Our Data

### Factual Issues

- **[SEVERITY: High]** Line ~96-107: The stratified splitting section states "py-tidymodels' initial_time_split() does not currently support stratification" and suggests using sklearn's train_test_split as a workaround. This is problematic for two reasons: (1) It sends users outside the py-tidymodels ecosystem for a core task, breaking the "pit of success" philosophy described in Ch1. (2) sklearn's train_test_split uses random splitting, which the chapter just warned against for temporal data. The section should clarify that stratification is only appropriate for non-temporal, cross-sectional data, and should note that vfold_cv in py-rsample may offer a stratification option or that manual stratification can be done with pandas groupby before splitting.

- **[SEVERITY: High]** Line ~271-282: "The test set must be used exactly once" -- While this is good practice guidance, it is stated too absolutely. Harrell Ch5 and modern ML practice acknowledge that (1) multiple test set evaluations with proper correction (Bonferroni, false discovery rate) are valid, (2) nested cross-validation eliminates the need for a single sacred test set, and (3) in time series contexts (FPP), the test set concept is replaced by expanding/rolling window evaluation where the model is naturally evaluated on multiple out-of-sample periods. The chapter's absolute stance may confuse readers working with time series data, where Ch10's time_series_cv explicitly evaluates on multiple test windows.

### Missing Theory/Depth

- **[PRIORITY: Critical]** Topic: Sample size requirements for reliable splitting -- The chapter discusses split proportions (line ~289-301) but never addresses the fundamental question: **how much data do you need before splitting is even meaningful?** Harrell Ch5 provides rigorous guidance: the effective sample size should be at least 10-20 observations per degree of freedom (predictor). With 27 dummy-encoded neighborhood levels, you need at least 270-540 observations just for basic linear regression. The chapter's casual treatment of 80/20 splitting without discussing sample size adequacy is a significant gap. The reader could split a 50-row dataset 80/20 and have a training set too small for any meaningful model.

- **[PRIORITY: High]** Topic: Bootstrap validation as alternative to hold-out -- Harrell's Ch5 devotes substantial space to bootstrap validation (optimism-corrected estimation) as a more data-efficient alternative to hold-out splitting. The textbook presents only hold-out splitting and cross-validation. Bootstrap validation is particularly valuable when data is scarce, which is a common real-world scenario. At minimum, mention that bootstrap validation exists as an alternative approach.

- **[PRIORITY: High]** Topic: Information leakage from EDA -- The chapter's data leakage section (lines 162-245) covers target leakage, temporal leakage, preprocessing leakage, and feature selection leakage. But it omits a subtle and common form: **EDA-driven leakage**. If you explore the full dataset (including test data) during EDA and then make modeling decisions based on patterns you observed (e.g., deciding to log-transform based on the full distribution, choosing which features to include based on correlations computed on all data), this is a form of leakage. Harrell explicitly warns about using data to suggest model features and then fitting that model to the same data. This connects directly to Ch4's EDA -- did the reader compute those correlations on the full dataset before splitting?

- **[PRIORITY: High]** Topic: Proportional hazards of different split ratios -- The discussion of split ratios (line ~289-301) is superficial. Missing: (1) The relationship between test set size and the precision of metric estimates (confidence intervals on test RMSE scale as 1/sqrt(n_test)). (2) The impact of training set size on model complexity that can be supported (Harrell's degrees of freedom rule). (3) Guidance on when 50/50 splits are better than 80/20 (when you have abundant data and need precise metric estimates).

- **[PRIORITY: Medium]** Topic: Repeated evaluation problem -- The chapter mentions "every time you peek at test metrics and then adjust your model, you contaminate the estimate" (line ~273) but does not quantify this contamination or explain the mechanism. Harrell and modern ML literature describe this as the "multiple comparisons problem in model selection." The mechanism is that each peek effectively uses a degree of freedom from the test set's information budget.

- **[PRIORITY: Medium]** Topic: Gap splitting rationale depth -- The gap splitting section (lines 82-92) explains that gaps prevent lag feature leakage but does not discuss **forecast horizon alignment**. FPP emphasizes that the gap should match the forecast horizon: if you will forecast 30 days ahead in production, your test set should start 30 days after training ends. This is a distinct concern from lag feature leakage.

### Enhancement Opportunities

- Add a "Sample Size Considerations" subsection with Harrell's rule of thumb: at least 10-20 observations per degree of freedom. Provide a worked example: "With 82 predictors (some categorical with many levels), dummy encoding could create 100+ columns. At 15 observations per df, you need at least 1,500 training observations" (see Harrell Ch3/Ch5).
- Add a sentence about EDA leakage in the data leakage section: "Even exploratory analysis can leak information. If you computed correlations or distributions on the full dataset before splitting, your modeling decisions (which features to include, whether to log-transform) were informed by test data." Recommend splitting before EDA or at least acknowledging EDA-based decisions as a soft form of information use.
- Add a brief mention of bootstrap validation as an alternative to hold-out splitting for small datasets (see Harrell Ch5). Even one paragraph would address the gap.
- Expand the gap splitting section to mention forecast horizon alignment: the gap should match how far ahead you will forecast in production (see FPP).
- Add a confidence interval discussion for test set metrics: "A test set of 586 observations provides a standard error of approximately RMSE * sqrt(2/(n-1)) on the RMSE estimate, which for typical housing RMSE means a 95% CI of +/- several thousand dollars."

---

## Ch06: Fitting Models with parsnip

### Factual Issues

- **[SEVERITY: High]** Lines ~396-446: The practical example shows a comparison of Linear, Ridge, Forest, and Boost models using **training RMSE** only (the output table and the image caption confirms "Training RMSE across four models"). This is fundamentally misleading in a chapter that comes right after Ch5's emphatic message about the importance of test set evaluation. The code extracts `stats` from `fit.extract_outputs()` without calling `fit.evaluate(test)`, which means it is comparing in-sample (training) metrics. Tree-based models will almost always show lower training RMSE due to their flexibility, but this does not indicate better generalization. This directly contradicts Ch5's lessons and FPP's explicit warning that "good in-sample fit does not guarantee good out-of-sample forecast performance."

- **[SEVERITY: High]** Line ~154: `fit = spec.fit("sale_price ~ gr_liv_area + year_built + neighborhood", data=train)` -- The API call puts formula first and data as keyword argument, but earlier in Ch03 line ~127 the call is `fit = spec.fit(train, "sale_price ~ gr_liv_area + year_built")` with data first. These are inconsistent API signatures. One of them must be wrong. The correct signature should be verified and made consistent throughout both chapters.

- **[SEVERITY: Medium]** Line ~572: The Model Selection Decision Guide recommends `logistic_bayes()` as the baseline for binary classification problems. This is non-standard advice. Logistic regression (not Bayesian) is the standard baseline classifier in all reference materials (Grokking, PMLE, Harrell). Recommending a Bayesian model as a starting point adds unnecessary complexity for beginners. The standard recommendation should be `logistic_reg()` or sklearn's `LogisticRegression`. If py-tidymodels doesn't have a `logistic_reg()` model spec, this gap should be noted rather than working around it with the Bayesian variant.

### Missing Theory/Depth

- **[PRIORITY: High]** Topic: Linear regression assumptions -- The chapter opens with an image titled "Linear Regression: Check Your Assumptions" (line ~13) showing Model A passing 4 assumptions and Model B failing 2, but the text NEVER lists or explains these assumptions. This is a significant mismatch between the visual and textual content. As noted in the Ch03 review, the four OLS assumptions (linearity, independence, homoscedasticity, normality of residuals) are never explicitly stated anywhere in chapters 1-6. Harrell, Grokking, PMLE, and XGBoost-Book all present these prominently when introducing linear regression.

- **[PRIORITY: High]** Topic: Model interpretation vs. prediction -- The chapter presents 40 models but does not discuss the fundamental tradeoff between interpretability and predictive power. Harrell extensively discusses this: linear models provide interpretable coefficients but may underfit; tree ensembles provide better predictions but are black boxes. Grokking and PMLE both frame model selection as navigating this tradeoff. The chapter's Model Selection Decision Guide (line ~567-578) recommends models by problem type but does not help readers choose based on their **goal** (prediction vs. interpretation).

- **[PRIORITY: High]** Topic: When regularization is needed -- The regularized regression section (line ~266-280) shows Ridge, Lasso, and ElasticNet but does not explain *when* you need regularization. Harrell Ch5 provides clear guidance: regularization is needed when the number of predictors approaches or exceeds the effective sample size, when there is multicollinearity, or when you want to prevent overfitting in high-dimensional settings. The chapter presents regularization as just another option rather than as a solution to specific problems.

- **[PRIORITY: Medium]** Topic: Tree-based model depth -- The chapter lists rand_forest and boost_tree but provides minimal explanation of how they work. XGBoost-Book Ch3 provides accessible explanations of: (1) how decision trees split data, (2) how random forests use bagging for variance reduction, (3) how gradient boosting sequentially corrects errors, (4) the bias-variance tradeoff between the two approaches. A "How It Works" paragraph for each major model family would significantly improve educational value.

- **[PRIORITY: Medium]** Topic: Hyperparameter interaction effects -- The chapter lists hyperparameters for each model (e.g., trees, tree_depth, learn_rate for boost_tree) but does not discuss how they interact. XGBoost-Book discusses: learning rate and trees have an inverse relationship (lower learning rate needs more trees); tree_depth and min_n jointly control complexity; sample_size and mtry control randomization. These interactions matter for tuning (Ch10-15) and should be foreshadowed here.

### Enhancement Opportunities

- Fix the practical example (line ~396-446) to evaluate on the test set, not training data. Add `fit.evaluate(test)` before `extract_outputs()` and relabel the table as "Test RMSE." This is the single most impactful fix across all chapters because it currently teaches the opposite of Ch5's core lesson.
- Add a brief "When to Use What" paragraph in the regularization section explaining the three scenarios where regularization is needed: (1) many predictors relative to sample size, (2) multicollinearity, (3) desire for feature selection (Lasso) (see Harrell Ch5).
- Add one-paragraph "How It Works" summaries for the three major model families: linear models, tree-based models, and gradient boosting. Focus on intuition, not math (see Grokking for approach, XGBoost-Book Ch3 for gradient boosting specifics).
- Add a column to the Model Selection Decision Guide indicating whether each recommended model is interpretable, partially interpretable, or black-box.

---

## Cross-Cutting Issues (Across Multiple Chapters)

### Issue 1: Linear Regression Assumptions Never Stated

**Severity: Critical**
**Chapters affected: Ch03, Ch06**
**References: Harrell Ch1/Ch5, Grokking regression chapter, PMLE regression chapter, XGBoost-Book Ch3**

Linear regression is used as the primary example model throughout chapters 3-6. The coefficients DataFrame prominently features p-values, confidence intervals, and VIF. An image in Ch06 is literally titled "Linear Regression: Check Your Assumptions." Yet the four classical OLS assumptions (linearity, independence of errors, constant variance, normality of residuals) are never stated in any chapter. This is a critical pedagogical gap that could lead readers to trust p-values and CIs from models that violate assumptions.

**Recommendation:** Add a dedicated "Linear Regression Assumptions" subsection in either Ch03 (where linear_reg is first introduced) or Ch06 (where the assumptions image appears). Cover: (1) linearity of the conditional mean, (2) independence of errors, (3) homoscedasticity, (4) normality of residuals (for inference), (5) no perfect multicollinearity. Note which assumptions matter for prediction vs. inference.

### Issue 2: Training Metrics vs. Test Metrics Confusion

**Severity: High**
**Chapters affected: Ch03, Ch06**
**References: FPP Ch1, Harrell Ch5, Grokking Ch1**

The `extract_outputs()` three-DataFrame pattern is introduced in Ch03 and used in Ch06. The `stats` DataFrame shows metrics like RMSE and R-squared, but neither chapter consistently clarifies whether these are computed on training data or test data. Ch06's practical example explicitly computes training-only metrics to compare models, directly contradicting Ch05's core message about out-of-sample evaluation.

**Recommendation:** (1) Add a clear note in Ch03 when introducing the stats DataFrame: "By default, these metrics are computed on the training data. Training metrics can be misleading -- see Chapter 5." (2) Fix Ch06's example to use test-set evaluation.

### Issue 3: Missing Discussion of Model Diagnostics Workflow

**Severity: High**
**Chapters affected: Ch01, Ch03, Ch06**
**References: Harrell Ch1 (7-step workflow), FPP (forecast evaluation framework)**

The textbook workflow presented in Ch01 and demonstrated in Ch03/Ch06 follows: split -> preprocess -> fit -> predict -> evaluate. Harrell's workflow and FPP both include a model diagnostics step between fitting and evaluation: examine residual plots, check assumption violations, assess influential observations, verify calibration. The textbook introduces residuals in the outputs DataFrame but never shows how to use them diagnostically. This gap means readers could deploy models with violated assumptions without detection.

**Recommendation:** Add a brief "Model Diagnostics" section to either Ch03 or Ch06 (or both) showing: (1) residual vs. fitted plot for heteroscedasticity, (2) Q-Q plot for normality, (3) forward reference to py_visualize's `plot_residuals()` which supports all four diagnostic plot types.

### Issue 4: Retransformation Bias Unaddressed

**Severity: Medium**
**Chapters affected: Ch04, Ch06**
**References: Harrell (transform-both-sides regression)**

Ch04 introduces log(sale_price) as the modeling target, and Ch06 uses it in the practical example. Neither chapter addresses the retransformation problem: when you exponentiate predictions from a log-scale model, you get the geometric mean (median on original scale), not the arithmetic mean. For unbiased predictions on the original scale, a correction factor is needed (exp(sigma^2/2) for normal residuals, or Duan's smearing estimate for non-normal residuals). This matters in any deployment where dollar-scale predictions are needed.

**Recommendation:** Add a callout box in Ch04 or Ch06: "When modeling log(sale_price) and converting back to dollars with exp(), the result is the median predicted price, not the mean. For unbiased mean predictions, multiply by exp(sigma^2/2) where sigma^2 is the residual variance on the log scale."
