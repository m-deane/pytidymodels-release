# Library Cross-Reference: Chapters 10-15 (Resampling, Tuning, Screening)

Audited 2026-03-06. Textbook chapters 10-15 cross-referenced against:
- **HPO Course**: Hyperparameter Optimization for Machine Learning (Sections 02-08, 10-12)
- **FPP**: Forecasting: Principles and Practice (Hyndman & Athanasopoulos, 2nd ed.)
- **FWML**: Forecasting with Machine Learning course (Sections 04-05)
- **XGBoost Book**: XGBoost for Regression, Predictive Modeling and Time Series Analysis

---

## A) Factual Errors

### Chapter 10: Resampling for Evaluating Performance

#### A1. LOO CV described as "extremely high variance" (line 59, MEDIUM)

**Textbook says:** "V=n (leave-one-out): Low bias but extremely high variance and computational cost."

**HPO course (Section-04/01-Cross-Validation) shows:** LOO produces `std_test_score = 0.2236` while 5-fold KFold produces `std_test_score = 0.0136`. The LOO std is 16x higher. So the "extremely high variance" claim is factually correct.

**However, the textbook omits the nuance:** LOO has high variance of the *individual fold estimates* (each fold tests on 1 observation, so each estimate is binary-like), but the *mean* estimate has low variance because there are n estimates. The standard error of the mean is `std / sqrt(n)`, which can be small. The HPO course demonstrates this with n=398 producing high per-fold std but a reliable mean. The textbook should clarify that LOO variance refers to per-fold estimates, not necessarily the aggregated mean.

**Status:** Minor inaccuracy in framing. The statement is technically defensible but could mislead readers about whether LOO's mean estimate is unreliable.

#### A2. No factual errors in time series CV description (PASS)

The expanding vs. sliding window description (lines 80-137) aligns with both FPP Chapter 3's "time series cross-validation" (rolling forecasting origin evaluation) and FWML Section 04's backtesting variants. The `cumulative=True/False` parameter correctly maps to expanding/rolling windows.

### Chapter 12: Model Tuning and Overfitting

#### A3. Bias-variance tradeoff description is correct (PASS)

**HPO course (Section-02/01-Response-Surface)** demonstrates the same concept: model performance varies across a hyperparameter response surface, with the goal of finding the minimum. The textbook's polynomial degree illustration (degree 1 = underfit, degree 3 = good, degree 15 = overfit) is a standard, correct framing.

**XGBoost book, Chapter 3** confirms: "As model complexity increases, bias decreases but variance increases. The sweet spot -- where total error is minimized -- is where hyperparameter tuning aims." The textbook aligns.

### Chapter 13: Grid Search

#### A4. `tune_random()` R equivalent claim is slightly misleading (line 131, LOW)

**Textbook says:** "`tune_random()` mirrors the combination of `grid_latin_hypercube(size = 20)` piped into `tune_grid()` in R's tune package."

**Issue:** The R function `grid_latin_hypercube()` produces a *Latin hypercube* sample, which has better space-filling properties than pure random sampling. py-tidymodels' `grid_random()` (which `tune_random()` wraps) generates *uniform random* samples, not Latin hypercube samples. These are different sampling strategies. Latin hypercube ensures each parameter's marginal distribution is uniformly covered; pure random can have clustering.

**Status:** The R equivalence claim overstates the similarity. The textbook should either note that `grid_random()` uses uniform random sampling (not Latin hypercube) or, if the implementation actually does use LHS, correct the description to explicitly say so.

### Chapter 14: Iterative Search

#### A5. Bayesian optimization description is correct (PASS)

The GP surrogate + acquisition function description (lines 30-43) correctly describes: (1) fitting a GP to observed results, (2) using EI/PI/UCB to select next point, (3) sequential iteration. This aligns with HPO Section-06 (Bayesian-Optimization-Demo) which uses `skopt.gp_minimize` with `acq_func="EI"`, showing the same three acquisition functions.

#### A6. Simulated annealing description is correct (PASS)

The algorithm description (lines 108-116) correctly captures: start random, perturb, accept better solutions always, accept worse solutions with probability decreasing with temperature. This is standard SA.

#### A7. Racing methods description is essentially correct (PASS)

ANOVA racing and Bradley-Terry racing descriptions are sound. The burn-in concept, per-fold elimination, and statistical testing are correctly described. No direct HPO course equivalent exists (the HPO course covers successive halving / Hyperband instead of racing), but the textbook's description matches the academic literature on racing.

---

## B) Gaps and Missing Depth

### B1. CRITICAL: No mention of Stratified K-Fold CV (Ch10)

**HPO course (Section-04/01-Cross-Validation)** explicitly teaches `StratifiedKFold` for classification problems, which ensures each fold preserves the class distribution of the original dataset. This is a critical technique for imbalanced datasets.

**Textbook gap:** Chapter 10 covers `vfold_cv` but never mentions stratification. While py-tidymodels focuses on regression, classification is supported (naive_bayes, logistic_bayes), and stratified CV is an important concept even for regression with skewed targets.

**Recommendation:** Add a note in Ch10 about stratified CV for classification tasks and why it matters for imbalanced data.

### B2. CRITICAL: No mention of Nested Cross-Validation (Ch10/Ch12)

**HPO course (Section-04/04-Nested-Cross-Validation)** devotes an entire notebook to nested CV, which addresses the optimistic bias problem: when you use CV both to select hyperparameters AND to estimate generalization error, the estimate is biased optimistically because the same data informs both the model selection and the evaluation.

**The course demonstrates:** Inner CV loop for hyperparameter selection, outer CV loop for unbiased generalization error estimation. The notebook shows that inner loop accuracy (0.955) overestimates compared to outer loop accuracy (0.962 for logistic regression), and the outer loop estimate is closer to the true test set performance.

**Textbook gap:** Chapters 10-13 never mention nested CV. The textbook's workflow is: (1) use CV to tune, (2) select best params, (3) evaluate on held-out test set. This is valid but incomplete -- nested CV is the statistically rigorous alternative when no separate test set is available, or when you want to estimate how well the *entire tuning process* generalizes.

**Recommendation:** Add a section in Ch10 or Ch12 on nested CV with a clear explanation of when it's needed and how it relates to the standard tune-then-test workflow.

### B3. CRITICAL: No mention of Group Cross-Validation (Ch10)

**HPO course (Section-04/03-Group-Cross-Validation)** covers `GroupKFold` and `LeaveOneGroupOut` for data with natural groups (e.g., patients, stores, experiments) where observations within a group are not independent.

**Textbook gap:** Chapter 10's "Nested and Global CV" section (lines 239-265) covers `time_series_nested_cv` and `time_series_global_cv` for panel data, which is related but specific to time series. The more general concept of group-aware CV (ensuring all observations from one group appear in the same fold) is not discussed.

**Recommendation:** Add a brief note in Ch10 about why group-aware CV matters beyond time series (e.g., patient data, store data) and how it prevents data leakage from dependent observations.

### B4. HIGH: No mention of Latin Hypercube Sampling, Sobol Sequences, or Halton Sequences (Ch13)

**HPO course (Section-05)** covers randomized search extensively. The R note in Ch13 mentions `grid_latin_hypercube()` but the textbook never explains *what* Latin hypercube sampling is or why it's superior to uniform random sampling.

**Key concepts missing:**
- **Latin Hypercube Sampling (LHS):** Ensures each parameter's marginal is uniformly covered -- no clustering. For N samples and D dimensions, divides each dimension into N equal intervals and places exactly one sample per interval per dimension.
- **Sobol Sequences:** Quasi-random low-discrepancy sequences that fill space more uniformly than random or LHS. Particularly effective in >5 dimensions.
- **Halton Sequences:** Another quasi-random sequence, simpler than Sobol but can degrade in high dimensions.

**HPO Section-02/02-Low-Effective-Dimension** also covers the concept that for many ML models, only a small number of hyperparameters actually matter ("low effective dimension"). Random search exploits this better than grid search because it samples unique values along each dimension, while grid search wastes evaluations on unimportant dimensions.

**The textbook briefly alludes to this** (Ch13 line 69: "Random grids are more efficient than regular grids in high dimensions... this is a consequence of the curse of dimensionality working in your favor") but doesn't explain the Bergstra & Bengio (2012) result properly.

**Recommendation:** Add a subsection in Ch13 explaining:
1. Why random search beats grid search (Bergstra & Bengio 2012 -- low effective dimensionality)
2. What LHS is and why it's better than pure random
3. Optionally mention Sobol/Halton as advanced alternatives

### B5. HIGH: No mention of TPE (Tree-structured Parzen Estimator) (Ch14)

**HPO course (Section-07/02-TPE-plots-for-slides, 03-TPE-with-CNN)** covers TPE extensively. TPE is the default optimizer in Hyperopt and Optuna -- two of the most popular HPO libraries.

**Key concept:** Instead of modeling p(y|x) directly with a GP (as in standard Bayesian optimization), TPE models p(x|y<y*) and p(x|y>=y*) -- the parameter distributions conditioned on whether the objective is above or below a threshold. This is computationally cheaper than GP-based BO, handles categorical/conditional parameters better, and scales to higher dimensions.

**Textbook gap:** Chapter 14 only covers GP-based Bayesian optimization. TPE is arguably more practically important for ML practitioners since it's the default in Optuna (the most popular HPO library as of 2025).

**Recommendation:** Add TPE as a third SMBO variant in Ch14 alongside GP and mention that it handles categorical/conditional hyperparameters better than GP.

### B6. HIGH: No mention of Successive Halving or Hyperband (Ch14/Ch15)

**HPO course (Section-08)** covers multi-fidelity optimization:
- **Successive Halving:** Start with many configurations on a small budget (subset of data or few epochs). Evaluate all. Discard bottom half. Double budget for survivors. Repeat until one winner remains. Available in sklearn as `HalvingRandomSearchCV` and `HalvingGridSearchCV`.
- **Hyperband:** Runs successive halving with different starting budgets to hedge against the "too aggressive early elimination" problem. Creates multiple "brackets" with varying aggressiveness.

**Textbook gap:** Chapter 14 covers racing methods (which are related -- they also eliminate poor candidates early), but successive halving and Hyperband are missing entirely. These are extremely practical for screening large numbers of configurations cheaply.

**Chapter 15** (Screening Many Models) would benefit enormously from Hyperband, since screening 100+ workflows is exactly the use case where multi-fidelity optimization shines -- evaluate all candidates on 1 CV fold first, eliminate the worst, then evaluate survivors on more folds.

**Recommendation:** Add successive halving/Hyperband to Ch14 as a "multi-fidelity" approach alongside racing. In Ch15, mention Hyperband as a scaling strategy for very large screenings.

### B7. HIGH: No mention of SMAC (Random Forest surrogate) for Bayesian Optimization (Ch14)

**HPO course (Section-07/01-SMAC-Scikit-Optimize-CNN)** demonstrates that GPs are not the only surrogate model for Bayesian optimization. Random Forests can also serve as surrogates (the SMAC approach), with advantages:
- Better handling of categorical/conditional hyperparameters
- Scales better to high dimensions
- Naturally handles discrete parameters

**Textbook gap:** Ch14 presents Bayesian optimization as exclusively GP-based. The "When to Use" section (lines 100-104) correctly notes GP limitations in high dimensions and with categorical parameters but doesn't offer RF surrogates as an alternative.

**Recommendation:** Add a brief note that RF-based surrogates (SMAC) and TPE exist as alternatives to GP for Bayesian optimization, with a table comparing their strengths.

### B8. MEDIUM: Backtesting with gap not covered (Ch10)

**FWML course (Section-04/05-backtesting-with-gap)** covers backtesting with a gap between training and test windows. This is critical when:
- The model uses lag features (the gap prevents the test window from overlapping with the most recent training observations used as lags)
- There's a deployment delay (predictions must be made N steps before they're used)

**Textbook gap:** Ch10's time series CV description covers expanding/sliding windows and skip, but doesn't mention the gap concept.

**Recommendation:** Add a note about gap-based backtesting in Ch10's time series CV section, explaining when it's needed.

### B9. MEDIUM: Backtesting with intermittent refitting not covered (Ch10)

**FWML course (Section-04/04-backtesting-with-intermittent-refitting)** covers refitting the model every N steps rather than every step. This is a practical compromise between:
- **No refit** (fast but model may degrade over time)
- **Refit every step** (accurate but computationally expensive)

**Textbook gap:** Ch10's time series CV section doesn't discuss refit frequency as a design choice.

**Recommendation:** Add a brief note about refit frequency in the time series CV section.

### B10. MEDIUM: No discussion of statistical tests for model comparison (Ch11)

**Academic literature** (not directly in the HPO course, but referenced) covers:
- **Dietterich's 5x2 CV paired t-test:** A specific CV protocol designed for comparing two classifiers, avoiding the inflated Type I error of naive paired t-tests on CV results
- **Corrected repeated k-fold paired t-test (Nadeau & Bengio, 2003):** Accounts for the non-independence of CV fold estimates
- **Wilcoxon signed-rank test:** Non-parametric alternative for comparing two models across folds

**Textbook gap:** Ch11 compares models via overlapping confidence intervals on `autoplot()` (an informal visual test) but never discusses formal statistical tests for whether two models are significantly different.

**Recommendation:** Add a section in Ch11 on formal statistical comparison methods, or at minimum a note that overlapping CI bars are an informal heuristic and that formal tests exist.

### B11. MEDIUM: No mention of response surface concept (Ch12)

**HPO course (Section-02/01-Response-Surface)** explicitly introduces the concept of the hyperparameter response surface -- the function mapping hyperparameter values to performance. The 3D visualization of `(max_depth, n_estimators) -> neg_MSE` makes the tuning problem concrete.

**Textbook gap:** Ch12 discusses bias-variance and overfitting but never names the "response surface" concept. The Ch13 grid search heatmap implicitly shows a response surface slice, but the term and concept are not introduced.

**Recommendation:** Add the response surface concept in Ch12 as motivation for why tuning is a search problem.

### B12. LOW: No mention of custom metrics for tuning (Ch13)

**FWML course (Section-04)** shows how to define custom error metrics for backtesting. The HPO course (Section-03) covers making custom metrics for CV evaluation.

**Textbook gap:** Ch13's `tune_grid()` uses `metric_set(rmse, mae)` but never discusses custom metrics. The textbook's Ch9 covers `metric_set()` composition but doesn't connect it to tuning.

**Recommendation:** Add a brief note in Ch13 that `metric_set()` can include custom metrics for tuning.

### B13. LOW: No mention of Optuna, Hyperopt, or scikit-optimize (Ch14)

**HPO course (Sections 10-12)** dedicates entire sections to these three major HPO libraries. They are the most widely used HPO tools in the Python ecosystem.

**Textbook gap:** Ch14 focuses entirely on py-tidymodels' built-in tuning methods. While this makes sense for a py-tidymodels textbook, a note about ecosystem alternatives would help readers who need more advanced HPO (e.g., conditional search spaces, pruning, distributed tuning).

**Recommendation:** Add a "Beyond py-tidymodels" note at the end of Ch14 mentioning Optuna (TPE + pruning), Hyperopt (TPE), and scikit-optimize (GP/RF) as complementary tools.

---

## C) Enhancement Opportunities

### C1. Ch10: Add LOO and Leave-P-Out as named techniques (MEDIUM)

**HPO course** covers Leave-One-Out and Leave-P-Out as named CV variants with distinct properties. The textbook mentions LOO only parenthetically as "V=n." Naming it explicitly and noting its properties (unbiased but high variance per fold, computationally expensive as O(n) fits) would improve completeness.

### C2. Ch10: Clarify expanding vs. sliding window tradeoffs (HIGH)

**FWML course and FPP** both discuss when to prefer expanding vs. sliding windows:
- **Expanding window:** More training data in later folds, but assumes stationarity across the full history
- **Sliding window:** Fixed training size, better for non-stationary data where old observations may hurt
- **Intermittent refitting:** Practical compromise for deployment

The textbook (Ch10 lines 124-137) shows the code difference but doesn't discuss *when* to prefer one over the other. This is a practical gap.

### C3. Ch11: Add effect size / practical significance discussion (MEDIUM)

The textbook's "Interpreting Overlapping Confidence Intervals" section (Ch11 lines 205-214) correctly advises parsimony when models overlap. But it could be enhanced with:
- The concept of *practical significance* vs. *statistical significance*
- Effect size: even if RMSE differences are statistically significant, are they large enough to matter in practice?
- The one-standard-error rule (already in Ch13's `select_by_one_std_err()`) could be introduced here as a model comparison principle

### C4. Ch12: Add early stopping as a regularization technique (HIGH)

**XGBoost book** and **HPO course** both treat early stopping as a key regularization method for gradient boosting. The idea: monitor validation loss during training and stop when it starts increasing.

Ch12 covers regularization via penalty parameters (penalty, tree_depth, min_n, learn_rate) but omits early stopping entirely. For boosted trees, early stopping is often the most effective regularization technique and is widely used in practice.

**py-tidymodels supports early stopping** via the LightGBM and XGBoost engines' `stop_iter` parameter.

### C5. Ch13: Add visualization of grid vs. random sampling in high dimensions (HIGH)

**HPO course (Section-05)** and the Bergstra & Bengio (2012) paper demonstrate visually why random search beats grid search: in a 2D grid where only one dimension matters, grid search samples only `sqrt(N)` unique values along the important dimension, while random search samples all N unique values.

The textbook's Ch13 includes an image for "regular grid versus random grid" (line 34) but doesn't explain the key insight about effective dimensionality. Adding a brief explanation with a figure would significantly improve understanding.

### C6. Ch14: Add convergence diagnostics for Bayesian optimization (MEDIUM)

**HPO course (Section-06, Section-07)** shows convergence plots (best objective vs. iteration) as a standard diagnostic. The textbook's Ch14 includes a convergence comparison image (line 282) but never discusses:
- How to tell if BO has converged
- When to stop early
- How n_initial affects convergence (too few random starts = poor GP model)

### C7. Ch14: Expand acquisition function discussion (MEDIUM)

The textbook correctly lists EI, PI, and UCB (lines 37-39) but gives one-sentence descriptions. The HPO course (Section-06) provides visual intuition:
- **EI:** Balances exploitation (where mean is good) and exploration (where uncertainty is high). Most commonly used.
- **PI:** Greedy -- only cares about probability of improvement, not magnitude. Can get stuck in local optima.
- **UCB:** Uses `kappa` to control exploration-exploitation. Higher kappa = more exploration. Most interpretable.

Adding 1-2 sentences per acquisition function and noting that EI is the standard default would help practitioners.

### C8. Ch15: Add multi-fidelity screening strategy (HIGH)

Ch15's screening approach evaluates all workflows on full CV folds equally. For very large screenings (50+ workflows), this is wasteful. A multi-fidelity strategy would:
1. Evaluate all 50 workflows on 1 CV fold
2. Eliminate the bottom 50%
3. Evaluate survivors on 2 more folds
4. Eliminate the bottom 50% again
5. Evaluate the top ~12 workflows on all 5 folds

This is essentially successive halving applied to model screening. The HPO course (Section-08) covers this exact idea. It would dramatically reduce computation for the large screenings that Ch15 is about.

### C9. Ch15: Add formula generation cost warnings (LOW)

Ch15's `generate_formula_combinations()` with `predictors=[x1...x20]` and no `max_predictors` limit generates 2^20 - 1 = 1,048,575 formulas. The textbook's exercise mentions the "formula explosion" but the main text doesn't warn about combinatorial blowup. A brief note about expected counts (C(20,1) + C(20,2) + ... + C(20,20) = 2^20 - 1) would help practitioners avoid accidentally generating millions of workflows.

---

## Summary

| Category | Count | Critical | High | Medium | Low |
|----------|-------|----------|------|--------|-----|
| A) Factual Errors | 1 actual issue | 0 | 0 | 1 (A1-LOO framing) | 1 (A4-LHS claim) |
| B) Gaps | 13 | 3 (B1-B3) | 4 (B4-B7) | 4 (B8-B11) | 2 (B12-B13) |
| C) Enhancements | 9 | 0 | 3 (C2,C4,C5,C8) | 4 (C1,C3,C6,C7) | 1 (C9) |

### Priority Actions

**Must-fix (Critical Gaps):**
1. **B2: Add nested CV** -- the textbook's omission of nested CV is the biggest gap relative to the HPO course. This is a foundational concept for rigorous model evaluation.
2. **B1: Add stratified CV** -- important for classification tasks, which py-tidymodels supports.
3. **B3: Add group CV** -- important for panel data beyond just time series.

**Should-fix (High Gaps/Enhancements):**
4. **B4: Add Latin hypercube / quasi-random sampling** to Ch13 random search discussion.
5. **B5: Add TPE** as an alternative to GP-based Bayesian optimization.
6. **B6: Add successive halving / Hyperband** to Ch14 and Ch15.
7. **C4: Add early stopping** as a regularization technique in Ch12.
8. **C8: Add multi-fidelity screening** strategy in Ch15.
9. **C5: Explain why random beats grid** (Bergstra & Bengio effective dimensionality result).

**Nice-to-have (Medium):**
10. B8-B11: Backtesting gaps, statistical comparison tests, response surface concept.
11. C1-C3, C6-C7: Named CV variants, acquisition function details, convergence diagnostics.
