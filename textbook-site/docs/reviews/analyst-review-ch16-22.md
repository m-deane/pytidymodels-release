# Analyst Review: Chapters 16-22

**Reviewer perspective:** Data analyst with 3+ years of pandas/sklearn experience, first-time py-tidymodels reader.

## Overall Impression

These seven chapters cover a wide arc from feature engineering (Ch 16-17) through interpretability and trust (Ch 18-19) to ensembles, time series, and Bayesian modeling (Ch 20-22). The writing is generally clear and well-structured, with strong code examples that build logically. The strongest chapters (16, 17, 19) feel like natural extensions of earlier material, while the weakest (20, 22) leave gaps in the end-to-end story --- particularly around generating predictions from stacks and understanding when Bayesian modeling is practically worth the overhead. The recently added sections (bagging/boosting in Ch 20, Box-Jenkins in Ch 21, Bayesian workflow sections in Ch 22) are substantively valuable but vary in integration quality.

## Chapter-by-Chapter Review

### Chapter 16: Dimensionality Reduction
**Rating:** A

**Strengths:**
- Opens with a concrete problem statement ("When Dimensions Become a Problem") that motivates the entire chapter before showing any code
- The PCA section is excellent: covers basic usage, scree plots, threshold-based selection, and CV-based tuning of `num_comp`. A reader finishes knowing exactly how to use PCA end-to-end
- The PCA vs. PLS comparison is the highlight --- explaining that PLS maximizes covariance with the outcome while PCA maximizes variance gives the reader a clear mental model for when to use each
- The summary table (Method / Type / Supervised? / Finds) is concise and scannable
- The WorkflowSet comparison example (raw vs PCA vs PLS crossed with LR and RF) is a genuinely useful pattern that teaches both the concept and a practical workflow
- Exercises are well-targeted and would actually teach something (especially #2 and #4)

**Issues:**
- The scree plot section (lines 62-82) drops into raw sklearn code (`from sklearn.decomposition import PCA`) rather than showing how to inspect variance explained from a prepped py-tidymodels recipe. An sklearn-experienced reader would follow this fine, but it breaks the "learn py-tidymodels" framing. Is there a way to extract explained variance from `prepped.bake()` or the step metadata? If so, show that instead.
- ICA section (lines 211-226) is thin. The bullet points list use cases but no code example shows a full workflow or explains how to interpret ICA components. A reader would not know how to evaluate whether ICA helped.
- Kernel PCA section (lines 228-240) is similarly skeletal. No discussion of kernel choice (RBF vs polynomial vs sigmoid), no guidance on when the computational cost is worth it, no comparison with standard PCA on actual data.
- The Gap Note about UMAP (line 279) is honest and appropriate, but a sentence about `umap-learn` as a manual workaround would be more helpful.

**Suggestions:**
- Add a 2-line note after the sklearn scree plot code showing the py-tidymodels way to inspect PCA variance (if available), or explicitly state "py-tidymodels does not currently expose per-component variance; use sklearn directly for this diagnostic step"
- Expand the ICA section by at least one paragraph: when would a data analyst actually reach for ICA over PCA? Give a concrete example (e.g., "ICA on financial factor returns where you suspect independent driving factors")
- Add a `kernel` parameter example to step_kpca, even if brief: `.step_kpca(all_numeric_predictors(), num_comp=3, kernel="rbf")`


### Chapter 17: Encoding Categorical Data
**Rating:** A

**Strengths:**
- The step ordering guidance (step_other -> step_novel -> step_integer -> step_dummy -> step_normalize) is the single most practically useful piece of advice in these seven chapters. It directly prevents common mistakes
- `step_novel()` is explained with a real failure scenario ("training data has red/blue/green, new data has purple") that would resonate with anyone who has deployed a model
- The `step_unknown()` vs `step_novel()` distinction table (lines 136-140) is crystal clear
- `step_indicate_na()` section is a nice inclusion --- the insight that missingness itself can be predictive is often overlooked
- The "Encoding and Tree-Based Models" section (lines 220-228) gives nuanced, practical advice (CatBoost handles strings natively, XGBoost/LightGBM prefer numeric)
- The complete encoding pipeline (lines 182-218) ties everything together with realistic data and sensible ordering

**Issues:**
- The `one_hot=True` default discussion (lines 43-55) could confuse readers. It says "By default, `step_dummy()` uses `one_hot=True`, which keeps ALL categories." Then later says to set `one_hot=False` for unregularized linear models. A reader might not know whether their model is "regularized" at this point. A brief note like "if you're using `linear_reg()` without penalty, use `one_hot=False`" would help.
- The `step_integer()` section (lines 168-178) does not explain what happens when the alphabetical sort order does not match the logical order. If categories are ["small", "medium", "large"], alphabetical sort gives large=1, medium=2, small=3 --- the reverse of the intended ordering. This is a real gotcha.
- The Gap Note about target encoding (line 230) mentions it would "need to be implemented manually" but gives no guidance on how. Even a 2-line sklearn example (`from sklearn.preprocessing import TargetEncoder`) would be helpful.

**Suggestions:**
- Add a warning after `step_integer()` about alphabetical ordering: "Note: `step_integer()` maps categories to integers in sorted order. For `['small', 'medium', 'large']`, this produces `large=1, medium=2, small=3`. If this is not the desired order, rename categories to sort correctly (e.g., `'1_small', '2_medium', '3_large'`) or use a custom mapping."
- In the `one_hot` discussion, add a one-liner: "If unsure, `one_hot=True` is safer --- most modern models handle multicollinearity."


### Chapter 18: Explaining Models and Predictions
**Rating:** B+

**Strengths:**
- The SHAP value table at the top (lines 28-35) is a perfect pedagogical device --- it demystifies SHAP instantly by showing a concrete decomposition
- The Shapley axioms section (lines 39-48) is well-written and gives the theoretical grounding without being dense. The emphasis on uniqueness ("SHAP is the *unique* attribution method satisfying all four") is compelling
- The five plot types are explained clearly with both code and English descriptions of what each answers
- The "Recipes and SHAP" section (lines 198-220) is valuable --- it warns about a real limitation (SHAP on PCA components is hard to interpret) that many textbooks ignore
- The "Beyond SHAP" section is a welcome addition that broadens the reader's toolkit

**Issues:**
- The "Beyond SHAP" section (lines 270-302) feels somewhat disconnected from the rest of the chapter. The chapter is primarily about py_interpret's `explain()` API, then suddenly pivots to py_story's `ModelStory` class. The reader has not been introduced to py_story yet. A transitional sentence like "These methods are covered in detail in Chapter 29 (Model Storytelling). Here is a brief preview of what is available" would help.
- The `explain()` return format is underspecified. Line 68 says "the returned DataFrame has one row per observation-feature combination" but does not show the actual columns. A reader does not know the column names without running the code. Show an explicit `print(shap_df.columns.tolist())` with example output.
- The correlation warning (line 50) is important but buried in a blockquote. This is one of the most common SHAP pitfalls --- it deserves more prominence, perhaps a dedicated subsection or a worked example showing how correlated features produce unstable SHAP values.
- The complete workflow (lines 226-257) does not show output. Every other chapter shows expected output in comments; this one just calls `.show()` without any indication of what the reader will see.

**Suggestions:**
- Add explicit column listing for `explain()` output: `# Columns: ['variable', 'shap_value', 'feature_value', 'observation_id']` (or whatever the actual columns are)
- Add a transitional sentence at the start of "Beyond SHAP" to frame it as a preview
- In the complete workflow, add at least one inline comment showing expected output shape: `# shap_df shape: (n_observations * n_features, 4)`
- Consider moving the correlation warning to a more prominent position, perhaps with a brief code example showing that removing one of two correlated features changes SHAP values for both


### Chapter 19: When Should You Trust Predictions
**Rating:** A-

**Strengths:**
- The opening scenario (stock 142 units?) is the best motivating example in all seven chapters. It immediately explains why prediction intervals matter in a way that resonates with anyone making business decisions
- The exchangeability assumption section (lines 239-241) is honest and well-explained --- it tells the reader exactly when the coverage guarantee breaks down
- The practical example (lines 190-207) showing how to compute empirical coverage and average width is exactly what an analyst needs to verify that conformal prediction actually works
- The panel data section (lines 224-237) is a nice touch --- connecting conformal prediction to grouped models
- The `compare_conformal()` section gives a clear decision criterion: same coverage + narrower width = better model

**Issues:**
- The chapter never shows a complete end-to-end example that starts from raw data and ends with a decision. The "Practical Example" starts from `wf_fit` with no indication of how it was created. Earlier chapters always show the full pipeline.
- The five methods are listed with complexity notation (O(1), O(K), O(n)) but no runtime guidance. An analyst does not know if O(n) means "2 seconds" or "2 hours" for a dataset of 10,000 rows. A sentence like "For a dataset of 10,000 rows, jackknife+ requires refitting the model 10,000 times --- expect minutes for simple models, hours for complex ones" would calibrate expectations.
- The `alpha` parameter convention could trip up readers. `alpha=0.05` means 95% confidence, which is counterintuitive if you have not encountered this convention. It is mentioned in passing but never explicitly stated as a formula: "confidence level = 1 - alpha."
- The "How It Works" section (lines 30-38) is too brief. Step 1 says "Fit a model on calibration data" but steps 2-3 describe using "held-out calibration data." This conflates two different subsets. Clarify: "Split the training data into a proper training set and a calibration set. Fit the model on the proper training set. Compute residuals on the calibration set."

**Suggestions:**
- Add a "confidence level = 1 - alpha" clarification the first time alpha is introduced
- Add runtime expectations for each method (even rough ones: "seconds/minutes/hours for typical datasets")
- Expand "How It Works" to clearly distinguish the proper training set from the calibration set
- Add a complete example from `initial_time_split()` through `conformal_predict()` to coverage verification


### Chapter 20: Ensembles of Models
**Rating:** B

**Strengths:**
- The bagging and boosting sections are well-written and provide genuine conceptual value. The insight "bagging reduces variance, boosting reduces bias" is stated clearly and would help a reader decide between the two
- The stacking algorithm description (4 steps, lines 53-56) is clear and precise
- The warning about when stacking can hurt (line 196) is practical and honest
- The "When Stacking Helps" vs "provides less benefit" contrast (lines 199-210) gives actionable guidance
- The full stacking workflow with `fitted_models` parameter (lines 218-273) fills what was previously a gap --- showing how to actually generate predictions, not just blend weights

**Issues:**
- The chapter title is "Ensembles of Models" but 80% of the content is about stacking. The bagging and boosting sections (lines 19-43) are brief overviews that do not show how to use bagging or boosting *as ensemble strategies* in py-tidymodels. A reader might think: "OK, bagging is random forest, boosting is XGBoost --- I already know those from earlier chapters. What's new here?" The answer is: stacking is new. The bagging/boosting sections feel like filler to justify the broader title.
- The bagging section (lines 19-31) includes a code snippet `rf = rand_forest(trees=500, mtry=5).set_engine("sklearn")` but does not explain `mtry`. Earlier chapters may have covered this, but a reminder like "mtry controls how many features are randomly considered at each split" would help.
- The `fitted_models` dictionary (lines 254-259) uses workflow IDs like `"y_lr_1"`, `"y_rf_1"`, `"y_xgb_1"`. The naming convention is explained later (line 295) but the reader encounters the IDs first. Move the naming convention explanation before the code.
- There is no comparison of the stacked model's RMSE vs. the best individual model's RMSE. The complete example (lines 149-194) prints individual model RMSE and stacking weights, but never evaluates the stack on test data. The reader cannot tell whether stacking actually helped.
- The `SimpleEnsemble` class mentioned in CLAUDE.md (`SimpleEnsemble.predict()`) is never discussed. If simple averaging is a valid alternative to stacking, mention it.
- The image at line 13 (`ch20-bagging-overview.png`) appears before bagging is discussed. The image at line 15 (`ch20-boosting-overview.png`) appears before boosting is discussed. Both appear under the heading "The Idea Behind Stacking" which is confusing --- the images are about bagging and boosting, not stacking.

**Suggestions:**
- Either rename the chapter to "Model Stacking" and trim bagging/boosting to a single paragraph, or expand bagging/boosting to show how they work as ensemble strategies in py-tidymodels (e.g., `bag_tree()`, manual bagging with different seeds)
- Move the bagging/boosting images to their respective sections, not under "The Idea Behind Stacking"
- Add a test-set RMSE evaluation in the complete stacking example to demonstrate that stacking actually improves predictions
- Explain the workflow ID naming convention before the code that uses it
- Add a brief mention of simple averaging (`SimpleEnsemble`) as a lower-overhead alternative


### Chapter 21: Time Series Forecasting
**Rating:** A-

**Strengths:**
- The dual-path architecture explanation (lines 17-41) is excellent. It clearly explains why time series models need a different path and how the dispatch is automatic. This is the kind of architectural insight that separates a good textbook from documentation
- The model taxonomy is comprehensive: 15 models plus tabular alternatives, with a clear decision guide (lines 419-427) that tells the reader exactly where to start
- The Box-Jenkins methodology note (line 54) is a valuable addition --- ACF/PACF interpretation guidance ("ACF cutting off after lag q suggests MA(q)") is exactly what an analyst needs
- The naive baseline section (lines 159-181) is pedagogically excellent: "any model that cannot beat it is not learning meaningful patterns"
- The MASE metric guidance is repeated in multiple places (lines 180-181, 428), which is appropriate given how important it is
- The complete workflow (lines 337-376) is the best end-to-end example in these seven chapters
- The reference table (lines 382-427) is thorough and well-organized

**Issues:**
- The chapter is long and dense. At ~456 lines it is significantly longer than the others (Ch 16: 305, Ch 17: 256, Ch 18: 329, Ch 19: 283, Ch 20: 328, Ch 22: 380). For an analyst learning time series for the first time, the volume of models could be overwhelming.
- The VARMAX section (lines 133-156) introduces concepts (cointegration, Granger causality) that are not explained. A reader who has never encountered these terms is left behind. Either explain them briefly or point to a reference.
- The `time_series_cv()` parameters (lines 206-216) use string-based time specifications (`"2 years"`, `"3 months"`) but never explain the syntax. What strings are valid? Can you use `"52 weeks"`? `"365 days"`? This is a practical question an analyst would immediately have.
- The data leakage warning (lines 294-295) uses `!!! warning` admonition syntax, which is the only place in these seven chapters that uses this format. All other warnings use `> **Warning:**` blockquote format. This inconsistency suggests the content was added at a different time.
- The cointegration note (line 145) mentions `step_cointegration()` and `step_select_cointegration()` but these have not been introduced and are not explained. A reader would not know what these do.
- The forecast combination paragraph (line 199) is a single sentence that jumps from "M4 competition" to `py_stacks` without transition. It feels dropped in.
- The `exp_smoothing` Important note (line 111) about `None` vs `"none"` is extremely valuable but could easily be missed in a blockquote. This is the kind of API gotcha that deserves bold formatting or a dedicated warning box.

**Suggestions:**
- Consider splitting the model reference table into a separate appendix or reference section, keeping the narrative focused on the 4-5 most important models (ARIMA, Prophet, ETS, naive, arima_boost)
- Add a brief explanation of cointegration and Granger causality (1-2 sentences each) or explicitly mark them as "covered in Chapter X"
- Document the valid time string syntax for `time_series_cv()` or point to where it is documented
- Standardize the warning format: either use `!!! warning` everywhere or `> **Warning:**` everywhere
- Expand the forecast combination paragraph into a proper subsection with a brief example


### Chapter 22: Bayesian Modeling
**Rating:** B+

**Strengths:**
- The opening "Bayesian Perspective" section (lines 20-25) clearly articulates when Bayesian modeling adds value over frequentist approaches
- The prior distribution table (lines 56-67) with syntax examples and use cases is exactly what an analyst needs to get started
- The "Choosing between positive-only priors" paragraph (line 70) is practical guidance rarely found in textbooks
- The convergence diagnostics section (lines 100-137) gives concrete thresholds (Rhat < 1.05, ESS > 100, divergences = 0) and actionable remediation steps
- The `compare_priors()` section (lines 278-324) is well-written and the three-case interpretation framework (all agree / partial agreement / all disagree) is very helpful
- The "When to Go Bayesian" pros/cons list (lines 342-354) is balanced and honest --- it does not oversell Bayesian methods

**Issues:**
- The "Prior Predictive Checks" section (lines 327-329) is a single paragraph that tells the reader to "simulate data from your priors" but does not show how. There is no code. This is a significant gap because prior predictive checks are a fundamental part of the Bayesian workflow.
- The "Posterior Predictive Checks" section (lines 331-333) is similarly thin --- one paragraph, no code example, no visual. It says to use `predict(type='predictive')` and compare to observed data, but does not show the comparison. What would a misspecified model look like?
- The "Model Comparison with LOO-CV and WAIC" section (lines 335-337) is a single paragraph that mentions these tools exist but provides no code, no example, and no interpretation guidance. An analyst would finish this section unable to use either method.
- The `pymc_hierarchical` example (lines 166-178) uses `fit_global()` which has not been introduced in the Bayesian chapter. The reader knows `fit()` and possibly `fit_nested()` from earlier chapters but `fit_global()` is not explained here.
- The complete Bayesian workflow (lines 228-272) uses `initial_time_split()` but Bayesian models are not inherently time-series models. This could confuse readers into thinking Bayesian = time series. Use `initial_split()` instead, or explain why time-based splitting is used.
- The "Dependencies" info box at the top (line 3-4) uses `!!! info` syntax while the rest of the chapter uses `> **Note:**` and `> **Important:**` blockquotes. Same admonition format inconsistency as Ch 21.
- The Bayesian workflow note (line 339) says "Don't treat it as a linear pipeline" but the complete example on lines 228-272 presents it as exactly that --- a linear step-by-step pipeline. This contradiction could confuse readers.

**Suggestions:**
- Add a code example for prior predictive checks: generate predictions with the prior (before fitting), plot the distribution, and show what "too wide" looks like
- Add a code example for posterior predictive checks: generate posterior predictive samples, overlay on observed data histogram, and show what a well-calibrated model looks like vs. a misspecified one
- Add a minimal LOO-CV/WAIC example: fit two models, compute LOO-CV for both, and show how to compare them
- Replace `initial_time_split()` with `initial_split()` in the complete workflow, or add a note explaining the choice
- Explain `fit_global()` when it appears in the hierarchical section, even if briefly: "fit_global() fits a single model pooling all groups, as opposed to fit_nested() which fits separate models per group"


## Cross-Cutting Observations

### Strengths Across All Chapters

1. **Consistent code style**: Every chapter follows the same import pattern, variable naming, and workflow structure. A reader builds muscle memory.
2. **Good use of comparison tables**: Almost every chapter includes a summary comparison table (methods, when to use, trade-offs). These are scannable and useful for reference.
3. **Exercises are well-designed**: They test conceptual understanding (not just "run this code"), and many involve comparing approaches, which builds judgment.
4. **Honest about limitations**: Gap Notes (UMAP, target encoding), limitation sections (SHAP correlation), and "when not to use" guidance (stacking, Bayesian) show the author respects the reader's time.
5. **Forward/backward references**: Chapters link to relevant content elsewhere (Ch 18 -> Ch 25 for SHAP selection, Ch 21 -> Ch 28 for backtesting, Ch 21 -> Ch 31 for financial indicators).

### Weaknesses Across All Chapters

1. **Inconsistent depth on recently added content**: The bagging/boosting sections in Ch 20, the Box-Jenkins note in Ch 21, and the prior/posterior predictive checks in Ch 22 vary from "well-integrated" to "feels like a paragraph was dropped in." The tone is generally consistent, but the depth is uneven.
2. **No output shown for many code examples**: Some examples show expected output in comments; others just call `.show()` or `print()` with no indication of what the reader will see. This is inconsistent and makes the chapters harder to follow without running the code.
3. **Admonition format inconsistency**: Ch 21 uses `!!! warning` MkDocs syntax, Ch 22 uses `!!! info`, while all other chapters use `> **Warning:**` blockquote format. Pick one and standardize.
4. **Missing prerequisite pointers**: Ch 21 introduces cointegration and Granger causality without explanation. Ch 22 uses `fit_global()` without introduction. Ch 18 references py_story without introduction. Readers hitting these for the first time would be lost.
5. **Some sections are too thin to be useful**: ICA (Ch 16), Kernel PCA (Ch 16), Prior Predictive Checks (Ch 22), Posterior Predictive Checks (Ch 22), and LOO-CV/WAIC (Ch 22) are each 1-3 paragraphs with no code. Either expand them to be useful or consolidate them into a "further reading" list.


## Top 10 Improvements (Prioritized)

1. **Ch 22: Add code examples for prior predictive checks, posterior predictive checks, and LOO-CV/WAIC.** These are core Bayesian workflow steps presented as text-only summaries. Without runnable code, the reader cannot actually perform them. This is the largest gap in the seven chapters.

2. **Ch 20: Add test-set evaluation of the stacked model's RMSE vs. individual models.** The chapter teaches how to build a stack but never demonstrates that it actually improves predictions. The payoff is missing.

3. **Ch 20: Move bagging/boosting images to their respective sections.** Currently both images sit under "The Idea Behind Stacking" which is misleading. This is a simple fix that improves flow.

4. **Standardize admonition format across all chapters.** Pick either `!!! warning`/`!!! note`/`!!! info` (MkDocs) or `> **Warning:**`/`> **Note:**` (blockquote) and use it consistently. The current mix suggests content was added at different times.

5. **Ch 21: Document valid time string syntax for `time_series_cv()`.** Readers need to know what strings are accepted (`"2 years"`, `"3 months"`, `"52 weeks"`, etc.). This is a frequently asked API question.

6. **Ch 18: Show the column structure of `explain()` output.** Print `shap_df.columns.tolist()` and show sample rows so readers know the exact return format.

7. **Ch 19: Add runtime expectations for each conformal method.** Even rough guidance ("seconds for split, minutes for cv+, hours for jackknife+ on 10K rows") would help analysts choose the right method.

8. **Ch 17: Add a warning about `step_integer()` alphabetical ordering.** This is a real gotcha that produces silently wrong ordinal encodings. A reader encoding `['small', 'medium', 'large']` will get the reverse of what they expect.

9. **Ch 21: Briefly explain cointegration and Granger causality** where they are referenced, or explicitly state "these concepts are introduced in Chapter X." Do not assume the reader knows these terms.

10. **Ch 16: Expand ICA and Kernel PCA sections** to at least include one parameter example each and a sentence about when an analyst would actually choose them over PCA. Currently they are too thin to guide a decision.
