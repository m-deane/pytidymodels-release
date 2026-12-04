# Analyst Review: Chapters 9-15

**Reviewer perspective:** Data analyst with 3+ years of sklearn/pandas experience, new to py-tidymodels. Reading this textbook to learn the framework.

## Overall Impression

These seven chapters form the evaluation-and-tuning arc of the textbook, and the progression from "how do I measure a model" (Ch 9) through "how do I systematically find the best one" (Ch 15) is logical and well-structured. The writing is generally clear and direct, with good use of decision frameworks and practical guidance. The weakest link is the gap between chapters -- several concepts (like the Ames dataset, the `workflow()` builder pattern, and what `extract_outputs()` returns) are used before being properly introduced or linked back to earlier chapters, which would trip up a sequential reader.

## Chapter-by-Chapter Review

### Chapter 9: Judging Model Effectiveness

**Rating:** A-

**Strengths:**
- Excellent decision framework in the "Choosing the Right Metric" section -- practical, scenario-driven, exactly what an analyst needs.
- The "Common Evaluation Pitfalls" section is gold. Every one of these is a mistake I have seen in production code. The log-scale evaluation pitfall (lines 340-354) is especially well explained with the concrete $100k vs $500k example.
- Good callout on SMAPE (line 73) citing Hyndman. This kind of authoritative "actually, don't use this" guidance saves analysts from real mistakes.
- The `metric_set()` explanation is clear: bundle metrics, get a DataFrame. Simple.
- R-squared image with alt-text (line 79) is a smart inclusion -- visual learners need that "patterned residuals" intuition.

**Issues:**
- **Missing setup context (line 380-396):** The practical example uses `ames`, `initial_time_split`, `boost_tree`, and `workflow()` without any setup. Where does `ames` come from? Is it loaded from a CSV? A built-in dataset? A reader hitting this chapter first (plausible if they skip to Part III) would be lost.
- **`extract_outputs()` return value (line 131-132):** The three-tuple return `(outputs, coefficients, stats)` is shown but never explained in this chapter. What are `outputs` and `coefficients`? The reader only sees `stats` printed. This pattern appears again in Ch 13 (line 207) with equally little explanation.
- **Classification metrics feel tacked on (lines 162-218):** The chapter is clearly regression-focused, but then includes a classification section that feels obligatory rather than motivated. There is no classification example, no dataset, and no practical scenario. The code snippets are fragments (`actuals`, `predictions`, `predicted_probabilities`) with no indication of where these come from.
- **Diagnostic tests section is thin (lines 222-252):** Four tests are listed with one-line descriptions but no interpretation guidance. What does a Durbin-Watson of 1.4 mean? What should you *do* if the Shapiro-Wilk test rejects normality? An analyst needs actionable guidance, not just function signatures.
- **MASE needs more context (line 102):** The `train=train_y` parameter is shown but the reader may not know they need to pass the training series. A sentence explaining "the denominator uses in-sample naive forecast errors, so you must provide the training series" would help.

**Suggestions:**
- Add a 3-line setup block at the top of the practical example showing where `ames` comes from and how to load it.
- Add a brief "how to interpret" paragraph to each diagnostic test, or at minimum link to the residual analysis in the visual diagnostics section.
- Either give the classification metrics a real worked example or move them to a dedicated classification chapter.
- Consider a summary table at the end: metric | direction | units | sensitive to outliers? | scale-free? -- this would be a highly referenceable asset.

---

### Chapter 10: Resampling for Evaluating Performance

**Rating:** A

**Strengths:**
- Excellent motivating question: "But how reliable is that number?" (line 18). This is exactly the right framing for an analyst who has only ever done train/test splits.
- The ASCII art CV diagram (lines 103-108) is simple and effective. Combined with the image, the concept is immediately clear.
- The `collect_metrics()` vs `show_best()` distinction (lines 170-203) is well explained with concrete output examples. This is a common source of confusion and the chapter handles it proactively.
- The "maximize defaults to True" warning box (lines 207-216) is perfectly placed and critically important. This is the kind of gotcha that wastes hours of debugging.
- The "Interpreting CV Results" section (lines 289-303) goes beyond mechanics into judgment -- what to do with high variance, what a negative R-squared means. This is mature, practical writing.
- The "Resampling as a Foundation" section (lines 377-381) beautifully ties the chapter forward to the rest of the book.

**Issues:**
- **The Part III introduction (line 3) is only in Chapter 10.** If Chapter 9 is also Part III, it should have the same introduction. If Chapter 9 is Part II, the boundary should be clearer. As written, a reader sees a Part III header suddenly appear in Ch 10 with no explanation of what happened to Part II.
- **Row-Aligned CV section (lines 319-340) is premature.** The reader has not learned about recipes or `step_lag()` or `step_naomit()` yet (those are covered in earlier chapters, but the specific combination of lag-then-naomit is advanced). This section should either be a brief note ("we handle this automatically; see Chapter X for details") or moved later.
- **`time_series_nested_cv` and `time_series_global_cv` (lines 239-266)** are introduced without enough motivation. Why would I use nested vs global? The docstring-style explanation ("per-group CV" vs "folds span all groups") is technically accurate but does not help an analyst decide which to use. A one-sentence scenario for each would help enormously.
- **Missing connection to Chapter 9 metrics.** The chapter uses `metric_set(rmse, mae, r_squared)` but does not reference Chapter 9. A sentence like "Using the `metric_set()` we learned in Chapter 9..." would help the reader feel the progression.

**Suggestions:**
- Clarify the Part III boundary. Either add the Part III introduction to Ch 9 or explicitly mark the boundary.
- Add a one-sentence scenario for nested vs global CV (e.g., "Use nested CV when each store has unique patterns; use global CV when you want a single model that generalizes across stores").
- Move the Row-Aligned CV section to a callout box or brief note, referencing a later chapter for the full explanation.

---

### Chapter 11: Comparing Models with Resampling

**Rating:** B+

**Strengths:**
- The `from_cross()` API is well-demonstrated with multiple input formats (lines 23-73). The progression from simple (list of formulas) to complex (dict of recipes + dict of models) is pedagogically sound.
- The `rank_results()` output example (lines 128-136) with wide-format columns is very helpful -- the reader can see exactly what the output looks like.
- The conformal intervals section (lines 230-251) is a genuinely valuable addition that most textbooks skip. The "narrower intervals are more informative at the same coverage" insight is actionable.
- Good explanation of overlapping confidence intervals (lines 205-214) and the parsimony principle.

**Issues:**
- **The chapter jumps to `WorkflowSet` without adequate bridge from Chapter 10.** Chapter 10 ends with `fit_resamples()` on a single workflow. Chapter 11 opens by introducing `WorkflowSet` as if the reader already knows what it is. A transitional paragraph ("In Chapter 10, we evaluated one workflow. But what if we want to compare several?") would smooth the transition.
- **The `preproc` legacy parameter (lines 65-73) is confusing.** The chapter introduces `formulas=` and `recipes=` as the primary API, then shows `preproc=` as "legacy." An analyst will wonder: should I use this? Is it deprecated? Either drop it or clearly label it as "older API, still supported."
- **No complete runnable example.** The "Complete Comparison Workflow" (lines 159-203) uses `data` but never loads it. Every prior code block also uses undefined variables. An analyst who copies this into a notebook will get NameErrors.
- **Nested/Global fitting section (lines 253-269) feels like an appendix.** It introduces `per_group_prep`, `fit_nested()`, and `fit_global()` with no prior setup of what panel data is or why it requires special treatment. This would be better as a cross-reference to a later chapter.
- **`autoplot()` return type not specified.** Is it a Plotly figure? A matplotlib figure? The text says "Plotly figure" (line 151) but this should be more prominent since the reader needs to know whether to call `.show()` or `plt.show()`.

**Suggestions:**
- Add a bridge paragraph at the start connecting to Chapter 10.
- Either remove the `preproc` legacy API or put it in a clearly marked "Legacy API" callout box.
- Make the complete example truly complete: import the dataset, define train/test, show the full pipeline.
- Move the nested/global section to a brief forward reference or remove it entirely.

---

### Chapter 12: Model Tuning and Overfitting

**Rating:** A-

**Strengths:**
- The bias-variance explanation (lines 13-21) is concise and correct without being dumbed down. The one-sentence definitions of bias and variance are excellent.
- The code example showing overfitting (lines 26-53) is concrete and runnable (modulo the undefined `data`). The train/test RMSE comparison is the exact diagnostic an analyst would use.
- The table of tunable parameters (lines 116-123) is a great quick reference. An analyst can scan this to know which knobs to turn for each model type.
- The regularization section (lines 181-208) clearly explains Ridge vs Lasso vs Elastic Net with code, which is exactly the level of detail needed.
- The tuning workflow summary (lines 212-221) is a clean 6-step roadmap that the reader can bookmark.
- The forward reference to `tune_random()` in the summary (line 233) is helpful -- it tells the reader there is a simpler path coming soon.

**Issues:**
- **Parameter space syntax is not explained well enough (lines 127-149).** The dict-of-dicts format `{"penalty": {"range": (0.001, 1.0), "trans": "log"}}` is introduced but the reader does not know where this dictionary is *used*. It is not connected to `tune_grid()` or any other function call until Chapter 13. The reader is left holding an abstract data structure with no idea what to do with it.
- **The `tune()` function behavior is vague (lines 103-112).** The text says "it tells the tuning functions 'try different values here'" but does not explain how. Is it a sentinel value? A special object? What happens if you accidentally print `spec.penalty` when it is `tune()`? A sentence on the mechanics would help.
- **No mention of which models *cannot* be tuned.** Some models (like `null_model`) have no hyperparameters. A brief note would prevent confusion.
- **The "Evaluating Without Tuning" section (lines 153-179) repeats Chapter 10 material.** `fit_resamples()` was already covered in detail. This section could be shortened to "As we saw in Chapter 10, use `fit_resamples()` to establish a baseline before tuning" with a cross-reference.

**Suggestions:**
- Connect the parameter space dict to a function call, even if just a forward reference: "This `param_info` dictionary will be passed to `tune_grid()` in Chapter 13."
- Add one sentence explaining what `tune()` returns (e.g., "a sentinel object that `tune_grid()` recognizes and replaces with values from the grid").
- Shorten the `fit_resamples()` section with a cross-reference to Chapter 10.

---

### Chapter 13: Grid Search

**Rating:** A

**Strengths:**
- The chapter is excellently structured: build tunable workflow -> generate grid -> run search -> analyze -> finalize. Each step is a clear section with code.
- The `show_best()` output example (lines 150-158) with `.config`, parameter values, and `std_err` is exactly what the reader needs to see.
- The distinction between `select_best()` (returns dict) and `select_by_one_std_err()` (conservative) is well explained. The one-standard-error rule is a best practice that many textbooks skip.
- The `tune_random()` convenience (lines 112-131) is a smart inclusion -- it gives impatient readers a quick path while the full API is available for power users.
- The "When Grid Search Falls Short" section (lines 265-273) honestly addresses limitations and points to Chapter 14 for alternatives.

**Issues:**
- **The finalization workflow (lines 191-209) is manual and verbose.** The reader must create a new spec, a new workflow, and refit. In sklearn, you would call `best_estimator_` or `refit=True`. The text does not acknowledge this friction or explain why py-tidymodels requires manual finalization. A brief note ("unlike sklearn's GridSearchCV which refits automatically, py-tidymodels separates selection from finalization for transparency") would help.
- **`grid` parameter overloading (lines 93-96):** The `grid` parameter accepts either an integer or a DataFrame. This is convenient but could confuse a reader. When is an integer appropriate vs a pre-built grid? A brief recommendation would help.
- **Missing: how to inspect the grid.** After calling `grid_regular()`, the reader should see the resulting DataFrame printed. The code calls `print(grid)` (line 49) but no output is shown.
- **`tune_grid` call signature inconsistency.** Lines 83-91 show `grid=5` (integer), but lines 100-108 show `grid=grid` (DataFrame). Both are valid, but the reader may not realize they are alternative approaches to the same parameter.

**Suggestions:**
- Show the output of `grid_regular()` so the reader can see what a grid DataFrame looks like.
- Add a brief note explaining why finalization is manual (separation of concerns, reproducibility).
- Clarify when to use `grid=5` vs `grid=grid_regular(...)` -- perhaps a rule of thumb like "use an integer for quick exploration, a DataFrame for precise control."

---

### Chapter 14: Iterative Search

**Rating:** B+

**Strengths:**
- The summary table (lines 17-23) at the top is an excellent quick reference. An analyst can immediately see which method to use when.
- The Bayesian optimization explanation (lines 30-41) is the clearest I have read. The 5-step algorithm is precise without being overly mathematical.
- The "When to Use" sections for each method (lines 93-104, 158-163, 218-229) are practical and well-calibrated. They give clear criteria rather than vague "it depends."
- The comparison code (lines 233-279) that runs all four methods on the same problem is a great teaching device. The final print loop is elegant.
- The summary table (lines 290-298) is comprehensive and well-organized.

**Issues:**
- **Bayesian optimization explanation assumes GP knowledge (lines 30-31).** "Builds a probabilistic model (Gaussian Process)" -- an analyst with sklearn experience may have never encountered GPs. A one-sentence analogy would help: "Think of a GP as a smooth curve fitted to the points you have evaluated so far, with confidence bands showing uncertainty in unexplored regions."
- **Acquisition function explanations are too terse (lines 37-39).** EI, PI, and UCB are listed with one-line descriptions, but the reader cannot make an informed choice. When should I use EI vs UCB? The exercise (line 309) asks the reader to compare them, but the chapter does not give enough background to interpret the results.
- **The `kappa` parameter (line 72) is unexplained.** It appears in the `BayesControl` code with comment "Exploration-exploitation balance for UCB" but is never explained. What does `kappa=1.96` mean? Higher = more exploration? The parameter name is also non-obvious.
- **Racing methods explanation is uneven.** ANOVA racing (lines 171-194) gets a good explanation of the statistical mechanism. Win/loss racing (lines 199-215) gets a briefer treatment. The reader may not understand *when* to prefer one over the other.
- **No guidance on choosing `n_initial` and `n_iter` for Bayesian optimization.** These are the two most important parameters, and the chapter uses `n_initial=10, n_iter=40` without explaining why. Is this a good default? When should you use more initial points?
- **The comparison example (lines 233-279) does not show output.** The reader sees the code but not the results. Adding a sample output block ("Grid: RMSE = 19800, Bayes: RMSE = 19200, ...") would make the comparison tangible.

**Suggestions:**
- Add a one-sentence GP analogy for analysts without probabilistic ML background.
- Expand the acquisition function descriptions: EI is the safe default, UCB with high kappa explores more, PI is greedy and risks missing better regions.
- Add a brief guidance on `n_initial` and `n_iter`: "Start with `n_initial` = 5-10, `n_iter` = 2-5x the number of parameters."
- Show sample output for the comparison example.

---

### Chapter 15: Screening Many Models

**Rating:** B+

**Strengths:**
- The `generate_formula_combinations()` API is well-demonstrated. The combination mode (lines 30-47) and positional mode (lines 63-82) are clearly distinct use cases.
- The "Organizing Large Screenings" section (lines 169-199) with descriptive naming is practical advice that pays off immediately. The dict-based naming pattern is clean.
- The "Interpreting Screening Results" section (lines 201-223) asks the right questions: does model type matter more than formula? Do additional features help? Do top results cluster? These are the analytical questions an experienced practitioner would ask.
- The formula count math (lines 77-82) showing how positional mode generates 14 formulas is a helpful worked example.

**Issues:**
- **`generate_recipe_grid()` syntax is confusing (lines 99-118).** The `step_options` dict maps string keys to lists that include `None` and step instances. This is unlike anything in sklearn. What does the string key ("normalize", "pca") do? Is it just a label? The relationship between the key name and the step class is not explained.
- **No discussion of combinatorial explosion.** The chapter mentions "screening dozens or hundreds of workflows" but does not warn about the computational cost. With 6 predictors (63 formula subsets) x 7 models x 5 CV folds = 2,205 model fits. Is this reasonable? At what point should the reader stop adding candidates and start using racing or Bayesian methods from Chapter 14?
- **The positional mode `position_mode="sequential"` (line 77) is introduced without explaining other modes.** Are there other options? What does "sequential" mean vs alternatives?
- **Interactions and polynomials section (lines 84-97) is too brief.** The output formula `'y ~ x1 + x2 + I(x1*x2) + I(x1**2) + I(x2**2)'` is shown but the `I()` syntax is not explained. Is this standard formula notation? A reader new to R-style formulas may be confused.
- **No connection to Chapter 14 iterative methods.** After screening, the top candidates could be further tuned. The chapter does not mention this natural next step.
- **The `generate_recipe_grid` import (line 104) references `py_recipes.steps.normalization` and `py_recipes.steps.pca`, but the standard pattern in earlier chapters is `recipe.step_normalize()`. Using step classes directly is a different API pattern that is not explained.**

**Suggestions:**
- Add a warning about combinatorial explosion with a rule of thumb ("Keep total workflows under 100 for 5-fold CV on a laptop; use `n_jobs=-1` and racing for larger screenings").
- Explain what `position_mode="sequential"` means and whether alternatives exist.
- Add a bridge paragraph at the end connecting screening results to tuning: "After identifying the top 3-5 workflows, use `tune_grid()` or `tune_bayes()` from Chapters 13-14 to fine-tune their hyperparameters."
- Clarify the `generate_recipe_grid()` API: explain the key names, the `None` convention, and how it differs from the recipe builder pattern used elsewhere.

---

## Cross-Cutting Observations

1. **Undefined variables are pervasive.** Nearly every chapter uses `data`, `ames`, `train`, `test`, `train_data`, `test_data`, or `ts_data` without defining them. An analyst following along in a notebook will hit NameErrors immediately. Either add a setup block per chapter or create a "Chapter Setup" appendix that loads common datasets.

2. **The `maximize` parameter is a recurring trap.** Chapters 10 and 13 both warn about it, which is good. But the repetition suggests the API itself is a footgun. Consider whether the textbook should recommend a helper pattern: `show_best_rmse = lambda r: r.show_best("rmse", maximize=False)`.

3. **Inconsistent depth of output examples.** Chapter 10 shows full `collect_metrics()` output. Chapter 11 shows `rank_results()` output. But Chapters 12 and 14 often show code without output. The chapters with output examples are significantly more useful.

4. **The "py-tidymodels Extra" callout boxes are valuable** but inconsistently placed. They appear in Chapters 9, 10, 11, and 15 but are absent from 12-14. These boxes help R users and also signal to sklearn users that the framework goes beyond what they may expect.

5. **Warning/Note boxes (recently added) are generally well-placed.** The `maximize=True` warning in Chapter 10 is perfectly positioned. The SMAPE warning in Chapter 9 citing Hyndman is authoritative. The `n_params` warning in Chapter 9 is practical. None of them feel disruptive. However, the "py-tidymodels Gotcha" label in Ch 10 line 207 uses a different naming convention than the standard "Warning" boxes -- consider standardizing.

6. **Images are well-chosen but some have no visible output in the text.** The chapter references images like `ch09-actual-vs-predicted.png` and `ch13-grid-heatmap.png` with good alt-text, but since I am reading the markdown source, I cannot verify they exist. The alt-text descriptions are detailed enough to be useful even without the images, which is good practice.

7. **Missing "when to use which" summary across the tuning chapters.** Chapters 12-14 cover grid search, random search, Bayesian, simulated annealing, and racing. But there is no single decision tree or flowchart that says "If you have N parameters and M budget, use method X." The summary table in Chapter 14 (lines 290-298) is close but should be cross-referenced from Chapters 12 and 13.

8. **Formula syntax is assumed knowledge.** The `y ~ x1 + x2` R-style formula syntax is used everywhere but never formally introduced in these chapters. Chapter 4 or 5 presumably covers it, but a brief reminder or a "See Chapter X" reference would help readers who jumped to Part III.

## Top 10 Improvements (Prioritized)

1. **Add dataset setup blocks to each chapter** (or a shared "Chapter Setup" appendix). Every practical example should be runnable. This is the single biggest barrier for an analyst trying to learn by doing.

2. **Show output for every code example that produces output.** The chapters that include `print()` statements but no output block leave the reader guessing. Priority: the comparison example in Ch 14 (lines 233-279) and the `grid_regular()` output in Ch 13 (line 49).

3. **Explain `extract_outputs()` return tuple** the first time it appears (Ch 9, line 131). A 3-sentence description of outputs/coefficients/stats would prevent confusion in every subsequent chapter.

4. **Add a tuning method decision flowchart** to Chapter 12 or 14. Something like: "1-2 parameters -> grid search. 3-5 parameters -> Bayesian or random. Large grid + many folds -> racing. Non-smooth landscape -> simulated annealing."

5. **Clarify the Part III boundary.** Either Ch 9 gets the Part III intro or Ch 10 gets a clearer "new part starts here" signal. The current placement is confusing.

6. **Expand the diagnostic tests section in Ch 9** (lines 222-252) with interpretation guidance. What to do when each test fails, not just how to call it.

7. **Explain the `generate_recipe_grid()` API in Ch 15** (lines 99-118). The step_options dict pattern is unlike anything else in the framework and needs more context.

8. **Add a one-sentence GP analogy in Ch 14** for analysts without probabilistic ML background. The current explanation assumes familiarity with Gaussian Processes.

9. **Connect Ch 15 screening to Ch 13-14 tuning.** After screening identifies top candidates, the reader should be guided to tune them. This closes the loop on the evaluation arc.

10. **Standardize callout box naming.** Use "Warning" consistently (not "py-tidymodels Gotcha") and consider adding "Tip" boxes for best practices (like the `maximize=False` pattern).
