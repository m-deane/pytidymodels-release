# Chapters 1-8 Review: Getting Started + Foundations Part 1

**Reviewer:** reviewer-1
**Date:** 2026-03-04
**Scope:** Chapters 1 through 8

---

## Summary Scorecard

| Ch | Title | Grade | Word Count | Sections | Est. Words Needed |
|----|-------|-------|-----------|----------|-------------------|
| 1 | Software for Modeling | B | ~2,009 | 9 | ~600 |
| 2 | A Python Data Science Primer | B- | ~1,856 | 10 | ~900 |
| 3 | Review of Python Modeling Fundamentals | B+ | ~2,059 | 9 | ~400 |
| 4 | The Ames Housing Data | B | ~1,973 | 7 | ~700 |
| 5 | Spending Our Data | B+ | ~1,872 | 9 | ~500 |
| 6 | Fitting Models with parsnip | B | ~1,862 | 10 | ~800 |
| 7 | A Model Workflow | B+ | ~1,709 | 11 | ~600 |
| 8 | Feature Engineering with Recipes | C+ | ~1,768 | 10 | ~1,500 |

**Grade key:**
A = Publication ready
B = Solid but needs minor additions
C = Needs significant expansion
D = Skeletal/needs rewrite

---

## Chapter 1: Software for Modeling

**Grade: B** | Word count: ~2,009 | Sections: 9

### Strengths
- Excellent opening taxonomy (descriptive / inferential / predictive) with clear, concrete examples.
- The "pit of success" philosophy is explained well with a concrete example (normalization leakage).
- Package map table and "what lives where" quick-reference are both useful and accurate.
- Engine abstraction section is clear, covers the 43-engine scope, and the R comparison callout is well placed.
- Immutability section is concise and technically accurate (correctly references MappingProxyType).
- Code examples are syntactically correct and runnable.

### Gaps Identified

**1. Three-DataFrame output pattern (line ~44-216: never mentioned)**
Chapter 1 introduces the ecosystem but never mentions `extract_outputs()` or the three-DataFrame pattern. This is one of py-tidymodels' most distinctive architectural choices and should appear in Chapter 1 to orient readers. Chapter 3 covers it, but the overview chapter should at least flag it.

**2. Time series scope is understated (line ~44-72)**
The package tables mention 40 models but do not signal that a large share are time series models. A reader coming to the book to do forecasting would not know from Chapter 1 that ARIMA, Prophet, ETS, TBATS, Theta, Croston, STL, NeuralProphet, and more are all available. A brief callout or sentence would help.

**3. No mention of py-rsample's time-series-specific CV functions**
The "what lives where" section mentions `time_series_cv()` but not `time_series_nested_cv()` or `time_series_global_cv()`, which are key to panel/grouped workflows. For a book covering panel data, this is worth a mention.

**4. Chapter-to-chapter roadmap missing**
The summary closes the chapter but does not tell the reader what comes next or how the book is organized. A brief paragraph previewing the chapter sequence would orient readers.

### Recommendations

1. **Add a "Three-DataFrame Pattern" sub-section (~150 words)** under "Connections to the Broader Python Ecosystem" showing the `outputs, coefficients, stats = fit.extract_outputs()` pattern and explaining why standardized outputs matter for model comparison.

2. **Add a sentence about time series coverage (~50 words)** in the ecosystem section noting that roughly half the 40 models are time series-specific (ARIMA, Prophet, ETS, TBATS, etc.).

3. **Add a book roadmap (~400 words)** after the Summary section: a structured overview of the 4 parts and how chapters connect. Include a flow diagram showing: Foundations (Ch 1-8) → Evaluation (Ch 9-11) → Tuning (Ch 12-15) → Advanced Topics.

**Estimated additional words needed: ~600**

---

## Chapter 2: A Python Data Science Primer

**Grade: B-** | Word count: ~1,856 | Sections: 10

### Strengths
- Covers all the operations that appear in later chapters.
- Method chaining section is well motivated with a before/after comparison.
- The `merge_asof()` tip for time series joins is a good practical addition.
- The modern RNG callout (`np.random.default_rng`) is technically accurate and a good habit to reinforce.
- R-to-Python callouts are well targeted (dplyr/mutate, stringr, lubridate comparisons).

### Gaps Identified

**1. No coverage of `pd.Categorical` and ordered categoricals (line ~321-337)**
The data types section mentions `object` and `category` dtypes but does not explain ordered categoricals. In the Ames dataset, `overall_qual` (1-10 ordinal) and `exter_qual` (Ex/Gd/TA/Fa/Po) are ordinal. Whether to treat them as numeric or ordered categorical is a real modeling decision. The chapter should briefly explain `pd.Categorical(ordered=True)` and when it matters.

**2. Missing: `pd.concat()` for combining DataFrames vertically**
Later chapters frequently concatenate DataFrames (e.g., joining train predictions and test predictions for comparison). The chapter covers `merge()` but not `concat()`. This is a gap.

**3. No coverage of time series indexing (DatetimeIndex)**
py-tidymodels works heavily with date columns. The chapter mentions `.dt` accessor operations but does not cover `pd.DatetimeIndex`, `pd.date_range()`, or how to set a datetime index. These patterns appear in recipe and time series chapters.

**4. Groupby `transform` example is misleading (line ~234-240)**
The `groupby().transform()` example says it computes "the group-level demeaned value" but the code `ames.groupby("neighborhood")["sale_price"].transform("mean")` actually returns the group mean (not the demeaned value). The assignment `ames["price_demeaned"] = ...` should subtract the mean, not assign the mean directly. This is a bug in the example code.

**5. The chapter is primer-level and thin on the "why"**
Most sections are reference-style (here is how to do X). There is limited explanation of *why* these idioms matter for modeling workflows. For example, the missing values section does not connect to what happens if you do not handle NaN before calling `fit()`.

### Recommendations

1. **Fix the groupby transform bug (line ~234):**
   Change `ames["price_demeaned"] = ames.groupby("neighborhood")["sale_price"].transform("mean")`
   to `ames["price_demeaned"] = ames["sale_price"] - ames.groupby("neighborhood")["sale_price"].transform("mean")`

2. **Add a `pd.concat()` section (~150 words)** covering vertical and horizontal concatenation, with a modeling-relevant example (combining train/test predictions for visualization).

3. **Add a DatetimeIndex sub-section (~200 words)** under "Datetime Operations" covering `pd.date_range()` and `pd.DatetimeIndex`, since these appear in time series examples.

4. **Add ordered categorical example (~150 words)** showing `pd.Categorical(["Fa","TA","Gd","Ex"], categories=["Fa","TA","Gd","Ex"], ordered=True)` and when this matters vs. integer encoding.

5. **Add a "NaN and Modeling" connection paragraph (~200 words)** at the end of the missing values section explaining that raw NaN will cause most model engines to fail or produce warnings, and that py-tidymodels recipe steps are the correct solution.

**Estimated additional words needed: ~900**

---

## Chapter 3: Review of Python Modeling Fundamentals

**Grade: B+** | Word count: ~2,059 | Sections: 9

### Strengths
- The formula syntax section is comprehensive and covers all important patterns including `I()` transforms.
- Mold/Forge explanation is clear and the "why blueprints matter" motivation is excellent.
- The unification section (scikit-learn vs. statsmodels vs. py-tidymodels) is one of the best passages in the first 8 chapters — it directly justifies why the abstraction exists.
- Dual-path architecture section is accurate and well-placed here in Ch3.
- Complete end-to-end code example at the end is runnable and demonstrates the loop-over-models pattern well.
- R comparison callout on formulaic vs. R formula parsing is well done.

### Gaps Identified

**1. Formula interaction syntax inconsistency**
Line ~22: the chapter shows `"sale_price ~ gr_liv_area + neighborhood + I(gr_liv_area*neighborhood)"`. This is technically valid but interactions between a continuous and a categorical variable produce different results than between two continuous variables. The chapter should briefly note this distinction and recommend `step_interact()` in a recipe for the continuous×categorical case, since `I(x*category)` expands the product against each dummy column.

**2. `extract_outputs()` column names are inconsistent with source (line ~160-189)**
The outputs table shows columns `actuals`, `forecast`, `residuals`, `split`. The CLAUDE.md reference says the outputs DataFrame has `actuals`, `fitted`, `forecast`, `residuals`, `split`. The `fitted` column (in-sample fitted values) is missing from the chapter's description. Readers following the chapter and calling `extract_outputs()` on a regression model will see a `fitted` column that the chapter never mentioned.

**3. Missing: how `evaluate()` returns metrics vs. `extract_outputs()`**
The `evaluate()` method appears on line ~267 but the chapter does not explain that `evaluate()` passes test data and returns test metrics, while `extract_outputs()` returns training-based fitted values. This is a conceptual distinction beginners often confuse.

**4. NestedModelFit not mentioned**
CLAUDE.md mentions `NestedModelFit` as a return type. The chapter describes `ModelFit` but does not acknowledge that grouped/panel modeling returns a different object. This is fine for Chapter 3, but a forward reference would help.

### Recommendations

1. **Clarify the outputs DataFrame columns (~100 words):** Add `fitted` to the outputs table and explain the difference between fitted values (training) and predictions (test).

2. **Add an `evaluate()` vs. `extract_outputs()` explanation (~150 words):** Clarify that `evaluate()` evaluates on a passed dataset (test), while `extract_outputs()` returns training-phase results plus optionally test results.

3. **Add a note on interaction syntax (~150 words):** Explain when `I(x*y)` in a formula is sufficient vs. when `step_interact()` in a recipe is preferable.

**Estimated additional words needed: ~400**

---

## Chapter 4: The Ames Housing Data

**Grade: B** | Word count: ~1,973 | Sections: 7

### Strengths
- Good motivation for using the Ames dataset — the "why this dataset" explanation is well done.
- Log transformation justification with skewness numbers is concrete and correct.
- Missing value pattern table is excellent — it correctly identifies informative vs. random missingness.
- Multicollinearity section connects EDA to model behavior appropriately.
- The "Note on Data Vintage" section is a good addition — connecting the time period to chronological splitting.

### Gaps Identified

**1. No actual visualization code (lines ~36-286, entire chapter)**
This is an EDA chapter, but it contains zero visualization code. All the "look at the distribution" and "examine the relationship" analysis is done with `.describe()` and `.corr()`, not plots. For a textbook chapter on EDA, this is a significant gap. At minimum, there should be:
- A histogram of `sale_price` before/after log transform
- A scatter plot of `gr_liv_area` vs `log_price`
- A bar chart of mean price by neighborhood

**2. No `sale_date` analysis (line ~267-271)**
The "Note on Data Vintage" section references sale dates but never shows how to inspect the date range, plot the temporal distribution of sales, or verify that the data is orderable by time. This leaves the time-splitting motivation (discussed in Ch 5) without concrete grounding in Ch 4.

**3. Duplicate multicollinearity paragraph**
Lines ~222-228 contain a near-verbatim repeat of lines ~223-228 (the multicollinearity paragraph appears to be duplicated). The second instance adds new content (`step_corr()`, `step_vif()` references) but the opening sentence is copy-pasted. This should be merged into a single, clean paragraph.

**4. Only 81 predictor variables listed but only ~14 are discussed**
The chapter frames the dataset as having 82 variables covering "nearly every aspect" but only discusses ~14 variables across the tables. For a chapter that is supposed to ground subsequent modeling decisions, there should be a more complete sense of what columns are available. At minimum, a full list organized by category (even as an appendix table) would help readers know which columns to consider when building recipes.

**5. No connection to feature engineering possibilities**
The "Feature Engineering Brainstorm" exercise asks readers to invent features but the chapter body never demonstrates creating derived features. A short section showing 3-4 concrete feature engineering ideas (age of home, total square footage, has_garage binary flag) would be instructive and connect to Chapter 8.

### Recommendations

1. **Add visualization sub-section (~400 words + 3 code blocks):** Show a histogram of raw vs. log-transformed sale price, a scatter plot of gr_liv_area vs. log_price, and a bar chart of neighborhood median prices using `plotly.express` or py-tidymodels' `py_visualize`.

2. **Add a date range inspection (~150 words):** Show how to inspect `sale_date`, plot the distribution of sales over time, and visualize seasonal patterns within the dataset.

3. **Fix duplicate paragraph (lines ~222-228):** Merge the two multicollinearity paragraphs into one.

4. **Add derived feature examples (~150 words):** Show 3 concrete feature engineering ideas with code before the exercises.

**Estimated additional words needed: ~700**

---

## Chapter 5: Spending Our Data

**Grade: B+** | Word count: ~1,872 | Sections: 9

### Strengths
- The three types of data leakage (target, temporal, preprocessing) are well explained with clear before/after code examples.
- The NaN target handling section is accurate and up-to-date with v0.9.1 functionality.
- "The Test Set Is Sacred" section is excellent — the 4 practical guidelines are directly actionable.
- Gap splitting (`gap=7`) is covered, which is a key practical concern for lag-based features.
- The stratified splitting limitation is honestly acknowledged with the appropriate workaround.

### Gaps Identified

**1. `vfold_cv()` mentioned but not explained (line ~18)**
Chapter 5 references cross-validation (Chapter 10) but does not introduce `vfold_cv()` even briefly. Since `initial_time_split` is in `py_rsample` and `vfold_cv` is also in `py_rsample`, a 2-sentence intro would help readers understand that py-rsample handles both kinds of splitting.

**2. No discussion of `time_series_cv()` for time series data (missing entirely)**
This chapter introduces data splitting but only covers `initial_time_split()`. For time series users, `time_series_cv()` (rolling/expanding window CV) is the primary resampling tool. It should at least be forward-referenced here, since the chapter is about "spending" time series data.

**3. The validation set example (lines ~94-108) has a slight confusion**
The comment `# 0.75 * 0.8 = 0.6` is helpful, but the code using `initial_time_split(train_val, prop=0.75)` requires knowing that `initial_time_split` will sort by row order (since no `date_column` is specified). This is fine, but the chapter should clarify that when `date_column` is not specified, the split is row-order-based and still chronological only if the data is already sorted.

**4. Feature selection leakage example is incomplete (lines ~168-184)**
The scikit-learn `SelectKBest` example correctly identifies the leakage but the fix (`step_corr` inside a recipe) uses a different step than `SelectKBest`. The reader might wonder how to replicate `SelectKBest`-style K-best feature selection inside a recipe. A brief note mentioning `step_boruta()` or `step_select_shap()` as recipe-native alternatives would complete the picture.

### Recommendations

1. **Add a forward reference to `time_series_cv()` (~100 words):** In the section on chronological splitting, add a paragraph noting that for model evaluation (not just a single train/test split), `time_series_cv()` provides rolling window cross-validation over time.

2. **Clarify `date_column` behavior (~100 words):** In the validation set section, note that omitting `date_column` makes the split row-order-based and is correct only if data is already sorted chronologically.

3. **Expand the feature selection leakage fix (~300 words):** Complete the example by showing a recipe-native supervised selection step (e.g., `step_boruta`) that properly encapsulates feature selection within the pipeline.

**Estimated additional words needed: ~500**

---

## Chapter 6: Fitting Models with parsnip

**Grade: B** | Word count: ~1,862 | Sections: 10

### Strengths
- The `ModelSpec` pattern is clearly introduced with the lazy evaluation point ("no model has been fitted yet").
- The default engine table is accurate and useful.
- The regularization section covering `penalty`/`mixture` for Ridge/Lasso/ElasticNet is well done.
- Null model baseline section is excellent — this is often missing from introductory texts.
- The complete Ames example at the end runs end-to-end and demonstrates the loop-over-models pattern.
- Classification modes with `type="class"` and `type="prob"` are correctly documented.

### Gaps Identified

**1. Only 8 of 40 models shown in the "Available Models" section (lines ~44-70)**
The chapter lists 8 models in code blocks but CLAUDE.md defines 40. More importantly, entire categories are absent: no mention of `panel_reg`, `recursive_reg`, `window_reg`, `gen_additive_mod`, `bag_tree`, `extra_trees`, `naive_bayes`, `pls`, `stl_reg`, or any of the 13 time series models beyond ARIMA, Prophet, and ETS. This is an incomplete picture of the model library. The chapter should at minimum provide a complete organized table matching CLAUDE.md's category breakdown.

**2. No discussion of `NestedModelFit` vs `ModelFit` (missing)**
When `fit_nested()` is called, it returns a `NestedModelFit`. The chapter introduces `ModelFit` but not `NestedModelFit`. A brief mention would prevent confusion when readers encounter nested fitting.

**3. Time series models section is thin (~lines 272-286)**
The ARIMA example is minimal: just constructor, fit, predict. There is no discussion of which parameters to set for `arima_reg` (e.g., `auto_arima=True`), what `seasonal_order` does, or how the raw path works differently from the standard path at a practical level. Given the textbook covers time series throughout, this deserves a more substantive treatment.

**4. Missing: `eval_time` / prediction horizons for time series (missing entirely)**
Time series models in py-tidymodels use the test data's date column to determine the forecast horizon. This is conceptually different from cross-sectional prediction and is not explained anywhere in Chapter 6.

**5. Engine-specific parameters not covered**
The chapter mentions engine-specific parameters exist but does not show how to pass them. For example, `boost_tree(engine="xgboost", learning_rate=0.05)` — does `learning_rate` go in the constructor or elsewhere? This is a common source of confusion that should be addressed.

**6. `model.params` / `model.hyperparameters` inspection not shown**
After creating a spec like `rand_forest(trees=500)`, readers might want to inspect what parameters are set vs. default. The chapter does not show how to inspect a `ModelSpec`.

### Recommendations

1. **Add a complete model table (~300 words):** Replace or supplement the partial import list with a table organized by category (Baseline, Linear/GLM, Tree-Based, Gradient Boosting, SVM, Time Series, Panel/Recursive, Bayesian, Causal), showing each model name, default engine, and mode support.

2. **Expand time series section (~300 words):** Add concrete examples of `arima_reg(auto_arima=True)` vs. manual order specification, and explain how the forecast horizon is determined by the test data rows.

3. **Add engine-specific parameters note (~100 words):** Show that engine-specific kwargs can be passed to the constructor and are forwarded to the engine on fit.

4. **Add model inspection snippet (~100 words):** Show how to print or inspect a `ModelSpec` to see its set parameters.

**Estimated additional words needed: ~800**

---

## Chapter 7: A Model Workflow

**Grade: B+** | Word count: ~1,709 | Sections: 11

### Strengths
- The "why workflows" motivation is excellent — it directly addresses the question new users ask.
- The formula vs. recipe path distinction with "when to use which" guidance is clear and practical.
- The `WorkflowFit` self-containment point is well made ("no external state is required").
- Conformal prediction section correctly documents all 5 methods and the `auto` option.
- Workflow immutability and branching example is clean and demonstrates a key use pattern.
- Complete Ames example at the end is comprehensive.
- "When to Use Workflows vs. Raw ModelSpec" section directly addresses the question beginners have.

### Gaps Identified

**1. `fit_nested()` section is too brief (lines ~219-227)**
The nested/global fitting section is 3 lines of code with minimal explanation. Given that the textbook presumably covers panel data in depth in a later chapter, Chapter 7 should provide enough context that readers understand what nested fitting means conceptually (one model per group vs. one shared model) and when to choose each.

**2. `forecast()` section is thin (lines ~229-246)**
The `forecast()` method is introduced but not explained: what does `horizon=12` mean? Units? How are future dates generated? Is this only for time series workflows? What columns does the output contain? This is a 2-sentence introduction to a feature that deserves 150 words.

**3. Missing: serialize/deserialize a WorkflowFit**
The chapter mentions that `WorkflowFit` is "self-contained" but does not show how to save and load it. In practice, this is important — you fit a workflow once and deploy it. A brief example with `pickle` or the `py_mlflow` integration would complete the picture.

**4. Missing: `add_recipe` vs `add_formula` mutual exclusivity enforcement**
Line ~81 states "you must choose one or the other" but does not show what error you get if you try to use both. A one-line example of the error message would make this concrete.

**5. No mention of `per_group_prep` parameter**
CLAUDE.md notes that `fit_nested()` has a `per_group_prep` parameter with different defaults between `Workflow.fit_nested()` and `WorkflowSet.fit_nested()`. This is an important behavioral difference that Chapter 7 should document.

### Recommendations

1. **Expand nested fitting (~250 words):** Add a conceptual explanation of nested vs. global fitting — what problem each solves, typical use cases, and a brief note on `per_group_prep`.

2. **Expand `forecast()` (~150 words):** Explain what `horizon` means, how future dates are generated, and what the output DataFrame contains.

3. **Add serialization example (~200 words):** Show how to save a `WorkflowFit` to disk and reload it using pickle or the MLflow integration.

**Estimated additional words needed: ~600**

---

## Chapter 8: Feature Engineering with Recipes

**Grade: C+** | Word count: ~1,768 | Sections: 10

### Strengths
- The prep/bake cycle explanation is correct and the data leakage prevention motivation is clear.
- Column selectors section is accurate — the context-awareness callout is important.
- Step ordering section with the "sensible default ordering" list is very useful.
- Time series steps section correctly documents `closed='left'` and `exclude_current=True` defaults.
- The complete Ames recipe at the end is a good working example.

### Gaps Identified — Critical

**1. Only ~20 of 120 steps are demonstrated (entire chapter)**
This is the most significant gap in the first 8 chapters. CLAUDE.md documents 120 steps across 39 files, yet Chapter 8 demonstrates roughly 20. The following step categories are completely absent:
- **Splines**: `step_spline()` — important for GAMs and nonlinear effects
- **ICA/Kernel PCA**: `step_ica()`, `step_kpca()` — mentioned in CLAUDE.md but absent
- **Advanced imputation**: `step_impute_bag()`, `step_impute_linear()`, `step_impute_roll()` — KNN imputation is shown but the other methods are not
- **Financial/domain steps**: `step_oscillators()`, `step_volatility()`, `step_trend()` — entirely absent
- **Supervised selection**: `step_boruta()`, `step_rfe()`, `step_vip()`, `step_pvalue()` — only `step_boruta` is briefly mentioned in the feature selection sub-section, none are explained
- **Causal selection**: `step_pcmci()`, `step_varlingam()`, `step_granger()` — entirely absent
- **EWM and expanding windows**: `step_ewm()`, `step_expanding()` — not shown
- **Holiday and Fourier**: `step_holiday()`, `step_fourier()` — `step_fourier()` appears in the TS section without explanation of parameters
- **Regime detection**: `step_detect_regime()` — entirely absent

Chapter 8 cannot document all 120 steps in depth, but it should at minimum:
(a) categorize all steps in an organized reference table
(b) demonstrate at least one representative step from each category
(c) explain when to reach for advanced steps (supervised selection, causal selection, regime detection)

**2. Feature selection steps section is too thin (lines ~257-272)**
Lines 257-272 are the only coverage of the supervised feature selection steps (SHAP-based, permutation, Boruta, RFE, ANOVA, mutual info, VIF, Genetic Algorithm). This is 12 lines covering 10+ steps with significant complexity. Each supervised selection step has important parameters (e.g., `step_boruta` needs a model, `step_select_shap` needs `top_n`). The current treatment is insufficient.

**3. No worked example of prep/bake being called manually**
The chapter says "in practice, you rarely call prep() and bake() manually" (line ~48) but never actually shows the manual call with inspection. The exercise asks readers to do this, but there is no model to follow. A short worked example explicitly calling `prepped = rec.prep(train)` and `train_baked = prepped.bake(train)` with inspection output would be valuable.

**4. No discussion of recipe step parameters (lines ~119-272)**
Nearly every step is shown with minimal parameters. Readers would not know:
- What `step_dummy()` does with the `one_hot=True` vs `drop_first=True` options
- How `step_pca(num_comp=5)` decides how many components are enough
- What `step_other(threshold=0.05)` means exactly (5% of training rows?)
- How `step_lag(lags=[1, 7, 14])` handles the NaN rows at the start of the series (this is briefly noted with `step_naomit` but not explained)

**5. Missing: recipe for time series with full end-to-end context**
The time series steps section (lines ~235-255) shows steps but without a complete runnable example that includes loading data, splitting, creating a recipe, and fitting. Given that time series feature engineering is a major use case for py-tidymodels, Chapter 8 needs a complete time series recipe example.

**6. No discussion of the `all_outcomes()` selector or custom selectors (missing)**
The selectors section shows 4 selectors but does not explain `all_outcomes()` or how to pass a lambda/function for custom column selection.

### Recommendations

1. **Add a complete step reference table (~500 words):** A markdown table with all step categories, step names, brief descriptions, and key parameters. This can be a collapsed section or appendix to the chapter. This is the single most impactful addition.

2. **Expand supervised feature selection (~400 words):** Dedicate a full sub-section to supervised selection steps with a worked example using `step_boruta()` and `step_select_shap()`, explaining what model they use internally and what parameters to tune.

3. **Add a complete time series recipe example (~300 words):** End-to-end example with gas demand or similar daily data: load, split, create recipe with `step_lag`, `step_rolling`, `step_date`, `step_fourier`, `step_naomit`, and fit inside a workflow.

4. **Add step parameter explanation (~200 words):** For the most commonly used steps (normalize, dummy, pca, other, lag), add a note on the most important optional parameters.

5. **Add prep/bake manual example (~100 words):** Show explicit `rec.prep(train)` and `prepped.bake(test)` calls with printed column inspection.

**Estimated additional words needed: ~1,500**

---

## Cross-Cutting Observations

### What Works Well Across Ch 1-8
- **Consistent code style**: All examples use snake_case, proper imports, and runnable patterns.
- **R comparison callouts**: Well-placed and accurate throughout.
- **py-tidymodels Extra callouts**: Used effectively to highlight Python-specific advantages.
- **Exercise quality**: Exercises are generally substantive, not generic filler. They ask readers to actually run code and inspect outputs.
- **Data consistency**: All examples use the Ames housing dataset, which makes chapters feel like a coherent narrative.

### Systemic Issues Across Multiple Chapters

**1. All 8 chapters are approximately the same length (~1,700-2,100 words)**
Real textbook chapters vary considerably in depth. Chapter 8 (120 recipe steps, core feature engineering) should be 3-4x longer than Chapter 2 (a primer). The current uniform length suggests chapters were written to a word limit rather than to content requirements. Chapter 8 in particular needs significant expansion.

**2. Code examples lack output comments**
Most code blocks show expected output as comments (e.g., `# Returns DataFrame with ".pred" column`) but few show actual sample data with values. For learners, seeing `# .pred: [213456.7, 108234.1, 175890.3]` is more grounding than a column name description.

**3. No performance benchmarks or timing guidance**
None of the chapters give any guidance on computational cost. A reader would not know that fitting `boost_tree(trees=500)` takes seconds while fitting a Bayesian model takes minutes, or that `step_select_shap` with `n_estimators=100` is expensive inside cross-validation. This matters for practical use.

**4. Limited error handling guidance**
The chapters do not show what errors look like or how to debug them. A section in Ch 8 on "what to do when your recipe fails" would be valuable.

**5. No real dataset files provided or referenced**
All examples reference `pd.read_csv("data/ames_housing.csv")` but the textbook does not explain where to get the data file. A setup/installation chapter or a note on downloading the data is needed.

---

## Priority Additions (Ranked by Impact)

| Priority | Chapter | Addition | Est. Words | Impact |
|----------|---------|---------|-----------|--------|
| 1 | Ch 8 | Complete step reference table | ~500 | Critical — 100+ undocumented steps |
| 2 | Ch 8 | Supervised feature selection section | ~400 | High — key differentiator |
| 3 | Ch 8 | Complete time series recipe example | ~300 | High — major use case undemonstrated |
| 4 | Ch 6 | Complete model table (all 40 models) | ~300 | High — incomplete model coverage |
| 5 | Ch 1 | Book roadmap + three-DataFrame intro | ~550 | Medium — orientation for readers |
| 6 | Ch 4 | Visualization code for EDA | ~400 | Medium — EDA chapter without plots |
| 7 | Ch 2 | Fix groupby transform bug + concat + DatetimeIndex | ~400 | Medium — accuracy + completeness |
| 8 | Ch 7 | Expand nested fitting + forecast() + serialization | ~600 | Medium — thin coverage of key features |
| 9 | Ch 5 | time_series_cv() forward reference + selection leakage fix | ~400 | Medium — time series coverage gap |
| 10 | Ch 3 | Fix extract_outputs() column list + eval() clarification | ~250 | Low — accuracy fix |

**Total estimated words to bring Ch 1-8 to publication-ready: ~5,500**
