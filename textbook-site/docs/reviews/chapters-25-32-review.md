# Review: Chapters 25-32

**Reviewer:** reviewer-4
**Date:** 2026-03-04
**Scope:** Chapters 25 (Advanced Feature Selection) through 32 (Production Workflows)
**Criteria:** Depth, code completeness, prose quality, factual accuracy, missing topics, exercises

---

## Overall Assessment of Part VI

Chapters 25-32 constitute the "Extras" section of the book — covering advanced feature selection, causal inference, model storytelling, backtesting, MLflow, interactive visualization, financial time series, and production workflows. This batch is the most technically ambitious in the book and is well-executed overall. The code examples are thorough, the API documentation is accurate for most chapters, and the "py-tidymodels Extra" callouts effectively flag differentiators from R's ecosystem.

**Key strengths:**
- Strong end-to-end practical examples with realistic simulated data
- Consistent coverage of the three-DataFrame output pattern throughout
- Good treatment of advanced topics that few ML textbooks cover (vintage backtesting, causal inference)

**Key weaknesses:**
- Two factual API errors (chapters 28 and 30) that would cause runtime failures
- Import inconsistency: `recipe` vs `Recipe` used interchangeably within and across chapters
- Several chapters in this batch are significantly shorter than earlier chapters with correspondingly weaker exercise sets
- Chapter 32 (Production Workflows) duplicates material already covered in Chapters 13 and 15

---

## Chapter 25: Advanced Feature Selection

**Rating: 8/10 — Strong**

### Strengths

- Excellent taxonomy table at the top (category, speed, interpretability) — immediately useful for readers choosing a method.
- SHAP vs permutation comparison is well-explained with the key design rationale for time series CV defaults.
- The causal selection section clearly distinguishes Granger, PCMCI, and VARLiNGAM — a rare treatment in ML textbooks.
- Genetic algorithm section is thorough: constraints, mandatory/forbidden features, NSGA-II multi-objective optimization are all covered.
- The practical example at the end (comparing selection strategies via WorkflowSet) ties the chapter together.
- Exercises are well-designed, especially Ex.4 (NSGA-II Pareto frontier) and Ex.5 (ensemble stability).

### Issues

**Critical:**
None.

**Warning:**
- The `StepSelectAggregator` code example (lines 394-413) shows direct class instantiation and `.prep()` calls outside the Recipe pipeline — which is inconsistent with how all other steps are used. This example needs either a note explaining this is a lower-level API, or it needs to be rewritten using `rec.add_step()` consistently.
- The example also imports `StepVif` from `py_recipes.steps.advanced_selection` and `StepBoruta` from `py_recipes.steps.feature_selection_advanced`. These internal paths are fragile and may change. Recommend importing via `recipe.step_vif()` and `recipe.step_boruta()` consistently.

**Suggestion:**
- Add a section on computational cost comparison: how long does each method take on a 100-feature, 10,000-row dataset? Readers need guidance on when to stop at VIF and when to invest in GA.
- Missing: no mention of `StepSelectMonotonic` or `StepSelectScreening` being available as recipe methods (they require `add_step()`). This inconsistency in the API surface should be documented.

---

## Chapter 26: Causal Inference

**Rating: 9/10 — Excellent**

### Strengths

- The opening prediction-vs-causation framing with the umbrella/rain and ice cream/drowning examples is pedagogically ideal.
- Meta-learner comparison table (T/S/X-Learner vs Causal Forest) is clear and actionable.
- Refutation tests (placebo and subset) are a mature treatment rarely seen in Python ML textbooks.
- The practical A/B test example is realistic and covers the full pipeline: diagnostics → estimation → refutation → segmentation.
- The "py-tidymodels Extra" note correctly flags that meta-learners work without econml.
- Exercises are well-targeted; Ex.3 (observational data challenge) is particularly pedagogically valuable.

### Issues

**Warning:**
- The chapter introduces `py_causal` exports (line 47-58) and they all match the actual `__init__.py` — but the chapter never explains what `econml` is before using it, and never tells the reader how to install it. A brief callout box ("Install with `pip install econml`") should appear when first introducing `causal_forest()`.
- Line 118: "mode=`causal`" — this is a non-standard mode not documented elsewhere in the book. A brief cross-reference to how py-parsnip modes work would help.

**Suggestion:**
- The chapter should mention the limitation that `CausalForestDML` has no predict_proba or confidence interval output in the current implementation. Readers may expect uncertainty bounds like they get from conformal prediction.
- Would benefit from a comparison of ATE estimates across methods (T, S, X, causal_forest) on the same data — this is alluded to in Ex.1 but never shown in the main text.

---

## Chapter 27: Model Storytelling and Reporting

**Rating: 7/10 — Good, with gaps**

### Strengths

- The opening VP of Marketing scenario immediately motivates the chapter.
- The causal vs predictive distinction section (27.5) is the best conceptual contribution of the chapter — the ice cream/sunburn example is memorable.
- StorySet's `generate_consensus_story()` is well explained.
- `domain_knowledge` parameter clearly documented with a realistic example.

### Issues

**Warning:**
- Section 27.8 (Exporting Reports) says PDF and PPTX "require additional optional dependencies" but never says what they are. Readers will be confused. At minimum, state `pip install weasyprint` for PDF and `pip install python-pptx` for PPTX.
- The chapter uses `from py_story import ModelStory` (line 34) which matches the actual `__init__.py`. Good. But the `create_dashboard()` in section 27.7 returns a static Plotly figure, not a Dash app — this is clearly stated but the five theme names listed ("emerald_dark", "corporate", etc.) are not verified against actual themes in `py_visualize/themes.py`. If any theme name is wrong, it will silently fail.

**Suggestion:**
- Missing: no mention of the `py_story.llm` module (LLM-enhanced narrative generation mentioned in CLAUDE.md). Either document it or explicitly note it as experimental/undocumented.
- The `analyze_relationships()` method documentation says `relationship_type` is classified as "linear", "nonlinear", "threshold", or "unknown" — but does not explain the classification algorithm. Readers will want to know if this is rule-based or learned.
- Exercise 4 asks for "5 themes" but only 5 are listed in the text (emerald_dark, corporate, academic, minimal, dark). This is fine — but the exercise should say "each of the 5 themes listed in section 27.7."

---

## Chapter 28: Vintage Backtesting

**Rating: 8/10 — Strong, with one critical API error**

### Strengths

- The GDP revision motivation (BEA advance/second/third estimates) is concrete and immediately convincing.
- `VintageCV` parameters are well-documented with the three time format options (string, integer, Timedelta).
- The `detect_performance_degradation()` early-warning framing is useful.
- 11 visualization functions are well-organized with clear use-case guidance.
- The practical example covers all key steps.

### Issues

**Critical:**
- Line 429 in the practical example uses `preprocessors={"base": formula}` as the kwarg to `WorkflowSet.from_cross()`. This parameter does not exist — the correct parameter is `preproc`. This code would raise a `TypeError` at runtime. **Must fix.**

**Warning:**
- `VintageRSplit` is described as accepting indexing with `vintage_cv[0]` (line 115) — this works if `VintageCV.__getitem__` is implemented. The source was not verified for this; if it is not implemented, iteration via `for rsplit in vintage_cv` is the correct pattern.
- The `collect_metrics(summarize=True)` call at line 199 is not documented in the `BacktestResults` API — verify this parameter exists.

**Suggestion:**
- The chapter should explain how to handle cases where a vintage date has no matching data (empty fold). What does `VintageCV` do? Raise an error? Skip the fold?
- No mention of how `fit_backtests()` handles models that fail on a particular fold (e.g., convergence failures). In vintage analysis with many folds, a single-fold failure should not abort the entire backtest.

---

## Chapter 29: Experiment Tracking with MLflow

**Rating: 9/10 — Excellent**

### Strengths

- The opening without-MLflow motivation (spreadsheets, "model_v3_final_FINAL2.pkl") is relatable.
- Blueprint serialization explanation (JSON + pickle dual save) is technically precise and accurate.
- Stage lifecycle diagram (None → Staging → Production → Archived) is clean.
- `archive_existing=True` behavior is clearly explained.
- Practical example (29.8) covers the complete lifecycle end-to-end — this is the book's best full-lifecycle example.
- Drift detection method comparison (KS vs simple) is appropriately nuanced.

### Issues

**Warning:**
- Line 108 uses `from py_recipes.recipe import recipe as Recipe` — aliasing lowercase `recipe` as `Recipe` is inconsistent with how recipes are imported in most other chapters (`from py_recipes.recipe import recipe`). This creates confusion for readers about whether `Recipe` is a class or a function alias.
- `ModelCard.from_model_fit()` is documented with `data` as the second positional parameter, but the actual signature in `model_card.py` shows it as a keyword argument. The call at line 504 (`ModelCard.from_model_fit(best_fit, data=train, title="...")`) is correct, but line 269 (`ModelCard.from_model_fit(model_fit=fit, data=train_data, title="...")`) would also work. Document consistently.

**Suggestion:**
- The chapter does not discuss what happens if MLflow is not running when `save_model()` is called. Does it silently save locally? Does it raise an error? This is the most common confusion for new MLflow users.
- The `export_for_serving()` function (line 428) is documented with minimal detail — what format does it produce? REST API wrapper? Docker container? This needs at least a sentence of explanation.

---

## Chapter 30: Interactive Visualizations and Dashboards

**Rating: 7/10 — Good but incomplete**

### Strengths

- The API at-a-glance table at the top is excellent — readers can find the function they need immediately.
- ACF/PACF section appropriately explains how to use both together for ARIMA order identification.
- Tuning visualization auto-type selection table is clear.
- Theme system is well-documented.

### Issues

**Critical:**
- Line 55 imports `from py_workflows.workflow import Workflow` (capital W). Then line 60 uses `Workflow().add_formula("sales ~ date").add_model(arima_reg())`. The actual class in `py_workflows/workflow.py` is `Workflow` (capital W), but earlier chapters (ch7, ch8) consistently use `from py_workflows.workflow import workflow` (lowercase function). While both are valid (both exist in source), the chapter should be internally consistent and consistent with the rest of the book. Using `Workflow()` directly bypasses the `workflow()` factory — document this difference or use the factory.
- The `plot_forecast()` call at line 64 passes `prediction_intervals=True`, but this requires conformal prediction to have been run first. The chapter does not mention this prerequisite — a new reader will run this code and get no intervals without understanding why.

**Warning:**
- Section 30.9 (Interactive Dashboards) says `create_dashboard()` is from `py_visualize.dash` — verify the actual import path is `from py_visualize.dash import create_dashboard` and not `from py_visualize import create_dashboard`.
- The "processed data best practice" section uses `fit.pre` to get the fitted recipe — document that `.pre` is only available when the workflow uses `add_recipe()`, not `add_formula()`.

**Suggestion:**
- Missing: no section on saving figures to disk (`.write_html()`, `.write_image()`). This is a common need for automated reporting.
- The chapter covers 11 plotting functions but the exercises only address 5 of them. ACF/PACF, decomposition, and forecast component plots deserve exercises.

---

## Chapter 31: Financial Time Series Analysis

**Rating: 8/10 — Strong**

### Strengths

- OHLCV data structure introduction is exactly what readers need before the steps.
- ADX interpretation table (0-20: weak, 20-25: emerging, etc.) is a classic reference that adds real value.
- Hurst exponent H < 0.5 / H = 0.5 / H > 0.5 classification is well-explained with trading strategy implications.
- `handle_na` parameter documentation is clear and practical.
- The complete financial workflow example (31.7) is comprehensive and realistic.
- The multi-asset panel workflow extension is a good bonus.

### Issues

**Warning:**
- The chapter uses `from py_recipes.recipe import Recipe` (capital R) throughout — this is the `recipe()` function aliased to `Recipe`, which works but is inconsistent with most other chapters. The chapter mixes `Recipe("returns ~ .")` (capital) throughout section 31.7. This is technically valid (it imports `Recipe = recipe`, a function call) but will confuse readers comparing with other chapters that use lowercase `recipe(...)`. Standardize across the book.
- `step_detect_regime()` is described in section 31.6 as requiring the `ruptures` library — this is correct. But the chapter places it in the financial context without noting that it is also available for any time series (it appears in recipe.py as a general step at line 2960). This may cause readers to miss its utility in non-financial contexts.

**Suggestion:**
- Missing: `step_trend()` in section 31.4 only covers ADX. The CLAUDE.md mentions `step_trend` includes SMA and EMA as well. The chapter should document the full signature.
- The `step_oscillators()` signature in section 31.2 shows `rsi_periods` accepting `None` to skip RSI — but the actual source shows `rsi_periods: Optional[Union[int, List[int]]] = None`. Document the default (None = RSI computed with default period 14? or None = skip RSI?). A `None` default that means "skip" is non-obvious and needs a callout.
- No mention of data leakage risk specific to financial indicators: RSI uses past prices which is fine, but indicator parameters (window lengths) should not be tuned on in-sample data. A brief warning here would be appropriate.

---

## Chapter 32: Production Workflows

**Rating: 6/10 — Adequate but weak**

### Strengths

- The parallel processing section (32.1) is the best documentation of `n_jobs` in the entire book, with the "when to parallelize" guidance being particularly useful.
- NaN target handling section (32.2) is thorough with the three-pattern strategy table.
- Blueprint immutability explanation (32.7) connects well to the py-hardhat content from Chapter 3.
- The "putting it all together" example (32.9) is the best integrated example in the batch.

### Issues

**Warning:**
- The chapter title is "Production Workflows" but Section 32.3 (Formula Generation) and 32.4 (Recipe Grids) duplicate content from Chapter 15 ("Screening Many Models") without adding new production-specific context. If these sections are retained, they should explicitly cross-reference Chapter 15 and focus only on what is new (e.g., using them with NaN-aware CV splits).
- `wf_set.workflows[best_wf_id]` at line 570 assumes `WorkflowSet` has a `workflows` dict attribute accessible by ID. This should be verified against the actual `WorkflowSet` implementation, and if the access pattern is different, the code will fail.
- Quantile regression (32.8) is new content not introduced elsewhere in the book. It should appear in Chapter 21 (Time Series Forecasting) where it would be more contextualized, not in a "Production" chapter.

**Suggestion:**
- The chapter is missing a section on model serialization best practices: when to use `pickle.dump()` vs `save_model()` (MLflow), how to version model files, environment pinning for reproducibility.
- Missing: no guidance on CI/CD integration — how do you run `fit_resamples()` in a scheduled job? How do you pin random seeds for reproducibility across runs?
- The `verbose=1` note says it "requires tqdm" — document how to install it and what the progress bar looks like. Readers will not know if it will work or silently fail.

---

## Summary of Critical Issues (Must Fix)

| Chapter | Issue | Severity |
|---------|-------|----------|
| Ch28 | `preprocessors=` kwarg in `WorkflowSet.from_cross()` — does not exist, should be `preproc=` | Critical |
| Ch30 | `prediction_intervals=True` in `plot_forecast()` requires conformal prediction — prerequisite not stated | Critical |

## Summary of Warnings (Should Fix)

| Chapter | Issue |
|---------|-------|
| Ch25 | `StepSelectAggregator` example uses raw class API inconsistently with recipe pipeline pattern |
| Ch27 | PDF/PPTX export dependencies not listed |
| Ch27 | LLM narrative generation (`py_story.llm`) not mentioned |
| Ch29 | `recipe as Recipe` alias pattern is inconsistent with rest of book |
| Ch30 | `Workflow()` vs `workflow()` inconsistency |
| Ch31 | `step_oscillators()` default `rsi_periods=None` behavior not documented clearly |
| Ch32 | Formula generation and recipe grids duplicate Chapter 15 without added production context |
| Ch32 | `wf_set.workflows[best_wf_id]` access pattern needs verification |
