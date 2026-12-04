# Library Cross-Reference Audit: Iteration 1 - Uncovered Chapters

**Date:** 2026-03-06
**Scope:** Ch7, Ch27, Ch29, Ch30, Ch32, Appendix
**Auditor:** Claude Opus 4.6 (agent: iter1-uncovered)

## Summary Table

| Chapter | CRITICAL | HIGH | MEDIUM | LOW | Total |
|---------|----------|------|--------|-----|-------|
| Ch7: A Model Workflow | 0 | 1 | 3 | 1 | 5 |
| Ch27: Model Storytelling | 0 | 3 | 4 | 1 | 8 |
| Ch29: MLflow Tracking | 0 | 2 | 3 | 1 | 6 |
| Ch30: Visualizations | 0 | 2 | 3 | 1 | 6 |
| Ch32: Production Workflows | 0 | 2 | 3 | 1 | 6 |
| Appendix: Debugging | 0 | 1 | 2 | 2 | 5 |
| **TOTAL** | **0** | **11** | **18** | **7** | **36** |

---

## Chapter 7: A Model Workflow

### (A) Factual Errors

No factual errors found. The chapter accurately describes the workflow composition, fit/predict lifecycle, and immutability patterns. The code examples use correct API conventions (`.pred` column, `metric`/`value` output columns, etc.).

### (B) Gaps / Missing Depth

**[HIGH] B7-1: No discussion of sklearn Pipeline comparison or the conceptual lineage**
The chapter introduces workflows without relating them to the widely known `sklearn.Pipeline` concept. Harrell (RMS, Ch1) and the XGBoost book both emphasize the importance of framing new tools in terms of what practitioners already know. Readers coming from scikit-learn will wonder: "How is this different from a Pipeline?" A brief comparison (1-2 paragraphs) would ground the concept:
- sklearn Pipeline: fixed linear sequence of transformers + estimator
- py-tidymodels Workflow: formula OR recipe + model, with immutability and composability
- Workflow supports nested/global fitting, conformal prediction, forecasting -- features Pipeline lacks

**[MEDIUM] B7-2: Missing guidance on when fit_nested per_group_prep matters**
The chapter mentions `per_group_prep=True` is the default for `Workflow.fit_nested()` but does not explain the statistical implications. Per-group prep means each group gets its own normalization parameters, which can be problematic when groups have very different sizes. The CLAUDE.md notes that `WorkflowSet.fit_nested()` defaults to `per_group_prep=False` for performance. This discrepancy deserves explanation.

**[MEDIUM] B7-3: No mention of recipe step ordering as a common failure mode**
The chapter introduces recipes but does not warn about step ordering (feature creation before filtering). This is the #1 debugging issue covered in the Appendix (Section 1). A brief forward-reference or warning would prevent the most common workflow failure.

**[MEDIUM] B7-4: Serialization section lacks versioning/compatibility warnings**
The serialization section shows plain pickle but does not mention that pickled models are tied to the library version. The MLflow chapter (Ch29) addresses this via the MLflow flavor, but Ch7 should at least note that raw pickle is fragile across library upgrades. Reference: Machine Learning Engineering with Python (Ch1) discusses serialization portability.

### (C) Enhancement Opportunities

**[LOW] C7-1: Add a diagram or table comparing formula path vs recipe path data flow**
The text describes both paths but a side-by-side comparison (formula: mold -> fit -> forge -> predict vs recipe: prep -> bake -> fit -> bake -> predict) would make the dual-path architecture immediately clear.

---

## Chapter 27: Model Storytelling and Reporting

### (A) Factual Errors

No factual errors found. The API descriptions for ModelStory, StorySet, analyze_importance(), analyze_relationships(), and distinguish_causal_predictive() are accurate.

### (B) Gaps / Missing Depth

**[HIGH] B27-1: ALE plot description omits the critical advantage over PDPs for correlated features**
Section 27.4 lists PDP, ICE, and ALE as options for `analyze_relationships()` but gives only a one-line description of each. Molnar (Interpretable ML, Ch3) devotes extensive treatment to the fundamental flaw of PDPs with correlated features: they average over physically impossible data instances, creating misleading effect estimates. ALE plots fix this by computing conditional differences rather than marginal averages. The chapter should explain:
- Why PDPs can be misleading when features are correlated (marginal averaging over impossible combinations)
- How ALE corrects this (conditional local effects, accumulated differences)
- The practical recommendation: default to ALE when features are correlated

Without this, readers may default to PDP and produce misleading relationship visualizations for stakeholders.

**[HIGH] B27-2: Missing discussion of SHAP theoretical foundation**
Section 27.3 introduces SHAP as a method but never explains what SHAP values actually represent. Molnar (Ch5) provides the key insight: SHAP values are the unique set of additive feature attributions satisfying the axioms of local accuracy, missingness, and consistency, derived from cooperative game theory (Shapley values). Without this foundation, readers cannot distinguish SHAP from permutation importance at a conceptual level. At minimum, the chapter should explain:
- SHAP values decompose each prediction into feature contributions that sum to the prediction
- This is a local method (per-prediction), aggregated to global importance by averaging absolute values
- TreeSHAP is exact for tree models; KernelSHAP is an approximation for any model

**[HIGH] B27-3: Causal reasoning section lacks formal framework for causal claims**
Section 27.5 distinguishes "causal drivers" from "predictive indicators" but does not provide a formal framework for when causal claims are warranted. The Causal AI book and Causal Inference in Python emphasize that causal inference requires either:
1. Randomized experiments (A/B tests)
2. Instrumental variables, difference-in-differences, or regression discontinuity designs
3. Structural causal models with the do-calculus
4. Granger causality (for time series, with strong caveats)

The chapter implies that domain knowledge + temporal precedence = causal evidence, which is an oversimplification. A warning that "correlation + domain knowledge does not prove causation" and a brief mention of the formal requirements would strengthen the chapter significantly.

**[MEDIUM] B27-4: No discussion of explanation stability/reliability**
Molnar (Ch1) emphasizes that explanations should be evaluated on stability (similar instances produce similar explanations) and consistency (similar models produce similar explanations). The chapter does not discuss how to validate that the importance rankings and relationship shapes are stable across bootstrap samples or CV folds. StorySet's `identify_stable_features()` partially addresses this, but the concept deserves explicit treatment.

**[MEDIUM] B27-5: Missing treatment of feature interaction importance**
Section 27.6 mentions `analyze_interactions()` briefly but does not explain how interactions are detected or measured. Molnar (Ch4) describes Friedman's H-statistic as the standard approach. The XGBoost book discusses how tree-based models naturally capture interactions. The chapter should explain:
- How interactions are measured (H-statistic or SHAP interaction values)
- Why interactions matter for stakeholder communication
- When to explicitly add interaction terms vs. relying on the model

**[MEDIUM] B27-6: Storytelling With Data principles not applied**
Cole Nussbaumer Knaflic (Storytelling With Data) establishes key principles: minimize cognitive load, use preattentive attributes, follow the 3-Minute Story/Big Idea framework, and use storyboarding. The chapter focuses on automated narrative generation but misses the opportunity to teach these communication principles:
- Visual hierarchy in the dashboard layout
- The "Big Idea" concept for executive summaries
- Decluttering: remove chartjunk, maximize data-ink ratio
- Audience-centric design: different outputs for different stakeholders

**[MEDIUM] B27-7: No discussion of limitations of automated narrative generation**
The chapter presents `generate_executive_summary()` and `generate_feature_stories()` as producing stakeholder-ready text, but does not discuss their limitations:
- Automated narratives may miss domain-specific nuances
- Generated text should be reviewed and edited by a domain expert
- LLM-enhanced narratives (mentioned but not detailed) carry hallucination risks

### (C) Enhancement Opportunities

**[LOW] C27-1: Add a comparison table of PDP vs ICE vs ALE strengths/weaknesses**
A concise table (like the one in Molnar Ch3) would help readers choose the right relationship visualization method.

---

## Chapter 29: Experiment Tracking with MLflow

### (A) Factual Errors

No factual errors found. The API descriptions for save_model, load_model, register_model, transition_model_stage, compare_model_versions, ModelCard, log_prediction_batch, and detect_data_drift are all accurate.

### (B) Gaps / Missing Depth

**[HIGH] B29-1: Missing discussion of experiment design and what to track**
The chapter shows how to log parameters and metrics but does not provide guidance on experiment design. Machine Learning Engineering with Python (Ch1) emphasizes:
- Defining a clear experimental protocol before running experiments
- Tracking not just metrics but also data versions, code versions, and environment specs
- Using controlled variable testing (change one thing at a time)
- The importance of baseline models as reference points

The chapter would benefit from a section on "Designing Experiments" that covers what to vary, what to hold constant, and how to structure comparison groups.

**[HIGH] B29-2: Drift detection section lacks treatment of concept drift vs data drift**
Section 29.6 covers data drift (feature distribution changes) but does not distinguish it from concept drift (the relationship between features and target changes). This is a critical distinction from Machine Learning Engineering with Python and the ML Solutions Architect Handbook:
- **Data drift** (covariate shift): P(X) changes but P(Y|X) stays the same
- **Concept drift**: P(Y|X) changes, meaning the model's learned relationships become invalid
- **Label drift**: P(Y) changes

The KS test described in the chapter only detects data drift. Concept drift requires monitoring prediction performance over time (tracking RMSE/MAE against actuals). The chapter's monitoring loop partially addresses this by logging actuals, but the conceptual distinction should be explicit.

**[MEDIUM] B29-3: Model card section lacks reference to established standards**
The ModelCard class is described as generating "standardized documentation" but does not reference the Google Model Cards for Model Reporting paper (Mitchell et al., 2019) or the Hugging Face model card specification. These established standards define sections like: intended uses, out-of-scope uses, training data demographics, evaluation data, ethical considerations, and caveats. The chapter's auto-populated sections (model type, training data summary, metrics) are a good start but miss key governance sections like fairness analysis and limitations.

**[MEDIUM] B29-4: No discussion of MLflow alternatives and when to choose them**
The chapter is entirely MLflow-focused but does not mention alternatives like Weights & Biases, Neptune, CometML, or even simple file-based tracking. A brief comparison would help readers understand when MLflow is the right choice:
- MLflow: open-source, self-hosted, good for on-premise
- W&B: cloud-hosted, better collaboration features, experiment comparison UI
- Simple logging: appropriate for small teams, minimal overhead

**[MEDIUM] B29-5: Missing discussion of reproducibility beyond tracking**
The chapter tracks parameters and metrics but does not discuss full reproducibility: pinning random seeds, recording library versions, containerizing environments, or using deterministic training. Machine Learning Engineering with Python emphasizes that tracking alone is insufficient for reproducibility.

### (C) Enhancement Opportunities

**[LOW] C29-1: Add a checklist for "production readiness" before model promotion**
A bulleted checklist (performance threshold met, model card complete, drift baseline established, monitoring loop configured) would give practitioners a concrete gate to clear before promoting to Production.

---

## Chapter 30: Interactive Visualizations and Dashboards

### (A) Factual Errors

No factual errors found. The 11 plotting functions are accurately described, and the theme system documentation is correct.

### (B) Gaps / Missing Depth

**[HIGH] B30-1: No discussion of visualization design principles**
The chapter describes what each function does but not how to design effective visualizations. Storytelling With Data (Knaflic) provides foundational principles that are absent:
- **Preattentive attributes**: color, size, and position should encode the most important information
- **Cognitive load**: every visual element should serve a purpose; remove gridlines, borders, and decorations that don't carry data
- **Data-ink ratio**: maximize the proportion of ink that represents data
- **Gestalt principles**: proximity, similarity, and enclosure guide how viewers group elements
- **Color blindness**: ~8% of males have color vision deficiency; always test with colorblind-safe palettes

The chapter assumes readers know how to design good charts and focuses only on the API. Adding even a brief "Design Principles" section would significantly improve the chapter.

**[HIGH] B30-2: ACF/PACF interpretation guidance is incomplete**
Section 30.3 shows how to generate ACF/PACF plots but provides only a brief interpretation guide. Forecasting: Principles and Practice (Hyndman & Athanasopoulos, Ch8) provides the essential patterns:
- ACF cuts off at lag q, PACF tails off -> MA(q) model
- ACF tails off, PACF cuts off at lag p -> AR(p) model
- Both tail off -> ARMA(p,q) model
- Seasonal spikes at lag s, 2s, 3s -> seasonal component needed
- Significance bounds at +/- 1.96/sqrt(n) for the white noise test

The chapter mentions the significance bands but not the AR/MA identification patterns. Since the chapter explicitly says "Use plot_acf() and plot_pacf() together to determine ARIMA order selection", it should provide the interpretation rules.

**[MEDIUM] B30-3: No discussion of when to use static vs interactive charts**
The chapter defaults to Plotly (interactive) for everything, but not all situations call for interactive charts:
- Printed reports -> static (matplotlib/PDF export)
- Jupyter notebooks -> interactive useful for exploration
- Presentations -> static or minimally interactive
- Dashboards -> fully interactive

Data Storytelling with Altair discusses this trade-off. The chapter should note that `fig.write_image("plot.png")` or `fig.write_image("plot.pdf")` can export static versions for print contexts.

**[MEDIUM] B30-4: Decomposition section lacks guidance on additive vs multiplicative choice**
Section 30.5 shows `model="additive"` and `model="multiplicative"` as options but does not explain when to use which. Forecasting: Principles and Practice (Ch6) provides the rule: if the seasonal variation is roughly constant regardless of the level of the time series, use additive; if seasonal variation increases proportionally with the level, use multiplicative. A log transformation converts multiplicative seasonality to additive.

**[MEDIUM] B30-5: Dashboard section missing accessibility considerations**
The dashboard section describes themes and layouts but does not mention accessibility:
- Color contrast ratios for readability (WCAG 2.1 AA requires 4.5:1)
- Alternative text for charts
- Keyboard navigation
- Screen reader compatibility

### (C) Enhancement Opportunities

**[LOW] C30-1: Add a "chart selection guide" mapping analysis questions to plot functions**
A table like "I want to compare model performance -> plot_model_comparison()" would help readers quickly find the right function.

---

## Chapter 32: Production Workflows

### (A) Factual Errors

No factual errors found. The parallel processing documentation, NaN handling parameters, formula generation, leakage prevention defaults, and conformal prediction methods are all accurately described.

### (B) Gaps / Missing Depth

**[HIGH] B32-1: Missing treatment of CI/CD for ML pipelines**
The chapter covers production-grade features of the library but does not discuss the deployment infrastructure. Machine Learning Engineering with Python (Ch1) identifies CI/CD as essential for production ML:
- Automated testing of model training pipelines
- Validation gates (model performance threshold, data quality checks)
- Blue/green or canary deployments for model updates
- Rollback procedures when a new model performs worse

The chapter focuses on what py-tidymodels provides but not how to operationalize it. Even a brief "Production Deployment Patterns" section would help readers bridge the gap.

**[HIGH] B32-2: Memory management and scaling considerations missing**
The chapter discusses parallelization but not memory management. The CLAUDE.md notes that "n_jobs=-1 can cause OS OOM kills at scale (120+ parallel fits)." Key production concerns absent from the chapter:
- Memory estimation: each parallel worker needs a copy of the data + model
- For 50 groups x 10 models with 1M rows: estimate memory before launching
- Strategies: chunk processing, reduce data per worker, use sequential for large datasets
- The ML Solutions Architect Handbook discusses horizontal vs vertical scaling

**[MEDIUM] B32-3: Data leakage section could be more comprehensive**
Section 32.5 covers leakage in rolling/expanding windows but misses other common sources:
- Target leakage from features derived from future data (e.g., using future month's average as a feature)
- Group leakage in nested fitting when groups are not truly independent
- Look-ahead bias in feature selection (using full dataset to select features before CV)
- The Python Feature Engineering Cookbook and Feature Engineering for Time Series courses provide comprehensive treatment

**[MEDIUM] B32-4: No discussion of data validation for production pipelines**
Production pipelines need data validation before model fitting:
- Schema validation (expected columns, types, ranges)
- Statistical validation (feature distributions within expected bounds)
- Completeness checks (acceptable missing data thresholds)
- Outlier detection and handling policies

Machine Learning Engineering with Python and the ML Solutions Architect Handbook both emphasize data validation as a production requirement.

**[MEDIUM] B32-5: Section numbering skip: 32.3 jumps to 32.5**
Section 32.4 is missing. The chapter goes from "32.3 Formula and Recipe Generation" to "32.5 Data Leakage Prevention". This is likely a numbering error.

### (C) Enhancement Opportunities

**[LOW] C32-1: Add a production checklist summarizing all the chapter's features**
A checklist at the end (NaN handling configured? Parallel processing benchmarked? Leakage prevention verified? Conformal intervals computed? Blueprint serializable?) would serve as a quick reference for practitioners preparing pipelines for production.

---

## Appendix: Debugging py-tidymodels

### (A) Factual Errors

No factual errors found. The 10 debugging entries accurately describe the error messages, causes, and fixes. Column name conventions, parameter conventions, and API patterns are correct.

### (B) Gaps / Missing Depth

**[HIGH] B-A-1: Missing debugging entries for common time series model failures**
The appendix covers 10 issues but misses several common time series debugging scenarios:
- **ARIMA convergence failures**: "ValueError: Non-stationary starting autoregressive parameters" -- fix by differencing or using auto_arima
- **Prophet model failures with non-daily data**: Prophet expects a `ds` column with datetime; passing numeric or non-daily indices causes cryptic errors
- **Forecast horizon mismatches**: requesting `forecast(horizon=12)` when training data is daily produces 12 daily forecasts, not 12 monthly forecasts
- **Group column not in data for fit_nested()**: "KeyError: 'store_id'" when the group column is missing or misspelled
- Modern Time Series Forecasting with Python and Forecasting: Principles and Practice both document these as common practitioner pitfalls

**[MEDIUM] B-A-2: No debugging guidance for performance/speed issues**
The appendix focuses on errors but not performance debugging:
- Model fitting is slow: check n_jobs, consider reducing CV folds, use simpler models first
- Memory errors: reduce parallel workers, chunk large datasets
- Recipe baking is slow: check for expensive steps like step_boruta with many features
- These are common production debugging scenarios

**[MEDIUM] B-A-3: step_rolling parameter name inconsistency**
Entry 2 uses `stats=["mean"]` for `step_rolling()`, but the CLAUDE.md Parameter Conventions table shows `stats=["mean", "std"]` for step_rolling and `statistics=["mean","std"]` for step_ewm/step_expanding. The Quick Reference table (line 399) also uses `stats`. This is correct but the difference between `stats` (step_rolling) and `statistics` (step_ewm/step_expanding) is a common source of confusion that deserves its own debugging entry or at least a note in the parameter conventions table.

### (C) Enhancement Opportunities

**[LOW] C-A-1: Add a "debugging workflow" flowchart**
A decision tree: "Is the error in prep/bake? -> Check recipe step ordering. Is the error in fit? -> Check for NaN, check formula. Is the error in predict? -> Check column alignment" would help readers systematically diagnose issues.

**[LOW] C-A-2: Add error message search index**
An alphabetical index of error messages mapping to the relevant debugging entry would make the appendix more useful as a reference (e.g., "KeyError: '.estimate' -> Entry 3").

---

## Cross-Cutting Observations

### 1. Consistent gap: no mention of sklearn equivalents
Ch7, Ch27, Ch29, and Ch32 all introduce py-tidymodels concepts without mapping them to sklearn equivalents. Many readers will be coming from sklearn and benefit from explicit comparisons:
- Workflow -> Pipeline
- Recipe -> ColumnTransformer + FunctionTransformer chain
- WorkflowSet -> no direct equivalent (manual loop over pipelines)
- ModelStory -> no direct equivalent (manual SHAP + plotting)

### 2. Reference materials underutilized
The library contains 154 book summaries and 10 courses, but several chapters could benefit from deeper engagement:
- Molnar's Interpretable ML is directly relevant to Ch27 but only superficially referenced
- Forecasting: Principles and Practice is directly relevant to Ch30 (ACF/PACF) and Ch32 (production forecasting) but not cited
- Storytelling With Data principles are absent from Ch27 (storytelling) and Ch30 (visualization)
- Machine Learning Engineering with Python is directly relevant to Ch29 (MLflow) and Ch32 (production) but not referenced

### 3. Section numbering error in Ch32
Section 32.4 is missing, jumping from 32.3 to 32.5. This should be fixed to maintain document integrity.
