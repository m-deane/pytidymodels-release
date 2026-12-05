# Model Storytelling with py_story

**Last Updated:** 2026-03-16
**Status:** Production Ready
**Audience:** Data scientists communicating results to stakeholders
**Estimated Reading Time:** 10 minutes
**Prerequisites:** [GETTING_STARTED_GUIDE.md](./GETTING_STARTED_GUIDE.md), a fitted model

---

## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [Feature Importance Analysis](#feature-importance-analysis)
4. [Causal vs Predictive Classification](#causal-vs-predictive-classification)
5. [Executive Summary](#executive-summary)
6. [Feature Stories](#feature-stories)
7. [Feature Units](#feature-units)
8. [Shape Characterization and ICE Heterogeneity](#shape-characterization-and-ice-heterogeneity)
9. [Model Comparison with StorySet](#model-comparison-with-storyset)
10. [Common Patterns](#common-patterns)

---

## Overview

py_story generates stakeholder-friendly model explanations. Instead of raw coefficients and SHAP values, it produces plain-language narratives that non-technical audiences can act on.

**Key capabilities:**
- **ModelStory**: Explain a single fitted model with importance analysis, executive summaries, and per-feature narratives
- **StorySet**: Compare explanations across multiple models from a WorkflowSet
- **Causal distinction**: Classify features as causal levers vs predictive indicators
- **Shape analysis**: Characterize how each feature affects the target (linear, diminishing returns, U-shaped, etc.)
- **13 model-specific mechanism explanations** via ModelNarrator (linear_reg, boost_tree, rand_forest, arima_reg, prophet_reg, and more)

---

## Quick Start

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_parsnip import linear_reg
from py_story.story import ModelStory

# Fit a model
spec = linear_reg()
fit = spec.fit(data, "sales ~ temperature + promotion + day_of_week")

# Create a story
story = ModelStory(fit, data, "sales")

# Analyze and generate narrative
story.analyze_importance()
story.distinguish_causal_predictive()
print(story.generate_executive_summary())
```

ModelStory also works with WorkflowFit objects:

```python title="Illustrative: NameError. NameError: name 'linear_reg' is not defined"
from py_workflows import Workflow

wf = Workflow().add_formula("sales ~ .").add_model(linear_reg())
fit = wf.fit(data)

story = ModelStory(fit, data, "sales")
print(story.generate_executive_summary())
```

---

## Feature Importance Analysis

`analyze_importance()` returns a DataFrame with unified importance scores across different model types.

```python title="Illustrative: NameError. NameError: name 'story' is not defined"
importance = story.analyze_importance(method="auto", top_n=10)
print(importance)
```

**Parameters:**
- `method`: `"auto"` (default), `"shap"`, `"permutation"`, or `"coefficients"`
- `top_n`: Limit to top N features (default: all)

**Output columns:** `feature`, `importance` (0-1 normalized), `rank`, `method`

The `"auto"` method selects the best approach for the model type: coefficients for linear models, SHAP for tree-based models, permutation importance as fallback.

---

## Causal vs Predictive Classification

`distinguish_causal_predictive()` classifies features based on available evidence from recipe causal steps (PCMCI, VARLiNGAM), temporal ordering, and user-supplied domain knowledge.

```python title="Illustrative: NameError. NameError: name 'story' is not defined"
classification = story.distinguish_causal_predictive()
causal_features = classification[classification["causal_evidence"] == "strong"]
print(causal_features)
```

**Output columns:** `feature`, `causal_evidence` (`strong`/`moderate`/`weak`/`none`), `causal_source`, `causal_strength`, `recommendation`

Supply domain knowledge at construction time for richer classification:

```python title="Illustrative: NameError. NameError: name 'ModelStory' is not defined"
story = ModelStory(
    fit, data, "sales",
    domain_knowledge={"promotion": "Controlled by marketing team"}
)
```

---

## Executive Summary

`generate_executive_summary()` produces a structured narrative with these sections:

```python title="Illustrative: NameError. NameError: name 'story' is not defined"
summary = story.generate_executive_summary(max_features=5)
print(summary)
```

**Sections in the output:**

| Section | Content |
|---------|---------|
| Data scope | Number of observations, features, target range |
| HOW THE MODEL WORKS | Model-specific mechanism explanation (e.g., how a random forest aggregates trees) |
| Performance | R-squared interpretation, RMSE relative to target scale, MAE, MAPE |
| RESIDUAL PATTERNS | Bias detection, heteroscedasticity, autocorrelation |
| KEY DRIVERS | Top features with % importance, direction clause (positive/negative), and causal/predictive labels |
| Feature coverage | How much variance the top N features explain vs the full set |
| ACTIONABLE LEVERS | Features with causal evidence that can be manipulated |
| MODEL STRENGTHS & LIMITATIONS | What the model handles well and where it may struggle |

The ModelNarrator supports 13 model types with tailored mechanism explanations: `linear_reg`, `poisson_reg`, `decision_tree`, `rand_forest`, `boost_tree`, `lm_boost`, `svm_rbf`/`svm_linear`/`svm_poly`, `nearest_neighbor`, `arima_reg`, `prophet_reg`, `arima_boost`/`prophet_boost`, and `exp_smoothing`. Other model types receive a generic description.

---

## Feature Stories

`generate_feature_stories()` produces per-feature narrative paragraphs incorporating importance, causal evidence, relationship shape, coefficient values, ICE heterogeneity, and interactions.

```python title="Illustrative: NameError. NameError: name 'story' is not defined"
stories = story.generate_feature_stories(max_features=5)
for feature, narrative in stories.items():
    print(f"--- {feature} ---")
    print(narrative)
    print()
```

Each narrative is generated by `FeatureNarrator`, which uses 9 sentence builders to compose multi-sentence explanations covering importance ranking, causal status, relationship direction, coefficient magnitude, shape description, interaction effects, and actionable recommendations.

**Binary feature detection:** Features with only values 0 and 1 are automatically detected and described with "Switching X from 0 to 1" phrasing instead of "per unit increase." Binary features also receive differentiated recommendations (e.g., A/B testing suggestions) rather than generic advice.

**Coefficient guard:** Coefficient-based sentences (e.g., "each unit increase in X changes Y by Z") are only generated for linear model types. Tree-based and ensemble models skip these sentences to avoid misleading interpretations.

**OLS-based direction:** For tree-based models, feature direction is inferred via a lightweight OLS regression rather than PDP slope, avoiding false "nonmonotonic" labels on features that are actually monotone.

---

## Feature Units

Pass `feature_units` to get human-readable units in narratives instead of raw column names:

```python title="Illustrative: NameError. NameError: name 'ModelStory' is not defined"
story = ModelStory(
    fit, data, "sales",
    feature_units={
        "temperature": "degree",
        "promotion": "campaign",
        "price": "dollar",
    }
)

# Narratives now reference "per degree" instead of "per unit of temperature"
stories = story.generate_feature_stories()
```

The units are used by `FeatureNarrator` when describing coefficient magnitudes and relationship effects.

---

## Shape Characterization and ICE Heterogeneity

For deeper analysis, use the `RelationshipAnalyzer` directly:

```python title="Illustrative: NameError. NameError: name 'fit' is not defined"
from py_story.analysis.relationships import RelationshipAnalyzer

analyzer = RelationshipAnalyzer(fit, data, "sales")

# Characterize the shape of the PDP curve
shape = analyzer.characterize_shape("temperature")
print(shape["shape_type"])       # e.g., "diminishing_returns"
print(shape["inflection_points"])  # x-values where curvature changes
print(shape["peak_effect_range"])  # region with strongest gradient
print(shape["diminishing_point"])  # where effect drops below 50% of max
```

**Possible shape types:** `linear`, `diminishing_returns`, `accelerating`, `u_shaped`, `inverted_u`, `step_function`, `s_curve`, `complex`

ICE heterogeneity measures whether a feature's effect is consistent across observations:

```python title="Illustrative: NameError. NameError: name 'analyzer' is not defined"
ice = analyzer.compute_ice_heterogeneity("temperature", sample_size=100)
print(ice["heterogeneity_score"])  # coefficient of variation of ICE slopes
print(ice["description"])          # "homogeneous", "moderately heterogeneous",
                                   # or "highly heterogeneous"
```

High heterogeneity means the feature's effect depends on other variables -- the PDP average may be misleading. `generate_feature_stories()` automatically incorporates both shape and ICE heterogeneity into narratives when available.

---

## Model Comparison with StorySet

`StorySet` generates and compares explanations across multiple models from a `WorkflowSet`.

You can also build a `StorySet` from pre-existing `ModelStory` objects using the alternate constructor:

```python title="Illustrative: NameError. NameError: name 'lm_story' is not defined"
from py_story.story import ModelStory, StorySet

story_set = StorySet.from_stories({"lm": lm_story, "rf": rf_story, "xgb": xgb_story})
```

### From WorkflowSet results

```python title="Illustrative: NameError. NameError: name 'data' is not defined"
from py_story.story import StorySet
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, r_squared

# Set up and evaluate models
wf_set = WorkflowSet.from_cross(
    preproc={"base": "sales ~ ."},
    models={"lm": linear_reg(), "rf": rand_forest(), "xgb": boost_tree()}
)
folds = vfold_cv(data, v=5)
results = wf_set.fit_resamples(folds, metric_set(rmse, r_squared))

# Compare stories
story_set = StorySet(results, data, "sales")
stories = story_set.generate_all_stories(top_n=3, metric="rmse")

# Per-model executive summaries
for wflow_id, model_story in stories.items():
    print(f"=== {wflow_id} ===")
    print(model_story.generate_executive_summary())

# Cross-model importance comparison (wide-format DataFrame)
comparison = story_set.compare_importance(normalize=True)
print(comparison)

# Identify features that are important across all models
stable = story_set.identify_stable_features()
print(stable)

# Consensus narrative
consensus = story_set.generate_consensus_story(max_features=5)
print(consensus)
```

**StorySet key methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `generate_all_stories(top_n, metric)` | `dict[str, ModelStory]` | Generate stories for top N workflows |
| `compare_importance(normalize)` | `pd.DataFrame` | Wide-format importance comparison |
| `identify_stable_features()` | `pd.DataFrame` | Features consistently important across models |
| `generate_consensus_story(max_features)` | `str` | Meta-narrative of cross-model agreement with methodological note explaining why models may disagree |

---

## Common Patterns

**Analyzing interactions before generating stories:**

```python title="Illustrative: NameError. NameError: name 'ModelStory' is not defined"
story = ModelStory(fit, data, "sales")
story.analyze_importance()
story.analyze_interactions(top_n=10)  # SHAP interaction values
story.distinguish_causal_predictive()
stories = story.generate_feature_stories()  # interactions are now included in narratives
```

**Getting a full analysis summary:**

```python title="Illustrative: NameError. NameError: name 'story' is not defined"
summary = story.get_analysis_summary(include_interactions=True)
# Returns dict with keys: importance, relationships, causal_classification, interactions
```

**Relationship analysis with different methods:**

```python title="Illustrative: NameError. NameError: name 'story' is not defined"
# Partial Dependence Plots (default)
pdps = story.analyze_relationships(method="pdp")

# Individual Conditional Expectation
ice = story.analyze_relationships(method="ice")

# Accumulated Local Effects (less biased with correlated features)
ale = story.analyze_relationships(method="ale")
```

---

## A JSON record, and the number guard

`story.export_json(path)` writes the same record as `story_to_dict(story)` and `generate_json_report`. The record has `target`, `model_type`, `n_rows`, `importance` and `sensitivity_caveats`. It has no figures. On a 40-row line `y = 2x + 1` the first note is `small_sample`.

`check_enhanced_narrative` reads `.99`, `1.25e3` and `1_250` as the numbers they spell. A rewrite of `0.82` as `82%` is still refused. "ninety" is still not a number. Chapter 156 has the four-row table.

## Related Guides

- [GETTING_STARTED_GUIDE.md](./GETTING_STARTED_GUIDE.md) -- fitting models
- [COMPLETE_MODEL_REFERENCE.md](./COMPLETE_MODEL_REFERENCE.md) -- model types and parameters
- [COMPLETE_WORKFLOW_REFERENCE.md](./COMPLETE_WORKFLOW_REFERENCE.md) -- workflows and WorkflowFit
- [COMPLETE_WORKFLOWSET_REFERENCE.md](./COMPLETE_WORKFLOWSET_REFERENCE.md) -- multi-model comparison
