# Model Storytelling

This guide covers py-story, which generates stakeholder-friendly model explanations and reports.

## Overview

py-story bridges the gap between technical model outputs and business understanding by providing:

* **ModelStory**: explanations for one fitted model. `target_col` is required.
* **StorySet**: compare explanations across models. `target_col` is required. Build it from workflow-set results, or from stories you already have with `StorySet.from_stories`.
* Feature importance (`analyze_importance`) from coefficients, permutation, or SHAP
* Relationship curves (`analyze_relationships`) for partial dependence, ICE, and ALE
* `plot_importance` and `plot_relationships` (plural)
* `generate_executive_summary` for a plain-language narrative
* `create_dashboard`, which returns a Plotly figure
* HTML export through `export_report`. PDF falls back to HTML when WeasyPrint is absent. PowerPoint needs `python-pptx`.

## Quick Start

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
importance = story.analyze_importance(method="coefficients")
print(importance[["feature", "importance", "rank"]].to_string(index=False))
fig = story.plot_relationships(features=["x1", "x2"])
print(type(fig).__name__)
```

## Feature Importance

`analyze_importance` accepts `method="coefficients"`, `"permutation"`, `"shap"`, or `"auto"`. `"auto"` tries SHAP first. On a linear model, `"coefficients"` ranks by the absolute standardised coefficient and does not need the SHAP package.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")

coef_importance = story.analyze_importance(method="coefficients")
print(coef_importance[["feature", "importance", "coefficient"]].to_string(index=False))

perm_importance = story.analyze_importance(method="permutation")
print(perm_importance[["feature", "importance"]].to_string(index=False))

fig = story.plot_importance(top_n=2)
print(type(fig).__name__)
```

!!! note

    `plot_importance` draws a horizontal bar chart of the importance table already computed, or of a fresh `analyze_importance()` call when none is cached. For a linear model fitted with `method="coefficients"`, the score is the absolute standardised coefficient.

## Relationship Visualization

`analyze_relationships(method=...)` returns a dict of feature name to curve. `plot_relationships` draws the cached partial-dependence curves. ICE curves are wide (`obs_0`, `obs_1`, ...) and are not stored in that cache.

### Partial Dependence Plots (PDPs)

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
curves = story.analyze_relationships(features=["x1", "x2"], method="pdp", grid_resolution=8)
print(curves["x1"][["feature_value", "effect"]].head(3).to_string(index=False))
fig = story.plot_relationships(features=["x1", "x2"])
print(type(fig).__name__)
```

!!! note

    A partial dependence curve is the average prediction as one feature moves across a grid and the others stay at their observed values. A straight line is what a linear model produces. A flat line means that feature barely moves the prediction.

### ICE Plots

Individual conditional expectation curves show the prediction path for each observation:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
ice = story.analyze_relationships(features=["x1"], method="ice", grid_resolution=6)
print(list(ice["x1"].columns[:4]))
print(ice["x1"].shape)
```

### ALE Plots

Accumulated local effects are the local alternative to partial dependence when predictors are correlated:

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = x1 + rng.normal(scale=0.3, size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
ale = story.analyze_relationships(features=["x1"], method="ale", grid_resolution=6)
print(ale["x1"][["feature_value", "effect", "relationship_type"]].head(3).to_string(index=False))
```

!!! note

    ALE computes effects inside small windows of the feature, so it does not average over combinations of `x1` and `x2` that never occur. Prefer it when those predictors move together.

## Multi-Model Comparison

`StorySet` compares stories. The constructor is `StorySet(workflow_set_results, data, target_col)`. When the stories already exist, `from_stories` skips the workflow-set object. `compare_importance` needs `analyze_importance()` on each story first.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory, StorySet

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
ols = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
ridge = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=0.2)).fit(data)
story_ols = ModelStory(ols, data, target_col="y")
story_ridge = ModelStory(ridge, data, target_col="y")
story_ols.analyze_importance(method="coefficients")
story_ridge.analyze_importance(method="coefficients")
story_set = StorySet.from_stories({"ols": story_ols, "ridge": story_ridge}, target_col="y")
comparison = story_set.compare_importance()
print(comparison.to_string())
print(story_set.generate_consensus_story(max_features=2)[:240])
```

## Report Export

`ModelStory.export_report` writes an HTML file. `generate_pdf_report` uses WeasyPrint when it is installed and otherwise writes HTML beside the requested path. `generate_pptx_report` needs `python-pptx`.

```python
import os
import tempfile
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory
from py_story.export import generate_pdf_report, generate_pptx_report

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
story.analyze_importance(method="coefficients")

html_path = os.path.join(tempfile.mkdtemp(), "report.html")
print(story.export_report(html_path, title="Linear model"))
pdf_path = os.path.join(tempfile.mkdtemp(), "report.pdf")
print(generate_pdf_report(story, pdf_path, title="Linear model"))
pptx_path = os.path.join(tempfile.mkdtemp(), "report.pptx")
try:
    print(generate_pptx_report(story, pptx_path, title="Linear model"))
except ImportError as exc:
    print(exc)
```

## Narratives

`generate_executive_summary(split="train")` writes the narrative from the training metrics. `split="test"` is the default and falls back to train, with a warning, when the fit has not been evaluated.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
story.analyze_importance(method="coefficients")
print(story.generate_executive_summary(max_features=2, split="train"))
```

`NarrativeEnhancer` can rewrite that text with an OpenAI or Anthropic client. Constructing it with `backend=None` does not call a service. Calling `enhance_summary` needs an API key and is not shown here.

```python
from py_story.llm.narrative_enhancer import NarrativeEnhancer

enhancer = NarrativeEnhancer(backend=None)
print(enhancer.backend)
```

## Dashboard

`create_dashboard` returns a Plotly figure. It does not start a server.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
story.analyze_importance(method="coefficients")
fig = story.create_dashboard(title="Linear model")
print(type(fig).__name__)
```

## Visualization Modules

`py_story.visualizations` provides the plotting functions used above and the ones below. All of these names import from the package:

```python
from py_story.visualizations import (
    plot_coefficient_forest,
    plot_coefficient_comparison,
    plot_vif_chart,
    plot_residuals_vs_fitted,
    plot_qq,
    plot_residual_histogram,
    plot_scale_location,
    plot_residual_diagnostics_panel,
    plot_residuals_vs_predictor,
    plot_variable_deepdive,
    plot_variable_comparison,
    create_enhanced_dashboard,
    create_stakeholder_summary,
    create_diagnostic_report,
    plot_model_metrics_comparison,
    plot_feature_importance_heatmap,
    create_model_comparison_dashboard,
    plot_prediction_comparison,
    plot_model_ranking_table,
)

print(plot_coefficient_forest.__name__)
```

### Coefficient Plots

`plot_coefficient_forest` needs `variable` and `coefficient`. Confidence-interval columns are optional (`conf_low` / `conf_high`). A linear `extract_outputs()` coefficient frame uses `ci_0.025` and `ci_0.975`, and it includes `vif` for the predictors.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story.visualizations import (
    plot_coefficient_forest,
    plot_coefficient_comparison,
    plot_vif_chart,
)

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
ols = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
ridge = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=0.2)).fit(data)
_, ols_coef, _ = ols.extract_outputs()
_, ridge_coef, _ = ridge.extract_outputs()
print(type(plot_coefficient_forest(ols_coef)).__name__)
print(type(plot_coefficient_comparison({"OLS": ols_coef, "Ridge": ridge_coef})).__name__)
print(type(plot_vif_chart(ols_coef)).__name__)
```

!!! note

    `plot_vif_chart` requires a `vif` column. Bars for predictors are drawn from that column. The intercept row is `NaN` and is omitted from the chart.

### Residual Diagnostics

These functions take the outputs frame from `extract_outputs()` (columns `fitted` and `residuals`). `plot_residuals_vs_predictor` also takes the original data and the predictor name.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story.visualizations import (
    plot_residuals_vs_fitted,
    plot_qq,
    plot_residual_histogram,
    plot_scale_location,
    plot_residual_diagnostics_panel,
    plot_residuals_vs_predictor,
)

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
outputs, _, _ = fit.extract_outputs()
for fig in (
    plot_residuals_vs_fitted(outputs),
    plot_qq(outputs),
    plot_residual_histogram(outputs),
    plot_scale_location(outputs),
    plot_residual_diagnostics_panel(outputs),
    plot_residuals_vs_predictor(outputs, data, "x1"),
):
    print(type(fig).__name__)
```

!!! note

    `plot_residual_diagnostics_panel` combines residuals versus fitted, a Q-Q plot, a histogram, and a scale-location plot in one figure.

### Variable Deep-Dive

`plot_variable_deepdive` takes the feature name, the data, that feature's PDP frame, and the importance frame. `plot_variable_comparison` takes the feature names, the data, the importance frame, and a dict of PDP frames.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory
from py_story.visualizations import plot_variable_deepdive, plot_variable_comparison

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
importance = story.analyze_importance(method="coefficients")
curves = story.analyze_relationships(features=["x1", "x2"], method="pdp", grid_resolution=8)
_, coefficients, _ = fit.extract_outputs()
deep = plot_variable_deepdive(
    "x1", data, curves["x1"], importance, coefficients_df=coefficients, target_col="y"
)
compared = plot_variable_comparison(
    ["x1", "x2"], data, importance, curves, coefficients_df=coefficients
)
print(type(deep).__name__, type(compared).__name__)
```

### Enhanced Dashboard

`create_enhanced_dashboard`, `create_stakeholder_summary`, and `create_diagnostic_report` return Plotly figures. They read a wide stats frame whose columns are metric names (`rmse`, `mae`, `rsq`). `extract_outputs()` stores stats in long form (`metric`, `value`, `split`), and the R-squared row is named `r_squared`, so the example pivots it.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory
from py_story.visualizations import (
    create_enhanced_dashboard,
    create_stakeholder_summary,
    create_diagnostic_report,
)

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
story = ModelStory(fit, data, target_col="y")
importance = story.analyze_importance(method="coefficients")
curves = story.analyze_relationships(features=["x1", "x2"], method="pdp", grid_resolution=8)
outputs, coefficients, stats = fit.extract_outputs()
wide = (
    stats.loc[stats["split"] == "train"]
    .drop_duplicates("metric")
    .set_index("metric")["value"]
    .to_frame()
    .T.reset_index(drop=True)
)
wide = wide.rename(columns={"r_squared": "rsq"})
print(type(create_enhanced_dashboard(
    importance, curves, wide, coefficients_df=coefficients, outputs_df=outputs, formula="y ~ x1 + x2"
)).__name__)
print(type(create_stakeholder_summary(importance, wide, model_name="OLS", target_name="y")).__name__)
print(type(create_diagnostic_report(outputs, coefficients, wide)).__name__)
```

### Model Comparison Dashboard

`create_model_comparison_dashboard` also returns a figure. Each model entry needs `outputs`, `coefficients`, `stats`, and `importance`. The stats frame is wide, as above. `plot_model_metrics_comparison` and `plot_model_ranking_table` read the same wide frame. `plot_feature_importance_heatmap` and `plot_prediction_comparison` read importance and outputs frames.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story import ModelStory
from py_story.visualizations import (
    plot_model_metrics_comparison,
    plot_feature_importance_heatmap,
    create_model_comparison_dashboard,
    plot_prediction_comparison,
    plot_model_ranking_table,
)

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": x1, "x2": x2, "y": y})


def wide_stats(stats):
    wide = (
        stats.loc[stats["split"] == "train"]
        .drop_duplicates("metric")
        .set_index("metric")["value"]
        .to_frame()
        .T.reset_index(drop=True)
    )
    return wide.rename(columns={"r_squared": "rsq"})


ols = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
ridge = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg(penalty=0.2)).fit(data)
ols_story = ModelStory(ols, data, target_col="y")
ridge_story = ModelStory(ridge, data, target_col="y")
ols_imp = ols_story.analyze_importance(method="coefficients")
ridge_imp = ridge_story.analyze_importance(method="coefficients")
ols_out, ols_coef, ols_stats = ols.extract_outputs()
ridge_out, ridge_coef, ridge_stats = ridge.extract_outputs()
stats_map = {"OLS": wide_stats(ols_stats), "Ridge": wide_stats(ridge_stats)}
print(type(plot_model_metrics_comparison(stats_map, metrics=["rmse", "mae", "rsq"])).__name__)
print(type(plot_feature_importance_heatmap({"OLS": ols_imp, "Ridge": ridge_imp})).__name__)
print(type(plot_prediction_comparison(
    {"OLS": ols_out, "Ridge": ridge_out}, date_col="date"
)).__name__)
print(type(plot_model_ranking_table(stats_map, metrics=["rmse", "mae", "rsq"])).__name__)
models = {
    "OLS": {"outputs": ols_out, "coefficients": ols_coef, "stats": stats_map["OLS"], "importance": ols_imp},
    "Ridge": {
        "outputs": ridge_out,
        "coefficients": ridge_coef,
        "stats": stats_map["Ridge"],
        "importance": ridge_imp,
    },
}
print(type(create_model_comparison_dashboard(models)).__name__)
```

### Diagnostic Analysis

`DiagnosticAnalyzer` takes the outputs frame, an optional coefficient frame, optional data, and `alpha`. `run_all_tests` runs normality, homoscedasticity, autocorrelation, and, when coefficients are passed, multicollinearity, plus outlier and influence checks.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow
from py_story.analysis.diagnostics import DiagnosticAnalyzer

rng = np.random.default_rng(0)
n = 40
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y = 2.0 + 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.3, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)
outputs, coefficients, _ = fit.extract_outputs()
analyzer = DiagnosticAnalyzer(outputs, coefficients, data=data, alpha=0.05)
results = analyzer.run_all_tests()
print(sorted(results))
print(results["normality"].get("passed"), results["autocorrelation"].get("passed"))
```

!!! note

    `run_all_tests()` returns a dict. The keys are `normality`, `homoscedasticity`, `autocorrelation`, `outliers`, `influential`, and `multicollinearity` when a coefficient frame was supplied. Each test dict includes a `passed` flag.

## Variable report

`variable_report` writes a one-page EDA pack for one column: distribution, an Augmented Dickey-Fuller check, the autocorrelation function, the relationship to an optional target, and any selection votes supplied for that column. `variable_reports` does the same for a shortlist. `output="pdf"` uses WeasyPrint when it is installed. The page describes the observed series and does not fit a model.

```python
import numpy as np
import pandas as pd
from py_story import variable_report

rng = np.random.default_rng(0)
n = 40
price = rng.normal(size=n).cumsum()
sales = 0.4 * price + rng.normal(scale=0.5, size=n)
data = pd.DataFrame(
    {
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "price": price,
        "sales": sales,
    }
)
html = variable_report(data, "price", target="sales", date_col="date")
print(html.split("<h2", 1)[0][-80:])
print(len(html))
```

## See Also

* [story](../api/story.md) - Complete API reference
* [interpretability](interpretability.md) - SHAP-based model interpretability
* [shap interpretability](../examples/shap_interpretability.md) - SHAP examples
