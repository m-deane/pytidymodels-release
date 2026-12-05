# Chapter 169: py_story

## Learning Objectives

- Place `py_story` in the stack and say what it needs (a fitted model plus the data) and what it produces (text, tables, HTML, JSON)
- Enumerate the public surface with `inspect`
- Build a `ModelStory`: importance table, relationships, feature narratives and an executive summary, with `split="test"` versus `"train"`
- Compare several models with `StorySet.from_stories` and find stable features
- Write a model report and a per-variable report to files
- Explain why a story is descriptive and not causal

`py_story` turns a fitted model into language for people who will not read a coefficient table. This page is the deep dive for that one package; the index is [Chapter 157](37-submodule-deep-dives.md).

## Purpose and layer

`py_story` is an advanced package above the model layers. It reads a `ModelFit` or `WorkflowFit` and the data, calls `py_sensitivity` (permutation importance and partial-dependence style relationships) and `py_interpret` where they apply, and writes narrative text on top of the numbers. It never refits the model. The narrative engine lives in `py_story/narrative/`; there is an optional LLM layer in `py_story/llm/` that is not used in this page.

Two honesty rules from the package are worth knowing before you use it. `generate_executive_summary` defaults to `split="test"`, so the headline R-squared is not the in-sample one. And a story describes what the model does; it says nothing about cause. `ModelStory` accepts a `causal_graph` argument but does not use it (a `UserWarning` says so).

## Public API tour

```python
import inspect, py_story as s

print("names in __all__:", len(s.__all__), s.__all__)
for cls in (s.ModelStory, s.StorySet, s.FeatureNarrator, s.ModelNarrator):
    public = [m for m in dir(cls) if not m.startswith("_")]
    print(f"\n{cls.__name__}{inspect.signature(cls.__init__) if cls is not s.ModelNarrator else '(target_col)'}")
    print("  ", public)
print()
for fn in (s.variable_report, s.variable_reports):
    print(fn.__name__, inspect.signature(fn))
```

```text
names in __all__: 6 ['ModelStory', 'StorySet', 'FeatureNarrator', 'ModelNarrator', 'variable_report', 'variable_reports']

ModelStory(self, fit: Union[ForwardRef('ModelFit'), ForwardRef('WorkflowFit')], data: pandas.core.frame.DataFrame, target_col: str, causal_graph: Optional[pandas.core.frame.DataFrame] = None, domain_knowledge: Optional[Dict[str, str]] = None, feature_units: Optional[Dict[str, str]] = None)
   ['analyze_importance', 'analyze_interactions', 'analyze_relationships', 'create_dashboard', 'distinguish_causal_predictive', 'export_json', 'export_report', 'generate_executive_summary', 'generate_feature_stories', 'get_analysis_summary', 'plot_importance', 'plot_relationships', 'relationships_to_dataframe', 'selected_features', 'sensitivity_caveats']

StorySet(self, workflow_set_results, data: pandas.core.frame.DataFrame, target_col: str)
   ['compare_importance', 'compare_relationships', 'from_stories', 'generate_all_stories', 'generate_consensus_story', 'identify_stable_features']

FeatureNarrator(self, target_col: str, target_stats: Optional[Dict] = None, feature_units: Optional[Dict] = None, model_type: Optional[str] = None) -> None
   ['narrate_feature', 'narrate_feature_brief']

ModelNarrator(target_col)
   ['narrate_data_scope', 'narrate_feature_coverage', 'narrate_model_mechanism', 'narrate_performance', 'narrate_residual_patterns', 'narrate_strengths_limitations']

variable_report (data: 'pd.DataFrame', var: 'str', target: 'Optional[str]' = None, date_col: 'Optional[str]' = None, group_col: 'Optional[str]' = None, selection_results: 'Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]' = None, output: 'str' = 'html') -> 'Union[str, bytes]'
variable_reports (data: 'pd.DataFrame', vars: 'Sequence[str]', target: 'Optional[str]' = None, date_col: 'Optional[str]' = None, group_col: 'Optional[str]' = None, selection_results: 'Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]]' = None, output: 'str' = 'html') -> 'Dict[str, Union[str, bytes]]'
```

| Role | Names |
|---|---|
| One model | `ModelStory` (`analyze_importance`, `analyze_relationships`, `analyze_interactions`, `generate_feature_stories`, `generate_executive_summary`, `distinguish_causal_predictive`, `sensitivity_caveats`, `plot_importance`, `plot_relationships`, `export_report`, `export_json`, `create_dashboard`) |
| Several models | `StorySet` (`from_stories`, `compare_importance`, `identify_stable_features`, `generate_consensus_story`, `compare_relationships`, `generate_all_stories`) |
| Building blocks | `FeatureNarrator` (`narrate_feature`, `narrate_feature_brief`), `ModelNarrator` (data scope, mechanism, performance, residuals, strengths and limits) |
| Data-only reports | `variable_report`, `variable_reports` (HTML or PDF bytes, no model needed) |

## Example 1: a story for one model

The data are **synthetic** (seeded): `sales` is driven by `temperature` and a `promotion` flag, and `noise` does nothing. A random forest is fit on 240 rows and evaluated on 60. The story is built on the training data. The same summary is requested twice, for the test rows and the training rows, to show that the headline number changes.

```python
import warnings; warnings.filterwarnings("ignore")
import re
import numpy as np, pandas as pd
from py_parsnip import rand_forest
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(181)
n = 300
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n),
                   "temperature": rng.normal(15, 5, n),
                   "promotion": rng.integers(0, 2, n).astype(float),
                   "noise": rng.normal(size=n)})
df["sales"] = 100 + 4 * df["temperature"] + 25 * df["promotion"] + rng.normal(0, 8, n)
train, test = df.iloc[:240], df.iloc[240:]

wf = workflow().add_formula("sales ~ temperature + promotion + noise").add_model(
    rand_forest(trees=60, min_n=5).set_engine("sklearn").set_mode("regression"))
fit = wf.fit(train).evaluate(test, inplace=True)

story = ModelStory(fit, train, target_col="sales", feature_units={"temperature": "degrees C"})
imp = story.analyze_importance()
print(imp[["feature", "shap_importance", "importance_share", "importance_category_share"]].round(3).to_string(index=False))

print("R-squared in the summary, split='test' :", sorted(set(re.findall(r"R² = ([0-9.]+)", story.generate_executive_summary(split="test")))))
print("R-squared in the summary, split='train':", sorted(set(re.findall(r"R² = ([0-9.]+)", story.generate_executive_summary(split="train")))))

stories = story.generate_feature_stories(max_features=2)
print(list(stories))
print(stories["temperature"])
```

```text
    feature  shap_importance  importance_share importance_category_share
temperature           15.173             0.538                  critical
  promotion           11.459             0.406                  critical
      noise            1.570             0.056                     minor
R-squared in the summary, split='test' : ['0.84']
R-squared in the summary, split='train': ['0.96']
['temperature', 'promotion']
temperature is a critical feature and ranks as the 1st most important predictor, accounting for 54% of model influence — 1.3x more influential than the next feature (promotion at 41%). As temperature increases, sales tends to increase. For every 1-degrees C increase in temperature, sales increases by approximately 3.52, representing approximately 2.0% of the average sales. Across the 2.55 to 28.63 span covered by its effect curve, temperature shifts sales predictions by 71.83 (41.0% of the average sales). The relationship between temperature and sales is approximately linear (R² = 0.97), making predictions straightforward to interpret across the full range. In the training data, temperature ranges from 2.55 to 28.63, with a mean of 15.40, and standard deviation of 4.79. No formal causal analysis has been applied to temperature; the observed association may reflect correlation rather than causation. temperature shows predictive value but requires further investigation (e.g., randomized experiment or causal analysis) to confirm interventional impact on sales.
```

`importance_category_share` is the label the narrative uses ("critical", "minor"): `temperature` and `promotion` are critical and `noise` is minor, which matches how the data were generated. The test and train summaries quote different R-squared values (0.84 against 0.96), which is the overfit gap a random forest shows; the test one is the number to repeat to stakeholders. The feature story mixes a rank, a share of model influence, a direction, a slope in the unit you gave and the linearity of the curve, all computed from the fit.

## Example 2: relationships, causal labels and caveats

`analyze_relationships` returns the effect curve per feature as a dict of frames, and `relationships_to_dataframe` flattens them. `distinguish_causal_predictive` labels each feature's causal evidence (`strong`, `moderate` or `none`) and the source of that label; the labels are descriptive only. `sensitivity_caveats` returns suitability notes (for example correlated predictors) for the methods the story used.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from py_parsnip import rand_forest
from py_workflows import workflow
from py_story import ModelStory

rng = np.random.default_rng(181)
n = 300
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n),
                   "temperature": rng.normal(15, 5, n),
                   "promotion": rng.integers(0, 2, n).astype(float),
                   "noise": rng.normal(size=n)})
df["sales"] = 100 + 4 * df["temperature"] + 25 * df["promotion"] + rng.normal(0, 8, n)
train, test = df.iloc[:240], df.iloc[240:]
fit = workflow().add_formula("sales ~ temperature + promotion + noise").add_model(
    rand_forest(trees=60, min_n=5).set_engine("sklearn").set_mode("regression")).fit(train).evaluate(test, inplace=True)
story = ModelStory(fit, train, target_col="sales")

try:
    story.relationships_to_dataframe()
except RuntimeError as err:
    print("before analyze_relationships ->", type(err).__name__)

rel = story.analyze_relationships()
print("relationship keys:", list(rel))
flat = story.relationships_to_dataframe()
print(flat.groupby("feature")[["relationship_type", "linear_r_squared"]].first().round(3).to_string())

story.analyze_importance()
print(story.distinguish_causal_predictive()[["feature", "causal_evidence", "causal_source"]].to_string(index=False))
print("sensitivity caveats:", story.sensitivity_caveats())
```

```text
before analyze_relationships -> RuntimeError
relationship keys: ['temperature', 'promotion', 'noise']
            relationship_type  linear_r_squared
feature                                        
noise               nonlinear             0.504
promotion              linear             1.000
temperature            linear             0.966
    feature causal_evidence causal_source
temperature            none          none
  promotion            none          none
      noise            none          none
sensitivity caveats: []
```

`relationships_to_dataframe` raises `RuntimeError` if you call it before `analyze_relationships`; the first lines show that. All three features come back `none` here, because nothing in this fit or recipe supplies causal evidence: it means the story has no evidence of cause, not evidence of no cause. `sensitivity_caveats()` returned an empty list, so no suitability notes were raised for these independent predictors. `noise` is classed `nonlinear` with a linear R-squared of 0.50; with a flat true effect that label reflects wiggle in the fitted curve, so read it together with its tiny importance share.

## Example 3: several models, and files

`StorySet.from_stories` takes a dict of already-built stories (each with `analyze_importance()` called) and compares them. `identify_stable_features` keeps features that are important in enough models. `export_report` writes one HTML file; `variable_report` writes a one-page report on a single column from the data alone.

```python
import warnings; warnings.filterwarnings("ignore")
import os, tempfile
import numpy as np, pandas as pd
from py_parsnip import rand_forest, linear_reg
from py_workflows import workflow
from py_story import ModelStory, StorySet, variable_report

rng = np.random.default_rng(181)
n = 300
df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n),
                   "temperature": rng.normal(15, 5, n),
                   "promotion": rng.integers(0, 2, n).astype(float),
                   "noise": rng.normal(size=n)})
df["sales"] = 100 + 4 * df["temperature"] + 25 * df["promotion"] + rng.normal(0, 8, n)
train, test = df.iloc[:240], df.iloc[240:]
formula = "sales ~ temperature + promotion + noise"

stories = {}
for name, spec in {"forest": rand_forest(trees=60, min_n=5).set_engine("sklearn").set_mode("regression"),
                   "linear": linear_reg().set_engine("sklearn")}.items():
    fit = workflow().add_formula(formula).add_model(spec).fit(train).evaluate(test, inplace=True)
    s = ModelStory(fit, train, target_col="sales")
    s.analyze_importance()
    stories[name] = s

ss = StorySet.from_stories(stories, target_col="sales")
print(ss.compare_importance().round(3).to_string())
print(ss.identify_stable_features().round(3).to_string(index=False))
print(ss.generate_consensus_story(max_features=2)[:420], "...")

with tempfile.TemporaryDirectory() as d:
    path = stories["forest"].export_report(os.path.join(d, "story.html"), title="Sales model")
    print("model report written:", os.path.basename(path), os.path.getsize(path) > 1000)
html = variable_report(df, "temperature", target="sales", date_col="date")
print("variable_report ->", type(html).__name__, "| starts:", html[:15], "| bytes:", len(html))
```

```text
             forest  linear   mean    std  rank
feature                                        
temperature   1.000   1.000  1.000  0.000   1.0
promotion     0.755   0.770  0.763  0.011   2.0
noise         0.103   0.003  0.053  0.071   3.0
    feature  n_models_important  avg_importance  std_importance  stability_score
temperature                   2           1.000           0.000              1.0
  promotion                   2           0.763           0.011              1.0
## Model Consensus Analysis

Across 2 different modeling approaches, the following features emerged as consistently important:


### 1. temperature
**Stability:** highly stable (2/2 models)
**Average Importance:** 100.0% (std: 0.0% across models)
**Per-model importances:** forest: 100.0%, linear: 100.0%


### 2. promotion
**Stability:** highly stable (2/2 models)
**Average Importance:** 76.3% (std: 1.1% across models ...
model report written: story.html True
variable_report -> str | starts: <!DOCTYPE html> | bytes: 4008
```

![Grouped bars of scaled feature importance for a random forest and a linear model on temperature, promotion and noise](../images/ch181_story_importance_by_model.png)

*Importance that `StorySet.compare_importance()` returns for the two models of Example 3 (synthetic sales series, seed 181): both rank temperature, then promotion, and both give noise almost nothing.*

## Gotchas (verified here)

- **Headline numbers depend on `split`.** `generate_executive_summary(split="test")` (default) and `split="train"` quote different R-squared values (Example 1). The test split needs `fit.evaluate(test)` first.
- **`WorkflowFit.evaluate()` warns about a coming change** (`inplace`). Pass `inplace=True` to keep the current behaviour and silence it.
- **`relationships_to_dataframe` before `analyze_relationships` raises `RuntimeError`** (Example 2).
- **`causal_graph=` is accepted and ignored**, with a `UserWarning`; labels come from recipe steps and `domain_knowledge`.
- **Stable is not causal.** `identify_stable_features` says the predictive importance holds across models, nothing more.
- **Heavy imports are lazy.** `py_sensitivity` loads on first use, so importing `py_story` is cheap.

## Dashboard

The Story is part of the **Explain** tab (`/dashboard/explain`, Story view). The backend routes in `api/routes/story.py` are `POST /api/story/create` and `POST /api/story/create-from-job`, then `GET /api/story/{id}/summary`, `/features`, `/relationships` and `/interactions`, plus `POST /compare`, `/list`, `/delete/{id}` and `GET /llm-status`. The Story is per model: `create-from-job` takes a `model_id` and a `group`, parameter terms such as `sigma2` or `ar.L1` are never reported as drivers, and an unresolved outcome or model type is shown as a notice instead of a guess.

![The Explain tab, Story view, after Generate for `linear_reg` on one country of the refinery data: Executive Summary, Key Drivers, Feature Importance and Feature Interactions](../images/dash/dash_explain_story.png)

The capture is a `linear_reg` fitted to Algeria's rows of `_md/__data/refinery_margins.csv` with the Executive audience, SHAP and PDP ticked and the LLM option off. The Executive Summary here is short and lists the four drivers in order; I did not turn the LLM option on. The Explain tab it sits on is shown in [Chapter 167](179-submodule-py_interpret.md).

## When to use it, pros and cons

Use it when the reader wants sentences and a ranked list, and you can stand behind the fit. Pair every story with the test-split metric and the caveats.

| Pros | Cons |
|---|---|
| Numbers in the text come from the fit (SHAP-style importance, effect curves, metrics) | Descriptive only; causal labels are weak by design |
| Test split is the default headline | Narrative is template-driven; check each sentence against the table |
| `StorySet` shows which features survive a change of model | Importance runs through `py_sensitivity`, so its optional extras apply |
| HTML and JSON export | A forest's in-sample numbers look better than they are |

## Related chapters

- [Chapter 157: Submodule Deep Dives](37-submodule-deep-dives.md), the index
- [Chapter 152: Model storytelling and reporting](27-model-storytelling-and-reporting.md)
- [Chapter 153: Story importance and relationships](72-story-importance-relationships.md)
- [Chapter 155: StorySet and variable reports](74-storyset-variable-reports.md)
- [Chapter 64: Relationships in plain language](147-story-relationships-in-plain-language.md)
- [Chapter 167: py_interpret](179-submodule-py_interpret.md), the explanation tools underneath
