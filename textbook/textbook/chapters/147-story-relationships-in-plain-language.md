# Chapter 64: Turning importance and relationships into a story, and checking it

`py_story.ModelStory` writes importance, effect shapes, interactions and a causal label into plain sentences. This chapter builds one on the simulated data from chapters 59 to 61, where we know the truth, and audits the generated text against it. The point is the audit: generated language is a draft to check, not a result.

Chapters 153 to 156 take the same tools through a worked refinery case: importance in 72, diagnostics in 73, `StorySet` comparison in 74, reports and narrative safety in 75. This page adds what a known-truth dataset can show.

## Learning Objectives

- Build a `ModelStory`, run `analyze_importance`, `analyze_relationships`, `analyze_interactions` and `generate_feature_stories`
- Read `relationships_to_dataframe()` as a machine-readable classification of shape
- Audit each generated claim against a known truth
- Avoid the three failure modes found in this run: a silent split fallback, percentages of a near-zero mean, and a free-text domain note that turns into a lever
- Decide what to rewrite by hand before it reaches a reader

## Build the story on an evaluated fit

Same data: seed 7, 1,200 rows, 900 train and 300 test, `y = 2*x1 + 1.5*x2**2 + 1.0*x3 + 1.2*x3*x4 + noise`. The model is the forest from chapter 59. `ModelStory(fit, data, target_col)` takes the data to explain; pass the held-out rows.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_story import ModelStory

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
fit = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")
fit = fit.evaluate(test)  # without this the story only has training metrics

story = ModelStory(fit, test, target_col="y")
imp = story.analyze_importance()
print(imp[["feature", "importance", "rank", "importance_share", "importance_category"]].round(3).to_string(index=False))

story.analyze_relationships(method="pdp", grid_resolution=20)
rel = story.relationships_to_dataframe()
print(rel.drop_duplicates("feature")[["feature", "relationship_type", "linear_r_squared", "slope"]].round(3).to_string(index=False))

print(story.analyze_interactions(top_n=3)[["feature_1", "feature_2", "interaction_strength", "interaction_type"]].round(3).to_string(index=False))
```

```text
feature  importance  rank  importance_share importance_category
     x1       1.581     1             0.433            critical
     x2       1.257     2             0.344            moderate
     x3       0.599     3             0.164               minor
     x4       0.215     4             0.059               minor
feature relationship_type  linear_r_squared  slope
     x1            linear             0.983  1.959
     x2         nonlinear             0.001 -0.052
     x3            linear             0.972  0.829
     x4         nonlinear             0.373  0.040
feature_1 feature_2  interaction_strength interaction_type
       x3        x4                 0.187       amplifying
       x1        x2                 0.093       amplifying
       x1        x3                 0.077       amplifying
```

These tables carry numbers you have already seen. The importance column is mean |SHAP| (`shap_importance` in the full frame, which also holds `coefficient`). The relationship table repeats the line-fit R² of chapter 60 (0.983, 0.001, 0.972, 0.373) and the PDP slopes (1.959, -0.052, 0.829, 0.040). The interaction strengths match the SHAP interaction matrix of chapter 61: 0.187 for `x3:x4`.

So the structured output is good. Everything in it can be traced to chapter 59 to 61 numbers. The risk is in the sentences built on top of it.

![Four line panels of the story's partial-dependence curves: x1 rises in a straight line, x2 is a U shape, x3 rises more gently and x4 is almost flat. Each panel title carries the relationship type the story assigned.](../images/ch147_story_relationship_curves.png)

*Synthetic data, seed 7, forest fitted on 900 rows and explained on 300 held-out rows. The curves are the `effect` column of `relationships_to_dataframe()`.*

The calls in this chapter run in this order:

```mermaid
flowchart LR
    A["fit.evaluate(test)"] --> B["ModelStory(fit, test, target_col)"]
    B --> C["analyze_importance()"]
    C --> D["analyze_relationships()"]
    D --> E["analyze_interactions()"]
    E --> F["generate_feature_stories()"]
    F --> G["audit each sentence by hand"]
```

## The generated sentences, audited

`story.generate_feature_stories(max_features=4)` returns one paragraph per feature. I printed all four and audited each claim against the generator. The table lists what the text said and what is true.

| Feature | The story said | Truth | Verdict |
|---|---|---|---|
| `x1` | critical, 1st, 43% of influence; "for every 1-unit increase in x1, y increases by approximately 1.96"; linear (R² = 0.98) | slope 2.0, a straight line | right |
| `x1` | "modified by its interaction with x2 ... (interaction strength: 0.09)" | `x1` and `x2` are additive | a weak false lead: the paragraph lists the top partner by strength, whatever its size |
| `x2` | "an abrupt transition, behaving almost like an on/off switch" | a smooth U (`1.5*x2**2`) | the table said `nonlinear` correctly; the prose is the wrong picture (see the next section for where it came from) |
| `x3` | "for every 1-unit increase in x3, y increases by approximately 0.83"; "moderate variation across observations"; interaction with `x4` (0.19) | slope is `1 + 1.2*x4`, so it averages 1.0 and varies by row | direction right, average understated, interaction found |
| `x4` | "complex and nonlinear ... can come from interactions, noise, or the stepwise fit of a tree model"; interaction with `x3` | no effect alone; acts only through `x3` | cautious and right |

Two observations that go beyond the table:

- The paragraph for `x2` calls it "critical", while the `importance_category` column in the importance frame says `moderate`. The frame holds two category columns (`importance_category` by rank and `importance_category_share`); in my run `x2` was `moderate` in the first and `critical` in the second, and the paragraph followed the second. Chapter 153 explains the two columns: `importance_category` is a rank band and `importance_category_share` uses each feature's share of the total (critical at 30%, moderate at 10%), and the narratives read the second. If a sentence and a table disagree, ask which column the sentence read.
- Every paragraph ends with the same sentence about correlation and "randomized experiment or causal analysis". That is deliberate hedging, and it belongs in the report.

The lesson of the audit: relation type, rank and slope are reliable here, and prose about shape and interaction needs a human read. The generator writes one template per shape class, and a U is not a switch.

## Where the shape wording comes from

The feature paragraphs use a richer classifier than the two-class `relationship_type` column. `RelationshipAnalyzer.characterize_shape(feature)` in `py_story.analysis.relationships` returns one of `linear`, `diminishing_returns`, `accelerating`, `u_shaped`, `inverted_u`, `step_function`, `s_curve` or `complex`, and `compute_ice_heterogeneity(feature)` scores how much the ICE curves disagree.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_story.analysis.relationships import RelationshipAnalyzer

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
fit = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4")

ra = RelationshipAnalyzer(fit, test, "y")
for f in ["x1", "x2", "x3", "x4"]:
    info = ra.characterize_shape(f)
    het = ra.compute_ice_heterogeneity(f)
    print(f, info["shape_type"], "| inflection points:", len(info["inflection_points"]),
          "| ICE heterogeneity:", round(float(het["heterogeneity_score"]), 3), het["description"])
```

```text
x1 linear | inflection points: 13 | ICE heterogeneity: 0.108 homogeneous
x2 step_function | inflection points: 6 | ICE heterogeneity: 1.971 highly heterogeneous
x3 linear | inflection points: 15 | ICE heterogeneity: 0.836 moderately heterogeneous
x4 complex | inflection points: 13 | ICE heterogeneity: 15.053 highly heterogeneous
```

This explains the `x2` sentence: the classifier called the U a `step_function`, because the forest's PDP has steep walls at about -1.5 and +1.5 (see the figure in chapter 60), and the narrator then wrote "on/off switch". A forest draws steps, so the label can reflect the model's way of drawing as much as the data. The `u_shaped` branch exists, and `optimal_value` would carry the low point for it; it did not fire here.

The heterogeneity scores order the features the way the ICE spread of chapter 60 does for `x1` (lowest), `x3` (middle) and `x4` (highest). `x2` is flagged "highly heterogeneous" at 1.971, although its ICE curves in the chapter 60 figure look nearly parallel. I did not investigate how the score is normalised, so treat it as a pointer to go and look at the ICE curves, not as a finding. The 13 to 15 inflection points on the near-linear curves show how noisy the underlying curve is; I would not quote them.

## Failure 1: the fit that was never evaluated

`generate_executive_summary(max_features=..., split="test")` defaults to the test split. If the fit has no test statistics, it falls back to the training split. It does warn, but the warning is a Python `UserWarning`, not a line in the text.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_story import ModelStory

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
spec = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression")
raw = spec.fit(train, "y ~ x1 + x2 + x3 + x4")
evaluated = spec.fit(train, "y ~ x1 + x2 + x3 + x4").evaluate(test)  # evaluate() changes the fit it is called on
print("same object after evaluate:", evaluated is raw)

for label, fit in [("not evaluated", raw), ("evaluated", evaluated)]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        story = ModelStory(fit, test, target_col="y")
        story.analyze_importance()
        text = story.generate_executive_summary(max_features=1)
    sentence = [s for s in text.split("\n") if s.startswith("The model achieves")][0].split(". ")[0]
    mentions_fallback = any("falling back" in str(w.message) for w in caught)
    print(f"{label:14s} | {sentence} | fallback warning: {mentions_fallback}")
```

```text
same object after evaluate: False
not evaluated  | The model achieves excellent (R² = 0.98) predictive fit for y, explaining 98% of the total variance | fallback warning: True
evaluated      | The model achieves good (R² = 0.85) predictive fit for y, explaining 85% of the total variance | fallback warning: False
```

The same forest, "excellent (R² = 0.98)" against "good (R² = 0.85)". The first is the training fit of 900 rows and the second is the held-out score. Only the evaluated fit is honest about generalisation. The first printed line shows that the two fits are separate objects. I built them separately on purpose: in a separate check, `raw.evaluate(test) is raw` was `True`, so `evaluate()` changes the fit it is called on and returns it. Had I called `raw.evaluate(test)` before building the first story, both stories would have read 0.85 (my first attempt did exactly that). Build the story either before or after the evaluate call knowingly, and evaluate in the same step that creates the fit.

Two more problems in the same summary:

- The first paragraph reads "trained on 300 observations ... in the training set". The 300 rows are the frame you handed to `ModelStory` (the test rows here), not the 900 training rows. Check any sentence about "training" against what you passed in.
- In the evaluated run the summary reported "a typical prediction error of approximately 89.2% of the average y" and a mean absolute percentage error of 99.8%. Here `y` has a mean of 1.53 and a standard deviation of 3.46 (printed in the summary), so any percentage of the mean explodes. The same near-zero mean made the feature story for `x1` say that its slope of 1.96 represents "approximately 128.3% of the average y". Delete percentage-of-mean sentences when the target is centred near zero.

## Failure 2: a note that becomes a lever

`domain_knowledge` takes `{feature: description}`. Chapter 156 traces how one entry becomes a causal label. Here is the same thing on this data, with `feature_units` as well.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest
from py_story import ModelStory

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
fit = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ x1 + x2 + x3 + x4").evaluate(test)

plain = ModelStory(fit, test, target_col="y").generate_feature_stories(features=["x1"])["x1"]
tuned = ModelStory(
    fit,
    test,
    target_col="y",
    feature_units={"x1": "degrees", "y": "kWh"},
    domain_knowledge={"x1": "Heating load rises with temperature in the lab trials"},
)
tuned.analyze_importance()
text = tuned.generate_feature_stories(features=["x1"])["x1"]
sentences = lambda t: [s.strip() for s in t.split(". ")]
print("only in the tuned story:")
for s in sentences(text):
    if s not in sentences(plain):
        print(" -", s[:230])
print(tuned.distinguish_causal_predictive(features=["x1", "x2"])[["feature", "causal_evidence", "causal_source", "causal_strength"]].to_string(index=False))
```

```text
only in the tuned story:
 - For every 1-degrees increase in x1, y increases by approximately 1.96, representing approximately 128.3% of the average y
 - DOMAIN analysis suggests x1 likely influences y causally, though some uncertainty remains: Heating load rises with temperature in the lab trials
 - x1 is an actionable lever: interventions that change x1 may directly impact y outcomes.
feature causal_evidence causal_source  causal_strength
     x1        moderate        domain              0.7
     x2            none          none              0.0
```

One dictionary entry produced two new sentences: "x1 likely influences y causally" and "x1 is an actionable lever". The data are the same, only the note changed. The `feature_units` entry for `x1` became "1-degrees" (a plural unit after a "1"), and the `kWh` entry for `y` did not appear in that sentence at all. Use `domain_knowledge` for evidence you can name, and edit the sentence when the evidence is a belief.

## What to rewrite by hand

Before the text reaches a stakeholder:

1. Replace percentage-of-mean statements when the mean is near zero or the series changes sign.
2. Rewrite shape sentences for any `relationship_type == "nonlinear"` with a curve you have looked at (chapter 60).
3. Drop interaction sentences whose `interaction_strength` is not clearly above a floor (chapter 61 explains the noise column).
4. Check the split: look for the `UserWarning` and check that the numbers are test-split.
5. Treat the "causal" wording as yours to confirm.

Chapter 66 supplies replacement wording for each of these cases.

## Dashboard

The Story view of the Explain tab calls `POST /api/story/create-from-job` for the one model you picked in "Selected Model" and shows a summary, feature importance, relationships, per-feature stories (expandable), interactions and causal labels. The tab also lets you choose an audience and export the story. The route takes a `model_id` and a `group`, so a Story is written for one model and not for all models of the run.

There is no screenshot. The capture of the generated story text came out faded and too low in contrast to read, so it was left out of the catalog. Chapter 65 describes the Explain tab through the captures that do exist.

## Summary

- `relationships_to_dataframe()` and the importance frame are traceable numbers. The paragraphs are templates over those numbers.
- On a dataset with a known answer, rank, linear slope and the main interaction came out right; the shape wording for a U and two side claims did not.
- Evaluate the fit first, pass held-out rows, and check the split of every number.
- A one-line `domain_knowledge` entry changes the language from predictive to causal. Own that choice.

## Exercises

1. Change `x2` to `1.5 * np.abs(x2)` and regenerate the `x2` paragraph. Does the wording change from "on/off switch"?
2. Run the failure-1 block with `split="all"` and report what the performance paragraph quotes (the docstring says it passes every stats row on).
3. Build `ModelStory` on `lin = linear_reg().fit(...)` from chapter 59 and generate the feature story for `x2`. Does the text mention the missing curve?
4. Write one replacement sentence per row of the audit table, in a form you could send to a manager.
