# Chapter 66: Explaining models and relationships to stakeholders

The earlier chapters of this part produced numbers. This one turns them into statements a manager can act on, and into a short list of checks before you send them. It covers a sentence template built from verified tables, a comparison across models with `StorySet`, the caveats the library raises for you, and a wording guide.

## Learning Objectives

- Build a plain-language sentence for a feature from computed values and not from memory
- Compare importance across two models with `StorySet` and treat disagreement as a finding
- Read and quote library caveats (`correlated_features`, `small_sample`)
- Choose wording for importance, shape, interaction and sign claims
- Run a pre-send checklist

## The statement you are allowed to make

A model explanation supports statements about the fitted model on the rows you scored. "In this model, higher x3 goes with higher predictions, more so when x4 is high" is a statement of that kind. "Raising x3 will raise y" is a claim about the world, and nothing in chapters 59, 60, 61, 64 and 65 tests it. Keep a one-line scope sentence in every deliverable: model, data, held-out or not, and "association, not cause".

```mermaid
flowchart TD
    Q["A claim you want to make"] --> M{"About the fitted model on scored rows?"}
    M -->|yes| N["State it with the number and the scope sentence"]
    M -->|no| W{"About the world, such as 'raising x3 raises y'?"}
    W -->|yes| X["Not supported by explanation tools: needs a causal design"]
    W -->|no| R["Rewrite until it names the model and the rows"]
```

## A sentence template, built from numbers

A template removes two classes of error: the number that is typed from memory and the adjective that was never computed. The function below produces one paragraph per feature from four verified quantities: the PFI drop in held-out R², the PDP shape (range and line R²), the ICE slope spread and the strongest H-statistic partner. It reuses the simulated data of chapter 59.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
feats = ["x1", "x2", "x3", "x4"]
fit = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, "y ~ " + " + ".join(feats))

pfi = fit.sensitivity(test, method="pfi", target="y", n_repeats=10, random_state=1).scores.set_index("feature")
pdp = fit.sensitivity(test, method="pdp", target="y").curves
ice = fit.sensitivity(test, method="ice", target="y").curves
hs = fit.sensitivity(test, method="h_statistic", target="y").scores


def ice_slope_sd(feat):
    g = ice[ice["feature"] == feat]
    s = g.groupby("observation_id").apply(
        lambda d: np.polyfit(d["feature_value"].to_numpy(float), d["effect"].to_numpy(float), 1)[0]
    )
    return float(s.std())


def sentence(feat):
    g = pdp[pdp["feature"] == feat]
    x, e = g["feature_value"].to_numpy(float), g["effect"].to_numpy(float)
    rng_ = e.max() - e.min()
    r2l = 1 - (e - np.polyval(np.polyfit(x, e, 1), x)).var() / e.var()
    slope = np.polyfit(x, e, 1)[0]
    drop = pfi.loc[feat, "importance"]
    head = f"Scrambling {feat} in the held-out rows lowers this model's R-squared by about {drop:.2f}."
    if rng_ < 0.1 * (pdp.groupby("feature")["effect"].agg(lambda s: s.max() - s.min()).max()):
        shape = f"On average {feat} barely moves the prediction ({rng_:.1f} across its range)."
    elif r2l > 0.9:
        shape = f"On average, each extra unit of {feat} goes with about {slope:+.2f} in the prediction."
    else:
        shape = f"The effect of {feat} is not a straight line: its average effect spans {rng_:.1f} across the observed range, so a single slope would mislead."
    sd = ice_slope_sd(feat)
    row = [r for r in hs.itertuples() if feat in r.feature.split(":")]
    top = max(row, key=lambda r: r.h_squared)
    partner = [p for p in top.feature.split(":") if p != feat][0]
    extra = f" It works differently from row to row (slope spread {sd:.2f}); the strongest partner is {partner}." if sd > 0.3 else ""
    return head + " " + shape + extra


for f in feats:
    print(sentence(f))
```

```text
Scrambling x1 in the held-out rows lowers this model's R-squared by about 0.60. On average, each extra unit of x1 goes with about +1.96 in the prediction.
Scrambling x2 in the held-out rows lowers this model's R-squared by about 0.66. The effect of x2 is not a straight line: its average effect spans 9.6 across the observed range, so a single slope would mislead.
Scrambling x3 in the held-out rows lowers this model's R-squared by about 0.21. On average, each extra unit of x3 goes with about +0.83 in the prediction. It works differently from row to row (slope spread 0.57); the strongest partner is x4.
Scrambling x4 in the held-out rows lowers this model's R-squared by about 0.12. On average x4 barely moves the prediction (0.4 across its range). It works differently from row to row (slope spread 0.45); the strongest partner is x3.
```

Compare these four paragraphs with the truth: a line of slope 2 (x1), a U (x2), a line with slope 1 that depends on x4 (x3), and a pure interaction partner (x4). Each sentence is right, and the two that need a caveat have one. The cut-offs in the function (0.9 for line R², 0.3 for slope spread, 10% of the largest range for "barely moves") are my choices, not library values. Set them on data you know, as here, before you rely on them.

Notice what the template does not say: it never says "drives", "causes" or "increases sales by". It says "goes with" and "lowers this model's R-squared".

## Where two models disagree

Different models can rank the same feature differently. `StorySet` puts the stories side by side. Disagreement is a finding: it tells you which feature to inspect.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, rand_forest
from py_story import ModelStory, StorySet

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
train, test = df.iloc[:900], df.iloc[900:]
f = "y ~ x1 + x2 + x3 + x4"
lin = linear_reg().fit(train, f).evaluate(test)
rf = rand_forest(trees=300, min_n=5, mtry=4).set_mode("regression").fit(train, f).evaluate(test)
stories = {"linear": ModelStory(lin, test, "y"), "forest": ModelStory(rf, test, "y")}
for s in stories.values():
    s.analyze_importance()
ss = StorySet.from_stories(stories, target_col="y")
pd.set_option("display.width", 200)
print(ss.compare_importance().round(3).to_string())
print(ss.identify_stable_features())
```

```text
         linear  forest   mean    std  rank
feature                                    
x1        1.000   1.000  1.000  0.000   1.0
x2        0.110   0.795  0.452  0.485   2.0
x3        0.461   0.379  0.420  0.058   3.0
x4        0.020   0.136  0.078  0.082   4.0
  feature  n_models_important  avg_importance  std_importance  stability_score
0      x1                   2        1.000000        0.000000              1.0
1      x2                   1        0.452429        0.484532              0.5
```

The columns are importance scaled within each model (`normalize=True` is the default in `compare_importance`; both models give `x1` a 1.000, so the scale is relative to each model's top feature). Only `x1` is stable across the two models. `x2` is 0.110 in the linear model and 0.795 in the forest, a standard deviation of 0.485: the signature of a curve that a line cannot use (chapter 60). The stakeholder sentence writes itself: "Both models agree that x1 matters most. They disagree on x2, because x2 acts through a bend that only the flexible model can use."

A table where the models agree is weaker evidence than it looks when the models are alike (two tree ensembles on the same columns share blind spots). Chapter 155 shows how to read stable features across more than two models.

## Caveats the library raises, and how to quote them

`fit.sensitivity(...)` attaches caveats to its result (`metadata["caveats"]`), each a code and a message. These two cover most stakeholder cases. The messages below are from running the library on the model of chapter 59 with a near-copy of `x1` added, once on 300 rows and once on the first 60 of them.

```python
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from py_parsnip import rand_forest

rng = np.random.default_rng(7)
n = 1200
x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
y = 2 * x1 + 1.5 * x2**2 + 1.0 * x3 + 1.2 * x3 * x4 + rng.normal(scale=0.5, size=n)
df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})
df["x1_copy"] = df["x1"] + rng.normal(scale=0.1, size=n)
train, test = df.iloc[:900], df.iloc[900:]
fit = rand_forest(trees=300, min_n=5, mtry=5).set_mode("regression").fit(train, "y ~ x1 + x1_copy + x2 + x3 + x4")

small = test.iloc[:60]
for label, data in [("300 rows", test), ("60 rows", small)]:
    res = fit.sensitivity(data, method="pdp", target="y")
    print(label)
    for c in res.metadata["caveats"]:
        print("  ", c["code"], "|", c["message"][:170])
```

```text
300 rows
   correlated_features | Highly correlated features: x1~x1_copy (1.00). PDP/ICE vary one feature with the others fixed, which creates combinations that never occur in the data; prefer ALE.
60 rows
   small_sample | Only 60 rows; rankings and curves can change with a different sample.
   correlated_features | Highly correlated features: x1~x1_copy (0.99). PDP/ICE vary one feature with the others fixed, which creates combinations that never occur in the data; prefer ALE.
```

Put each caveat in the document, in your words, next to the claim it limits: "x1 and x1_copy carry almost the same signal, so the model's reliance is split between them and each one looks weaker than the pair is" (chapter 59). A caveat that sits in an appendix gets skipped.

## Wording guide

| You computed | Say | Do not say |
|---|---|---|
| PFI drop in R² | "Scrambling X lowers this model's held-out R² by 0.6" | "X explains 60% of the outcome" |
| Mean absolute SHAP | "On average, X moves a prediction by about 1.6 units" | "X is responsible for 43% of y" |
| Importance share | "X accounts for the largest share of this model's attribution" | "X is the most important driver of the business" |
| Linear PDP slope | "Each extra unit of X goes with +1.96 in the prediction" | "If we raise X by 1, y rises by 1.96" |
| Bent PDP | "The effect of X changes direction around 0; a single slope would mislead" | "X has no effect" (when a line slope is near zero) |
| Fanned ICE, flat PDP | "X pushes predictions up for some cases and down for others; the pattern follows Z" | "X does not matter" |
| High H for a pair | "The effect of X depends on Z" | "X and Z cause the outcome together" |
| Models disagree | "Model A cannot use X's curved effect; model B can" | "The models are unreliable" |
| Correlated pair | "X and W carry the same signal; their combined effect is Q" | "W is not important" |

When an effect must be given as a percentage of the average of `y`, check that the average is far from zero first (chapter 64 found a story that wrote "128.3% of the average y" for a target with mean 1.5).

## A pre-send checklist

Each line names a check you can run on the work, with the chapter that shows how.

1. Scores are from held-out rows and the fit is evaluated before the story is built (chapter 64).
2. Importance is shown with at least two methods, or with its spread (chapter 59).
3. Every "linear" claim has a curve behind it (chapter 60).
4. Every named interaction beats a floor, and a refit with the term raised held-out R² (chapter 61).
5. Every sign claim has a shape that is a line, and a small p-value if it comes from a coefficient (chapter 61).
6. Correlated predictors are grouped or flagged (chapter 59).
7. The caveats the library raised appear in the text.
8. No sentence implies an intervention unless a causal design supports it (chapter 156).
9. The scope line is present.

## Dashboard

The Explain tab's Story view writes drafts for three audiences, Executive, Analyst and Technical, and exports to HTML, PDF and PPTX (chapter 65). Use the same wording guide: the draft is a starting point, and the checklist above applies to the exported file. The tab's Relationships view prints the same `correlated_features` and `small_sample` caveats under each curve, so a screenshot of a curve carries its own warning only if you keep the note in the frame. No capture of the Story view is available (the generated text was too faded to read), so none is shown.

## Summary

- A template built from computed values removes typed-from-memory numbers and uncomputed adjectives.
- Model disagreement points at the feature to study.
- Quote caveats next to the claims they limit.
- Choose verbs that describe the model: "goes with", "lowers this model's R-squared".

## Exercises

1. Add a fifth feature that duplicates `x2` with a little noise and rerun the template. Which sentence becomes misleading, and what caveat would you add?
2. Change the 0.9 line threshold to 0.99 and see which features change class.
3. Write the stakeholder paragraph for the `StorySet` table in one hundred words, using only the verbs in the wording guide.
4. Take any paragraph from chapter 153 and run the checklist against it.
