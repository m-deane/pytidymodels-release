# Chapter 7: Classification with parsnip and yardstick

Chapter 6 shows `set_mode("classification")`. Chapter 13 lists the metrics. This chapter is the missing **workflow**: split → recipe → a spec that actually classifies → `type="class"` / `type="prob"` → live yardstick names → tune. Spatial Hub's default shell can run a classification recipe the same way it runs a regression one; Classic `/workflow/*` stays opt-in.

![Classification path: split, recipe, set_mode("classification"), type=class/prob, then metric_set(accuracy, f_meas, roc_auc), which are live yardstick names (f1_score and auc_roc do not exist).](../images/ch46_classification_pipeline.png)

![Style A: set_mode("classification") → predict class/prob → score with f_meas / roc_auc (not f1_score).](../images/style-a/sa_ch46_class_mode.png)

## Learning Objectives

- Choose a spec that supports classification (`naive_bayes`; `discrim_linear` / `discrim_quad`; trees; `logistic_bayes`; not `linear_reg` / `nearest_neighbor` / `mlp`)
- Predict with `type="class"` vs `type="prob"` and read `.pred_class` / `.pred_<level>` (and `.pred_prob` on `logistic_bayes`)
- Evaluate with `metric_set(accuracy, precision, recall, f_meas, roc_auc)` using the **public** function names
- Encode categoricals for a linear-ish classifier vs a tree (tie to Chapter 10)
- Tune a classification workflow by looping over `vfold_cv` folds and maximising `roc_auc` / `f_meas` (`tune_grid` cannot score a classifier yet)
- State the `svm_poly` hole: `type="prob"` is not available (Chapter 182)
- Know `logistic_bayes` rejects `type="numeric"` (Chapter 48)

## Which specs actually classify

`ModelSpec.set_mode("classification")` is a *declaration*. The engine still has to implement a classifier. Chapter 182 executed the raises; do not discover them in production.

| Spec | Classification? | Predict types | Notes |
|------|-----------------|---------------|-------|
| `naive_bayes()` | **Yes, only mode** | `class`, `prob` | Defaults to classification. `set_mode("regression")` raises. Engine is `GaussianNB`. |
| `discrim_linear()` / `discrim_quad()` | **Yes, only mode** | `class`, `prob` | sklearn LDA (shared covariance) / QDA (per-class). `penalty` / `regularization` are shrinkage terms and give no RDA. NaNs raise; intercept column is dropped. |
| `decision_tree()` / `rand_forest()` / `bag_tree()` / `extra_trees()` | Yes after `.set_mode("classification")` | `class`, `prob` | `.pred_class` and one `.pred_<level>` column per class. |
| `logistic_bayes()` | Yes (binary) | `prob`, `class`, `conf_int`, `posterior` | `.pred_prob` is P(outcome=1). **Do not** pass `type="numeric"`. Needs `[bayes]`. |
| `svm_poly()` | Yes after `.set_mode("classification")` | **`class` only** | `type="prob"` raises: sklearn `SVC` has no `predict_proba` unless constructed with `probability=True`, and the public factory has no such knob. |
| `linear_reg()` / `nearest_neighbor()` / `mlp()` / `mars()` | **No** | n/a | `.set_mode("classification")` then `.fit()` raises (Chapter 182). |
| `svm_rbf()` / `svm_linear()` | **No** | n/a | Engines wrap `SVR` / `LinearSVR`. |
| `boost_tree()` | Treat as **regression / quantile** | `.pred` / `.pred_q*` | Default `xgboost` engine fits `XGBRegressor`. Do not assume a hidden `XGBClassifier` path. |

`rule_fit()` also documents `regression` and `classification` modes (Chapter 43). Reach for it when you want a sparse rule list. It is a poor first classifier.

## End-to-end: split, fit, predict

Use a holdout (`initial_split`) the way Chapter 5 spends regression data. Classification is not a time-series problem here, so `vfold_cv` (Chapter 18) is the resample you will tune with.

```python title="Fit naive_bayes and read .pred_class / .pred_<level>"
import numpy as np
import pandas as pd
from py_parsnip import naive_bayes, rand_forest
from py_rsample import initial_split, training, testing
from py_workflows import workflow
from py_yardstick.metrics import (
    accuracy,
    f_meas,
    metric_set,
    precision,
    recall,
    roc_auc,
)

np.random.seed(3)
n = 200
x1 = np.random.uniform(0, 10, n)
x2 = np.random.uniform(-5, 5, n)
prob = 1 / (1 + np.exp(-(0.8 * x1 - 1.2 * x2 - 4)))
label = np.where(np.random.rand(n) < prob, "churn", "stay")
df = pd.DataFrame({"label": label, "x1": x1, "x2": x2})

split = initial_split(df, prop=0.8)
train, test = training(split), testing(split)

wf = (
    workflow()
    .add_formula("label ~ x1 + x2")
    .add_model(naive_bayes())  # already mode="classification"
)
fit = wf.fit(train)

pred_class = fit.predict(test, type="class")
pred_prob = fit.predict(test, type="prob")
print(pred_class.head(3))
print(pred_prob.head(3))
print("test accuracy:", (pred_class[".pred_class"].values == test["label"].values).mean())
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">  .pred_class
0        stay
1       churn
2       churn
   .pred_churn  .pred_stay
0     0.201936    0.798064
1     0.790560    0.209440
2     0.975851    0.024149
test accuracy: 0.9</div>

The probability table and `0.9` accuracy are the executed Chapter 182 `naive_bayes` run on this same seed and generator. `.pred_class` is a single label column (one row per test observation).

Two contracts in one table:

- **`type="class"`** → a single `.pred_class` column of labels.
- **`type="prob"`** on sklearn classifiers (`naive_bayes`, `rand_forest`, `decision_tree`, …) → one `.pred_<level>` column **per class**, named from `model.classes_`.

`logistic_bayes` is the exception you will hit if you copy a tree snippet onto a Bayesian GLM: `type="prob"` returns `.pred_prob` (P(y=1)), not `.pred_1`. See Chapter 48.

`naive_bayes()` takes `smoothness=` only when you want to override sklearn `GaussianNB`'s `var_smoothing`. The factory default is `None` (engine default `1e-9`). Do not pass `smoothness=1.0` as a "safe" starting value. That is nine orders of magnitude larger than the engine default (Chapter 182 pitfall).

## Swap in LDA or QDA without touching the rest

`discrim_linear()` and `discrim_quad()` are drop-in replacements for `naive_bayes()` in the workflow above, with the same `add_formula` / `add_model`, same `type="class"` / `type="prob"` contract, same `.pred_<level>` column naming. The only thing that changes is the covariance assumption: LDA shares one covariance matrix across classes (so the decision boundary is linear), QDA fits one per class (so it curves).

```python title="discrim_linear and discrim_quad on the same split"
from py_parsnip import discrim_linear, discrim_quad

for spec, name in ((discrim_linear(), "discrim_linear"), (discrim_quad(), "discrim_quad")):
    wf = workflow().add_formula("label ~ x1 + x2").add_model(spec)
    fit = wf.fit(train)
    pred_class = fit.predict(test, type="class")
    pred_prob = fit.predict(test, type="prob")
    acc = (pred_class[".pred_class"].values == test["label"].values).mean()
    print(name, "accuracy:", round(float(acc), 4), "| prob cols:", list(pred_prob.columns))
    print(pred_prob.head(3).round(6))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;">discrim_linear accuracy: 0.925 | prob cols: ['.pred_churn', '.pred_stay']
   .pred_churn  .pred_stay
0     0.203554    0.796446
1     0.945997    0.054003
2     0.995595    0.004405
discrim_quad accuracy: 0.925 | prob cols: ['.pred_churn', '.pred_stay']
   .pred_churn  .pred_stay
0     0.228456    0.771544
1     0.944727    0.055273
2     0.995820    0.004180</div>

Both discriminant specs land on `0.925` here against `0.9` for `naive_bayes`, a gap of one test row. The generator's boundary really is linear in `x1` and `x2`. This is the case where LDA's shared-covariance assumption is *correct* and QDA's extra per-class covariance parameters buy nothing. The probabilities differ though: LDA and QDA are more confident on rows 1 and 2 than `naive_bayes` was (`0.946` / `0.996` vs `0.791` / `0.976`), because naive Bayes throws away the `x1` and `x2` covariance that the discriminant models keep. Read that as a reminder that equal accuracy does not mean equal calibration. Score `roc_auc` as well as `accuracy` before picking between them.

![Three contour panels of predicted probability of churn over x1 and x2 for naive_bayes, discrim_linear and discrim_quad, with the 0.5 boundary in black and the 40 test rows as circles for churn and squares for stay. The boundaries are close to straight and nearly the same in all three.](../images/ch46_decision_surfaces.png)

*The probability maps that the three fitted specs give over the same plane. The three boundaries nearly coincide.*

Neither factory is R's full RDA. Both accept only the knobs that map onto sklearn:

```python
discrim_linear(penalty=0.5)                        # switches the solver svd -> lsqr
discrim_linear(regularization_method="shrink_cov") # the ONLY supported method
discrim_quad(regularization=0.3)                   # sklearn reg_param, in [0, 1]
```

> **Coming from R?** `discrim_linear(regularization_method=...)` supports `None` and `"shrink_cov"` only. R's `"diagonal"`, `"min_distance"` and `"shrink_mean"` raise at **fit** time; construction accepts them:
>
> <div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 12px; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre-wrap; overflow-x: auto;">ValueError: discrim_linear regularization_method='diagonal' is not supported by the sklearn engine. Supported values: ['shrink_cov'].</div>
>
> Passing `penalty=` is what flips sklearn's solver from `svd` to `lsqr`; it is a shrinkage amount. It is unrelated to the L1/L2 penalty of `linear_reg()`.

Both engines drop the patsy intercept column and both **raise on NaNs** rather than dropping rows. Run `step_impute_*` (Chapter 12) before them.

## Score with the live yardstick names

Chapter 13 used to import `f1_score`, `auc_roc`, and `balanced_accuracy`. Those names **are not** `py_yardstick.metrics` functions. The public names, verified in `py_yardstick/metrics.py`, are:

| What you mean | Function | `metric` column | Input |
|---------------|----------|-----------------|-------|
| Accuracy | `accuracy` | `accuracy` | class labels |
| Precision / recall | `precision` / `recall` | same | class labels; `positive_class=` (default `1`) |
| F1 (β=1) | **`f_meas`** | `f_meas` | class labels; `beta=1.0` |
| Balanced accuracy | **`bal_accuracy`** | `bal_accuracy` | class labels |
| Specificity / MCC | `specificity` / `mcc` | same | class labels |
| ROC AUC | **`roc_auc`** | `roc_auc` | **probabilities** for the positive class |
| Log loss / Brier | `log_loss` / `brier_score` | same | probabilities |

`roc_auc(truth, estimate_prob, positive_class=1)` needs a probability series, not `.pred_class`. For a string label like `"churn"`, pass `positive_class="churn"` and the matching `.pred_churn` column.

```python title="metric_set on class labels; roc_auc on probabilities"
clf_metrics = metric_set(accuracy, precision, recall, f_meas)
print(clf_metrics(test["label"], pred_class[".pred_class"], positive_class="churn"))

print(roc_auc(test["label"], pred_prob[".pred_churn"], positive_class="churn"))
```

The `metric` column prints the function names (`accuracy`, `precision`, `recall`, `f_meas`, `roc_auc`), and no `f1` or `auc_roc` appears. `accuracy` on this seed is `0.9` (Chapter 182). `roc_auc` must be passed `.pred_churn` (or whichever level you set as `positive_class`), not `.pred_class`.

The result is always a DataFrame with `metric` and `value` columns (not R's `.metric` / `.estimate`).

> **Do not confuse string aliases on other APIs.** `step_select_genetic_algorithm(metric=)` accepts the strings `'f1'` and `'auc_roc'` (Chapter 78). Those are **that step's** metric keys. They are not `py_yardstick` import names. When you call yardstick or `metric_set`, use `f_meas` and `roc_auc`.

## Encode before a linear-ish classifier; trees are more tolerant

A formula `label ~ x1 + x2` skips encoding. The moment you add a city or merchant id, Chapter 10's family matters:

- **Trees** (`rand_forest`, `decision_tree`, `extra_trees`): `step_dummy(..., one_hot=True)` or `step_integer` is usually enough. High-cardinality ZIP / merchant still explodes dummy columns, so use `step_other` first, or a supervised encoder (Chapter 10).
- **`naive_bayes` (Gaussian)** wants numeric predictors. Dummy-encode nominals; do not feed raw strings.
- **`logistic_bayes`**: dummy or `step_woe` (binary y, log-odds scale) or `step_target_encode`. WoE is the wrong tool for a continuous outcome, and `prep()` raises (Chapter 181).

Supervised encoders (`step_target_encode`, `step_woe`, `step_quantile_encode`) need the outcome **at `Recipe.prep(train)`**. They are listed in `py_workflows.supervised_steps._SUPERVISED_STEP_TYPE_NAMES`, so `Workflow.fit` / `fit_nested(per_group_prep=True)` refits them on training rows (and per group when nested). Baking the test frame through a recipe that was prepped on test labels is leakage.

```python title="Dummy-encode a nominal, then classify"
from py_recipes import recipe
from py_recipes.selectors import all_nominal_predictors

rec = (
    recipe(train, "label ~ x1 + x2 + city")
    .step_novel(all_nominal_predictors())
    .step_dummy(all_nominal_predictors())
)
wf = workflow().add_recipe(rec).add_model(rand_forest(trees=200).set_mode("classification"))
fit = wf.fit(train)
```

## Tune with `roc_auc` or `f_meas`

The metric is a *maximise* metric: pick the grid row with the largest `f_meas` or `roc_auc`, not the smallest. RMSE's "lower is better" is the wrong default here.

`tune_grid()` scores each fold with a plain numeric `predict()`. A classification spec refuses that call (`rand_forest in classification mode supports type='class' or 'prob', got 'numeric'`; `naive_bayes` raises the same way), so `tune_grid(wf, folds, ...)` on a classifier fails on every config x fold combination with no metrics produced. Until the tuner requests `type="class"` / `type="prob"`, run the search by hand: loop over the grid, fit on each fold's analysis rows, predict the assessment rows with the type the metric needs, and average.

```python title="Grid search a random forest on f_meas, by hand over vfold_cv"
import itertools
import pandas as pd
from py_rsample import vfold_cv
from py_parsnip import rand_forest
from py_workflows import workflow
from py_yardstick import f_meas, accuracy

folds = vfold_cv(train, v=5, seed=42)
rows = []
for trees, min_n in itertools.product([50, 150, 300], [2, 10, 20]):
    spec = rand_forest(trees=trees, min_n=min_n).set_mode("classification")
    wf = workflow().add_formula("label ~ x1 + x2").add_model(spec)
    scores = []
    for split in folds.splits:
        fit = wf.fit(split.analysis())
        held = split.assessment()
        pred = fit.predict(held, type="class")[".pred_class"]
        scores.append(f_meas(held["label"], pred, positive_class="churn")["value"].iloc[0])
    rows.append({"trees": trees, "min_n": min_n, "f_meas": sum(scores) / len(scores)})

grid = pd.DataFrame(rows).sort_values("f_meas", ascending=False)
print(grid.head(4).round(4).to_string(index=False))
```

<div class="code-output" style="background: #1e1e2e; color: #a6adc8; padding: 1rem; border-radius: 0 0 12px 12px; margin-top: -1rem; font-family: 'JetBrains Mono', monospace; font-size: 0.85em; white-space: pre; overflow-x: auto;"> trees  min_n  f_meas
    50     20  0.8677
   150     10  0.8474
   300     20  0.8469
    50     10  0.8403</div>

![Heat map of mean five-fold f_meas for rand_forest over 3 values of trees and 3 values of min_n, with the best cell outlined; the values range from about 0.81 to 0.87.](../images/ch46_f_meas_grid.png)

*Mean `f_meas` over the five `vfold_cv` folds of the 160 training rows (seed 3 data from this chapter) for each `trees` x `min_n` pair; the outlined cell is the best.*

Swap `f_meas` for `roc_auc` by predicting `type="prob"` and passing `.pred_churn` with `positive_class="churn"`. The differences between the top rows are small next to the fold-to-fold spread on 160 training rows, so treat the ranking as a shortlist, not a verdict.

## Two predict-type holes (executed, not folklore)

**`svm_poly` has no probabilities.** Chapter 182 fitted `svm_poly(degree=2).set_mode("classification")`, got sklearn `SVC`, and `predict(..., type="prob")` raised `AttributeError: This 'SVC' has no attribute 'predict_proba'`. Use `type="class"` only, or pick `rand_forest` / `naive_bayes` / `logistic_bayes` when you need `roc_auc`.

**`logistic_bayes` rejects `type="numeric"`.** Chapter 48: `type="prob"` → `.pred_prob`; `type="class"` → `.pred_class`. Copying a regression `predict(test)` (default `type="numeric"`) onto this spec fails. Priors and MCMC knobs are factory kwargs on `logistic_bayes(...)`; install extras with `pip install -e ".[bayes]"`.

## Ames companion

Chapter 6 exercise 4 asks for a binary `overall_qual` classifier. Same path: build `high_qual = (overall_qual >= 7)` (or another threshold you declare), `set_mode("classification")` on a tree or `naive_bayes`, score `f_meas` / `roc_auc` on the holdout from `initial_time_split` if you keep the Ames date order, or `initial_split` if you treat the table as i.i.d. Do not evaluate on the training rows (Chapter 13).

## Summary

Classification is not "regression metrics with different names." You must pick a spec whose engine implements a classifier, request `type="class"` or `type="prob"` and read the column that engine actually emits, and import `f_meas` / `roc_auc` / `bal_accuracy` from `py_yardstick`. Encoding uses the same Workflow objects as the rest of the book; the mode, the predict type, the maximise direction and a hand-written tuning loop are what change.

## Exercises

1. **Name the functions.** Import `f_meas`, `roc_auc`, and `bal_accuracy`. Confirm `f1_score` / `auc_roc` / `balanced_accuracy` raise `ImportError` from `py_yardstick.metrics`.

2. **Positive class.** On a `"churn"` / `"stay"` label, compute `f_meas` with `positive_class="churn"` and again with the default `positive_class=1`. Why is the second result empty or NaN?

3. **Spec that refuses.** Fit `nearest_neighbor().set_mode("classification")` (or `mlp`, or `linear_reg`) and record the `ValueError`. Then fit `naive_bayes()` on the same frame.

4. **`svm_poly` hole.** Fit `svm_poly().set_mode("classification")`. Show `type="class"` works and `type="prob"` raises. Score accuracy from `.pred_class` only; you cannot compute `roc_auc` from this spec.

5. **Tune maximize.** Run the grid-search snippet, then sort by `f_meas` ascending (wrong) and descending (right). Which configuration wins each time?
