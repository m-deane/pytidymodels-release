# Chapter 175: py_causal

`py_causal` estimates treatment effects from observational or experimental tables: meta-learners (T, S, X, R), a doubly robust AIPW estimator, overlap and balance diagnostics, refutation tests, and a causal-forest model spec. This page tours the API, runs it, and records where the numbers can mislead. Everything here is a statistical estimate under assumptions the data cannot verify (no unmeasured confounding above all); none of it is investment or policy advice.

## Learning Objectives

- Place `py_causal` in the stack and list its API from the code
- Check balance, overlap and assumptions before estimating anything
- Estimate an ATE with meta-learners and with AIPW, and compare their intervals
- Refute an estimate with a placebo test
- Use the learners as parsnip models, and know what needs the optional `econml` extra

## Purpose and layer

`py_causal` is an advanced package. Its meta-learners are pure scikit-learn; they are also registered as parsnip models (`tlearner_reg`, `slearner_reg`, `xlearner_reg`, `rlearner_reg`, engine `py_causal`) so they fit into workflows. The causal forest (`causal_forest`, engine `econml`) needs the optional `econml` package, which is not installed in the environment this chapter was run in; those parts are labelled not executed.

## About the data in this chapter

Causal claims need a known answer to check against, and no bundled file has one. The examples therefore use a seeded simulation with a known truth, and say so: 1,500 rows, covariates `x1`, `x2`, `x3`; treatment probability rises with `x1` and falls with `x2` (confounding); the treatment effect is 2 when `x3 <= 0` and 3 when `x3 > 0`, so the true ATE is about 2.5. The simulation is a teaching device, not a result about any real market.

## Public API tour

```python
import inspect
import py_causal

for name in py_causal.__all__:
    obj = getattr(py_causal, name)
    kind = "class" if inspect.isclass(obj) else "function"
    params = ", ".join(inspect.signature(obj).parameters)
    print(f"{kind:8s} {name}({params})")
```

```text
class    CausalEstimate(ate, ate_ci, cate, method, diagnostics)
class    TLearner(base_model)
class    SLearner(base_model)
class    XLearner(base_model)
class    RLearner(base_model, n_folds, propensity_clip)
function estimate_ate(data, outcome, treatment, covariates, method, base_model)
function estimate_cate(data, outcome, treatment, covariates, method, base_model)
class    AIPWEstimate(ate, std_error, ate_ci, z_stat, p_value, influence_values, propensity_scores, treatment_used, n_trimmed, n_used, diagnostics)
function aipw_ate(data, outcome, treatment, covariates, outcome_model, propensity_C, trim_lower, trim_upper, cross_fit, n_folds, alpha, random_state)
function balance_check(data, treatment, covariates)
function overlap_check(data, treatment, covariates)
function refutation_test(estimate, data, outcome, treatment, covariates, method, n_simulations, base_model)
function overlap_plot(source, data, treatment, covariates, propensity_C, nbins, title, trim_lower, trim_upper)
function check_causal_assumptions(data, outcome, treatment, covariates, smd_threshold, overlap_bounds, max_outside_overlap)
function plot_cate_distribution(cate_values, title, nbins)
function plot_treatment_balance(balance_df, title, threshold)
function plot_propensity_overlap(propensity_df, title, nbins)
function causal_forest(n_estimators, max_depth, min_samples_leaf, engine)
```

| Group | Names |
|---|---|
| Estimators | `estimate_ate`, `estimate_cate`, `TLearner`, `SLearner`, `XLearner`, `RLearner`, `aipw_ate`, `causal_forest` |
| Result containers | `CausalEstimate`, `AIPWEstimate` |
| Diagnostics | `balance_check`, `overlap_check`, `check_causal_assumptions`, `refutation_test` |
| Plots (Plotly) | `overlap_plot`, `plot_cate_distribution`, `plot_treatment_balance`, `plot_propensity_overlap` |

## Check before you estimate

`balance_check` returns the standardised mean difference (SMD) per covariate; `check_causal_assumptions` wraps balance and overlap into a list of findings and says plainly what it cannot test.

```python
import numpy as np
import pandas as pd
import py_causal

rng = np.random.default_rng(0)
n = 1500
x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2))))
y = 1 + x1 + 0.5 * x2 + (2.0 + 1.0 * (x3 > 0)) * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, x3=x3))
cov = ["x1", "x2", "x3"]

print("naive treated-minus-control difference:", round(df.y[df.t == 1].mean() - df.y[df.t == 0].mean(), 3), "(true ATE about 2.5)")
print(py_causal.balance_check(df, "t", cov).round(3).to_string(index=False))
report = py_causal.check_causal_assumptions(df, "y", "t", cov)
print("ok:", report["ok"], "| n:", report["n"], "| treated:", report["n_treated"])
for f in report["findings"]:
    print(f"- [{f['severity']}] {f['code']}: {f['message']}")
```

```text
naive treated-minus-control difference: 2.966 (true ATE about 2.5)
covariate  mean_treated  mean_control   smd
       x1         0.337        -0.367 0.761
       x2        -0.277         0.170 0.459
       x3         0.051         0.024 0.026
ok: True | n: 1500 | treated: 749
- [warning] imbalanced_covariate: 'x1' is imbalanced between arms (SMD 0.76 > 0.1).
- [warning] imbalanced_covariate: 'x2' is imbalanced between arms (SMD 0.46 > 0.1).
- [info] untestable: Unconfoundedness (no omitted confounders) and whether any covariate is a collider or a mediator cannot be tested from data; justify them with domain knowledge.
```

The naive difference (2.97) overshoots because treated units have higher `x1`, which also raises the outcome. SMDs of 0.76 and 0.46 on `x1` and `x2` confirm the groups differ, so adjustment is needed. The last finding is the important one: unconfoundedness cannot be tested from the data.

## Meta-learners

`estimate_ate(data, outcome, treatment, covariates, method=..., base_model=None)` documents `"t-learner"`, `"s-learner"`, `"x-learner"` and `"causal_forest"` (the last needs `econml`). The loop below shows that `"r-learner"` is accepted too, although the docstring does not list it. `base_model` is any sklearn regressor (default `GradientBoostingRegressor`).

```python
import numpy as np
import pandas as pd
import py_causal

rng = np.random.default_rng(0)
n = 1500
x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2))))
y = 1 + x1 + 0.5 * x2 + (2.0 + 1.0 * (x3 > 0)) * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, x3=x3))
cov = ["x1", "x2", "x3"]

for method in ["t-learner", "s-learner", "x-learner", "r-learner"]:
    est = py_causal.estimate_ate(df, "y", "t", cov, method=method)
    lo, hi = est.ate_ci
    print(f"{method:10s} ATE {est.ate:.3f}  CI ({lo:.3f}, {hi:.3f})  cate_std {est.diagnostics['cate_std']:.3f}")
true_cate = 2.0 + 1.0 * (x3 > 0)
est = py_causal.estimate_cate(df, "y", "t", cov, method="x-learner")
print("CATE vector:", est.cate.shape, "| correlation with the true CATE:", round(float(np.corrcoef(est.cate, true_cate)[0, 1]), 3))
```

```text
t-learner  ATE 2.414  CI (2.371, 2.456)  cate_std 0.829
s-learner  ATE 2.405  CI (2.376, 2.435)  cate_std 0.578
x-learner  ATE 2.415  CI (2.380, 2.451)  cate_std 0.703
r-learner  ATE 2.474  CI (2.389, 2.564)  cate_std 1.623
CATE vector: (1500,) | correlation with the true CATE: 0.659
```

All four land near 2.4 to 2.5, against a truth of about 2.5. Note that the T-, S- and X-learner intervals are narrow and all three exclude 2.5. The code explains why: `_bootstrap_ate_ci` in `py_causal/meta_learners.py` resamples the per-row CATE values and averages them, so the interval reflects only the spread of the fitted CATEs, not the uncertainty of fitting the outcome models. Treat those intervals as optimistic.

## AIPW (doubly robust)

`aipw_ate` fits a propensity model and per-arm outcome models with K-fold cross-fitting, trims extreme propensities, and reports an influence-function standard error, z statistic and p-value.

```python
import numpy as np
import pandas as pd
import py_causal

rng = np.random.default_rng(0)
n = 1500
x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2))))
y = 1 + x1 + 0.5 * x2 + (2.0 + 1.0 * (x3 > 0)) * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, x3=x3))
cov = ["x1", "x2", "x3"]

a = py_causal.aipw_ate(df, "y", "t", cov)
print(f"AIPW ATE {a.ate:.3f}  se {a.std_error:.3f}  CI ({a.ate_ci[0]:.3f}, {a.ate_ci[1]:.3f})  p {a.p_value:.3g}")
print("rows used:", a.n_used, "| trimmed:", a.n_trimmed)
print("propensity range kept:", round(float(a.propensity_scores.min()), 3), "to", round(float(a.propensity_scores.max()), 3))
```

```text
AIPW ATE 2.435  se 0.068  CI (2.302, 2.567)  p 0
rows used: 1500 | trimmed: 0
propensity range kept: 0.031 to 0.966
```

The AIPW interval is wider than the meta-learner intervals and covers 2.5, which is the honest picture of the estimation error. When you need an interval, prefer this one.

## Refute the estimate

`refutation_test(estimate, data, outcome, treatment, covariates, method="placebo"|"subset", n_simulations=100)` reassigns treatment at random (placebo) or subsamples the rows (subset) and re-estimates. Under a placebo the effect should collapse to zero.

```python
import numpy as np
import pandas as pd
import py_causal

rng = np.random.default_rng(0)
n = 1500
x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2))))
y = 1 + x1 + 0.5 * x2 + (2.0 + 1.0 * (x3 > 0)) * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, x3=x3))
cov = ["x1", "x2", "x3"]

est = py_causal.estimate_ate(df, "y", "t", cov, method="x-learner")
ref = py_causal.refutation_test(est, df, "y", "t", cov, method="placebo", n_simulations=20)
print("original ATE:", round(est.ate, 3))
print("placebo ATEs: mean", round(ref["ate"].mean(), 3), "| min", round(ref["ate"].min(), 3), "| max", round(ref["ate"].max(), 3))
```

```text
original ATE: 2.415
placebo ATEs: mean -0.001 | min -0.177 | max 0.209
```

A passing placebo test shows the pipeline does not invent effects from noise. It does not prove the original estimate is unconfounded.

## The learners as parsnip models

`tlearner_reg()`, `slearner_reg()`, `xlearner_reg()` and `rlearner_reg()` fit through the usual `spec.fit(data, formula)` path. The treatment column must be named `treatment`. `predict()` returns the CATE as `.pred` and only `type="numeric"` is accepted; the coefficient table is empty and the ATE appears in the stats table.

```python
import numpy as np
import pandas as pd
import py_parsnip as pp
import py_causal  # registers the py_causal engines

rng = np.random.default_rng(0)
n = 800
x1, x2 = rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-x1)))
y = 1 + x1 + x2 + 2 * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, treatment=t, x1=x1, x2=x2))

fit = pp.tlearner_reg().fit(df, "y ~ treatment + x1 + x2")
_, coefs, stats = fit.extract_outputs()
print("coefficient rows:", len(coefs))
print(stats[["metric", "value"]].head(5).to_string(index=False))
print(fit.predict(df.head(3)))
try:
    fit.predict(df.head(3), type="cate")
except ValueError as exc:
    print("ValueError:", exc)
```

```text
coefficient rows: 0
  metric     value
     ate  1.998899
cate_std  0.850059
cate_min -0.496588
cate_max  5.988159
   n_obs       800
      .pred
0  3.339795
1  0.864755
2  2.639926
ValueError: tlearner_reg only supports type='numeric' (returns CATE), got 'cate'
```

### S- and X-learner specs with an explicit engine

`slearner_reg` and `xlearner_reg` share the signature `(base_model=None, engine="py_causal")`. `engine="py_causal"` is the only engine and the default; passing it by name makes the choice explicit. The S-learner fits one outcome model with the treatment as a feature and takes the CATE as the difference between predictions with the treatment switched on and off. The X-learner fits separate treated and control models, imputes individual effects, and blends two effect models by the propensity score, which helps when the treated and control groups differ in size. `base_model` swaps the underlying scikit-learn estimator. The same data as above (rebuilt here so the block runs alone):

```python
import numpy as np
import pandas as pd
import py_parsnip as pp
import py_causal  # registers the py_causal engines

rng = np.random.default_rng(0)
n = 800
x1, x2 = rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-x1)))
y = 1 + x1 + x2 + 2 * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, treatment=t, x1=x1, x2=x2))

for factory in (pp.slearner_reg, pp.xlearner_reg):
    fit = factory(engine="py_causal").fit(df, "y ~ treatment + x1 + x2")
    _, _, stats = fit.extract_outputs()
    print(factory.__name__)
    print(stats[["metric", "value"]].to_string(index=False))
    print(fit.predict(df.head(3)))
```

```text
slearner_reg
     metric        value
        ate     1.962186
   cate_std     0.536654
   cate_min     0.019588
   cate_max     4.610992
      n_obs          800
 model_type slearner_reg
model_class     SLearner
      .pred
0  2.218429
1  2.115425
2  2.095803
xlearner_reg
     metric        value
        ate     1.997288
   cate_std     0.695766
   cate_min     0.058825
   cate_max      5.78609
      n_obs          800
 model_type xlearner_reg
model_class     XLearner
      .pred
0  3.098326
1  0.976270
2  2.548520
```

The true effect is 2 for every row. Both learners recover an ATE near 2, but the S-learner's CATEs are compressed (standard deviation 0.54, range 0.02 to 4.61) because a single outcome model tends to shrink the treatment term, while the X-learner's spread is wider (0.70, up to 5.79). Neither spread is real heterogeneity here, since the simulated effect is constant.

## Causal forest (not executed)

`causal_forest(n_estimators=200, max_depth=None, min_samples_leaf=5, engine="econml")` returns a parsnip spec for econml's `CausalForestDML`. Without `econml` installed the failure is immediate and clear:

```python
import numpy as np
import pandas as pd
import py_causal

rng = np.random.default_rng(0)
df = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
df["t"] = rng.integers(0, 2, 100)
try:
    py_causal.estimate_ate(df, "a", "t", ["b", "c"], method="causal_forest")
except ImportError as exc:
    print("ImportError:", exc)
```

```text
ImportError: Method 'causal_forest' requires the econml package. Install it with: pip install econml
```

I did not run a causal-forest fit because `econml` is absent here; its behaviour on real data is unverified in this chapter.

## Plots

The plot helpers return Plotly figures. This block only confirms they build from the diagnostics above; it does not display them.

```python
import numpy as np
import pandas as pd
import py_causal

rng = np.random.default_rng(0)
n = 1500
x1, x2, x3 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
t = rng.binomial(1, 1 / (1 + np.exp(-(0.8 * x1 - 0.5 * x2))))
y = 1 + x1 + 0.5 * x2 + (2.0 + 1.0 * (x3 > 0)) * t + rng.normal(size=n)
df = pd.DataFrame(dict(y=y, t=t, x1=x1, x2=x2, x3=x3))
cov = ["x1", "x2", "x3"]

est = py_causal.estimate_cate(df, "y", "t", cov, method="t-learner")
figs = {
    "cate distribution": py_causal.plot_cate_distribution(est.cate),
    "love plot": py_causal.plot_treatment_balance(py_causal.balance_check(df, "t", cov)),
    "overlap": py_causal.overlap_plot(df, treatment="t", covariates=cov),
}
for name, fig in figs.items():
    print(f"{name:18s} {type(fig).__name__} with {len(fig.data)} trace(s)")
```

```text
cate distribution  Figure with 1 trace(s)
love plot          Figure with 1 trace(s)
overlap            Figure with 2 trace(s)
```

![Left: ATE estimates with intervals for four meta-learners and AIPW against the true value 2.5. Right: histograms of x-learner CATE estimates split by the sign of x3](../images/ch187_causal_ate_cate.png)

*Estimates on the data of this chapter (synthetic, 1,500 rows, seed 0; true ATE 2.5, true CATE 2 when x3 <= 0 and 3 when x3 > 0). Dashed lines mark the true values.*

## Gotchas (verified above)

| Wrong | Right |
|---|---|
| Reading a meta-learner `ate_ci` as a confidence interval for the ATE | It is a bootstrap of the fitted CATE values only; use `aipw_ate` for an interval that includes estimation error |
| A treatment column named anything but 0/1 | `estimate_ate` raises unless the column holds both 0 and 1; the parsnip learners need a column named `treatment` |
| `fit.predict(..., type="cate")` | Learners accept `type="numeric"` only; the numeric value is the CATE |
| Looking for coefficients on a learner fit | The coefficient table is empty; read the ATE from the stats table |
| `method="causal_forest"` without `econml` | `ImportError`; install `econml` first |
| Treating a passed placebo or balance check as proof | Unconfoundedness is untestable; the assumptions report says so |

## Dashboard

`causal_forest` is catalogued under category "Causal" with the `econml` engine, and the four meta-learners with the `py_causal` engine (`react-dashboard/backend/api/routes/models.py`). Each takes a required `treatment_col` parameter naming a binary 0/1 column; the executor renames it to `treatment` before fitting. They run from Build & Execute like any model. No dashboard capture exists for a causal model, and the dashboard has no dedicated causal page; I have not verified how a CATE prediction is displayed on Model Details.

## When to use it

| Pros | Cons |
|---|---|
| Several estimators on one interface; learners compose with workflows | Meta-learner intervals are optimistic |
| Doubly robust AIPW with an influence-function standard error | Binary treatment only |
| Balance, overlap and refutation helpers | No sensitivity analysis for unmeasured confounding |
| Pure scikit-learn for the learners | `causal_forest` needs `econml` |

## Related chapters

Chapter 67 (causal inference), Chapter 74 (time-series and causal selectors).
