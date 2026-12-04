# Count, GLM and robust regression

Use one of these when ordinary least squares is the wrong loss: counts, a heavy tail, or a quantile.

`extract_outputs()` returns `(outputs, coefficients, stats)`.

## glm()

`glm(family="gaussian", link=None, engine="statsmodels")`. Mode `regression`. Families include `gaussian`, `poisson`, `gamma`, `binomial`, `inverse_gaussian`, `negative_binomial` and `tweedie`. `link` omitted means the canonical link.

`family="binomial"` keeps `type="numeric"` as the mean probability and also accepts `type="class"` and `type="prob"`. Other families reject `type="class"`. Outputs include `leverage`, `cooks_d` and `student_resid`. Stats include `family`, `link`, `deviance`, `aic` and `bic`.

## huber_reg(), robust_reg(), bayesian_ridge(), quantile_reg()

Use Huber or RLM when a few points should not swing the line. Use Bayesian ridge when you want a ridge penalty with a posterior variance. Use `quantile_reg` for one conditional quantile.

| Spec | Engine | Main arguments |
| --- | --- | --- |
| `huber_reg(epsilon=1.35, penalty=None)` | `sklearn` | `epsilon` is the Huber threshold |
| `robust_reg(m_estimator="huber")` | `statsmodels` | also `bisquare`, `hampel` |
| `bayesian_ridge(alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6)` | `sklearn` | gamma hyperpriors on the noise and coefficient precision |
| `quantile_reg(quantile=0.5, penalty=None)` | `sklearn` | one quantile in `(0, 1)` |

On a 60-row line with one planted outlier (seed 2026), the first fitted value was 2.761 (Huber), 2.774 (RLM), 3.069 (Bayesian ridge), 2.741 (median quantile) and 3.083 (Gaussian GLM). Huber's stats include `n_outliers`. Quantile stats include `pinball_loss`.

`quantile_reg` `type="pred_int"` is the `1 - alpha` quantile of absolute training residuals. The width is constant. It is not a conformal interval. `WorkflowFit.conformal_predict` is the distribution-free interval. See the quantile versus conformal example.

## zero_inflated_reg() and hurdle_reg()

Use a zero-inflated model when extra zeros come from a separate process. Use a hurdle when the zero versus positive decision is estimated apart from the positive counts.

`zero_inflated_reg(dist="poisson", inflation="logit", engine="statsmodels")`. `dist` is `poisson` or `negbin`. `inflation` is `logit` or `probit`. The inflation equation uses the same predictors as the count equation.

`hurdle_reg(dist="poisson", zerodist="poisson", engine="statsmodels")`. `dist` is the positive-count distribution. `zerodist` is the hurdle. Both need statsmodels 0.14 or newer for the hurdle fitter.

Both are standard-path models. The coefficient table has `z_stat` as well as `t_stat`. On an 80-row Poisson draw with the first 25 outcomes forced to 0, both fits returned 4 coefficient rows and stats `aic` and `log_likelihood`.

## survival_reg() and proportional_hazards()

Use these when the outcome is a time and an event indicator.

`survival_reg(dist=None, penalty=None, engine="lifelines")`. Mode is `censored`. `dist` of `None` or `"weibull"` is the Weibull AFT. Also `"lognormal"`, `"loglogistic"`, and `"cox"` / `"coxph"`. `penalty` is the lifelines penalizer. `"exponential"` raises `ValueError`.

Formulas: `"Surv(time, event) ~ x"`, `"time + event ~ x"`, or `"time ~ x"` plus `event_col` through `set_args`.

`proportional_hazards(penalty=None, engine="lifelines")` returns `survival_reg(dist="cox", penalty=penalty)`. The spec's `model_type` is `survival_reg`. Coefficients are log hazard ratios. `type="pred_int"` (alias `interval`) returns `.pred`, `.pred_lower` and `.pred_upper`. Install with `pip install -e ".[survival]"`.

## Checked example

```python
import numpy as np
import pandas as pd
from py_parsnip import (
    bayesian_ridge,
    glm,
    huber_reg,
    hurdle_reg,
    proportional_hazards,
    quantile_reg,
    robust_reg,
    survival_reg,
    zero_inflated_reg,
)
from py_workflows import workflow

rng = np.random.default_rng(2026)
x1 = rng.normal(size=60)
y = 2 + 1.5 * x1 + rng.normal(scale=0.4, size=60)
y[0] = 20
reg = pd.DataFrame({"x1": x1, "y": y})
first = {}
for name, spec in (
    ("huber", huber_reg()),
    ("robust", robust_reg(m_estimator="huber")),
    ("bridge", bayesian_ridge()),
    ("quantile", quantile_reg(quantile=0.5)),
    ("glm", glm(family="gaussian")),
):
    assert spec.mode == "regression"
    fit = workflow().add_formula("y ~ x1").add_model(spec).fit(reg)
    first[name] = round(float(fit.predict(reg.head(1))[".pred"].iloc[0]), 3)
assert first["huber"] < first["glm"]
assert first["robust"] < first["glm"]
assert first["quantile"] < first["glm"]

counts = pd.DataFrame({"x1": rng.normal(size=80)})
counts["y"] = rng.poisson(lam=np.exp(0.3 * rng.normal(size=80)))
counts.loc[counts.index[:25], "y"] = 0
for spec in (zero_inflated_reg(), hurdle_reg()):
    fit = workflow().add_formula("y ~ x1").add_model(spec).fit(counts)
    metrics = set(fit.extract_outputs()[2]["metric"])
    assert "aic" in metrics and "log_likelihood" in metrics

assert survival_reg().mode == "censored"
assert survival_reg().engine == "lifelines"
cox = proportional_hazards()
assert cox.model_type == "survival_reg" and cox.args["dist"] == "cox"
```
