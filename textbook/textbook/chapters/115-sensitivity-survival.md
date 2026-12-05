# Chapter 145: Permutation importance on a survival model

Chapter 134 ranks the Rossi recidivism model by concordance: `age` 0.066, `prio` 0.047, a noise column 0.014, `fin` 0.009. This chapter uses that same fit to show what else the raw path will do, and what it refuses.

`survival_reg` fits through `fit_raw`. `is_time_series_fit` is False for it, because a time-to-event model is listed separately from the forecasters. `is_raw_path_fit` is True. PFI scores by Harrell's concordance. The curve and shock methods call `predict_expectation` and report a change in expected survival time, in weeks.

## Learning Objectives

- Confirm `is_time_series_fit` is False and `is_raw_path_fit` is True on a `survival_reg` fit
- Read a tornado in weeks of expected survival time, next to the concordance ranking
- See `pdp_2d` raise `IncompatibleMethodError`, and see `n_jobs` ignored on this path too

## The same ranking, then a shock in weeks

`lifelines` ships the Rossi data: 432 people, followed for up to 52 weeks, with `week` and `arrest`. The noise column is standard normal, seed 0. The mean of `.pred` on these rows is about 129 weeks, longer than the follow-up, because `predict_expectation` integrates the fitted survival curve past the last observed week. A shock is a change in that number, and it can be larger than 52.

```python
import warnings
import numpy as np
from lifelines.datasets import load_rossi
from py_parsnip import survival_reg
from py_sensitivity import IncompatibleMethodError, SensitivityError, is_raw_path_fit, is_time_series_fit

rossi = load_rossi()
rossi["noise"] = np.random.default_rng(0).normal(size=len(rossi))
fit = survival_reg().fit(rossi, "Surv(week, arrest) ~ fin + age + prio + noise")
print("time series", is_time_series_fit(fit), "raw path", is_raw_path_fit(fit))
print("mean predicted weeks", round(float(fit.predict(rossi)[".pred"].mean()), 2))

res = fit.sensitivity(method="pfi", data=rossi, target="week", n_repeats=10, random_state=1)
print("metric", res.metadata["metric"])
print(res.scores[["feature", "importance", "importance_std", "rank"]].round(4).to_string(index=False))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fit.sensitivity(method="pfi", data=rossi, target="week", n_repeats=2, n_jobs=2, random_state=1)
print([str(item.message) for item in caught if "n_jobs" in str(item.message)][0])

tor = fit.sensitivity(method="tornado", data=rossi, target="week", shock_pct=0.10)
print(tor.perturb)
print(tor.scores[["feature", "importance", "direction"]].round(4).to_string(index=False))
print(tor.curves[["feature", "feature_value", "effect"]].round(3).to_string(index=False))

try:
    fit.sensitivity(method="pdp_2d", data=rossi, target="week")
except IncompatibleMethodError as exc:
    print(type(exc).__name__)
    print(exc)
try:
    fit.sensitivity(method="pfi", data=rossi, target="week", metric="r2", n_repeats=2)
except SensitivityError as exc:
    print(exc)
```

```text
time series False raw path True
mean predicted weeks 129.4
metric concordance
feature  importance  importance_std  rank
    age      0.0660          0.0109     1
   prio      0.0466          0.0093     2
  noise      0.0141          0.0070     3
    fin      0.0089          0.0101     4
pfi: n_jobs=2 is ignored; permutations run sequentially (metadata['n_jobs'] records 1).
raw
feature  importance direction
    age     33.2855         +
   prio      4.2918         -
    fin      3.7544         +
  noise      0.3593         +
feature  feature_value  effect
    fin           -0.1  -1.853
    fin            0.1   1.901
    age           -0.1 -15.497
    age            0.1  17.788
   prio           -0.1   2.180
   prio            0.1  -2.112
  noise           -0.1  -0.173
  noise            0.1   0.186
IncompatibleMethodError
pdp_2d needs the baked model matrix, which a raw-path time-series engine cannot predict from (its date column is not a number). Build the 2-D grid by hand with fit.predict() on raw copies of the data instead.
Unsupported metric 'r2' for a survival model. PFI scores survival_reg by concordance index; pass metric=None or 'concordance'.
```

The concordance order matches Chapter 134, including the noise column sitting above `fin`. `n_jobs=2` warns and is ignored, the same sentence as on a regression fit.

The tornado is a different unit. A 10% older `age` raises expected survival by 17.8 weeks, and a 10% younger `age` lowers it by 15.5. The importance, 33.3, is the gap between those two effects. Prior arrests push the other way: more priors, shorter expected time. Financial aid moves the prediction by about 1.9 weeks. The noise column moves it by under 0.2 weeks, which is the useful comparison. Concordance said noise and `fin` were hard to tell apart. In weeks, `fin` is about ten times the noise column.

![Tornado of ±10% shocks on the Rossi model. Age moves expected survival by about 16 to 18 weeks. Prior arrests, financial aid and the noise column are much smaller, and priors point the other way.](../images/ch115_survival_tornado.png)

`pdp_2d` refuses. The message calls the fit a raw-path time-series engine. `is_time_series_fit` on this object is False, and `is_raw_path_fit` is True, so the sentence in the error is using "time series" for the raw path. `ale_2d` and `h_statistic` are in the same baked-only group (Chapter 142). `metric="r2"` is refused, and the message names `concordance`.

PFI remains the ranking to quote. The tornado is there when someone asks how many weeks a 10% change moves the prediction, with the 129-week baseline kept in view: the level sits past the 52 weeks of follow-up.

## Summary

- On this fit `is_time_series_fit` is False and `is_raw_path_fit` is True. PFI's metric is `concordance`, and `age` leads at 0.066.
- A ±10% age shock moves expected survival by -15.5 and +17.8 weeks. The noise column moves it by about 0.2 weeks.
- `pdp_2d` raises `IncompatibleMethodError`. `n_jobs=2` warns and stores 1. `metric="r2"` raises `SensitivityError`.

## Exercises

1. Run `method="elasticity"` with `shock_pct=0.05` on this fit. `age` led the tornado. Does it lead the elasticity table too?
2. Drop the noise column from the formula and refit. Where does `fin` sit in the concordance ranking?
3. Run `method="ale_2d"` on this fit. Is the exception type the same as for `pdp_2d`?
