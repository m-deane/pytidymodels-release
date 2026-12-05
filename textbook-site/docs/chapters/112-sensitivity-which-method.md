# Chapter 135: Which question, which method

A trader asks one sentence. The method is the one whose answer is in the units of that sentence.

SHAP (`explain()`, Chapter 58) splits one prediction into contributions, in $/bbl for one row. Permutation importance ranks inputs by how far a score falls when a column is shuffled, on rows the model did not fit. Morris screens a long input list with a few dozen model runs. A tornado answers "what does 10% do?" in the units of the prediction.

![Four panels: SHAP for one row, PFI for a ranking on held-out rows, Morris for a long input list, and a tornado for a 10% shock.](../images/ch112_which_method.png)

The panel to open is the one whose label matches the sentence you were asked.

## Learning Objectives

- Match a desk question to SHAP, `pfi`, `morris` or `tornado`
- Read the `SensitivityError` that a misspelt keyword raises, and see that `None` skips the check
- See why `metadata['n_jobs']` stays 1 on a PFI result
- Tell a PFI interval from the `importance_std` on an OAT sweep
- Use `is_time_series_fit`, `is_raw_path_fit`, `required_history_buffer` and `TIME_SERIES_MODEL_TYPES`, and read `result.perturb == "mixed"`

## A keyword the method does not take

`sensitivity()` checks the keyword against the method before it runs anything. A typo raises `SensitivityError` and prints the names that would have been accepted. `groups=None` is treated as "not set", so a caller can hand every method the same bag.

The fit below is a linear model on 60 training rows. `x2` is almost a copy of `x1` (correlation 0.994 on the 20 test rows). That pair comes back in Chapter 143.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_sensitivity import SensitivityError
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 80
x1 = rng.normal(size=n)
x2 = 0.95 * x1 + rng.normal(scale=0.15, size=n)
y = 2.0 * x1 - 0.3 * x2 + rng.normal(scale=0.4, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:60], data.iloc[60:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)

try:
    fit.sensitivity(test, method="pfi", grops={"a": ["x1"]})
except SensitivityError as exc:
    print(exc)

ok = fit.sensitivity(test, method="pfi", groups=None, n_repeats=4)
print(ok.scores[["feature", "importance", "importance_std", "rank"]].round(4).to_string(index=False))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warned = fit.sensitivity(test, method="pfi", n_jobs=-1, n_repeats=4)
msgs = [str(item.message) for item in caught if "n_jobs" in str(item.message)]
print(msgs[0])
print("metadata n_jobs", warned.metadata["n_jobs"])
```

```text
Unknown keyword argument(s) for method 'pfi': ['grops']. Allowed: ['feature_level', 'grid_resolution', 'groups', 'metric', 'n_bins', 'n_trajectories', 'rollup', 'shock_pct'].
feature  importance  importance_std  rank
     x1      2.8892          0.4634     1
     x2      0.0419          0.0254     2
pfi: n_jobs=-1 is ignored; permutations run sequentially (metadata['n_jobs'] records 1).
metadata n_jobs 1
```

`grops` is refused. The allowed list includes `groups`, which is the real name, and a few keys the dispatcher accepts for every method so one shared bag does not have to be trimmed. `groups=None` ran. `n_jobs=-1` ran too, after a warning, and the metadata records 1.

The same warning is raised on a survival fit (Chapter 145). The shuffles are a loop in one process either way.

## What `importance_std` is counting

On PFI, `importance_std` is the spread of the shuffle repeats. `confidence_intervals()` turns that spread into a t interval. On OAT it is the spread of the effects along the shock grid, and the interval columns stay empty. Chapter 137 and Chapter 140 go through the formulas. Here both numbers come from the same 20 rows, so you can see they are not interchangeable.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import workflow

rng = np.random.default_rng(0)
n = 80
x1 = rng.normal(size=n)
x2 = 0.95 * x1 + rng.normal(scale=0.15, size=n)
y = 2.0 * x1 - 0.3 * x2 + rng.normal(scale=0.4, size=n)
data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
train, test = data.iloc[:60], data.iloc[60:]
fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)

pfi = fit.sensitivity(test, method="pfi", groups=None, n_repeats=4)
oat = fit.sensitivity(test, method="oat", shock_grid=[-0.2, 0.0, 0.2])
print("perturb", pfi.perturb, oat.perturb)
print(oat.scores[["feature", "importance", "importance_std", "direction"]].round(4).to_string(index=False))
print(pfi.confidence_intervals()[["feature", "ci_lower", "ci_upper"]].round(4).to_string(index=False))
print("oat intervals all missing", bool(oat.confidence_intervals()["ci_lower"].isna().all()))
```

```text
perturb baked baked
feature  importance  importance_std direction
     x1      0.0987          0.0806         +
     x2      0.0150          0.0123         -
feature  ci_lower  ci_upper
     x1    2.0377    3.7406
     x2   -0.0048    0.0886
oat intervals all missing True
```

OAT's default is `perturb="raw"`. On this formula fit there is no history to re-bake, so the run is baked and stays quiet, which is the rule in Chapter 134. The OAT `importance` is the largest absolute move in the prediction (about 0.10 on `x1`). The PFI `importance` is a drop in R squared (2.89 on `x1`). Putting those two 0.08-ish standard deviations on one axis would mix a shuffle with a curve.

![Left: PFI importance of x1 and x2 with the t interval from 4 shuffles. Right: OAT importance on the same rows, with no interval, because that spread is the shape of the shock grid.](../images/ch112_pfi_interval_vs_oat_spread.png)

`x2`'s PFI interval includes numbers below zero. With 4 shuffles and a correlation of 0.994, that column's rank is noise. Chapter 143's caveat list says the same thing in a sentence.

## Raw path, time series, and a mixed comparison

`is_time_series_fit` is True when the engine fits on the raw path and the model is one of the time-series types. `is_raw_path_fit` is True for those models and also for `survival_reg`, which is raw-path and is absent from `TIME_SERIES_MODEL_TYPES`. `required_history_buffer` reads a list of prepared recipe steps and returns how many past rows a raw perturbation needs. An empty list needs none.

`compare_sensitivity` records the perturb each fit actually used. When they disagree, `result.perturb` is `"mixed"` and a warning names the map.

```python
import warnings
import numpy as np
import pandas as pd
from py_parsnip import linear_reg, naive_reg
from py_sensitivity import (
    TIME_SERIES_MODEL_TYPES,
    compare_sensitivity,
    is_raw_path_fit,
    is_time_series_fit,
    required_history_buffer,
)
from py_workflows import workflow

print("history rows", required_history_buffer([]))
print(
    "arima_reg" in TIME_SERIES_MODEL_TYPES,
    "survival_reg" in TIME_SERIES_MODEL_TYPES,
    len(TIME_SERIES_MODEL_TYPES),
)

rng = np.random.default_rng(0)
n = 36
frame = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
    "x": rng.normal(size=n),
})
frame["y"] = 0.6 * frame["x"] + np.linspace(0, 1, n) + rng.normal(scale=0.1, size=n)
train, test = frame.iloc[:24], frame.iloc[24:]
lin = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
naive = workflow().add_formula("y ~ x").add_model(naive_reg()).fit(train)
print("linear", is_time_series_fit(lin), is_raw_path_fit(lin))
print("naive", is_time_series_fit(naive), is_raw_path_fit(naive))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    cmp = compare_sensitivity({"lin": lin, "naive": naive}, test, method="pfi", n_repeats=3)
print(cmp.perturb)
print(cmp.metadata["perturb_by_fit"])
print([str(item.message) for item in caught if "perturb" in str(item.message)][0])
print(cmp.scores[["model_id", "feature", "importance"]].round(3).to_string(index=False))
```

```text
history rows 0
True False 37
linear False False
naive True True
mixed
{'lin': 'baked', 'naive': 'raw'}
compare_sensitivity: fits used different perturb strategies {'lin': 'baked', 'naive': 'raw'}; result.perturb is 'mixed'.
     model_id feature  importance
          lin       x       2.246
        naive       x       0.000
__aggregate__       x       1.123
```

`TIME_SERIES_MODEL_TYPES` has 37 names. `arima_reg` is one of them. `survival_reg` is not. The linear fit is neither a time-series fit nor a raw-path fit. The naive fit is both, so its PFI runs raw.

The naive model ignores `x`, so the permutation scores 0. The aggregate row averages 2.246 and 0 and prints 1.123. That average mixes a baked score with a raw score, which is what the warning is for. Drop the naive fit, or skip the aggregate (`include_aggregate=False`), before you quote the 1.123.

The quickstart that walks a whole workflow is `../quickstart/SENSITIVITY_QUICKSTART.md`.

## Summary

- A misspelt keyword raises `SensitivityError` and lists the allowed names. `groups=None` runs.
- PFI with `n_jobs=-1` warns and stores `metadata['n_jobs']` as 1.
- On these 20 rows the PFI interval for `x1` is 2.04 to 3.74. The OAT interval is empty. OAT's `importance_std` of 0.081 is the grid, and the run's `perturb` is `baked`.
- A linear fit beside a naive fit produces `result.perturb == "mixed"`. The aggregate importance of `x`, 1.123, averages a real score with a zero.

## Exercises

1. Call `fit.sensitivity(test, method="pfi", n_bins=5)` on the linear fit. Does it raise, or does the shared-bag key get through?
2. Rerun the comparison with `include_aggregate=False`. Which row disappears, and which warning remains?
3. `required_history_buffer` on a lag recipe is Chapter 142. After you prep `step_lag(lags=[1, 4])`, what integer does the function return?
