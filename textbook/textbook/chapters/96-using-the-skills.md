# Chapter 185: Using the py-tidymodels skills

Chapter 188 described the skills repository: what is in it and which checks gate a change. This chapter is for the person at the keyboard. It shows how to install the skills, how to ask for work so the right skill is used, what a skill changes in the code an agent writes, and how to check that code yourself. Every code block below was run against the library, and its output is printed underneath.

## Learning Objectives

- Install the two plugins and the library at the commit the skills were checked against
- Phrase a request so Claude Code loads the matching skill, and know which skill covers which task
- Read a gotcha and use it: the wrong call, the right call, and how the claim was verified
- Recognise five traps the skills catch, each shown here with the library's own output
- Check an agent's work with the same commands the skills use
- Know the limits: what the skills cannot promise, and what changes between the pin and library HEAD

## What a skill does in a session

A skill is a Markdown file that Claude Code reads when your request matches its description. It does not run anything by itself. What it changes is the code the agent writes. The agent starts from the real signature of each call, the shape of each result and the traps the library holds, instead of from what it remembers of R's tidymodels.

A typical request goes like this. You ask for a 7-day forecast with time series cross-validation. Claude Code matches the request against each skill's `description`, loads `resampling` and `time-series-forecasting`, and follows their Workflow steps. The steps name exact calls such as `time_series_cv(train, date_column="date", initial=..., assess=...)`. They seal the test set, and they ask the agent to run its code and show the printed output. When the agent is about to write a call the skill lists as a gotcha, the skill gives it the correct form.

The skills do not replace reading the output. They make the first draft much more likely to be right. They also tell the agent what to print, so you can see whether it is.

```mermaid
flowchart LR
    A["Your request"] --> B["Match skill descriptions"]
    B --> C["Load skills"]
    C --> D["Follow Workflow steps"]
    D --> E["Write code with checked calls"]
    E --> F["Run it and print results"]
    F --> G["You read the output"]
```

## Install

Inside Claude Code, add the marketplace and install the plugin you need:

```text
/plugin marketplace add m-deane/pytidymodels-skills-standalone
/plugin install pytidymodels-users@pytidymodels-skills
/plugin install pytidymodels-developers@pytidymodels-skills
```

`pytidymodels-users` (24 skills) is for fitting, tuning, forecasting and reporting. `pytidymodels-developers` (4 skills) is for adding a model, an engine, a recipe step or a metric to the library itself. Most readers need only the first.

The skills were checked against one library commit, stored in the repository's `PINNED_SHA` file: `4c363bf`. Install that commit so that what the skills say matches what runs:

```bash
pip install "py-tidymodels[timeseries,bayes,gam,mlflow,interpret,sensitivity,causal] @ git+https://github.com/m-deane/py-tidymodels2@4c363bfcbdc42830fb03f9659662d6c2eb9626b3"
```

> **Note:** The examples in this chapter were run against library HEAD, not the pin, because the textbook tracks HEAD. Each of the five traps below behaves the same way at both commits. Where a skill states a fact that holds only at the pin, it says "at 4c363bf" and adds a note on HEAD.

## Asking for work

You do not call a skill by name. Each skill's description ends with "Use when ..." and a list of the phrases people type. Close wording helps the agent pick the right one. This table maps common requests to the skill that answers them.

| You ask for | Skill that covers it |
|---|---|
| "fit a model", "predict", "what does extract_outputs return" | `core-workflow` |
| "which models are there", "set an engine", "seed a random forest" | `model-catalog` |
| "split the data", "cross-validate", "time_series_cv" | `resampling` |
| "add lags", "build a recipe", "normalise", "dummy variables" | `recipes-feature-engineering` |
| "tune", "grid search", "select_best" | `hyperparameter-tuning` |
| "forecast", "ARIMA", "Prophet", "prediction intervals" | `time-series-forecasting` |
| "one model per store", "fit_nested", "panel" | `panel-nested-forecasting` |
| "compare many models", "workflow set", "rank" | `model-screening` |
| "backtest on vintages", "point in time", "as-of" | `vintage-backtesting` |
| "Bayesian", "priors", "PyMC" | `bayesian-modeling` |

The full list of 28 skills, with each description, is in the repository's README and on its documentation site. Ask for an outcome and name the data you have, for example "a 7-day forecast of `y` from `x` and `z` on this daily frame, with time series CV". That gives the agent enough to match the right skill and enough to write a complete script.

## Reading a gotcha

The Gotchas section of each skill is a list of traps, each written in one line:

```text
wrong usage → correct usage (verified: how the claim was checked)
```

The left side is a call the agent is likely to write from memory. The right side is the call that works, with the reason. The note in brackets says how the claim was checked: an `inspect.signature`, a runnable example in the skill's `examples/` folder, or a run on a named dataset. Two lines from `resampling`:

```text
- time_series_cv(df, v=5) → no v; use initial=, assess=, slice_limit= (verified: inspect.signature(py_rsample.time_series_cv))
- initial_split(df) on i.i.d. data → it is chronological here (first 75 percent train, last rows test), not random; shuffle with a seed first, or use vfold_cv
```

When you review an agent's code, the gotchas are a checklist. If the code contains the left side of a line, it has fallen into the trap.

## Five traps, with the library's output

Each example below uses the same small daily frame: 120 days, two predictors and an outcome. Each one shows the wrong call, the right one, and what the library prints.

### 1. Cross-validation that leaks the forecast horizon

The R signature of `time_series_cv` has `v`, and the Python one does not. The more serious trap is the gap. A 7-day-ahead forecast needs 7 days between the end of training and the first scored day, and that is what `lag` sets. `audit_resamples` checks it.

```python
import numpy as np
import pandas as pd
from py_rsample import time_series_cv, audit_resamples

rng = np.random.default_rng(42)
n = 120
df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"),
                   "x": rng.normal(size=n), "z": rng.normal(size=n)})
df["y"] = 10 + 2 * df["x"] + 0.5 * df["z"] + rng.normal(size=n)

try:
    time_series_cv(df, v=5)
except TypeError as err:
    print("TypeError:", err)

for lag in (0, 7):
    cv = time_series_cv(df, date_column="date", initial="60 days", assess="7 days",
                        skip="7 days", lag=lag, slice_limit=4)
    audit = audit_resamples(cv, date_column="date", target_horizon=7)
    print(f"lag={lag}: {len(cv)} splits, audit findings: {len(audit.findings)}")
```

```text
TypeError: time_series_cv() got an unexpected keyword argument 'v'
lag=0: 4 splits, audit findings: 4
lag=7: 4 splits, audit findings: 0
```

With `lag=0`, all four splits score days the model could not have seen at a 7-day horizon, and the audit reports each one. With `lag=7`, it reports none. The `resampling` skill tells the agent to set `lag` to the horizon and to run the audit. One of the skills' efficacy tasks checks exactly this.

![Two panels of four horizontal bars each, training days in blue and the 7 assessment days in orange. With lag=0 each assessment window starts the day after training ends and the audit reports 4 findings. With lag=7 a 7-day gap separates them and the audit reports 0.](../images/ch96_cv_lag_gap.png)

Figure: the four splits from each `time_series_cv` call above. The gap between the blue and orange bars is what `lag=7` adds, and it is what the audit checks against the 7-day horizon.

### 2. The `stats` frame is not numeric

`extract_outputs()` returns three frames (Chapter 6). In `stats`, the `value` column holds numbers and text together. The training rows include the first and last training dates as ISO strings whenever the frame has one date column, so a bare cast fails.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg

rng = np.random.default_rng(42)
n = 120
df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"),
                   "x": rng.normal(size=n), "z": rng.normal(size=n)})
df["y"] = 10 + 2 * df["x"] + 0.5 * df["z"] + rng.normal(size=n)

fit = linear_reg().fit(df.iloc[:90], "y ~ x + z").evaluate(df.iloc[90:])
outputs, coefficients, stats = fit.extract_outputs()
train = stats[stats["split"] == "train"]
print("value dtype:", stats["value"].dtype)
print("date rows:", sorted(train.loc[train["metric"].str.endswith("_date"), "metric"]))
try:
    pd.to_numeric(train.set_index("metric")["value"])
except ValueError as err:
    print("bare cast:", err)
vals = pd.to_numeric(train.set_index("metric")["value"], errors="coerce").dropna()
print("train r_squared:", round(float(vals["r_squared"]), 4))
```

```text
value dtype: object
date rows: ['train_end_date', 'train_start_date']
bare cast: Unable to parse string "2024-01-01T00:00:00.000000000" at position 19
train r_squared: 0.6305
```

The `core-workflow` skill gives the agent two safe forms: cast with `errors="coerce"`, or select metrics by name before casting. It also says why the error is hard to predict. Whether the date rows appear depends on the frame (a `DatetimeIndex` counts too) and is the same for every formula.

### 3. `y ~ . - z` does not drop `z`

The formula `y ~ .` means "every column except the outcome". Datetime columns are left out automatically. When the frame has a datetime column, though, a `- z` after the dot is ignored.

```python
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_workflows import Workflow

rng = np.random.default_rng(42)
n = 120
df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"),
                   "x": rng.normal(size=n), "z": rng.normal(size=n)})
df["y"] = 10 + 2 * df["x"] + 0.5 * df["z"] + rng.normal(size=n)

for formula, frame in [("y ~ . - z", df), ("y ~ . - z", df.drop(columns="date")), ("y ~ x", df)]:
    coefs = Workflow().add_formula(formula).add_model(linear_reg()).fit(frame).extract_outputs()[1]
    label = "with date" if "date" in frame else "no date  "
    print(f"{formula:<10} {label} -> {coefs['variable'].tolist()}")
```

```text
y ~ . - z  with date -> ['Intercept', 'x', 'z']
y ~ . - z  no date   -> ['Intercept', 'x']
y ~ x      with date -> ['Intercept', 'x']
```

This is a library bug, and the skill records it as one. The model you get is not the one you asked for, and no warning says so. The workaround in `core-workflow` is to name the predictors, or to drop the column from the frame before fitting.

> **Note:** The output above is what the library version the skills are verified against prints. Re-running this block on a later py-tidymodels checkout gives `['Intercept', 'x']` on the first line as well: the later code drops `z` even when the frame has a date column. Check which version you have before you rely on either behaviour, and keep naming the predictors, which is correct on both.

### 4. A seed that does nothing, and a prior that does too much

Two quieter traps. `initial_split` is an alias of `initial_time_split`, so the split is chronological and a `seed=` argument is accepted and ignored. In `py_bayes`, a prior written as `"half_cauchy(0, 2)"` is read as `beta=0`, a prior with zero scale. The author meant location 0 and scale 2.

```python
import numpy as np
import pandas as pd
from py_rsample import initial_split, training, testing
from py_bayes import parse_prior

df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=120, freq="D"),
                   "y": np.arange(120.0)})
for seed in (1, 99):
    split = initial_split(df, prop=0.75, seed=seed)
    tr, te = training(split), testing(split)
    print(f"seed={seed}: train {tr['date'].min().date()}..{tr['date'].max().date()}, "
          f"test {te['date'].min().date()}..{te['date'].max().date()}")

print(parse_prior("half_cauchy(2)"))
print(parse_prior("half_cauchy(0, 2)"))
```

```text
seed=1: train 2024-01-01..2024-03-30, test 2024-03-31..2024-04-29
seed=99: train 2024-01-01..2024-03-30, test 2024-03-31..2024-04-29
{'dist': 'half_cauchy', 'beta': 2.0}
{'dist': 'half_cauchy', 'beta': 0.0}
```

The two seeds give the same split, because the rows are taken in date order. For a random split of i.i.d. rows, shuffle with a seed first, or use `vfold_cv`. At the skills' pin, sampling with the two-number form failed with `SamplingError: Initial evaluation of model at starting point failed`. The `bayesian-modeling` skill gives the one-number form, `"half_cauchy(2)"`.

> **Warning:** Code copied from older material often carries one of these forms. A wrong call that raises an error is easy to spot. A seed that is ignored, a column that stays in the model, or a prior with zero scale gives no error, so the result looks fine and is wrong.

### 5. Results that depend on the machine

One gotcha in `panel-nested-forecasting` is about the machine the code runs on. `panel_reg(random_effects="intercept")` fitted with `fit_global` can raise `numpy.linalg.LinAlgError('Singular matrix')` when the groups are hard to tell apart. Whether it does depends on which OpenBLAS kernel NumPy picked for your CPU. On 40 seeded two-group panels it failed on 31 with the Haswell kernel and on none with the generic Prescott kernel. The skill gives two routes that worked on both: put the group in the formula (`y ~ x + store` with `linear_reg`), or pass `panel_reg(intercept=False)`. The example for that gotcha runs the check under both kernels, so it passes on either machine.

## Checking the agent's work

Three habits catch most problems.

1. **Ask for the run, not just the code.** Every skill's Workflow ends by telling the agent to run the script and show the printed output. If the reply has code but no output, ask for the output.
2. **Read the numbers against the gotchas.** A `stats` table cast without `errors="coerce"`, a split with `seed=`, or a CV with `lag=0` on a multi-step forecast each match a line in a skill.
3. **Run the skill's own examples when in doubt.** Each skill ships runnable scripts under `examples/`. In a clone of the skills repository, with the pinned library installed:

```bash
python scripts/run_examples.py --skill resampling
```

The command runs every example of that skill in a fresh temporary directory and prints a PASS or FAIL table. If an example fails on your machine, the skill's claim does not hold there. That is worth knowing before you trust code built on it.

## Limits

- **The skills describe one commit.** They were checked at `4c363bf`. Behaviour that changed after it may differ. A claim marked "at 4c363bf" carries a note on HEAD.
- **They teach calls, not judgement.** A skill can stop `vfold_cv` on dated data. It cannot tell you whether a 7-day horizon is the right business question.
- **Some traps are library bugs.** Thirteen recorded gaps are library issues, such as the `y ~ . - z` case above. The skills give a workaround, and the fix belongs in the library.
- **Efficacy is measured, and the measurement is modest.** On the repository's 22 efficacy tasks, agents with and without the skills passed every task. The skills made them faster. They did not make them cheaper (Chapter 188).

## Summary

- Install `pytidymodels-users` (and `pytidymodels-developers` if you extend the library), and install the library at `4c363bf`, the commit in `PINNED_SHA`.
- Skills load from your wording. Ask for an outcome and name your data, and the right skill follows.
- A gotcha reads `wrong usage → correct usage (verified: ...)`. Use the left sides as a review checklist.
- Five traps shown here: CV with no gap before a multi-step horizon, a `stats` column that is not numeric, `y ~ . - z` keeping `z`, an ignored split seed with a zero-scale half-Cauchy prior, and a failure that depends on the BLAS kernel.
- Ask for printed output, read it against the gotchas, and run `scripts/run_examples.py --skill <name>` when a claim matters.

Chapter 187 explains how the skills were written and checked, including the loop that found most of the traps in this chapter.

## Exercises

1. Take a script an agent wrote for you. List every call it makes from `py_rsample`, and check each against the Gotchas section of `resampling`.
2. Re-run trap 1 with `assess="14 days"` and `target_horizon=14`. Which `lag` gives zero audit findings?
3. Add a second datetime column to the frame in trap 2. Do the date rows still appear in `stats`? Then set a `DatetimeIndex` as well and check again.
4. Fit trap 3's formula through a recipe, `recipe("y ~ . - z", df)`, instead of a formula workflow. Is `z` dropped?
5. Write a prompt that should load `vintage-backtesting`, and one that should load `panel-nested-forecasting`. Check which skill the agent reports using.

## Related: the in-repo guards

The skills in this chapter are guidance a host reads. For checks that refuse a leaking call in code, with output you can reproduce, see `py_skills_ai` in [Chapter 92](161-workflows-and-hooks.md), and the MCP server a host drives in [Chapter 86](158-the-mcp-tool-inventory.md) and [Chapter 87](159-driving-the-server-in-process.md).
